#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

CONDA_ENV="${CONDA_ENV:-farsight_env}"
MODEL="${MODEL:-/root/data-public/huggingface-models/Qwen/Qwen3-4B}"
BASELINE_ROOT="${BASELINE_ROOT:-/root/distance_based_attention}"
RULER_ROOT="${RULER_ROOT:-${ROOT_DIR}/third_party/RULER}"
OURS_COEFFICIENTS="${OURS_COEFFICIENTS:-${ROOT_DIR}/artifacts/kvzip_distance_uniform1_isotonic_128samples_0720/max_weighted_coefficients.npz}"
BASELINE_COEFFICIENTS="${BASELINE_COEFFICIENTS:-${BASELINE_ROOT}/artifacts/longbench_comparison_20260709_131631/calibration_sum/coefficients.npz}"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/artifacts/ruler/data}"
RUN_DIR="${RUN_DIR:-${ROOT_DIR}/artifacts/ruler/run_${TIMESTAMP}}"

LENGTHS="${LENGTHS:-4096 32768}"
BUDGET_CONFIGS="${BUDGET_CONFIGS:-512:128 1024:256 2048:512}"
TASKS="${TASKS:-niah_single_1 niah_single_2 niah_single_3 niah_multikey_1 niah_multikey_2 niah_multikey_3 niah_multivalue niah_multiquery vt cwe fwe qa_1 qa_2}"
METHODS="${METHODS:-kvzip_max max_weighted_isotonic h2o snapkv pyramidkv}"
SAMPLES="${SAMPLES:-500}"
START_INDEX="${START_INDEX:-0}"
DEVICES="${DEVICES:-cuda:0 cuda:1}"
SINK_SIZE="${SINK_SIZE:-32}"
PREFILL_CHUNK_SIZE="${PREFILL_CHUNK_SIZE:-128}"
KVZIP_CHUNK_SIZE="${KVZIP_CHUNK_SIZE:-2000}"
QUERY_CHUNK_SIZE="${QUERY_CHUNK_SIZE:-128}"
DTYPE="${DTYPE:-bfloat16}"
PREPARE_DATA="${PREPARE_DATA:-0}"
RUN_TESTS="${RUN_TESTS:-1}"
NO_CHAT_TEMPLATE="${NO_CHAT_TEMPLATE:-0}"

read -r -a LENGTH_ARGS <<< "${LENGTHS}"
read -r -a BUDGET_ARGS <<< "${BUDGET_CONFIGS}"
read -r -a TASK_ARGS <<< "${TASKS}"
read -r -a METHOD_ARGS <<< "${METHODS}"
read -r -a DEVICE_ARGS <<< "${DEVICES}"
if [[ "${#DEVICE_ARGS[@]}" -eq 0 ]]; then
  echo "ERROR: DEVICES must contain at least one device" >&2
  exit 1
fi
if [[ "${SAMPLES}" -le 0 ]]; then
  echo "ERROR: SAMPLES must be positive" >&2
  exit 1
fi
if [[ "${START_INDEX}" -lt 0 ]]; then
  echo "ERROR: START_INDEX must be non-negative" >&2
  exit 1
fi
workers="${#DEVICE_ARGS[@]}"
if [[ "${#METHOD_ARGS[@]}" -eq 0 ]]; then
  echo "ERROR: METHODS must contain at least one method" >&2
  exit 1
fi

KVZIP_METHOD_ARGS=()
BASELINE_METHOD_ARGS=()
SEEN_METHODS=" "
for method in "${METHOD_ARGS[@]}"; do
  if [[ "${method}" == "full_cache" ]]; then
    method="fullcache"
  fi
  if [[ "${SEEN_METHODS}" == *" ${method} "* ]]; then
    echo "ERROR: duplicate method ${method} in METHODS" >&2
    exit 1
  fi
  SEEN_METHODS+="${method} "
  case "${method}" in
    fullcache|kvzip_max|max_weighted_isotonic)
      KVZIP_METHOD_ARGS+=("${method}")
      ;;
    h2o|snapkv|pyramidkv)
      BASELINE_METHOD_ARGS+=("${method}")
      ;;
    *)
      echo "ERROR: unknown method ${method}; choose from: fullcache kvzip_max max_weighted_isotonic h2o snapkv pyramidkv" >&2
      exit 1
      ;;
  esac
done

needs_ours_coefficients=0
for method in "${KVZIP_METHOD_ARGS[@]}"; do
  if [[ "${method}" != "fullcache" ]]; then
    needs_ours_coefficients=1
  fi
done
if [[ "${needs_ours_coefficients}" == "1" && ! -f "${OURS_COEFFICIENTS}" ]]; then
  echo "ERROR: missing ours coefficients: ${OURS_COEFFICIENTS}" >&2
  exit 1
fi
if [[ "${#BASELINE_METHOD_ARGS[@]}" -gt 0 && ! -f "${BASELINE_COEFFICIENTS}" ]]; then
  echo "ERROR: missing baseline coefficients: ${BASELINE_COEFFICIENTS}" >&2
  exit 1
fi

if [[ "${PREPARE_DATA}" == "1" ]]; then
  MODEL="${MODEL}" DATA_ROOT="${DATA_ROOT}" RULER_ROOT="${RULER_ROOT}" LENGTHS="${LENGTHS}" \
    TASKS="${TASKS}" SAMPLES="$((START_INDEX + SAMPLES))" CONDA_ENV="${CONDA_ENV}" \
    bash "${ROOT_DIR}/scripts/prepare_ruler_data.sh"
fi

for length in "${LENGTH_ARGS[@]}"; do
  for task in "${TASK_ARGS[@]}"; do
    data_file="${DATA_ROOT}/${length}/${task}/validation.jsonl"
    if [[ ! -f "${data_file}" ]]; then
      echo "ERROR: missing ${data_file}. Set PREPARE_DATA=1 or run prepare_ruler_data.sh." >&2
      exit 1
    fi
  done
done

mkdir -p "${RUN_DIR}"
if [[ "${RUN_TESTS}" == "1" ]]; then
  conda run --no-capture-output -n "${CONDA_ENV}" python "${ROOT_DIR}/tests/run_unit_tests.py"
fi

echo "================================================================================"
echo "RULER comparison"
echo "model=${MODEL}"
echo "lengths=${LENGTHS}"
echo "budget:recent=${BUDGET_CONFIGS}"
echo "tasks=${TASKS}"
echo "methods=${METHODS}"
echo "samples=${SAMPLES}, start=${START_INDEX}"
echo "devices=${DEVICES}"
echo "budget strategy=global/non-uniform"
echo "run_dir=${RUN_DIR}"
echo "================================================================================"

shard_size() {
  local rank="$1" total="$2"
  local base=$((total / workers))
  local remainder=$((total % workers))
  if (( rank < remainder )); then
    echo $((base + 1))
  else
    echo "${base}"
  fi
}

shard_start() {
  local rank="$1" total="$2"
  local base=$((total / workers))
  local remainder=$((total % workers))
  echo $((START_INDEX + rank * base + (rank < remainder ? rank : remainder)))
}

jobs=()
for length in "${LENGTH_ARGS[@]}"; do
  for config in "${BUDGET_ARGS[@]}"; do
    IFS=: read -r budget recent <<< "${config}"
    if [[ -z "${budget}" || -z "${recent}" ]]; then
      echo "ERROR: invalid BUDGET_CONFIGS entry ${config}; expected budget:recent" >&2
      exit 1
    fi
    if [[ "${budget}" -lt $((SINK_SIZE + recent)) ]]; then
      echo "ERROR: budget ${budget} cannot cover sink=${SINK_SIZE} and recent=${recent}" >&2
      exit 1
    fi
    active_backends=()
    [[ "${#KVZIP_METHOD_ARGS[@]}" -gt 0 ]] && active_backends+=(kvzip)
    [[ "${#BASELINE_METHOD_ARGS[@]}" -gt 0 ]] && active_backends+=(baseline)
    for backend in "${active_backends[@]}"; do
      for rank in "${!DEVICE_ARGS[@]}"; do
        count="$(shard_size "${rank}" "${SAMPLES}")"
        if [[ "${count}" -eq 0 ]]; then
          continue
        fi
        start="$(shard_start "${rank}" "${SAMPLES}")"
        jobs+=("${rank}|${backend}|${length}|${budget}|${recent}|${start}|${count}")
      done
    done
  done
done

worker() {
  local rank="$1" device="$2"
  local job target_rank backend length budget recent shard_start_index shard_samples output
  for job_index in "${!jobs[@]}"; do
    job="${jobs[${job_index}]}"
    IFS='|' read -r target_rank backend length budget recent shard_start_index shard_samples <<< "${job}"
    if [[ "${target_rank}" -ne "${rank}" ]]; then
      continue
    fi
    output_dir="${RUN_DIR}/${length}/budget_${budget}"
    mkdir -p "${output_dir}"
    extra_args=()
    if [[ "${NO_CHAT_TEMPLATE}" == "1" ]]; then
      extra_args+=(--no-chat-template)
    fi
    echo "[worker ${rank}] backend=${backend}, device=${device}, length=${length}, budget=${budget}, recent=${recent}, samples=[${shard_start_index},$((shard_start_index + shard_samples)))"
    if [[ "${backend}" == "kvzip" ]]; then
      output="${output_dir}/kvzip_shard_${rank}.json"
      conda run --no-capture-output -n "${CONDA_ENV}" \
        python "${ROOT_DIR}/scripts/evaluate_kvzip_ruler.py" \
          --model "${MODEL}" \
          --data-dir "${DATA_ROOT}/${length}" \
          --coefficients "${OURS_COEFFICIENTS}" \
          --output "${output}" \
          --tasks "${TASK_ARGS[@]}" \
          --methods "${KVZIP_METHOD_ARGS[@]}" \
          --samples "${shard_samples}" \
          --start-index "${shard_start_index}" \
          --context-length "${length}" \
          --budget "${budget}" \
          --sink-size "${SINK_SIZE}" \
          --recent-size "${recent}" \
          --prefill-chunk-size "${PREFILL_CHUNK_SIZE}" \
          --kvzip-chunk-size "${KVZIP_CHUNK_SIZE}" \
          --device "${device}" \
          --dtype "${DTYPE}" \
          "${extra_args[@]}"
    else
      output="${output_dir}/baseline_shard_${rank}.json"
      conda run --no-capture-output -n "${CONDA_ENV}" \
        python "${ROOT_DIR}/scripts/evaluate_baseline_ruler.py" \
          --baseline-root "${BASELINE_ROOT}" \
          --model "${MODEL}" \
          --data-dir "${DATA_ROOT}/${length}" \
          --coefficients "${BASELINE_COEFFICIENTS}" \
          --output "${output}" \
          --tasks "${TASK_ARGS[@]}" \
          --methods "${BASELINE_METHOD_ARGS[@]}" \
          --samples "${shard_samples}" \
          --start-index "${shard_start_index}" \
          --context-length "${length}" \
          --budget "${budget}" \
          --sink-size "${SINK_SIZE}" \
          --recent-size "${recent}" \
          --query-chunk-size "${QUERY_CHUNK_SIZE}" \
          --device "${device}" \
          --dtype "${DTYPE}" \
          "${extra_args[@]}"
    fi
  done
}

pids=()
for rank in "${!DEVICE_ARGS[@]}"; do
  worker "${rank}" "${DEVICE_ARGS[${rank}]}" &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    failed=1
  fi
done
if [[ "${failed}" -ne 0 ]]; then
  echo "ERROR: at least one RULER worker failed; partial outputs remain in ${RUN_DIR}" >&2
  exit 1
fi

for length in "${LENGTH_ARGS[@]}"; do
  for config in "${BUDGET_ARGS[@]}"; do
    IFS=: read -r budget recent <<< "${config}"
    output_dir="${RUN_DIR}/${length}/budget_${budget}"
    backend_merge_args=()
    if [[ "${#KVZIP_METHOD_ARGS[@]}" -gt 0 ]]; then
      shard_merge_args=()
      for rank in "${!DEVICE_ARGS[@]}"; do
        count="$(shard_size "${rank}" "${SAMPLES}")"
        [[ "${count}" -eq 0 ]] && continue
        shard_merge_args+=(--input "${output_dir}/kvzip_shard_${rank}.json")
      done
      conda run --no-capture-output -n "${CONDA_ENV}" \
        python "${ROOT_DIR}/scripts/merge_ruler_shards.py" \
          "${shard_merge_args[@]}" \
          --output "${output_dir}/kvzip.json"
      backend_merge_args+=(--input "${output_dir}/kvzip.json")
    fi
    if [[ "${#BASELINE_METHOD_ARGS[@]}" -gt 0 ]]; then
      shard_merge_args=()
      for rank in "${!DEVICE_ARGS[@]}"; do
        count="$(shard_size "${rank}" "${SAMPLES}")"
        [[ "${count}" -eq 0 ]] && continue
        shard_merge_args+=(--input "${output_dir}/baseline_shard_${rank}.json")
      done
      conda run --no-capture-output -n "${CONDA_ENV}" \
        python "${ROOT_DIR}/scripts/merge_ruler_shards.py" \
          "${shard_merge_args[@]}" \
          --output "${output_dir}/baselines.json"
      backend_merge_args+=(--input "${output_dir}/baselines.json")
    fi
    conda run --no-capture-output -n "${CONDA_ENV}" \
      python "${ROOT_DIR}/scripts/merge_ruler_outputs.py" \
        "${backend_merge_args[@]}" \
        --output "${output_dir}/ruler.json"
  done
done

echo "================================================================================"
echo "RULER results: ${RUN_DIR}"
find "${RUN_DIR}" -name ruler.md -print | sort
echo "================================================================================"

