#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

MODEL="${MODEL:-/root/data-public/huggingface-models/Qwen/Qwen3-4B}"
DATA_DIR="${DATA_DIR:-/root/LongBench/data/data}"
COEFFICIENTS="${COEFFICIENTS:-${ROOT_DIR}/artifacts/kvzip_distance_nnls_30samples/nnls_coefficients.npz}"
echo "😀 load coefficients from ${COEFFICIENTS}"
TASKS="${TASKS:-qasper multifieldqa_en hotpotqa 2wikimqa}"
SAMPLES="${SAMPLES:-50}"
START_INDEX="${START_INDEX:-0}"
MAX_CONTEXT_TOKENS="${MAX_CONTEXT_TOKENS:-32000}"
CODE_QUERY_TOKENS="${CODE_QUERY_TOKENS:-512}"
KV_BUDGET="${KV_BUDGET:-2048}"
SINK_SIZE="${SINK_SIZE:-32}"
RECENT_SIZE="${RECENT_SIZE:-512}"
PREFILL_CHUNK_SIZE="${PREFILL_CHUNK_SIZE:-128}"
KVZIP_CHUNK_SIZE="${KVZIP_CHUNK_SIZE:-2000}"
SCORING_BACKEND="${SCORING_BACKEND:-auto}"
METHODS="${METHODS:-fullcache kvzip_max kvzip_total nnls_distance}"
DEVICES="${DEVICES:-cuda:0 cuda:1}"
DTYPE="${DTYPE:-bfloat16}"
RUN_TESTS="${RUN_TESTS:-1}"
USE_LONGBENCH_E="${USE_LONGBENCH_E:-0}"
RUN_DIR="${RUN_DIR:-${ROOT_DIR}/artifacts/kvzip_longbench/run_${TIMESTAMP}}"
OUTPUT="${OUTPUT:-${ROOT_DIR}/artifacts/kvzip_longbench/longbench_${TIMESTAMP}.json}"

read -r -a TASK_ARGS <<< "${TASKS}"
read -r -a METHOD_ARGS <<< "${METHODS}"
read -r -a DEVICE_ARGS <<< "${DEVICES}"
if [[ "${#DEVICE_ARGS[@]}" -eq 0 ]]; then
  echo "DEVICES must contain at least one device" >&2
  exit 1
fi
if [[ "${SAMPLES}" -le 0 ]]; then
  echo "SAMPLES must be positive" >&2
  exit 1
fi

mkdir -p "${RUN_DIR}" "$(dirname "${OUTPUT}")"

echo "================================================================"
echo "LongBench downstream comparison (query-agnostic; non-E by default)"
echo "================================================================"
echo "tasks                = ${TASKS}"
echo "samples per task     = ${SAMPLES}, start=${START_INDEX}"
echo "devices              = ${DEVICES}"
echo "methods              = ${METHODS}"
echo "scoring backend      = ${SCORING_BACKEND}"
echo "model                = ${MODEL}"
echo "coefficients         = ${COEFFICIENTS}"
echo "budget               = ${KV_BUDGET} (global/non-uniform)"
echo "sink/recent          = ${SINK_SIZE}/${RECENT_SIZE}"
echo "max context          = ${MAX_CONTEXT_TOKENS}"
echo "code query suffix     = ${CODE_QUERY_TOKENS} tokens (lcc/repobench-p)"
echo "eviction             = physically packed ragged cache"
echo "LongBench-E          = ${USE_LONGBENCH_E}"
echo "run directory        = ${RUN_DIR}"
echo "final output         = ${OUTPUT}"
echo "================================================================"

if [[ "${RUN_TESTS}" == "1" ]]; then
  echo "[1/3] Running unit tests"
  python "${ROOT_DIR}/tests/run_unit_tests.py"
else
  echo "[1/3] Unit tests skipped (RUN_TESTS=${RUN_TESTS})"
fi

shard_size() {
  local rank="$1"
  local workers="$2"
  local total="$3"
  local base=$((total / workers))
  local remainder=$((total % workers))
  if (( rank < remainder )); then
    echo $((base + 1))
  else
    echo "${base}"
  fi
}

shard_start() {
  local rank="$1"
  local workers="$2"
  local total="$3"
  local base=$((total / workers))
  local remainder=$((total % workers))
  echo $((START_INDEX + rank * base + (rank < remainder ? rank : remainder)))
}

echo "[2/3] Running GPU shards"
PIDS=()
SHARD_OUTPUTS=()
WORKERS="${#DEVICE_ARGS[@]}"
for rank in "${!DEVICE_ARGS[@]}"; do
  count="$(shard_size "${rank}" "${WORKERS}" "${SAMPLES}")"
  if [[ "${count}" -eq 0 ]]; then
    continue
  fi
  start="$(shard_start "${rank}" "${WORKERS}" "${SAMPLES}")"
  device="${DEVICE_ARGS[${rank}]}"
  shard_output="${RUN_DIR}/shard_${rank}.json"
  SHARD_OUTPUTS+=("${shard_output}")
  echo "  shard=${rank} device=${device} range=[${start},$((start + count)))"

  EXTRA_ARGS=()
  if [[ "${USE_LONGBENCH_E}" == "1" ]]; then
    EXTRA_ARGS+=(--longbench-e)
  fi
  python "${ROOT_DIR}/scripts/evaluate_kvzip_longbench.py" \
    --model "${MODEL}" \
    --data-dir "${DATA_DIR}" \
    --coefficients "${COEFFICIENTS}" \
    --output "${shard_output}" \
    --tasks "${TASK_ARGS[@]}" \
    --methods "${METHOD_ARGS[@]}" \
    --samples "${count}" \
    --start-index "${start}" \
    --max-context-tokens "${MAX_CONTEXT_TOKENS}" \
    --code-query-tokens "${CODE_QUERY_TOKENS}" \
    --budget "${KV_BUDGET}" \
    --sink-size "${SINK_SIZE}" \
    --recent-size "${RECENT_SIZE}" \
    --prefill-chunk-size "${PREFILL_CHUNK_SIZE}" \
    --kvzip-chunk-size "${KVZIP_CHUNK_SIZE}" \
    --scoring-backend "${SCORING_BACKEND}" \
    --device "${device}" \
    --dtype "${DTYPE}" \
    "${EXTRA_ARGS[@]}" &
  PIDS+=("$!")
done

FAILED=0
for pid in "${PIDS[@]}"; do
  if ! wait "${pid}"; then
    FAILED=1
  fi
done
if [[ "${FAILED}" -ne 0 ]]; then
  echo "At least one LongBench shard failed; shard outputs remain in ${RUN_DIR}" >&2
  exit 1
fi

echo "[3/3] Merging paired shard results"
MERGE_ARGS=()
for shard_output in "${SHARD_OUTPUTS[@]}"; do
  MERGE_ARGS+=(--input "${shard_output}")
done
python "${ROOT_DIR}/scripts/merge_kvzip_longbench.py" \
  "${MERGE_ARGS[@]}" \
  --output "${OUTPUT}"

echo "================================================================"
echo "JSON: ${OUTPUT}"
echo "CSV:  ${OUTPUT%.json}.csv"
echo "MD:   ${OUTPUT%.json}.md"
echo "================================================================"
