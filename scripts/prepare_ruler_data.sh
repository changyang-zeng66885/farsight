#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
RULER_ROOT="${RULER_ROOT:-${ROOT_DIR}/third_party/RULER}"
CONDA_ENV="${CONDA_ENV:-farsight_env}"
MODEL="${MODEL:-/root/data-public/huggingface-models/Qwen/Qwen3-4B}"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/artifacts/ruler/data}"
NLTK_DATA_DIR="${RULER_NLTK_DATA:-${ROOT_DIR}/third_party/nltk_data}"
LENGTHS="${LENGTHS:-4096 32768}"
TASKS="${TASKS:-niah_single_1 niah_single_2 niah_single_3 niah_multikey_1 niah_multikey_2 niah_multikey_3 niah_multivalue niah_multiquery vt cwe fwe qa_1 qa_2}"
SAMPLES="${SAMPLES:-500}"
SEED="${SEED:-42}"

PREPARE="${RULER_ROOT}/scripts/data/prepare.py"
if [[ ! -f "${PREPARE}" ]]; then
  echo "ERROR: NVIDIA/RULER not found at ${RULER_ROOT}. Run scripts/setup_ruler.sh first." >&2
  exit 1
fi
if [[ ! -d "${NLTK_DATA_DIR}/tokenizers/punkt" || ! -d "${NLTK_DATA_DIR}/tokenizers/punkt_tab" ]]; then
  echo "ERROR: project-local NLTK data is missing. Run scripts/setup_ruler.sh." >&2
  exit 1
fi
export NLTK_DATA="${NLTK_DATA_DIR}"
if [[ "${SAMPLES}" -le 0 ]]; then
  echo "ERROR: SAMPLES must be positive" >&2
  exit 1
fi

conda run -n "${CONDA_ENV}" python -c "import nltk, wonderwords, yaml, transformers, tenacity" || {
  echo "ERROR: RULER generation dependencies are missing. Run scripts/setup_ruler.sh." >&2
  exit 1
}

read -r -a LENGTH_ARGS <<< "${LENGTHS}"
read -r -a TASK_ARGS <<< "${TASKS}"
for length in "${LENGTH_ARGS[@]}"; do
  if [[ "${length}" -le 0 ]]; then
    echo "ERROR: context lengths must be positive: ${length}" >&2
    exit 1
  fi
  length_dir="${DATA_ROOT}/${length}"
  mkdir -p "${length_dir}"
  for task in "${TASK_ARGS[@]}"; do
    echo "Preparing RULER task=${task}, length=${length}, samples=${SAMPLES}"
    conda run --no-capture-output -n "${CONDA_ENV}" \
      python "${PREPARE}" \
        --save_dir "${length_dir}" \
        --benchmark synthetic \
        --task "${task}" \
        --tokenizer_path "${MODEL}" \
        --tokenizer_type hf \
        --max_seq_length "${length}" \
        --model_template_type base \
        --num_samples "${SAMPLES}" \
        --random_seed "${SEED}"
    output="${length_dir}/${task}/validation.jsonl"
    if [[ ! -f "${output}" ]]; then
      echo "ERROR: RULER generator did not create ${output}" >&2
      exit 1
    fi
    lines="$(wc -l < "${output}")"
    if [[ "${lines}" -ne "${SAMPLES}" ]]; then
      echo "ERROR: ${output} contains ${lines} samples; expected ${SAMPLES}" >&2
      exit 1
    fi
  done
done

echo "RULER data ready: ${DATA_ROOT}"

