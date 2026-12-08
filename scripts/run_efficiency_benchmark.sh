#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

MODEL="${MODEL:-/root/data-public/huggingface-models/Qwen/Qwen3-4B}"
DATA="${DATA:-/root/data-public/huggingface-datasets/THUDM/LongAlign-10k/long.jsonl}"
COEFFICIENTS="${COEFFICIENTS:-${ROOT_DIR}/artifacts/kvzip_distance_uniform50_isotonic_128samples_0719/max_weighted_coefficients.npz}"
METHODS="${METHODS:-fullcache kvzip_max max_weighted_isotonic}"
START_INDEX="${START_INDEX:-256}"
NUM_SAMPLES="${NUM_SAMPLES:-30}"
MAX_CONTEXT_TOKENS="${MAX_CONTEXT_TOKENS:-8192}"
MAX_ANSWER_TOKENS="${MAX_ANSWER_TOKENS:-256}"
KV_BUDGET="${KV_BUDGET:-2048}"
SINK_SIZE="${SINK_SIZE:-32}"
RECENT_SIZE="${RECENT_SIZE:-512}"
PREFILL_CHUNK_SIZE="${PREFILL_CHUNK_SIZE:-128}"
KVZIP_CHUNK_SIZE="${KVZIP_CHUNK_SIZE:-2000}"
PPL_CHUNK_SIZE="${PPL_CHUNK_SIZE:-128}"
PPL_ATOL="${PPL_ATOL:-0.01}"
PPL_RTOL="${PPL_RTOL:-0.00001}"
DEVICE="${DEVICE:-cuda:0}"
DTYPE="${DTYPE:-bfloat16}"
REFERENCE_PPL_JSON="${REFERENCE_PPL_JSON:-}"
STRICT_PPL_MATCH="${STRICT_PPL_MATCH:-0}"
OUTPUT="${OUTPUT:-${ROOT_DIR}/artifacts/kvzip_efficiency/seqlen${MAX_CONTEXT_TOKENS}_budget${KV_BUDGET}_${TIMESTAMP}.json}"

EXTRA_ARGS=()
if [[ -n "${REFERENCE_PPL_JSON}" ]]; then
  EXTRA_ARGS+=(--reference-ppl-json "${REFERENCE_PPL_JSON}")
fi
if [[ "${STRICT_PPL_MATCH}" == "1" ]]; then
  EXTRA_ARGS+=(--strict-ppl-match)
fi

echo "methods=${METHODS}"
echo "split=[${START_INDEX},$((START_INDEX + NUM_SAMPLES))) max_context=${MAX_CONTEXT_TOKENS} budget=${KV_BUDGET}"
echo "coefficients=${COEFFICIENTS}"
echo "reference_ppl_json=${REFERENCE_PPL_JSON:-none}"
echo "output=${OUTPUT}"

python "${ROOT_DIR}/scripts/evaluate_kvzip_efficiency.py" \
  --model "${MODEL}" \
  --data "${DATA}" \
  --coefficients "${COEFFICIENTS}" \
  --output "${OUTPUT}" \
  --methods ${METHODS} \
  --start-index "${START_INDEX}" \
  --num-samples "${NUM_SAMPLES}" \
  --max-context-tokens "${MAX_CONTEXT_TOKENS}" \
  --max-answer-tokens "${MAX_ANSWER_TOKENS}" \
  --budget "${KV_BUDGET}" \
  --sink-size "${SINK_SIZE}" \
  --recent-size "${RECENT_SIZE}" \
  --prefill-chunk-size "${PREFILL_CHUNK_SIZE}" \
  --kvzip-chunk-size "${KVZIP_CHUNK_SIZE}" \
  --ppl-chunk-size "${PPL_CHUNK_SIZE}" \
  --ppl-atol "${PPL_ATOL}" \
  --ppl-rtol "${PPL_RTOL}" \
  --device "${DEVICE}" \
  --dtype "${DTYPE}" \
  "${EXTRA_ARGS[@]}"
