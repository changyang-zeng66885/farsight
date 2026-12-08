#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

MODEL="${MODEL:-/root/data-public/huggingface-models/Qwen/Qwen3-4B}"
DATA="${DATA:-/root/data-public/huggingface-datasets/THUDM/LongAlign-10k/long.jsonl}"
COEFFICIENTS="${COEFFICIENTS:-${ROOT_DIR}/artifacts/kvzip_distance_nnls_30samples/nnls_coefficients.npz}"
echo "😀 load coefficients from ${COEFFICIENTS}"
PPL_STRATEGY="${PPL_STRATEGY:-ppl}"
START_INDEX="${START_INDEX:-60}"
NUM_SAMPLES="${NUM_SAMPLES:-30}"
MAX_CONTEXT_TOKENS="${MAX_CONTEXT_TOKENS:-8192}"
MAX_ANSWER_TOKENS="${MAX_ANSWER_TOKENS:-256}"
KV_BUDGET="${KV_BUDGET:-2048}"
SINK_SIZE="${SINK_SIZE:-32}"
RECENT_SIZE="${RECENT_SIZE:-512}"
QUERY_CHUNK_SIZE="${QUERY_CHUNK_SIZE:-128}"
KVZIP_CHUNK_SIZE="${KVZIP_CHUNK_SIZE:-2000}"
LONGPPL_SHORT_CONTEXT="${LONGPPL_SHORT_CONTEXT:-512}"
LONGPPL_SLIDING_WINDOW="${LONGPPL_SLIDING_WINDOW:-1024}"
LONGPPL_ALPHA="${LONGPPL_ALPHA:-2.0}"
LONGPPL_BETA="${LONGPPL_BETA:--2.0}"
METHODS="${METHODS:-fullcache kvzip_max kvzip_total nnls_distance}"
DEVICE="${DEVICE:-cuda:0}"
DTYPE="${DTYPE:-bfloat16}"
OUTPUT="${OUTPUT:-${ROOT_DIR}/artifacts/kvzip_ppl/${PPL_STRATEGY}_${TIMESTAMP}.json}"

echo "strategy=${PPL_STRATEGY} split=[${START_INDEX},$((START_INDEX + NUM_SAMPLES))) budget=${KV_BUDGET}"
echo "methods=${METHODS}"
echo "output=${OUTPUT}"

python "${ROOT_DIR}/scripts/evaluate_kvzip_ppl.py" \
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
  --query-chunk-size "${QUERY_CHUNK_SIZE}" \
  --kvzip-chunk-size "${KVZIP_CHUNK_SIZE}" \
  --ppl-strategy "${PPL_STRATEGY}" \
  --longppl-short-context "${LONGPPL_SHORT_CONTEXT}" \
  --longppl-sliding-window "${LONGPPL_SLIDING_WINDOW}" \
  --longppl-alpha "${LONGPPL_ALPHA}" \
  --longppl-beta "${LONGPPL_BETA}" \
  --device "${DEVICE}" \
  --dtype "${DTYPE}"
