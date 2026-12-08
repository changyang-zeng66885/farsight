#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
RULER_ROOT="${RULER_ROOT:-${ROOT_DIR}/third_party/RULER}"
CONDA_ENV="${CONDA_ENV:-farsight_env}"
RULER_REPOSITORY="${RULER_REPOSITORY:-https://github.com/NVIDIA/RULER.git}"
RULER_REVISION="${RULER_REVISION:-c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a}"

if [[ ! -f "${RULER_ROOT}/scripts/data/prepare.py" ]]; then
  mkdir -p "$(dirname "${RULER_ROOT}")"
  mkdir -p "${RULER_ROOT}"
  git -C "${RULER_ROOT}" init
  git -C "${RULER_ROOT}" remote add origin "${RULER_REPOSITORY}"
  git -C "${RULER_ROOT}" fetch --depth 1 origin "${RULER_REVISION}"
  git -C "${RULER_ROOT}" checkout --detach FETCH_HEAD
fi

conda run -n "${CONDA_ENV}" python -m pip install wonderwords nltk pyyaml tenacity

JSON_DIR="${RULER_ROOT}/scripts/data/synthetic/json"
ENGLISH_WORDS_JSON="${JSON_DIR}/english_words.json"
ENGLISH_WORDS_URL="${RULER_ENGLISH_WORDS_URL:-https://media.githubusercontent.com/media/NVIDIA/RULER/${RULER_REVISION}/scripts/data/synthetic/json/english_words.json}"
ENGLISH_WORDS_SHA256="${RULER_ENGLISH_WORDS_SHA256:-affcd6d45fdf3cc843d585c99c97ad615094e760e6c4756b654bab6c73bc2eca}"
ESSAY_JSON="${JSON_DIR}/PaulGrahamEssays.json"
ESSAY_EPUB="${JSON_DIR}/PaulGrahamEssays.epub"
ESSAY_EPUB_URL="${RULER_ESSAY_EPUB_URL:-https://github.com/ofou/graham-essays/releases/download/2026-06-15_233/graham.epub}"
ESSAY_EPUB_SHA256="${RULER_ESSAY_EPUB_SHA256:-86177eee01865f9f91208b353898fe4c3ce3e0bdcfc4f493735dd5caf6997dd8}"


# english_words.json is stored with Git LFS; verify that this is the real asset, not its pointer.
verify_english_words() {
  conda run -n "${CONDA_ENV}" python -c "import hashlib,json,sys; p=sys.argv[1]; raw=open(p, 'rb').read(); assert hashlib.sha256(raw).hexdigest() == sys.argv[2]; data=json.loads(raw); assert isinstance(data, dict) and data" "$1" "${ENGLISH_WORDS_SHA256}" >/dev/null 2>&1
}
if ! verify_english_words "${ENGLISH_WORDS_JSON}"; then
  echo "Fetching the RULER Git LFS asset english_words.json" >&2
  english_words_tmp="${ENGLISH_WORDS_JSON}.tmp"
  curl -L --fail --show-error --retry 5 --retry-all-errors --connect-timeout 20 --max-time 300 "${ENGLISH_WORDS_URL}" -o "${english_words_tmp}"
  if ! verify_english_words "${english_words_tmp}"; then
    echo "ERROR: downloaded english_words.json failed checksum or JSON validation" >&2
    exit 1
  fi
  mv "${english_words_tmp}" "${ENGLISH_WORDS_JSON}"
fi

essay_valid=0
if [[ -f "${ESSAY_JSON}" && "$(stat -c%s "${ESSAY_JSON}")" -ge 1000000 ]]; then
  essay_valid=1
elif [[ -f "${ESSAY_JSON}" ]]; then
  echo "Existing ${ESSAY_JSON} is incomplete; rebuilding it." >&2
fi
if [[ "${essay_valid}" == "0" ]]; then
  curl -L --fail --show-error \
    --retry 5 --retry-all-errors --connect-timeout 20 --max-time 300 \
    "${ESSAY_EPUB_URL}" -o "${ESSAY_EPUB}"
  read -r actual_sha256 _ < <(sha256sum "${ESSAY_EPUB}")
  if [[ "${actual_sha256}" != "${ESSAY_EPUB_SHA256}" ]]; then
    echo "ERROR: essay EPUB checksum mismatch: ${actual_sha256}" >&2
    exit 1
  fi
  conda run --no-capture-output -n "${CONDA_ENV}" \
    python "${ROOT_DIR}/scripts/prepare_ruler_essay_corpus.py" \
      --epub "${ESSAY_EPUB}" \
      --output "${ESSAY_JSON}"
fi
if [[ ! -f "${JSON_DIR}/squad.json" || ! -f "${JSON_DIR}/hotpotqa.json" ]]; then
  (
    cd "${JSON_DIR}"
    bash download_qa_dataset.sh
  )
fi

RULER_NLTK_DATA="${ROOT_DIR}/third_party/nltk_data" CONDA_ENV="${CONDA_ENV}" \
  bash "${ROOT_DIR}/scripts/setup_ruler_nltk.sh"

echo "RULER ready: ${RULER_ROOT}"

