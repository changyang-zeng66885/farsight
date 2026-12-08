#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CONDA_ENV="${CONDA_ENV:-farsight_env}"
NLTK_DATA_DIR="${RULER_NLTK_DATA:-${ROOT_DIR}/third_party/nltk_data}"

mkdir -p "${NLTK_DATA_DIR}/tokenizers"

install_package() {
  local name="$1" expected_sha256="$2"
  local archive="${NLTK_DATA_DIR}/tokenizers/${name}.zip"
  local package_dir="${NLTK_DATA_DIR}/tokenizers/${name}"
  local url="https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/tokenizers/${name}.zip"

  if [[ -d "${package_dir}" ]]; then
    return
  fi
  curl -L --fail --show-error \
    --retry 5 --retry-all-errors --connect-timeout 20 --max-time 300 \
    "${url}" -o "${archive}"
  read -r actual_sha256 _ < <(sha256sum "${archive}")
  if [[ "${actual_sha256}" != "${expected_sha256}" ]]; then
    echo "ERROR: ${name}.zip checksum mismatch: ${actual_sha256}" >&2
    exit 1
  fi
  unzip -oq "${archive}" -d "${NLTK_DATA_DIR}/tokenizers"
}

install_package punkt 51c3078994aeaf650bfc8e028be4fb42b4a0d177d41c012b6a983979653660ec
install_package punkt_tab e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106

NLTK_DATA="${NLTK_DATA_DIR}" conda run -n "${CONDA_ENV}" python -c \
  "import nltk; nltk.data.find('tokenizers/punkt'); nltk.data.find('tokenizers/punkt_tab')"

echo "Project-local NLTK data ready: ${NLTK_DATA_DIR}"
