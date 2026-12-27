#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TARGET_DIR="${1:-${REPO_ROOT}/engine/src/main/cpp/third_party/llama.cpp}"
PINNED_COMMIT="525dba5653262812d0a607e9ef1d81a9c74a2fee"
PATCH_FILE="${REPO_ROOT}/engine/src/main/cpp/patches/llama_cpp_notedream.patch"

if [[ -f "${TARGET_DIR}/CMakeLists.txt" ]]; then
  echo "llama.cpp already present at ${TARGET_DIR}"
  exit 0
fi

mkdir -p "$(dirname "${TARGET_DIR}")"
git clone https://github.com/ggml-org/llama.cpp.git "${TARGET_DIR}"
git -C "${TARGET_DIR}" checkout "${PINNED_COMMIT}"
git -C "${TARGET_DIR}" apply "${PATCH_FILE}"
echo "llama.cpp ready at commit ${PINNED_COMMIT} with NoteDream patches applied."
