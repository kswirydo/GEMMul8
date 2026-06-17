#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPT_DIR}/env.sh"

cd "${GEMMUL8_ROOT}/test"

echo "Building GEMMul8 test binary for GB300 (GPU_ARCH=${GPU_ARCH})..."
make -j"$(nproc)" BACKEND="${BACKEND}" CUDA_PATH="${CUDA_PATH}" GPU_ARCH="${GPU_ARCH}"

echo ""
echo "Done. Artifact:"
ls -lh test
