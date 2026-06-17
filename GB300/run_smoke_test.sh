#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPT_DIR}/env.sh"

cd "${GEMMUL8_ROOT}/test"

if [[ ! -x ./test ]]; then
  echo "Test binary not found. Run build_test.sh first." >&2
  exit 1
fi

echo "Running GEMM accuracy smoke test on GB300..."
./test accuracy_rectangle GEMM S D transA=N transB=N no_Ozaki1_INT8
