#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

"${SCRIPT_DIR}/build_lib.sh"
"${SCRIPT_DIR}/build_test.sh"

echo ""
echo "Full GB300 build complete."
