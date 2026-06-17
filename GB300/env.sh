#!/usr/bin/env bash
# Source this file before building or running GEMMul8 on GB300:
#   source GB300/env.sh

export BACKEND=cuda
export CUDA_PATH=/usr/local/cuda-13.1
export GPU_ARCH=103

export PATH="${CUDA_PATH}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_PATH}/lib64:${LD_LIBRARY_PATH:-}"

# Repo root (parent of GB300/)
export GEMMUL8_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
