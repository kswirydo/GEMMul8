# GB300 build wrapper for GEMMul8
#
# Usage (from repo root or from GB300/):
#   make -C GB300 all          # build library + test binary
#   make -C GB300 lib            # build library only
#   make -C GB300 test           # build test binary only
#   make -C GB300 run-smoke      # run accuracy smoke test
#   make -C GB300 clean          # clean library and test artifacts

BACKEND   := cuda
CUDA_PATH := /usr/local/cuda-13.1
GPU_ARCH  := 103

REPO_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
NPROC     := $(shell nproc 2>/dev/null || echo 4)

MAKE_FLAGS := -j$(NPROC) BACKEND=$(BACKEND) CUDA_PATH=$(CUDA_PATH) GPU_ARCH=$(GPU_ARCH)

export PATH := $(CUDA_PATH)/bin:$(PATH)
export LD_LIBRARY_PATH := $(CUDA_PATH)/lib64:$(LD_LIBRARY_PATH)

.PHONY: all lib test run-smoke clean info

all: lib test

lib:
	$(MAKE) -C $(REPO_ROOT) $(MAKE_FLAGS)

test: lib
	$(MAKE) -C $(REPO_ROOT)/test $(MAKE_FLAGS)

run-smoke: test
	$(MAKE) -C $(REPO_ROOT)/test $(MAKE_FLAGS) run \
		MODE="accuracy_rectangle GEMM S D transA=N transB=N no_Ozaki1_INT8"

clean:
	$(MAKE) -C $(REPO_ROOT) clean
	$(MAKE) -C $(REPO_ROOT)/test clean

info:
	@echo "GEMMul8 GB300 build settings"
	@echo "  REPO_ROOT : $(REPO_ROOT)"
	@echo "  BACKEND   : $(BACKEND)"
	@echo "  CUDA_PATH : $(CUDA_PATH)"
	@echo "  GPU_ARCH  : $(GPU_ARCH)"
	@echo "  JOBS      : $(NPROC)"
