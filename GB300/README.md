# GEMMul8 on NVIDIA GB300

This folder captures the exact build configuration used to compile and test GEMMul8 on the current GB300 system (compute capability 10.3, aarch64).

See [system_info.txt](system_info.txt) for hardware and software versions.

## Quick start

From the repo root:

```bash
# Option A: Makefile wrapper
make -C GB300 all
make -C GB300 run-smoke

# Option B: shell scripts
GB300/build_all.sh
GB300/run_smoke_test.sh
```

## Environment

Source before manual builds:

```bash
source GB300/env.sh
```

| Variable    | Value                 |
| :---------- | :-------------------- |
| `BACKEND`   | `cuda`                |
| `CUDA_PATH` | `/usr/local/cuda-13.1` |
| `GPU_ARCH`  | `103`                 |

`GPU_ARCH=auto` also works (`nvidia-smi` reports 10.3, converted to `103` by the project Makefile).

## Commands used

### 1. Build library

```bash
cd /path/to/GEMMul8
make -j$(nproc) BACKEND=cuda CUDA_PATH=/usr/local/cuda-13.1 GPU_ARCH=103
```

Output: `lib/libgemmul8.a`, `lib/libgemmul8.so`

### 2. Build tests

```bash
cd /path/to/GEMMul8/test
make -j$(nproc) BACKEND=cuda CUDA_PATH=/usr/local/cuda-13.1 GPU_ARCH=103
```

Output: `test/test`

### 3. Run smoke test (optional)

```bash
export LD_LIBRARY_PATH=/usr/local/cuda-13.1/lib64:$LD_LIBRARY_PATH
cd /path/to/GEMMul8/test
./test accuracy_rectangle GEMM S D transA=N transB=N no_Ozaki1_INT8
```

## Files in this folder

| File               | Purpose                                      |
| :----------------- | :------------------------------------------- |
| `env.sh`           | Export `BACKEND`, `CUDA_PATH`, `GPU_ARCH`    |
| `Makefile`         | Wrapper around repo and test Makefiles       |
| `build_lib.sh`     | Build static and shared libraries            |
| `build_test.sh`    | Build test executable                        |
| `build_all.sh`     | Build library + tests                        |
| `run_smoke_test.sh`| Run GEMM accuracy smoke test                 |
| `system_info.txt`  | Captured system and CUDA details             |

## Project Makefiles (unchanged)

The build uses the existing project make system:

- [`../Makefile`](../Makefile) — library build entry point
- [`../make/config.mk`](../make/config.mk) — `BACKEND`, `CUDA_PATH`, `GPU_ARCH` defaults
- [`../make/backend.mk`](../make/backend.mk) — CUDA/HIP setup, `-gencode sm_103`
- [`../test/Makefile`](../test/Makefile) — test executable build

No project source files were modified for GB300; only `GPU_ARCH=103` and `CUDA_PATH` differ from defaults.

## Clean rebuild

```bash
make -C GB300 clean
make -C GB300 all
```

## Notes

- **aarch64**: the root `Makefile` adds `-Xlinker --stub-group-size=33554432` automatically on ARM64.
- **Build time**: the library build takes several minutes (~3 min with 144 threads on this system).
- **Artifacts size**: `libgemmul8.a` ~1.6 GB, `libgemmul8.so` ~1.3 GB.
