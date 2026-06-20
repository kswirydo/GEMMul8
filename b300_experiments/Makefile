CUDA_PATH ?= /usr/local/cuda
GPU_ARCH  ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '.')
NUM_MOD   ?= 15

COMPILER := nvcc
# Optional overrides: TF_INT8 / TF_FP8 map to the per-backend block sizes.
FLAGS    := -std=c++20 -O3 -DNUM_MOD=$(NUM_MOD)U
ifdef TF_INT8
FLAGS    += -DGEMMUL8_THREADS_FAST_INT8=$(TF_INT8)
endif
ifdef TF_FP8
FLAGS    += -DGEMMUL8_THREADS_FAST_FP8=$(TF_FP8)
endif
ARCH     := -gencode arch=compute_$(GPU_ARCH),code=sm_$(GPU_ARCH)
LIBS     := -lcublas -lcublasLt -lcudart -lcuda

SRC := ../src/oz2

# FP64 / INT8 / full / non-unit instantiations needed by the gemm N,N path.
INST_FULL   := -DGEMMUL8_INST_TYPE=double -DGEMMUL8_INST_BACKEND=INT8 \
               -DGEMMUL8_INST_FILLMODE=CUBLAS_FILL_MODE_FULL -DGEMMUL8_INST_DIAG=CUBLAS_DIAG_NON_UNIT

OBJS := scaling_accu.o extract_accu.o scaling_fast.o scaling_rowwise.o mod_hi2mid.o undo_scaling.o

INST_FULL_FP8 := -DGEMMUL8_INST_TYPE=double -DGEMMUL8_INST_BACKEND=FP8 \
                 -DGEMMUL8_INST_FILLMODE=CUBLAS_FILL_MODE_FULL -DGEMMUL8_INST_DIAG=CUBLAS_DIAG_NON_UNIT

OBJS_FP8 := scaling_accu_fp8.o extract_accu_fp8.o scaling_fast_fp8.o scaling_rowwise_fp8.o mod_hi2mid_fp8.o undo_scaling_fp8.o

TARGET := scaling_bench
TARGET_FP8 := scaling_bench_fp8

all: $(TARGET)

fp8: $(TARGET_FP8)

scaling_accu.o: $(SRC)/scaling/accu/cu_recipe/scaling.cu
	$(COMPILER) -c $< $(FLAGS) $(ARCH) $(INST_FULL) -DGEMMUL8_INST_FILLMODE_C=CUBLAS_FILL_MODE_FULL -o $@

extract_accu.o: $(SRC)/scaling/accu/cu_recipe/extract.cu
	$(COMPILER) -c $< $(FLAGS) $(ARCH) $(INST_FULL) -o $@

scaling_fast.o: $(SRC)/scaling/fast/cu_recipe/scaling.cu
	$(COMPILER) -c $< $(FLAGS) $(ARCH) $(INST_FULL) -o $@

scaling_rowwise.o: $(SRC)/scaling/general/cu_recipe/scaling_rowwise.cu
	$(COMPILER) -c $< $(FLAGS) $(ARCH) $(INST_FULL) -DGEMMUL8_INST_CONJ=false -o $@

mod_hi2mid.o: $(SRC)/mod/cu_recipe/mod_hi2mid.cu
	$(COMPILER) -c $< $(FLAGS) $(ARCH) -DGEMMUL8_INST_BACKEND=INT8 -DGEMMUL8_INST_COMPLEX=false -DGEMMUL8_INST_FILLMODE=CUBLAS_FILL_MODE_FULL -o $@

undo_scaling.o: $(SRC)/undo_scaling/cu_recipe/undo_scaling.cu
	$(COMPILER) -c $< $(FLAGS) $(ARCH) -DGEMMUL8_INST_TYPE=double -DGEMMUL8_INST_TYPE_ALPHA=double -DGEMMUL8_INST_TYPE_BETA=double -DGEMMUL8_INST_BACKEND=INT8 -DGEMMUL8_INST_FILLMODE=CUBLAS_FILL_MODE_FULL -o $@

$(TARGET): $(TARGET).cu $(OBJS)
	$(COMPILER) $< $(OBJS) $(FLAGS) $(ARCH) -o $@ $(LIBS)

# ---- FP8 (cuBLASLt) ----
scaling_accu_fp8.o: $(SRC)/scaling/accu/cu_recipe/scaling.cu
	$(COMPILER) -c $< $(FLAGS) $(ARCH) $(INST_FULL_FP8) -DGEMMUL8_INST_FILLMODE_C=CUBLAS_FILL_MODE_FULL -o $@

extract_accu_fp8.o: $(SRC)/scaling/accu/cu_recipe/extract.cu
	$(COMPILER) -c $< $(FLAGS) $(ARCH) $(INST_FULL_FP8) -o $@

scaling_fast_fp8.o: $(SRC)/scaling/fast/cu_recipe/scaling.cu
	$(COMPILER) -c $< $(FLAGS) $(ARCH) $(INST_FULL_FP8) -o $@

scaling_rowwise_fp8.o: $(SRC)/scaling/general/cu_recipe/scaling_rowwise.cu
	$(COMPILER) -c $< $(FLAGS) $(ARCH) $(INST_FULL_FP8) -DGEMMUL8_INST_CONJ=false -o $@

mod_hi2mid_fp8.o: $(SRC)/mod/cu_recipe/mod_hi2mid.cu
	$(COMPILER) -c $< $(FLAGS) $(ARCH) -DGEMMUL8_INST_BACKEND=FP8 -DGEMMUL8_INST_COMPLEX=false -DGEMMUL8_INST_FILLMODE=CUBLAS_FILL_MODE_FULL -o $@

undo_scaling_fp8.o: $(SRC)/undo_scaling/cu_recipe/undo_scaling.cu
	$(COMPILER) -c $< $(FLAGS) $(ARCH) -DGEMMUL8_INST_TYPE=double -DGEMMUL8_INST_TYPE_ALPHA=double -DGEMMUL8_INST_TYPE_BETA=double -DGEMMUL8_INST_BACKEND=FP8 -DGEMMUL8_INST_FILLMODE=CUBLAS_FILL_MODE_FULL -o $@

$(TARGET_FP8): $(TARGET).cu $(OBJS_FP8)
	$(COMPILER) $< $(OBJS_FP8) $(FLAGS) -DBACKEND_FP8 $(ARCH) -o $@ $(LIBS)

clean:
	rm -f $(TARGET) $(TARGET_FP8) $(OBJS) $(OBJS_FP8)
