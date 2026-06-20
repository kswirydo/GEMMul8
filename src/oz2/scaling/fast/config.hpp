#pragma once
#include "../../common/common.hpp"

namespace gemmul8::scaling::fast {

// Fast-mode colwise scaling/quant block size, tuned per backend on GB300
// (sm_103). These kernels are SM/compute-bound (mem ~24%, occ ~71%), so the
// optimum depends on per-thread work: INT8 favors a smaller 128-thread block
// (better wave granularity); FP8 emits ~3x the output per element and hides
// latency better with 256. Overridable via -DGEMMUL8_THREADS_FAST_INT8 / _FP8.
// See b300_experiments/ for the sweep.
#ifndef GEMMUL8_THREADS_FAST_INT8
    #define GEMMUL8_THREADS_FAST_INT8 128
#endif
#ifndef GEMMUL8_THREADS_FAST_FP8
    #define GEMMUL8_THREADS_FAST_FP8 256
#endif
template <Backend BACKEND> inline constexpr size_t threads_fast    = GEMMUL8_THREADS_FAST_INT8;
template <> inline constexpr size_t threads_fast<Backend::FP8>      = GEMMUL8_THREADS_FAST_FP8;
inline constexpr unsigned threads_x_findmax_tile = common::TILE_DIM;
inline constexpr unsigned threads_y_findmax_tile = common::TILE_DIM;

inline constexpr unsigned rowwise_sft_col_tile         = 256U;
inline constexpr unsigned rowwise_sft_split_threshold  = 1024U;
inline constexpr unsigned threads_x_rowwise_sft_reduce = 32U;
inline constexpr unsigned threads_y_rowwise_sft_reduce = 8U;

} // namespace gemmul8::scaling::fast
