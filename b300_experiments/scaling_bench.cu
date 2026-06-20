// Standalone microbenchmark for the GEMMul8 scaling/quantization phase.
//
// It instantiates ONLY the FP64 real INT8 path (gemm_core<...,NUM_MOD>) by
// including the implementation headers directly, so launch-config / kernel
// changes can be measured without rebuilding the full libgemmul8 archive.
//
// Reports the four internal phase timings (seconds) returned by oz2_core:
//   t[0] scaling+quant, t[1] low-prec matmul, t[2] re-quant, t[3] CRT+undo
//
// Build (see Makefile): nvcc -std=c++20 -O3 -arch=sm_<cc> ...

#include "../src/oz2/gemm/gemm_core.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

// BACKEND_FP8: if defined, use the FP8 (cuBLASLt) path; otherwise INT8 (cuBLAS).
#ifndef NUM_MOD
    #ifdef BACKEND_FP8
        #define NUM_MOD 13U
    #else
        #define NUM_MOD 15U
    #endif
#endif

using gemmul8::Backend;
using gemmul8::Func;

#ifdef BACKEND_FP8
constexpr Backend kBackend = Backend::FP8;
using HandleT              = cublasLtHandle_t;
using HandleTag           = gemmul8::common::CublasLtTag;
#else
constexpr Backend kBackend = Backend::INT8;
using HandleT              = cublasHandle_t;
using HandleTag           = gemmul8::common::CublasTag;
#endif

static void check(cudaError_t e, const char *what) {
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Sizes {
    size_t m, n, k;
};

int main(int argc, char **argv) {
    int reps      = 50;
    int warmup    = 10;
    bool fastmode = true; // default: exercise the fast-mode scaling kernels
    int only      = -1;   // shape index to run (-1 = all)
    if (argc > 1) fastmode = (std::atoi(argv[1]) != 0);
    if (argc > 2) reps = std::atoi(argv[2]);
    if (argc > 3) only = std::atoi(argv[3]);
    if (argc > 4) warmup = std::atoi(argv[4]);

    cudaSetDevice(0);
    HandleT handle;
    cudaStream_t stream = 0;
#ifdef BACKEND_FP8
    cublasLtCreate(&handle);
#else
    cublasCreate(&handle);
    cublasSetStream(handle, stream);
#endif

    const double alpha = 1.0, beta = 0.0;

    // A spread of shapes: square + a couple of rectangular / non-256-multiple k.
    std::vector<Sizes> shapes = {
        {1024, 1024, 1024},
        {2048, 2048, 2048},
        {4096, 4096, 4096},
        {8192, 8192, 8192},
        {4096, 4096, 1000},  // k not a multiple of 256
        {8192, 1024, 8192},  // wide
        {1024, 8192, 8192},  // tall
    };

    printf("# fastmode=%d  num_moduli=%u  reps=%d (warmup=%d)\n",
           int(fastmode), unsigned(NUM_MOD), reps, warmup);
    printf("# %6s %6s %6s | %10s %10s %10s %10s %10s\n",
           "m", "n", "k", "scal(ms)", "mm(ms)", "requant", "crt+undo", "total");

    std::mt19937 rng(12345);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    for (size_t si = 0; si < shapes.size(); ++si) {
        if (only >= 0 && size_t(only) != si) continue;
        const auto &s  = shapes[si];
        const size_t m = s.m, n = s.n, k = s.k;
        const size_t lda = m, ldb = k, ldc = m;

        std::vector<double> hA(lda * k), hB(ldb * n);
        for (auto &x : hA) x = dist(rng);
        for (auto &x : hB) x = dist(rng);

        double *A, *B, *C;
        check(cudaMalloc(&A, lda * k * sizeof(double)), "malloc A");
        check(cudaMalloc(&B, ldb * n * sizeof(double)), "malloc B");
        check(cudaMalloc(&C, ldc * n * sizeof(double)), "malloc C");
        check(cudaMemcpy(A, hA.data(), lda * k * sizeof(double), cudaMemcpyHostToDevice), "cpy A");
        check(cudaMemcpy(B, hB.data(), ldb * n * sizeof(double), cudaMemcpyHostToDevice), "cpy B");
        check(cudaMemset(C, 0, ldc * n * sizeof(double)), "memset C");

        auto run = [&](void *work) {
            return gemmul8::oz2::gemm::gemm_core<double, double, double, kBackend, NUM_MOD>(
                gemmul8::common::Handle_t(HandleTag{}, handle),
                CUBLAS_OP_N, CUBLAS_OP_N, m, n, k,
                &alpha, A, lda, B, ldb, &beta, C, ldc,
                fastmode, work, nullptr, nullptr,
                false, false, false, false, stream);
        };

        // workspace query
        std::vector<double> q = run(nullptr);
        const size_t lwork    = size_t(q[0]);
        void *work            = nullptr;
        check(cudaMalloc(&work, lwork), "malloc work");

        for (int i = 0; i < warmup; ++i) run(work);
        check(cudaDeviceSynchronize(), "warmup sync");

        std::vector<double> acc(4, 0.0);
        for (int i = 0; i < reps; ++i) {
            std::vector<double> t = run(work);
            for (int p = 0; p < 4; ++p) acc[p] += t[p];
        }
        check(cudaDeviceSynchronize(), "rep sync");

        for (auto &v : acc) v = v / reps * 1e3; // ms
        const double tot = acc[0] + acc[1] + acc[2] + acc[3];
        printf("  %6zu %6zu %6zu | %10.4f %10.4f %10.4f %10.4f %10.4f\n",
               m, n, k, acc[0], acc[1], acc[2], acc[3], tot);

        cudaFree(work);
        cudaFree(C);
        cudaFree(B);
        cudaFree(A);
    }

#ifdef BACKEND_FP8
    cublasLtDestroy(handle);
#else
    cublasDestroy(handle);
#endif
    return 0;
}
