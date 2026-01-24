#pragma once

#if defined(__HIPCC__)
    #include <hip/hip_complex.h>
    #include <hip/hip_runtime.h>
    #include <hipblas/hipblas.h>
    #include <rocblas/rocblas.h>
    #include <unordered_map>
    #include <mutex>

    #if defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
        #define __CUDA_ARCH__ 0
    #endif
    #define CUBLAS_VER_MAJOR 0

    #define cublasCreate                  hipblasCreate
    #define cublasDestroy                 hipblasDestroy
    #define cublasDestroy_v2              hipblasDestroy
    #define cublasHandle_t                hipblasHandle_t
    #define cublasOperation_t             hipblasOperation_t
    #define cublasStatus_t                hipblasStatus_t
    #define cublasComputeType_t           hipblasComputeType_t
    #define cublasGemmAlgo_t              hipblasGemmAlgo_t
    #define CUBLAS_STATUS_SUCCESS         HIPBLAS_STATUS_SUCCESS
    #define CUBLAS_STATUS_NOT_SUPPORTED   HIPBLAS_STATUS_NOT_SUPPORTED
    #define CUBLAS_STATUS_ALLOC_FAILED    HIPBLAS_STATUS_ALLOC_FAILED
    #define CUBLAS_STATUS_NOT_INITIALIZED HIPBLAS_STATUS_NOT_INITIALIZED

    // Use rocblas_gemm_ex directly to bypass hipBLASLt for INT8 GEMM
    namespace gemmul8_rocblas {
        inline std::unordered_map<int, rocblas_handle> g_rocblas_handles;
        inline std::mutex g_rocblas_mutex;
        inline rocblas_handle g_external_handle = nullptr;

        // Set an external rocblas_handle to use instead of creating new ones
        inline void set_external_handle(rocblas_handle h) {
            g_external_handle = h;
        }

        inline rocblas_handle get_rocblas_handle(hipStream_t stream = nullptr) {
            // If external handle is set, use it
            if (g_external_handle) {
                if (stream) rocblas_set_stream(g_external_handle, stream);
                return g_external_handle;
            }
            
            int device;
            hipGetDevice(&device);
            
            std::lock_guard<std::mutex> lock(g_rocblas_mutex);
            auto it = g_rocblas_handles.find(device);
            if (it != g_rocblas_handles.end()) {
                if (stream) rocblas_set_stream(it->second, stream);
                return it->second;
            }
            
            rocblas_handle handle;
            rocblas_create_handle(&handle);
            if (stream) rocblas_set_stream(handle, stream);
            g_rocblas_handles[device] = handle;
            return handle;
        }

        // INT8 GEMM using rocblas directly (bypasses hipBLASLt)
        inline hipblasStatus_t int8_gemm_ex(
            hipblasHandle_t    hipHandle,
            hipblasOperation_t transA,
            hipblasOperation_t transB,
            int                m,
            int                n,
            int                k,
            const int32_t*     alpha,
            const int8_t*      A,
            int                lda,
            const int8_t*      B,
            int                ldb,
            const int32_t*     beta,
            int32_t*           C,
            int                ldc
        ) {
            // Get stream from hipblas handle first
            hipStream_t stream = nullptr;
            hipblasGetStream(hipHandle, &stream);
            
            // Get rocblas handle for current device (with stream)
            rocblas_handle rbHandle = get_rocblas_handle(stream);
            
            // Convert operation types
            rocblas_operation rbTransA = (transA == HIPBLAS_OP_N) ? rocblas_operation_none :
                                         (transA == HIPBLAS_OP_T) ? rocblas_operation_transpose :
                                         rocblas_operation_conjugate_transpose;
            rocblas_operation rbTransB = (transB == HIPBLAS_OP_N) ? rocblas_operation_none :
                                         (transB == HIPBLAS_OP_T) ? rocblas_operation_transpose :
                                         rocblas_operation_conjugate_transpose;
            
            // Call rocblas_gemm_ex with INT8 types
            rocblas_status status = rocblas_gemm_ex(
                rbHandle,
                rbTransA, rbTransB,
                m, n, k,
                alpha,
                A, rocblas_datatype_i8_r, lda,
                B, rocblas_datatype_i8_r, ldb,
                beta,
                C, rocblas_datatype_i32_r, ldc,
                C, rocblas_datatype_i32_r, ldc,  // D = C for in-place
                rocblas_datatype_i32_r,          // compute type
                rocblas_gemm_algo_standard,
                0,  // solution_index
                0   // flags
            );
            
            return (status == rocblas_status_success) ? HIPBLAS_STATUS_SUCCESS : HIPBLAS_STATUS_EXECUTION_FAILED;
        }
    }

    // Keep hipblasGemmEx for non-INT8 operations, use special function for INT8
    #if defined(HIPBLAS_V2)
        #define cublasGemmEx   hipblasGemmEx
        #define cublasCgemm_v2 hipblasCgemm
        #define cublasZgemm_v2 hipblasZgemm
    #else
        #define cublasGemmEx   hipblasGemmEx_v2
        #define cublasCgemm_v2 hipblasCgemm_v2
        #define cublasZgemm_v2 hipblasZgemm_v2
    #endif
    #define cublasSgemm_v2                 hipblasSgemm
    #define cublasDgemm_v2                 hipblasDgemm
    #define CUBLAS_OP_N                    HIPBLAS_OP_N
    #define CUBLAS_OP_T                    HIPBLAS_OP_T
    #define CUBLAS_OP_C                    HIPBLAS_OP_C
    #define CUDA_R_8I                      HIP_R_8I
    #define CUDA_R_32I                     HIP_R_32I
    #define CUDA_R_32F                     HIP_R_32F
    #define CUDA_R_64F                     HIP_R_64F
    #define CUDA_C_32F                     HIP_C_32F
    #define CUDA_C_64F                     HIP_C_64F
    #define CUBLAS_COMPUTE_32I             HIPBLAS_COMPUTE_32I
    #define CUBLAS_GEMM_DEFAULT            HIPBLAS_GEMM_DEFAULT
    #define CUBLAS_COMPUTE_32F             HIPBLAS_COMPUTE_32F
    #define CUBLAS_COMPUTE_64F             HIPBLAS_COMPUTE_64F
    #define CUBLAS_COMPUTE_32F_FAST_TF32   HIPBLAS_COMPUTE_32F_FAST_TF32
    #define CUBLAS_STATUS_EXECUTION_FAILED HIPBLAS_STATUS_EXECUTION_FAILED
    #define CUBLAS_STATUS_INVALID_VALUE    HIPBLAS_STATUS_INVALID_VALUE

    #define cudaDeviceSynchronize                  hipDeviceSynchronize
    #define cudaMemcpyToSymbol(symbol, src, count) hipMemcpyToSymbol(HIP_SYMBOL(symbol), src, count)
    #define cudaDeviceProp                         hipDeviceProp_t
    #define cudaGetDeviceProperties                hipGetDeviceProperties
    #define cudaMalloc                             hipMalloc
    #define cudaMemcpy                             hipMemcpy
    #define cudaMemcpyDeviceToHost                 hipMemcpyDeviceToHost
    #define cudaFree                               hipFree
    #define cudaError_t                            hipError_t
    #define cudaSuccess                            hipSuccess
    #define cudaDataType                           hipDataType
    #define cudaGetErrorString                     hipGetErrorString

    #define cuComplex              hipFloatComplex
    #define cuFloatComplex         hipFloatComplex
    #define cuDoubleComplex        hipDoubleComplex
    #define cuCreal                hipCreal
    #define cuCrealf               hipCrealf
    #define cuCimag                hipCimag
    #define cuCimagf               hipCimagf
    #define make_cuComplex         make_hipFloatComplex
    #define make_cuFloatComplex    make_hipFloatComplex
    #define make_cuDoubleComplex   make_hipDoubleComplex
    #define cuCmul                 hipCmul
    #define cuCmulf                hipCmulf
    #define cuCadd                 hipCadd
    #define cuCaddf                hipCaddf
    #define cuCfma                 hipCfma
    #define cuCfmaf                hipCfmaf
    #define cuCabs                 hipCabs
    #define cuCsub                 hipCsub
    #define cuCsubf                hipCsubf
    #define cuComplexFloatToDouble hipComplexFloatToDouble
    #define cuComplexDoubleToFloat hipComplexDoubleToFloat

    #define STR_MACRO(x) #x
    #define STR(x) STR_MACRO(x)

    #define __shfl_down_sync(mask, val, offset, width) __shfl_down(val, offset, width)
#else
    // No change for cuda
    #define STR(x) #x
#endif
