// Copyright (c) 2026 Centre for Development of Advanced Computing (C-DAC)
//
// This file is part of the CLAP library, a component of the ParaS Ecosystem.
//
// This library is free software: you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License (LGPL) version 3
// as published by the Free Software Foundation.
//
// This library is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
// See the GNU Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public License
// along with this library. If not, see <https://www.gnu.org/licenses/>.
// -----------------------------------------------------------------------------

#include "clap/blas/cublas/cublas_backend.hpp"
#include "clap/blas/cublas/cublas_utils.hpp"
#include <dlfcn.h>
#include <stdexcept>
#include <algorithm>
#include <string>
#include <cstdint>

namespace clap {
namespace {

// Private ABI-compatible cuBLAS enum declarations.
// Keep cuBLAS dynamically loaded; do not require CUDA headers or direct
// linkage against the native cuBLAS library.
enum class ClapCudaDataType : int { R32F = 0, R16F = 2, R16BF = 14 };

enum class ClapCublasComputeType : int { Compute32F = 68 };

enum class ClapCublasGemmAlgo : int { Default = -1 };

ClapCudaDataType cublas_data_type(BlasDataType type) {
  switch (type) {
  case BlasDataType::Float16:
    return ClapCudaDataType::R16F;
  case BlasDataType::BFloat16:
    return ClapCudaDataType::R16BF;
  case BlasDataType::Float32:
    return ClapCudaDataType::R32F;
  }
  throw std::invalid_argument("Unsupported BLAS datatype");
}

template <typename T> T vendor_symbol(const char *symbol) {
  static void *library = [] {
    void *h = dlopen("libcublas.so", RTLD_LAZY | RTLD_LOCAL);
    if (!h)
      h = dlopen("libcublas.so.13", RTLD_LAZY | RTLD_LOCAL);
    if (!h)
      h = dlopen("libcublas.so.12", RTLD_LAZY | RTLD_LOCAL);
    if (!h)
      h = dlopen("libcublas.so.11", RTLD_LAZY | RTLD_LOCAL);
    if (!h)
      throw std::runtime_error("Unable to load cuBLAS for device GEMM");
    return h;
  }();
  auto fn = reinterpret_cast<T>(dlsym(library, symbol));
  if (!fn)
    throw std::runtime_error(std::string("Missing BLAS symbol: ") + symbol);
  return fn;
}

void validate(Layout layout, Transpose a, Transpose b, int m, int n, int k,
              int lda, int ldb, int ldc, const void *A, const void *B,
              void *C) {
  if (m < 0 || n < 0 || k < 0)
    throw std::invalid_argument("Negative GEMM dimension");
  const int rowsA =
      (layout == Layout::ColMajor ? (a == Transpose::NoTrans ? m : k)
                                  : (a == Transpose::NoTrans ? k : m));
  const int rowsB =
      (layout == Layout::ColMajor ? (b == Transpose::NoTrans ? k : n)
                                  : (b == Transpose::NoTrans ? n : k));
  const int rowsC = (layout == Layout::ColMajor ? m : n);
  if (lda < std::max(1, rowsA) || ldb < std::max(1, rowsB) ||
      ldc < std::max(1, rowsC))
    throw std::invalid_argument("Invalid GEMM leading dimension");
  if (m && n && (!A || !B || !C))
    throw std::invalid_argument("Null GEMM device pointer");
}

struct Params {
  int m, n, k, lda, ldb, ldc;
  cublasOperation_t a, b;
};
Params params(Layout layout, Transpose transA, Transpose transB, int m, int n,
              int k, int lda, int ldb, int ldc) {
  Params p{
      m, n, k, lda, ldb, ldc, to_cublas_trans(transA), to_cublas_trans(transB)};
  if (layout == Layout::RowMajor) {
    std::swap(p.m, p.n);
    std::swap(p.a, p.b);
    std::swap(p.lda, p.ldb);
  }
  return p;
}

void set_stream(cublasHandle_t device_handle, void *stream) {
  // Always update the device_handle. A nullptr stream means the default CUDA
  // stream. Returning early could leave a previously assigned custom stream
  // active.
  using Fn = cublasStatus_t (*)(cublasHandle_t, void *);
  auto fn = vendor_symbol<Fn>("cublasSetStream_v2");
  if (fn(device_handle, stream) != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("Failed to set device GEMM stream");
}

void check(int status) {
  if (status != 0)
    throw std::runtime_error("device BLAS GEMM status=" +
                             std::to_string(status));
}
} // namespace

void CuBlasBackend::gemm_device(Layout layout, Transpose transA,
                                Transpose transB, int m, int n, int k,
                                float alpha, const float *A, int lda,
                                const float *B, int ldb, float beta, float *C,
                                int ldc, void *stream) {
  validate(layout, transA, transB, m, n, k, lda, ldb, ldc, A, B, C);
  if (m == 0 || n == 0)
    return;
  set_stream(device_handle, stream);
  auto p = params(layout, transA, transB, m, n, k, lda, ldb, ldc);
  auto op = clap::dyn::p_cublasSgemm_v2;
  if (!op)
    throw std::runtime_error("cuBLAS sgemm unavailable");
  check((int)op(
      device_handle, p.a, p.b, p.m, p.n, p.k,
      reinterpret_cast<const float *>(&alpha),
      reinterpret_cast<const float *>(layout == Layout::RowMajor ? B : A),
      p.lda,
      reinterpret_cast<const float *>(layout == Layout::RowMajor ? A : B),
      p.ldb, reinterpret_cast<const float *>(&beta),
      reinterpret_cast<float *>(C), p.ldc));
}

void CuBlasBackend::gemm_device(Layout layout, Transpose transA,
                                Transpose transB, int m, int n, int k,
                                double alpha, const double *A, int lda,
                                const double *B, int ldb, double beta,
                                double *C, int ldc, void *stream) {
  validate(layout, transA, transB, m, n, k, lda, ldb, ldc, A, B, C);
  if (m == 0 || n == 0)
    return;
  set_stream(device_handle, stream);
  auto p = params(layout, transA, transB, m, n, k, lda, ldb, ldc);
  auto op = clap::dyn::p_cublasDgemm_v2;
  if (!op)
    throw std::runtime_error("cuBLAS dgemm unavailable");
  check((int)op(
      device_handle, p.a, p.b, p.m, p.n, p.k,
      reinterpret_cast<const double *>(&alpha),
      reinterpret_cast<const double *>(layout == Layout::RowMajor ? B : A),
      p.lda,
      reinterpret_cast<const double *>(layout == Layout::RowMajor ? A : B),
      p.ldb, reinterpret_cast<const double *>(&beta),
      reinterpret_cast<double *>(C), p.ldc));
}

void CuBlasBackend::gemm_device(Layout layout, Transpose transA,
                                Transpose transB, int m, int n, int k,
                                const std::complex<float> *alpha,
                                const std::complex<float> *A, int lda,
                                const std::complex<float> *B, int ldb,
                                const std::complex<float> *beta,
                                std::complex<float> *C, int ldc, void *stream) {
  validate(layout, transA, transB, m, n, k, lda, ldb, ldc, A, B, C);
  if (m == 0 || n == 0)
    return;
  set_stream(device_handle, stream);
  auto p = params(layout, transA, transB, m, n, k, lda, ldb, ldc);
  auto op = clap::dyn::p_cublasCgemm_v2;
  if (!op)
    throw std::runtime_error("cuBLAS cgemm unavailable");
  check((int)op(
      device_handle, p.a, p.b, p.m, p.n, p.k,
      reinterpret_cast<const cuComplex *>(alpha),
      reinterpret_cast<const cuComplex *>(layout == Layout::RowMajor ? B : A),
      p.lda,
      reinterpret_cast<const cuComplex *>(layout == Layout::RowMajor ? A : B),
      p.ldb, reinterpret_cast<const cuComplex *>(beta),
      reinterpret_cast<cuComplex *>(C), p.ldc));
}

void CuBlasBackend::gemm_device(
    Layout layout, Transpose transA, Transpose transB, int m, int n, int k,
    const std::complex<double> *alpha, const std::complex<double> *A, int lda,
    const std::complex<double> *B, int ldb, const std::complex<double> *beta,
    std::complex<double> *C, int ldc, void *stream) {
  validate(layout, transA, transB, m, n, k, lda, ldb, ldc, A, B, C);
  if (m == 0 || n == 0)
    return;
  set_stream(device_handle, stream);
  auto p = params(layout, transA, transB, m, n, k, lda, ldb, ldc);
  auto op = clap::dyn::p_cublasZgemm_v2;
  if (!op)
    throw std::runtime_error("cuBLAS zgemm unavailable");
  check((int)op(device_handle, p.a, p.b, p.m, p.n, p.k,
                reinterpret_cast<const cuDoubleComplex *>(alpha),
                reinterpret_cast<const cuDoubleComplex *>(
                    layout == Layout::RowMajor ? B : A),
                p.lda,
                reinterpret_cast<const cuDoubleComplex *>(
                    layout == Layout::RowMajor ? A : B),
                p.ldb, reinterpret_cast<const cuDoubleComplex *>(beta),
                reinterpret_cast<cuDoubleComplex *>(C), p.ldc));
}

void CuBlasBackend::gemm_bf16_device(Layout layout, Transpose ta, Transpose tb,
                                     int m, int n, int k, float alpha,
                                     const void *A, int lda, const void *B,
                                     int ldb, float beta, void *C, int ldc,
                                     void *stream) {
  validate(layout, ta, tb, m, n, k, lda, ldb, ldc, A, B, C);
  if (!m || !n)
    return;
  set_stream(device_handle, stream);
  auto p = params(layout, ta, tb, m, n, k, lda, ldb, ldc);
  using Fn = cublasStatus_t (*)(
      cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
      const void *, const void *, ClapCudaDataType, int, const void *,
      ClapCudaDataType, int, const void *, void *, ClapCudaDataType, int,
      ClapCublasComputeType, ClapCublasGemmAlgo);
  auto fn = vendor_symbol<Fn>("cublasGemmEx");
  const void *a = (layout == Layout::RowMajor ? B : A);
  const void *b = (layout == Layout::RowMajor ? A : B);
  check((int)fn(device_handle, p.a, p.b, p.m, p.n, p.k, &alpha, a,
                ClapCudaDataType::R16BF, p.lda, b, ClapCudaDataType::R16BF,
                p.ldb, &beta, C, ClapCudaDataType::R16BF, p.ldc,
                ClapCublasComputeType::Compute32F,
                ClapCublasGemmAlgo::Default));
}

void CuBlasBackend::gemm_strided_batched_bf16_device(
    Layout layout, Transpose ta, Transpose tb, int m, int n, int k, float alpha,
    const void *A, int lda, long long strideA, const void *B, int ldb,
    long long strideB, float beta, void *C, int ldc, long long strideC,
    int batches, void *stream) {

  if (batches < 0 || strideA < 0 || strideB < 0 || strideC < 0)
    throw std::invalid_argument("Invalid BF16 batched GEMM count/stride");

  validate(layout, ta, tb, m, n, k, lda, ldb, ldc, A, B, C);

  if (batches == 0 || m == 0 || n == 0)
    return;

  set_stream(device_handle, stream);
  auto p = params(layout, ta, tb, m, n, k, lda, ldb, ldc);
  using Fn = cublasStatus_t (*)(
      cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
      const void *, const void *, ClapCudaDataType, int, long long,
      const void *, ClapCudaDataType, int, long long, const void *, void *,
      ClapCudaDataType, int, long long, int, ClapCublasComputeType,
      ClapCublasGemmAlgo);

  auto fn = vendor_symbol<Fn>("cublasGemmStridedBatchedEx");
  const void *a = (layout == Layout::RowMajor ? B : A);
  const void *b = (layout == Layout::RowMajor ? A : B);

  auto sa = (layout == Layout::RowMajor ? strideB : strideA);
  auto sb = (layout == Layout::RowMajor ? strideA : strideB);

  check((int)fn(device_handle, p.a, p.b, p.m, p.n, p.k, &alpha, a,
                ClapCudaDataType::R16BF, p.lda, sa, b, ClapCudaDataType::R16BF,
                p.ldb, sb, &beta, C, ClapCudaDataType::R16BF, p.ldc, strideC,
                batches, ClapCublasComputeType::Compute32F,
                ClapCublasGemmAlgo::Default));
}

void CuBlasBackend::gemm_ex_strided_batched_device(
    Layout layout, Transpose ta, Transpose tb, int m, int n, int k, float alpha,
    const void *A, BlasDataType typeA, int lda, long long strideA,
    const void *B, BlasDataType typeB, int ldb, long long strideB, float beta,
    void *C, BlasDataType typeC, int ldc, long long strideC, int batches,
    void *stream) {

  if (batches < 0 || strideA < 0 || strideB < 0 || strideC < 0)
    throw std::invalid_argument(
        "Invalid mixed-precision batched GEMM count/stride");

  const ClapCudaDataType aType = cublas_data_type(typeA);
  const ClapCudaDataType bType = cublas_data_type(typeB);
  const ClapCudaDataType cType = cublas_data_type(typeC);

  if (typeA != typeB ||
      (typeA == BlasDataType::Float32
           ? typeC != BlasDataType::Float32
           : (typeC != typeA && typeC != BlasDataType::Float32))) {
    throw std::invalid_argument(
        "Unsupported mixed-precision GEMM datatype combination");
  }

  validate(layout, ta, tb, m, n, k, lda, ldb, ldc, A, B, C);

  if (batches == 0 || m == 0 || n == 0)
    return;

  set_stream(device_handle, stream);
  auto p = params(layout, ta, tb, m, n, k, lda, ldb, ldc);

  using Fn = cublasStatus_t (*)(
      cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
      const void *, const void *, ClapCudaDataType, int, long long,
      const void *, ClapCudaDataType, int, long long, const void *, void *,
      ClapCudaDataType, int, long long, int, ClapCublasComputeType,
      ClapCublasGemmAlgo);

  auto fn = vendor_symbol<Fn>("cublasGemmStridedBatchedEx");

  const void *a = (layout == Layout::RowMajor ? B : A);
  const void *b = (layout == Layout::RowMajor ? A : B);
  const ClapCudaDataType aDataType =
      (layout == Layout::RowMajor ? bType : aType);
  const ClapCudaDataType bDataType =
      (layout == Layout::RowMajor ? aType : bType);

  const auto sa = (layout == Layout::RowMajor ? strideB : strideA);
  const auto sb = (layout == Layout::RowMajor ? strideA : strideB);

  check((int)fn(device_handle, p.a, p.b, p.m, p.n, p.k, &alpha, a, aDataType,
                p.lda, sa, b, bDataType, p.ldb, sb, &beta, C, cType, p.ldc,
                strideC, batches, ClapCublasComputeType::Compute32F,
                ClapCublasGemmAlgo::Default));
}

void CuBlasBackend::gemm_strided_batched_device(
    Layout layout, Transpose ta, Transpose tb, int m, int n, int k, float alpha,
    const float *A, int lda, long long strideA, const float *B, int ldb,
    long long strideB, float beta, float *C, int ldc, long long strideC,
    int batches, void *stream) {

  if (batches < 0 || strideA < 0 || strideB < 0 || strideC < 0)
    throw std::invalid_argument("Invalid batched GEMM count/stride");
  validate(layout, ta, tb, m, n, k, lda, ldb, ldc, A, B, C);
  if (batches == 0 || m == 0 || n == 0)
    return;
  set_stream(device_handle, stream);

  auto p = params(layout, ta, tb, m, n, k, lda, ldb, ldc);

  using Fn = cublasStatus_t (*)(
      cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
      const float *, const float *, int, long long, const float *, int,
      long long, const float *, float *, int, long long, int);

  auto fn = vendor_symbol<Fn>("cublasSgemmStridedBatched");
  const float *a =
      static_cast<const float *>(layout == Layout::RowMajor ? B : A);
  const float *b =
      static_cast<const float *>(layout == Layout::RowMajor ? A : B);
  auto sa = layout == Layout::RowMajor ? strideB : strideA;
  auto sb = layout == Layout::RowMajor ? strideA : strideB;

  check((int)fn(device_handle, p.a, p.b, p.m, p.n, p.k, &alpha, a, p.lda, sa, b,
                p.ldb, sb, &beta, static_cast<float *>(C), p.ldc, strideC,
                batches));
}

void CuBlasBackend::gemm_strided_batched_device(
    Layout layout, Transpose ta, Transpose tb, int m, int n, int k,
    double alpha, const double *A, int lda, long long strideA, const double *B,
    int ldb, long long strideB, double beta, double *C, int ldc,
    long long strideC, int batches, void *stream) {

  if (batches < 0 || strideA < 0 || strideB < 0 || strideC < 0)
    throw std::invalid_argument("Invalid batched GEMM count/stride");

  validate(layout, ta, tb, m, n, k, lda, ldb, ldc, A, B, C);

  if (batches == 0 || m == 0 || n == 0)
    return;

  set_stream(device_handle, stream);

  auto p = params(layout, ta, tb, m, n, k, lda, ldb, ldc);

  using Fn = cublasStatus_t (*)(
      cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
      const double *, const double *, int, long long, const double *, int,
      long long, const double *, double *, int, long long, int);

  auto fn = vendor_symbol<Fn>("cublasDgemmStridedBatched");

  const double *a = (layout == Layout::RowMajor ? B : A);
  const double *b = (layout == Layout::RowMajor ? A : B);

  auto sa = (layout == Layout::RowMajor ? strideB : strideA);
  auto sb = (layout == Layout::RowMajor ? strideA : strideB);

  check((int)fn(device_handle, p.a, p.b, p.m, p.n, p.k, &alpha, a, p.lda, sa, b,
                p.ldb, sb, &beta, C, p.ldc, strideC, batches));
}

void CuBlasBackend::gemm_strided_batched_device(
    Layout layout, Transpose ta, Transpose tb, int m, int n, int k,
    const std::complex<float> *alpha, const std::complex<float> *A, int lda,
    long long strideA, const std::complex<float> *B, int ldb, long long strideB,
    const std::complex<float> *beta, std::complex<float> *C, int ldc,
    long long strideC, int batches, void *stream) {

  if (batches < 0 || strideA < 0 || strideB < 0 || strideC < 0)
    throw std::invalid_argument("Invalid batched GEMM count/stride");

  validate(layout, ta, tb, m, n, k, lda, ldb, ldc, A, B, C);

  if (batches == 0 || m == 0 || n == 0)
    return;

  if (!alpha || !beta)
    throw std::invalid_argument("Null complex GEMM scalar pointer");

  set_stream(device_handle, stream);

  auto p = params(layout, ta, tb, m, n, k, lda, ldb, ldc);

  using Fn = cublasStatus_t (*)(
      cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
      const cuComplex *, const cuComplex *, int, long long, const cuComplex *,
      int, long long, const cuComplex *, cuComplex *, int, long long, int);

  auto fn = vendor_symbol<Fn>("cublasCgemmStridedBatched");

  const cuComplex *a =
      reinterpret_cast<const cuComplex *>(layout == Layout::RowMajor ? B : A);
  const cuComplex *b =
      reinterpret_cast<const cuComplex *>(layout == Layout::RowMajor ? A : B);

  auto sa = (layout == Layout::RowMajor ? strideB : strideA);
  auto sb = (layout == Layout::RowMajor ? strideA : strideB);

  check((int)fn(device_handle, p.a, p.b, p.m, p.n, p.k,
                reinterpret_cast<const cuComplex *>(alpha), a, p.lda, sa, b,
                p.ldb, sb, reinterpret_cast<const cuComplex *>(beta),
                reinterpret_cast<cuComplex *>(C), p.ldc, strideC, batches));
}

void CuBlasBackend::gemm_strided_batched_device(
    Layout layout, Transpose ta, Transpose tb, int m, int n, int k,
    const std::complex<double> *alpha, const std::complex<double> *A, int lda,
    long long strideA, const std::complex<double> *B, int ldb,
    long long strideB, const std::complex<double> *beta,
    std::complex<double> *C, int ldc, long long strideC, int batches,
    void *stream) {

  if (batches < 0 || strideA < 0 || strideB < 0 || strideC < 0)
    throw std::invalid_argument("Invalid batched GEMM count/stride");

  validate(layout, ta, tb, m, n, k, lda, ldb, ldc, A, B, C);

  if (batches == 0 || m == 0 || n == 0)
    return;

  if (!alpha || !beta)
    throw std::invalid_argument("Null complex GEMM scalar pointer");

  set_stream(device_handle, stream);

  auto p = params(layout, ta, tb, m, n, k, lda, ldb, ldc);

  using Fn = cublasStatus_t (*)(
      cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
      const cuDoubleComplex *, const cuDoubleComplex *, int, long long,
      const cuDoubleComplex *, int, long long, const cuDoubleComplex *,
      cuDoubleComplex *, int, long long, int);

  auto fn = vendor_symbol<Fn>("cublasZgemmStridedBatched");

  const cuDoubleComplex *a = reinterpret_cast<const cuDoubleComplex *>(
      layout == Layout::RowMajor ? B : A);

  const cuDoubleComplex *b = reinterpret_cast<const cuDoubleComplex *>(
      layout == Layout::RowMajor ? A : B);

  auto sa = (layout == Layout::RowMajor ? strideB : strideA);
  auto sb = (layout == Layout::RowMajor ? strideA : strideB);

  check((int)fn(device_handle, p.a, p.b, p.m, p.n, p.k,
                reinterpret_cast<const cuDoubleComplex *>(alpha), a, p.lda, sa,
                b, p.ldb, sb, reinterpret_cast<const cuDoubleComplex *>(beta),
                reinterpret_cast<cuDoubleComplex *>(C), p.ldc, strideC,
                batches));
}

} // namespace clap
