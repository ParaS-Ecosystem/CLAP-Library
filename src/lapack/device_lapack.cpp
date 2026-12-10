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

#define CLAP_DISABLE_BLAS_MACROS
#include "clap/lapack/cusolver/cusolver_backend.hpp"
#include "clap/lapack/rocsolver/rocsolver_backend.hpp"
#include "clap/dyn_backends.hpp"
#include "clap/detail/device_runtime.hpp"
#include "clap/lapack_dyn.hpp"
#include "clap/lapack/device/device_getrf_utils.hpp"
#include <limits>
#include <utility>

namespace clap {
namespace {

void validate_solve(Layout layout, int n, int nrhs, const void *A, int lda,
                    const int *ipiv, const void *B, int ldb, const int *info,
                    bool factorize, const char *routine) {
  const std::string name = std::string("device ") + routine;
  if (layout != Layout::ColMajor)
    throw std::invalid_argument(name + " requires column-major layout");
  if (n < 0 || nrhs < 0)
    throw std::invalid_argument(name + " has a negative dimension");
  if (lda < std::max(1, n) || ldb < std::max(1, n))
    throw std::invalid_argument(name + " has an invalid leading dimension");
  if (!info || (n && (factorize || nrhs) && (!A || !ipiv)) || (n && nrhs && !B))
    throw std::invalid_argument(name + " has a null device pointer");
}

int solve_transpose(Transpose trans, bool cuda) {
  switch (trans) {
  case Transpose::NoTrans:
    return cuda ? 0 : rocblas_operation_none;
  case Transpose::Trans:
    return cuda ? 1 : rocblas_operation_transpose;
  case Transpose::ConjTrans:
    return cuda ? 2 : rocblas_operation_conjugate_transpose;
  }
  throw std::invalid_argument("Invalid device GETRS transpose");
}

namespace cuda_device {

void set_stream(cusolverDnHandle_t handle, void *stream) {
  using Fn = cusolverStatus_t (*)(cusolverDnHandle_t, void *);
  static auto fn = device_getrf::symbol<Fn>(
      {"libcusolver.so", "libcusolver.so.11", "libcusolver.so.12"},
      "cusolverDnSetStream");
  device_getrf::check(fn(handle, stream), "cusolverDnSetStream");
}

void clear_info(int *info, void *stream) {
  detail::clear_device_info(BackendType::CUDA, info, stream);
}

template <typename T, typename Query, typename Factor>
void factor_device(cusolverDnHandle_t handle, Layout layout, int m, int n, T *A,
                   int lda, int *ipiv, int *info, void *stream,
                   std::shared_ptr<void> &workspace, std::size_t &capacity,
                   Query query, Factor factor) {
  device_getrf::validate(layout, m, n, A, lda, ipiv, info);
  set_stream(handle, stream);
  if (m == 0 || n == 0) {
    clear_info(info, stream);
    return;
  }
  if (!query || !factor)
    throw std::runtime_error("cuSOLVER device GETRF unavailable");

  int lwork = 0;
  device_getrf::check(query(handle, m, n, A, lda, &lwork),
                      "cusolverDn getrf_bufferSize");
  if (lwork < 0 || static_cast<std::size_t>(lwork) >
                       std::numeric_limits<std::size_t>::max() / sizeof(T))
    throw std::runtime_error("Invalid cuSOLVER GETRF workspace size");
  const auto bytes = static_cast<std::size_t>(std::max(1, lwork)) * sizeof(T);
  if (bytes > capacity) {
    if (!dyn::p_cudaMalloc || !dyn::p_cudaFree)
      throw std::runtime_error("CUDA workspace allocation unavailable");
    void *pointer = nullptr;
    device_getrf::check(dyn::p_cudaMalloc(&pointer, bytes), "cudaMalloc");
    auto free_workspace = dyn::p_cudaFree;
    std::shared_ptr<void> replacement(
        pointer, [free_workspace](void *p) { free_workspace(p); });
    workspace = std::move(replacement);
    capacity = bytes;
  }
  device_getrf::check(factor(handle, m, n, A, lda,
                             static_cast<T *>(workspace.get()), ipiv, info),
                      "cusolverDn getrf");
}

template <typename T, typename Solve>
void solve_device(cusolverDnHandle_t handle, Layout layout, Transpose trans,
                  int n, int nrhs, const T *A, int lda, const int *ipiv, T *B,
                  int ldb, int *info, void *stream, Solve solve) {
  validate_solve(layout, n, nrhs, A, lda, ipiv, B, ldb, info, false, "GETRS");
  const int op = solve_transpose(trans, true);
  set_stream(handle, stream);
  if (n == 0 || nrhs == 0) {
    clear_info(info, stream);
    return;
  }
  if (!solve)
    throw std::runtime_error("cuSOLVER device GETRS unavailable");
  device_getrf::check(solve(handle, op, n, nrhs, A, lda, ipiv, B, ldb, info),
                      "cusolverDn getrs");
}

template <typename T, typename Query, typename Factor, typename Solve>
void gesv_device(cusolverDnHandle_t handle, Layout layout, int n, int nrhs,
                 T *A, int lda, int *ipiv, T *B, int ldb, int *info,
                 void *stream, std::shared_ptr<void> &workspace,
                 std::size_t &capacity, Query query, Factor factor,
                 Solve solve) {
  validate_solve(layout, n, nrhs, A, lda, ipiv, B, ldb, info, true, "GESV");
  if (n && nrhs && !solve)
    throw std::runtime_error("cuSOLVER device GETRS unavailable for GESV");
  factor_device(handle, layout, n, n, A, lda, ipiv, info, stream, workspace,
                capacity, query, factor);
  if (n == 0 || nrhs == 0)
    return;

  device_getrf::check(solve(handle, 0, n, nrhs, A, lda, ipiv, B, ldb,
                            static_cast<int *>(workspace.get())),
                      "cusolverDn getrs (GESV)");
}

} // namespace cuda_device

namespace roc_device {

void set_stream(rocsolver_handle handle, void *stream) {
  using Fn = rocblas_status (*)(rocblas_handle, void *);
  static auto fn = device_getrf::symbol<Fn>(
      {"librocblas.so", "librocblas.so.5", "librocblas.so.4"},
      "rocblas_set_stream");
  device_getrf::check(fn(handle, stream), "rocblas_set_stream");
}

void clear_info(int *info, void *stream) {
  detail::clear_device_info(BackendType::AMD, info, stream);
}

template <typename T, typename Factor>
void factor_device(rocsolver_handle handle, Layout layout, int m, int n, T *A,
                   int lda, int *ipiv, int *info, void *stream, Factor factor) {
  device_getrf::validate(layout, m, n, A, lda, ipiv, info);
  set_stream(handle, stream);
  if (m == 0 || n == 0) {
    clear_info(info, stream);
    return;
  }
  if (!factor)
    throw std::runtime_error("rocSOLVER device GETRF unavailable");
  device_getrf::check(factor(handle, m, n, A, lda, ipiv, info),
                      "rocsolver getrf");
}

template <typename T, typename Solve>
void solve_device(rocsolver_handle handle, Layout layout, Transpose trans,
                  int n, int nrhs, const T *A, int lda, const int *ipiv, T *B,
                  int ldb, int *info, void *stream, Solve solve) {
  validate_solve(layout, n, nrhs, A, lda, ipiv, B, ldb, info, false, "GETRS");
  const int op = solve_transpose(trans, false);
  set_stream(handle, stream);
  if (n && nrhs) {
    if (!solve)
      throw std::runtime_error("rocSOLVER device GETRS unavailable");
    device_getrf::check(solve(handle, op, n, nrhs, A, lda, ipiv, B, ldb),
                        "rocsolver getrs");
  }
  clear_info(info, stream);
}

template <typename T, typename Factor, typename Solve>
void gesv_device(rocsolver_handle handle, Layout layout, int n, int nrhs, T *A,
                 int lda, int *ipiv, T *B, int ldb, int *info, void *stream,
                 Factor factor, Solve solve) {
  validate_solve(layout, n, nrhs, A, lda, ipiv, B, ldb, info, true, "GESV");
  if (n == 0 || nrhs == 0) {
    factor_device(handle, layout, n, n, A, lda, ipiv, info, stream, factor);
    return;
  }
  if (!solve)
    throw std::runtime_error("rocSOLVER device GESV unavailable");
  set_stream(handle, stream);
  device_getrf::check(solve(handle, n, nrhs, A, lda, ipiv, B, ldb, info),
                      "rocsolver gesv");
}

} // namespace roc_device
} // namespace

void CuSolverBackend::getrf_device(Layout layout, int m, int n, float *dA,
                                   int lda, int *d_ipiv, int *d_info,
                                   void *stream) {
  cuda_device::factor_device(m_handle, layout, m, n, dA, lda, d_ipiv, d_info,
                             stream, m_getrf_workspace, m_getrf_workspace_bytes,
                             dyn_lapack::p_cusolverDnSgetrf_bufferSize,
                             dyn_lapack::p_cusolverDnSgetrf);
}

void CuSolverBackend::getrf_device(Layout layout, int m, int n, double *dA,
                                   int lda, int *d_ipiv, int *d_info,
                                   void *stream) {
  cuda_device::factor_device(m_handle, layout, m, n, dA, lda, d_ipiv, d_info,
                             stream, m_getrf_workspace, m_getrf_workspace_bytes,
                             dyn_lapack::p_cusolverDnDgetrf_bufferSize,
                             dyn_lapack::p_cusolverDnDgetrf);
}

void CuSolverBackend::getrf_device(Layout layout, int m, int n, cuComplex *dA,
                                   int lda, int *d_ipiv, int *d_info,
                                   void *stream) {
  cuda_device::factor_device(m_handle, layout, m, n, dA, lda, d_ipiv, d_info,
                             stream, m_getrf_workspace, m_getrf_workspace_bytes,
                             dyn_lapack::p_cusolverDnCgetrf_bufferSize,
                             dyn_lapack::p_cusolverDnCgetrf);
}

void CuSolverBackend::getrf_device(Layout layout, int m, int n,
                                   cuDoubleComplex *dA, int lda, int *d_ipiv,
                                   int *d_info, void *stream) {
  cuda_device::factor_device(m_handle, layout, m, n, dA, lda, d_ipiv, d_info,
                             stream, m_getrf_workspace, m_getrf_workspace_bytes,
                             dyn_lapack::p_cusolverDnZgetrf_bufferSize,
                             dyn_lapack::p_cusolverDnZgetrf);
}

void RocSolverBackend::getrf_device(Layout layout, int m, int n, float *dA,
                                    int lda, int *d_ipiv, int *d_info,
                                    void *stream) {
  roc_device::factor_device(m_handle, layout, m, n, dA, lda, d_ipiv, d_info,
                            stream, dyn_lapack::p_rocsolver_sgetrf);
}

void RocSolverBackend::getrf_device(Layout layout, int m, int n, double *dA,
                                    int lda, int *d_ipiv, int *d_info,
                                    void *stream) {
  roc_device::factor_device(m_handle, layout, m, n, dA, lda, d_ipiv, d_info,
                            stream, dyn_lapack::p_rocsolver_dgetrf);
}

void RocSolverBackend::getrf_device(Layout layout, int m, int n,
                                    rocblas_float_complex *dA, int lda,
                                    int *d_ipiv, int *d_info, void *stream) {
  roc_device::factor_device(m_handle, layout, m, n, dA, lda, d_ipiv, d_info,
                            stream, dyn_lapack::p_rocsolver_cgetrf);
}

void RocSolverBackend::getrf_device(Layout layout, int m, int n,
                                    rocblas_double_complex *dA, int lda,
                                    int *d_ipiv, int *d_info, void *stream) {
  roc_device::factor_device(m_handle, layout, m, n, dA, lda, d_ipiv, d_info,
                            stream, dyn_lapack::p_rocsolver_zgetrf);
}

void CuSolverBackend::getrs_device(Layout layout, Transpose trans, int n,
                                   int nrhs, const float *dA, int lda,
                                   const int *d_ipiv, float *dB, int ldb,
                                   int *d_info, void *stream) {
  cuda_device::solve_device(m_handle, layout, trans, n, nrhs, dA, lda, d_ipiv,
                            dB, ldb, d_info, stream,
                            dyn_lapack::p_cusolverDnSgetrs);
}

void CuSolverBackend::gesv_device(Layout layout, int n, int nrhs, float *dA,
                                  int lda, int *d_ipiv, float *dB, int ldb,
                                  int *d_info, void *stream) {
  cuda_device::gesv_device(
      m_handle, layout, n, nrhs, dA, lda, d_ipiv, dB, ldb, d_info, stream,
      m_getrf_workspace, m_getrf_workspace_bytes,
      dyn_lapack::p_cusolverDnSgetrf_bufferSize, dyn_lapack::p_cusolverDnSgetrf,
      dyn_lapack::p_cusolverDnSgetrs);
}

void CuSolverBackend::getrs_device(Layout layout, Transpose trans, int n,
                                   int nrhs, const double *dA, int lda,
                                   const int *d_ipiv, double *dB, int ldb,
                                   int *d_info, void *stream) {
  cuda_device::solve_device(m_handle, layout, trans, n, nrhs, dA, lda, d_ipiv,
                            dB, ldb, d_info, stream,
                            dyn_lapack::p_cusolverDnDgetrs);
}

void CuSolverBackend::gesv_device(Layout layout, int n, int nrhs, double *dA,
                                  int lda, int *d_ipiv, double *dB, int ldb,
                                  int *d_info, void *stream) {
  cuda_device::gesv_device(
      m_handle, layout, n, nrhs, dA, lda, d_ipiv, dB, ldb, d_info, stream,
      m_getrf_workspace, m_getrf_workspace_bytes,
      dyn_lapack::p_cusolverDnDgetrf_bufferSize, dyn_lapack::p_cusolverDnDgetrf,
      dyn_lapack::p_cusolverDnDgetrs);
}

void CuSolverBackend::getrs_device(Layout layout, Transpose trans, int n,
                                   int nrhs, const cuComplex *dA, int lda,
                                   const int *d_ipiv, cuComplex *dB, int ldb,
                                   int *d_info, void *stream) {
  cuda_device::solve_device(m_handle, layout, trans, n, nrhs, dA, lda, d_ipiv,
                            dB, ldb, d_info, stream,
                            dyn_lapack::p_cusolverDnCgetrs);
}

void CuSolverBackend::gesv_device(Layout layout, int n, int nrhs, cuComplex *dA,
                                  int lda, int *d_ipiv, cuComplex *dB, int ldb,
                                  int *d_info, void *stream) {
  cuda_device::gesv_device(
      m_handle, layout, n, nrhs, dA, lda, d_ipiv, dB, ldb, d_info, stream,
      m_getrf_workspace, m_getrf_workspace_bytes,
      dyn_lapack::p_cusolverDnCgetrf_bufferSize, dyn_lapack::p_cusolverDnCgetrf,
      dyn_lapack::p_cusolverDnCgetrs);
}

void CuSolverBackend::getrs_device(Layout layout, Transpose trans, int n,
                                   int nrhs, const cuDoubleComplex *dA, int lda,
                                   const int *d_ipiv, cuDoubleComplex *dB,
                                   int ldb, int *d_info, void *stream) {
  cuda_device::solve_device(m_handle, layout, trans, n, nrhs, dA, lda, d_ipiv,
                            dB, ldb, d_info, stream,
                            dyn_lapack::p_cusolverDnZgetrs);
}

void CuSolverBackend::gesv_device(Layout layout, int n, int nrhs,
                                  cuDoubleComplex *dA, int lda, int *d_ipiv,
                                  cuDoubleComplex *dB, int ldb, int *d_info,
                                  void *stream) {
  cuda_device::gesv_device(
      m_handle, layout, n, nrhs, dA, lda, d_ipiv, dB, ldb, d_info, stream,
      m_getrf_workspace, m_getrf_workspace_bytes,
      dyn_lapack::p_cusolverDnZgetrf_bufferSize, dyn_lapack::p_cusolverDnZgetrf,
      dyn_lapack::p_cusolverDnZgetrs);
}

void RocSolverBackend::getrs_device(Layout layout, Transpose trans, int n,
                                    int nrhs, const float *dA, int lda,
                                    const int *d_ipiv, float *dB, int ldb,
                                    int *d_info, void *stream) {
  roc_device::solve_device(m_handle, layout, trans, n, nrhs, dA, lda, d_ipiv,
                           dB, ldb, d_info, stream,
                           dyn_lapack::p_rocsolver_sgetrs);
}

void RocSolverBackend::gesv_device(Layout layout, int n, int nrhs, float *dA,
                                   int lda, int *d_ipiv, float *dB, int ldb,
                                   int *d_info, void *stream) {
  roc_device::gesv_device(m_handle, layout, n, nrhs, dA, lda, d_ipiv, dB, ldb,
                          d_info, stream, dyn_lapack::p_rocsolver_sgetrf,
                          dyn_lapack::p_rocsolver_sgesv);
}

void RocSolverBackend::getrs_device(Layout layout, Transpose trans, int n,
                                    int nrhs, const double *dA, int lda,
                                    const int *d_ipiv, double *dB, int ldb,
                                    int *d_info, void *stream) {
  roc_device::solve_device(m_handle, layout, trans, n, nrhs, dA, lda, d_ipiv,
                           dB, ldb, d_info, stream,
                           dyn_lapack::p_rocsolver_dgetrs);
}

void RocSolverBackend::gesv_device(Layout layout, int n, int nrhs, double *dA,
                                   int lda, int *d_ipiv, double *dB, int ldb,
                                   int *d_info, void *stream) {
  roc_device::gesv_device(m_handle, layout, n, nrhs, dA, lda, d_ipiv, dB, ldb,
                          d_info, stream, dyn_lapack::p_rocsolver_dgetrf,
                          dyn_lapack::p_rocsolver_dgesv);
}

void RocSolverBackend::getrs_device(Layout layout, Transpose trans, int n,
                                    int nrhs, const rocblas_float_complex *dA,
                                    int lda, const int *d_ipiv,
                                    rocblas_float_complex *dB, int ldb,
                                    int *d_info, void *stream) {
  roc_device::solve_device(m_handle, layout, trans, n, nrhs, dA, lda, d_ipiv,
                           dB, ldb, d_info, stream,
                           dyn_lapack::p_rocsolver_cgetrs);
}

void RocSolverBackend::gesv_device(Layout layout, int n, int nrhs,
                                   rocblas_float_complex *dA, int lda,
                                   int *d_ipiv, rocblas_float_complex *dB,
                                   int ldb, int *d_info, void *stream) {
  roc_device::gesv_device(m_handle, layout, n, nrhs, dA, lda, d_ipiv, dB, ldb,
                          d_info, stream, dyn_lapack::p_rocsolver_cgetrf,
                          dyn_lapack::p_rocsolver_cgesv);
}

void RocSolverBackend::getrs_device(Layout layout, Transpose trans, int n,
                                    int nrhs, const rocblas_double_complex *dA,
                                    int lda, const int *d_ipiv,
                                    rocblas_double_complex *dB, int ldb,
                                    int *d_info, void *stream) {
  roc_device::solve_device(m_handle, layout, trans, n, nrhs, dA, lda, d_ipiv,
                           dB, ldb, d_info, stream,
                           dyn_lapack::p_rocsolver_zgetrs);
}

void RocSolverBackend::gesv_device(Layout layout, int n, int nrhs,
                                   rocblas_double_complex *dA, int lda,
                                   int *d_ipiv, rocblas_double_complex *dB,
                                   int ldb, int *d_info, void *stream) {
  roc_device::gesv_device(m_handle, layout, n, nrhs, dA, lda, d_ipiv, dB, ldb,
                          d_info, stream, dyn_lapack::p_rocsolver_zgetrf,
                          dyn_lapack::p_rocsolver_zgesv);
}

} // namespace clap
