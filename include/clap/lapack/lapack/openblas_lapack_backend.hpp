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

#pragma once
#include "clap/lapack_factory.hpp"

namespace clap {

class OpenBlasLapackBackend : public ILapackBackend {
public:
  OpenBlasLapackBackend();
  ~OpenBlasLapackBackend() override = default;

  void sgetrf(Layout layout, lapack_int m, lapack_int n, float *A,
              lapack_int lda, lapack_int *ipiv, lapack_int *info) override;
  void dgetrf(Layout layout, lapack_int m, lapack_int n, double *A,
              lapack_int lda, lapack_int *ipiv, lapack_int *info) override;
  void cgetrf(Layout layout, lapack_int m, lapack_int n,
              lapack_complex_float *A, lapack_int lda, lapack_int *ipiv,
              lapack_int *info) override;
  void zgetrf(Layout layout, lapack_int m, lapack_int n,
              lapack_complex_double *A, lapack_int lda, lapack_int *ipiv,
              lapack_int *info) override;

  void sgetrs(Layout layout, Transpose trans, lapack_int n, lapack_int nrhs,
              const float *A, lapack_int lda, const lapack_int *ipiv, float *B,
              lapack_int ldb, lapack_int *info) override;
  void dgetrs(Layout layout, Transpose trans, lapack_int n, lapack_int nrhs,
              const double *A, lapack_int lda, const lapack_int *ipiv,
              double *B, lapack_int ldb, lapack_int *info) override;
  void cgetrs(Layout layout, Transpose trans, lapack_int n, lapack_int nrhs,
              const lapack_complex_float *A, lapack_int lda,
              const lapack_int *ipiv, lapack_complex_float *B, lapack_int ldb,
              lapack_int *info) override;
  void zgetrs(Layout layout, Transpose trans, lapack_int n, lapack_int nrhs,
              const lapack_complex_double *A, lapack_int lda,
              const lapack_int *ipiv, lapack_complex_double *B, lapack_int ldb,
              lapack_int *info) override;

  void sgesv(lapack_int n, lapack_int nrhs, float *A, lapack_int lda,
             lapack_int *ipiv, float *B, lapack_int ldb,
             lapack_int *info) override;
  void dgesv(lapack_int n, lapack_int nrhs, double *A, lapack_int lda,
             lapack_int *ipiv, double *B, lapack_int ldb,
             lapack_int *info) override;
  void cgesv(lapack_int n, lapack_int nrhs, lapack_complex_float *A,
             lapack_int lda, lapack_int *ipiv, lapack_complex_float *B,
             lapack_int ldb, lapack_int *info) override;
  void zgesv(lapack_int n, lapack_int nrhs, lapack_complex_double *A,
             lapack_int lda, lapack_int *ipiv, lapack_complex_double *B,
             lapack_int ldb, lapack_int *info) override;

  void sgetri(lapack_int n, float *A, lapack_int lda, const lapack_int *ipiv,
              lapack_int *info) override;
  void dgetri(lapack_int n, double *A, lapack_int lda, const lapack_int *ipiv,
              lapack_int *info) override;
  void cgetri(lapack_int n, lapack_complex_float *A, lapack_int lda,
              const lapack_int *ipiv, lapack_int *info) override;
  void zgetri(lapack_int n, lapack_complex_double *A, lapack_int lda,
              const lapack_int *ipiv, lapack_int *info) override;

  void spotrf(Layout layout, Uplo uplo, lapack_int n, float *A, lapack_int lda,
              lapack_int *info) override;
  void dpotrf(Layout layout, Uplo uplo, lapack_int n, double *A, lapack_int lda,
              lapack_int *info) override;
  void cpotrf(Layout layout, Uplo uplo, lapack_int n, lapack_complex_float *A,
              lapack_int lda, lapack_int *info) override;
  void zpotrf(Layout layout, Uplo uplo, lapack_int n, lapack_complex_double *A,
              lapack_int lda, lapack_int *info) override;

  void spotri(Layout layout, Uplo uplo, lapack_int n, float *A, lapack_int lda,
              lapack_int *info) override;

  void dpotri(Layout layout, Uplo uplo, lapack_int n, double *A, lapack_int lda,
              lapack_int *info) override;
  void cpotri(Layout layout, Uplo uplo, lapack_int n, lapack_complex_float *A,
              lapack_int lda, lapack_int *info) override;
  void zpotri(Layout layout, Uplo uplo, lapack_int n, lapack_complex_double *A,
              lapack_int lda, lapack_int *info) override;

  void spotrs(Layout layout, Uplo uplo, lapack_int n, lapack_int nrhs,
              const float *A, lapack_int lda, float *B, lapack_int ldb,
              lapack_int *info) override;
  void dpotrs(Layout layout, Uplo uplo, lapack_int n, lapack_int nrhs,
              const double *A, lapack_int lda, double *B, lapack_int ldb,
              lapack_int *info) override;
  void cpotrs(Layout layout, Uplo uplo, lapack_int n, lapack_int nrhs,
              const lapack_complex_float *A, lapack_int lda,
              lapack_complex_float *B, lapack_int ldb,
              lapack_int *info) override;
  void zpotrs(Layout layout, Uplo uplo, lapack_int n, lapack_int nrhs,
              const lapack_complex_double *A, lapack_int lda,
              lapack_complex_double *B, lapack_int ldb,
              lapack_int *info) override;

  void sposv(Layout layout, Uplo uplo, lapack_int n, lapack_int nrhs, float *A,
             lapack_int lda, float *B, lapack_int ldb,
             lapack_int *info) override;
  void dposv(Layout layout, Uplo uplo, lapack_int n, lapack_int nrhs, double *A,
             lapack_int lda, double *B, lapack_int ldb,
             lapack_int *info) override;
  void cposv(Layout layout, Uplo uplo, lapack_int n, lapack_int nrhs,
             lapack_complex_float *A, lapack_int lda, lapack_complex_float *B,
             lapack_int ldb, lapack_int *info) override;
  void zposv(Layout layout, Uplo uplo, lapack_int n, lapack_int nrhs,
             lapack_complex_double *A, lapack_int lda, lapack_complex_double *B,
             lapack_int ldb, lapack_int *info) override;

  void sgeqrf(Layout layout, lapack_int m, lapack_int n, float *A,
              lapack_int lda, float *tau, lapack_int *info) override;
  void dgeqrf(Layout layout, lapack_int m, lapack_int n, double *A,
              lapack_int lda, double *tau, lapack_int *info) override;
  void cgeqrf(Layout layout, lapack_int m, lapack_int n,
              lapack_complex_float *A, lapack_int lda,
              lapack_complex_float *tau, lapack_int *info) override;
  void zgeqrf(Layout layout, lapack_int m, lapack_int n,
              lapack_complex_double *A, lapack_int lda,
              lapack_complex_double *tau, lapack_int *info) override;

  void sorgqr(Layout layout, lapack_int m, lapack_int n, lapack_int k, float *A,
              lapack_int lda, const float *tau, lapack_int *info) override;
  void dorgqr(Layout layout, lapack_int m, lapack_int n, lapack_int k,
              double *A, lapack_int lda, const double *tau,
              lapack_int *info) override;
  void cungqr(Layout layout, lapack_int m, lapack_int n, lapack_int k,
              lapack_complex_float *A, lapack_int lda,
              const lapack_complex_float *tau, lapack_int *info) override;
  void zungqr(Layout layout, lapack_int m, lapack_int n, lapack_int k,
              lapack_complex_double *A, lapack_int lda,
              const lapack_complex_double *tau, lapack_int *info) override;

  void sgels(Layout layout, Transpose trans, lapack_int m, lapack_int n,
             lapack_int nrhs, float *A, lapack_int lda, float *B,
             lapack_int ldb, lapack_int *info) override;
  void dgels(Layout layout, Transpose trans, lapack_int m, lapack_int n,
             lapack_int nrhs, double *A, lapack_int lda, double *B,
             lapack_int ldb, lapack_int *info) override;
  void cgels(Layout layout, Transpose trans, lapack_int m, lapack_int n,
             lapack_int nrhs, lapack_complex_float *A, lapack_int lda,
             lapack_complex_float *B, lapack_int ldb,
             lapack_int *info) override;
  void zgels(Layout layout, Transpose trans, lapack_int m, lapack_int n,
             lapack_int nrhs, lapack_complex_double *A, lapack_int lda,
             lapack_complex_double *B, lapack_int ldb,
             lapack_int *info) override;

  void ssyev(Layout layout, Job jobz, Uplo uplo, lapack_int n, float *A,
             lapack_int lda, float *w, lapack_int *info) override;
  void dsyev(Layout layout, Job jobz, Uplo uplo, lapack_int n, double *A,
             lapack_int lda, double *w, lapack_int *info) override;
  void cheev(Layout layout, Job jobz, Uplo uplo, lapack_int n,
             lapack_complex_float *A, lapack_int lda, float *w,
             lapack_int *info) override;
  void zheev(Layout layout, Job jobz, Uplo uplo, lapack_int n,
             lapack_complex_double *A, lapack_int lda, double *w,
             lapack_int *info) override;

  void sgeev(Layout layout, Job jobvl, Job jobvr, lapack_int n, float *A,
             lapack_int lda, float *wr, float *wi, float *VL, lapack_int ldvl,
             float *VR, lapack_int ldvr, lapack_int *info) override;
  void dgeev(Layout layout, Job jobvl, Job jobvr, lapack_int n, double *A,
             lapack_int lda, double *wr, double *wi, double *VL,
             lapack_int ldvl, double *VR, lapack_int ldvr,
             lapack_int *info) override;
  void cgeev(Layout layout, Job jobvl, Job jobvr, lapack_int n,
             lapack_complex_float *A, lapack_int lda, lapack_complex_float *w,
             lapack_complex_float *VL, lapack_int ldvl,
             lapack_complex_float *VR, lapack_int ldvr,
             lapack_int *info) override;
  void zgeev(Layout layout, Job jobvl, Job jobvr, lapack_int n,
             lapack_complex_double *A, lapack_int lda, lapack_complex_double *w,
             lapack_complex_double *VL, lapack_int ldvl,
             lapack_complex_double *VR, lapack_int ldvr,
             lapack_int *info) override;

  void sgesvd(Layout layout, Job jobu, Job jobvt, lapack_int m, lapack_int n,
              float *A, lapack_int lda, float *s, float *U, lapack_int ldu,
              float *VT, lapack_int ldvt, float *superb,
              lapack_int *info) override;
  void dgesvd(Layout layout, Job jobu, Job jobvt, lapack_int m, lapack_int n,
              double *A, lapack_int lda, double *s, double *U, lapack_int ldu,
              double *VT, lapack_int ldvt, double *superb,
              lapack_int *info) override;
  void cgesvd(Layout layout, Job jobu, Job jobvt, lapack_int m, lapack_int n,
              lapack_complex_float *A, lapack_int lda, float *s,
              lapack_complex_float *U, lapack_int ldu, lapack_complex_float *VT,
              lapack_int ldvt, float *superb, lapack_int *info) override;
  void zgesvd(Layout layout, Job jobu, Job jobvt, lapack_int m, lapack_int n,
              lapack_complex_double *A, lapack_int lda, double *s,
              lapack_complex_double *U, lapack_int ldu,
              lapack_complex_double *VT, lapack_int ldvt, double *superb,
              lapack_int *info) override;

  void strtrs(Layout layout, Uplo uplo, Transpose trans, Diag diag,
              lapack_int n, lapack_int nrhs, const float *A, lapack_int lda,
              float *B, lapack_int ldb, lapack_int *info) override;
  void dtrtrs(Layout layout, Uplo uplo, Transpose trans, Diag diag,
              lapack_int n, lapack_int nrhs, const double *A, lapack_int lda,
              double *B, lapack_int ldb, lapack_int *info) override;
  void ctrtrs(Layout layout, Uplo uplo, Transpose trans, Diag diag,
              lapack_int n, lapack_int nrhs, const lapack_complex_float *A,
              lapack_int lda, lapack_complex_float *B, lapack_int ldb,
              lapack_int *info) override;
  void ztrtrs(Layout layout, Uplo uplo, Transpose trans, Diag diag,
              lapack_int n, lapack_int nrhs, const lapack_complex_double *A,
              lapack_int lda, lapack_complex_double *B, lapack_int ldb,
              lapack_int *info) override;

  void sormqr(Layout layout, Side side, Transpose trans, lapack_int m,
              lapack_int n, lapack_int k, const float *a, lapack_int lda,
              const float *tau, float *c, lapack_int ldc, int *info) override;

  void dormqr(Layout layout, Side side, Transpose trans, lapack_int m,
              lapack_int n, lapack_int k, const double *a, lapack_int lda,
              const double *tau, double *c, lapack_int ldc, int *info) override;

  void cunmqr(Layout layout, Side side, Transpose trans, lapack_int m,
              lapack_int n, lapack_int k, const lapack_complex_float *a,
              lapack_int lda, const lapack_complex_float *tau,
              lapack_complex_float *c, lapack_int ldc, int *info) override;

  void zunmqr(Layout layout, Side side, Transpose trans, lapack_int m,
              lapack_int n, lapack_int k, const lapack_complex_double *a,
              lapack_int lda, const lapack_complex_double *tau,
              lapack_complex_double *c, lapack_int ldc, int *info) override;
};

} // namespace clap
