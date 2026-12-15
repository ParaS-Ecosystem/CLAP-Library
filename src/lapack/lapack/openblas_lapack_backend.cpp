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

#include "clap/lapack/lapack/openblas_lapack_backend.hpp"
#include "clap/lapack/lapack_macros.hpp"
#include "clap/lapack_dyn.hpp"
#include <iostream>
#include <stdexcept>

namespace clap {

static int to_lapack_layout(Layout l) {
  return (l == Layout::ColMajor) ? LAPACK_COL_MAJOR : LAPACK_ROW_MAJOR;
}

static char to_lapack_uplo(Uplo u) { return (u == Uplo::Upper) ? 'U' : 'L'; }

static char to_lapack_trans(Transpose t) {
  switch (t) {
  case Transpose::NoTrans:
    return 'N';
  case Transpose::Trans:
    return 'T';
  case Transpose::ConjTrans:
    return 'C';
  }
  return 'N';
}

static char to_lapack_diag(Diag d) { return (d == Diag::Unit) ? 'U' : 'N'; }
static char to_lapack_side(Side side) {
  return (side == Side::Left) ? 'L' : 'R';
}

static char to_lapack_job(Job j) { return static_cast<char>(j); }

OpenBlasLapackBackend::OpenBlasLapackBackend() {
  std::cout << "Using OpenBLAS LAPACK backend\n";
  if (!dyn_lapack::loadOpenBLASLapack())
    throw std::runtime_error("OpenBLAS LAPACK load failed");
}

void OpenBlasLapackBackend::sgetrf(Layout layout, lapack_int m, lapack_int n,
                                   float *A, lapack_int lda, lapack_int *ipiv,
                                   lapack_int *info) {
  *info = clap_LAPACKE_sgetrf(to_lapack_layout(layout), m, n, A, lda, ipiv);
}

void OpenBlasLapackBackend::dgetrf(Layout layout, lapack_int m, lapack_int n,
                                   double *A, lapack_int lda, lapack_int *ipiv,
                                   lapack_int *info) {
  *info = clap_LAPACKE_dgetrf(to_lapack_layout(layout), m, n, A, lda, ipiv);
}

void OpenBlasLapackBackend::cgetrf(Layout layout, lapack_int m, lapack_int n,
                                   lapack_complex_float *A, lapack_int lda,
                                   lapack_int *ipiv, lapack_int *info) {
  *info = clap_LAPACKE_cgetrf(to_lapack_layout(layout), m, n, A, lda, ipiv);
}

void OpenBlasLapackBackend::zgetrf(Layout layout, lapack_int m, lapack_int n,
                                   lapack_complex_double *A, lapack_int lda,
                                   lapack_int *ipiv, lapack_int *info) {
  *info = clap_LAPACKE_zgetrf(to_lapack_layout(layout), m, n, A, lda, ipiv);
}

void OpenBlasLapackBackend::sgetrs(Layout layout, Transpose trans, lapack_int n,
                                   lapack_int nrhs, const float *A,
                                   lapack_int lda, const lapack_int *ipiv,
                                   float *B, lapack_int ldb, lapack_int *info) {
  *info = clap_LAPACKE_sgetrs(to_lapack_layout(layout), to_lapack_trans(trans),
                              n, nrhs, A, lda, ipiv, B, ldb);
}

void OpenBlasLapackBackend::dgetrs(Layout layout, Transpose trans, lapack_int n,
                                   lapack_int nrhs, const double *A,
                                   lapack_int lda, const lapack_int *ipiv,
                                   double *B, lapack_int ldb,
                                   lapack_int *info) {
  *info = clap_LAPACKE_dgetrs(to_lapack_layout(layout), to_lapack_trans(trans),
                              n, nrhs, A, lda, ipiv, B, ldb);
}

void OpenBlasLapackBackend::cgetrs(Layout layout, Transpose trans, lapack_int n,
                                   lapack_int nrhs,
                                   const lapack_complex_float *A,
                                   lapack_int lda, const lapack_int *ipiv,
                                   lapack_complex_float *B, lapack_int ldb,
                                   lapack_int *info) {
  *info = clap_LAPACKE_cgetrs(to_lapack_layout(layout), to_lapack_trans(trans),
                              n, nrhs, A, lda, ipiv, B, ldb);
}

void OpenBlasLapackBackend::zgetrs(Layout layout, Transpose trans, lapack_int n,
                                   lapack_int nrhs,
                                   const lapack_complex_double *A,
                                   lapack_int lda, const lapack_int *ipiv,
                                   lapack_complex_double *B, lapack_int ldb,
                                   lapack_int *info) {
  *info = clap_LAPACKE_zgetrs(to_lapack_layout(layout), to_lapack_trans(trans),
                              n, nrhs, A, lda, ipiv, B, ldb);
}

void OpenBlasLapackBackend::sgesv(lapack_int n, lapack_int nrhs, float *A,
                                  lapack_int lda, lapack_int *ipiv, float *B,
                                  lapack_int ldb, lapack_int *info) {
  *info = clap_LAPACKE_sgesv(LAPACK_COL_MAJOR, n, nrhs, A, lda, ipiv, B, ldb);
}

void OpenBlasLapackBackend::dgesv(lapack_int n, lapack_int nrhs, double *A,
                                  lapack_int lda, lapack_int *ipiv, double *B,
                                  lapack_int ldb, lapack_int *info) {
  *info = clap_LAPACKE_dgesv(LAPACK_COL_MAJOR, n, nrhs, A, lda, ipiv, B, ldb);
}

void OpenBlasLapackBackend::cgesv(lapack_int n, lapack_int nrhs,
                                  lapack_complex_float *A, lapack_int lda,
                                  lapack_int *ipiv, lapack_complex_float *B,
                                  lapack_int ldb, lapack_int *info) {
  *info = clap_LAPACKE_cgesv(LAPACK_COL_MAJOR, n, nrhs, A, lda, ipiv, B, ldb);
}

void OpenBlasLapackBackend::zgesv(lapack_int n, lapack_int nrhs,
                                  lapack_complex_double *A, lapack_int lda,
                                  lapack_int *ipiv, lapack_complex_double *B,
                                  lapack_int ldb, lapack_int *info) {
  *info = clap_LAPACKE_zgesv(LAPACK_COL_MAJOR, n, nrhs, A, lda, ipiv, B, ldb);
}

void OpenBlasLapackBackend::sgetri(lapack_int n, float *A, lapack_int lda,
                                   const lapack_int *ipiv, lapack_int *info) {
  *info = clap_LAPACKE_sgetri(LAPACK_COL_MAJOR, n, A, lda, ipiv);
}

void OpenBlasLapackBackend::dgetri(lapack_int n, double *A, lapack_int lda,
                                   const lapack_int *ipiv, lapack_int *info) {
  *info = clap_LAPACKE_dgetri(LAPACK_COL_MAJOR, n, A, lda, ipiv);
}

void OpenBlasLapackBackend::cgetri(lapack_int n, lapack_complex_float *A,
                                   lapack_int lda, const lapack_int *ipiv,
                                   lapack_int *info) {
  *info = clap_LAPACKE_cgetri(LAPACK_COL_MAJOR, n, A, lda, ipiv);
}

void OpenBlasLapackBackend::zgetri(lapack_int n, lapack_complex_double *A,
                                   lapack_int lda, const lapack_int *ipiv,
                                   lapack_int *info) {
  *info = clap_LAPACKE_zgetri(LAPACK_COL_MAJOR, n, A, lda, ipiv);
}

void OpenBlasLapackBackend::spotrf(Layout layout, Uplo uplo, lapack_int n,
                                   float *A, lapack_int lda, lapack_int *info) {
  *info = clap_LAPACKE_spotrf(to_lapack_layout(layout), to_lapack_uplo(uplo), n,
                              A, lda);
}

void OpenBlasLapackBackend::dpotrf(Layout layout, Uplo uplo, lapack_int n,
                                   double *A, lapack_int lda,
                                   lapack_int *info) {
  *info = clap_LAPACKE_dpotrf(to_lapack_layout(layout), to_lapack_uplo(uplo), n,
                              A, lda);
}

void OpenBlasLapackBackend::cpotrf(Layout layout, Uplo uplo, lapack_int n,
                                   lapack_complex_float *A, lapack_int lda,
                                   lapack_int *info) {
  *info = clap_LAPACKE_cpotrf(to_lapack_layout(layout), to_lapack_uplo(uplo), n,
                              A, lda);
}

void OpenBlasLapackBackend::zpotrf(Layout layout, Uplo uplo, lapack_int n,
                                   lapack_complex_double *A, lapack_int lda,
                                   lapack_int *info) {
  *info = clap_LAPACKE_zpotrf(to_lapack_layout(layout), to_lapack_uplo(uplo), n,
                              A, lda);
}

void OpenBlasLapackBackend::spotri(Layout layout, Uplo uplo, lapack_int n,
                                   float *A, lapack_int lda, lapack_int *info) {
  *info = clap_LAPACKE_spotri(to_lapack_layout(layout), to_lapack_uplo(uplo), n,
                              A, lda);
}

void OpenBlasLapackBackend::dpotri(Layout layout, Uplo uplo, lapack_int n,
                                   double *A, lapack_int lda,
                                   lapack_int *info) {
  *info = clap_LAPACKE_dpotri(to_lapack_layout(layout), to_lapack_uplo(uplo), n,
                              A, lda);
}

void OpenBlasLapackBackend::cpotri(Layout layout, Uplo uplo, lapack_int n,
                                   lapack_complex_float *A, lapack_int lda,
                                   lapack_int *info) {
  *info = clap_LAPACKE_cpotri(to_lapack_layout(layout), to_lapack_uplo(uplo), n,
                              A, lda);
}

void OpenBlasLapackBackend::zpotri(Layout layout, Uplo uplo, lapack_int n,
                                   lapack_complex_double *A, lapack_int lda,
                                   lapack_int *info) {
  *info = clap_LAPACKE_zpotri(to_lapack_layout(layout), to_lapack_uplo(uplo), n,
                              A, lda);
}

void OpenBlasLapackBackend::spotrs(Layout layout, Uplo uplo, lapack_int n,
                                   lapack_int nrhs, const float *A,
                                   lapack_int lda, float *B, lapack_int ldb,
                                   lapack_int *info) {
  *info = clap_LAPACKE_spotrs(to_lapack_layout(layout), to_lapack_uplo(uplo), n,
                              nrhs, A, lda, B, ldb);
}

void OpenBlasLapackBackend::dpotrs(Layout layout, Uplo uplo, lapack_int n,
                                   lapack_int nrhs, const double *A,
                                   lapack_int lda, double *B, lapack_int ldb,
                                   lapack_int *info) {
  *info = clap_LAPACKE_dpotrs(to_lapack_layout(layout), to_lapack_uplo(uplo), n,
                              nrhs, A, lda, B, ldb);
}

void OpenBlasLapackBackend::cpotrs(Layout layout, Uplo uplo, lapack_int n,
                                   lapack_int nrhs,
                                   const lapack_complex_float *A,
                                   lapack_int lda, lapack_complex_float *B,
                                   lapack_int ldb, lapack_int *info) {
  *info = clap_LAPACKE_cpotrs(to_lapack_layout(layout), to_lapack_uplo(uplo), n,
                              nrhs, A, lda, B, ldb);
}

void OpenBlasLapackBackend::zpotrs(Layout layout, Uplo uplo, lapack_int n,
                                   lapack_int nrhs,
                                   const lapack_complex_double *A,
                                   lapack_int lda, lapack_complex_double *B,
                                   lapack_int ldb, lapack_int *info) {
  *info = clap_LAPACKE_zpotrs(to_lapack_layout(layout), to_lapack_uplo(uplo), n,
                              nrhs, A, lda, B, ldb);
}

void OpenBlasLapackBackend::sposv(Layout layout, Uplo uplo, lapack_int n,
                                  lapack_int nrhs, float *A, lapack_int lda,
                                  float *B, lapack_int ldb, lapack_int *info) {
  *info = clap_LAPACKE_sposv(to_lapack_layout(layout), to_lapack_uplo(uplo), n,
                             nrhs, A, lda, B, ldb);
}

void OpenBlasLapackBackend::dposv(Layout layout, Uplo uplo, lapack_int n,
                                  lapack_int nrhs, double *A, lapack_int lda,
                                  double *B, lapack_int ldb, lapack_int *info) {
  *info = clap_LAPACKE_dposv(to_lapack_layout(layout), to_lapack_uplo(uplo), n,
                             nrhs, A, lda, B, ldb);
}

void OpenBlasLapackBackend::cposv(Layout layout, Uplo uplo, lapack_int n,
                                  lapack_int nrhs, lapack_complex_float *A,
                                  lapack_int lda, lapack_complex_float *B,
                                  lapack_int ldb, lapack_int *info) {
  *info = clap_LAPACKE_cposv(to_lapack_layout(layout), to_lapack_uplo(uplo), n,
                             nrhs, A, lda, B, ldb);
}

void OpenBlasLapackBackend::zposv(Layout layout, Uplo uplo, lapack_int n,
                                  lapack_int nrhs, lapack_complex_double *A,
                                  lapack_int lda, lapack_complex_double *B,
                                  lapack_int ldb, lapack_int *info) {
  *info = clap_LAPACKE_zposv(to_lapack_layout(layout), to_lapack_uplo(uplo), n,
                             nrhs, A, lda, B, ldb);
}

void OpenBlasLapackBackend::sgeqrf(Layout layout, lapack_int m, lapack_int n,
                                   float *A, lapack_int lda, float *tau,
                                   lapack_int *info) {
  *info = clap_LAPACKE_sgeqrf(to_lapack_layout(layout), m, n, A, lda, tau);
}

void OpenBlasLapackBackend::dgeqrf(Layout layout, lapack_int m, lapack_int n,
                                   double *A, lapack_int lda, double *tau,
                                   lapack_int *info) {
  *info = clap_LAPACKE_dgeqrf(to_lapack_layout(layout), m, n, A, lda, tau);
}

void OpenBlasLapackBackend::cgeqrf(Layout layout, lapack_int m, lapack_int n,
                                   lapack_complex_float *A, lapack_int lda,
                                   lapack_complex_float *tau,
                                   lapack_int *info) {
  *info = clap_LAPACKE_cgeqrf(to_lapack_layout(layout), m, n, A, lda, tau);
}

void OpenBlasLapackBackend::zgeqrf(Layout layout, lapack_int m, lapack_int n,
                                   lapack_complex_double *A, lapack_int lda,
                                   lapack_complex_double *tau,
                                   lapack_int *info) {
  *info = clap_LAPACKE_zgeqrf(to_lapack_layout(layout), m, n, A, lda, tau);
}

void OpenBlasLapackBackend::sorgqr(Layout layout, lapack_int m, lapack_int n,
                                   lapack_int k, float *A, lapack_int lda,
                                   const float *tau, lapack_int *info) {
  *info = clap_LAPACKE_sorgqr(to_lapack_layout(layout), m, n, k, A, lda, tau);
}

void OpenBlasLapackBackend::dorgqr(Layout layout, lapack_int m, lapack_int n,
                                   lapack_int k, double *A, lapack_int lda,
                                   const double *tau, lapack_int *info) {
  *info = clap_LAPACKE_dorgqr(to_lapack_layout(layout), m, n, k, A, lda, tau);
}

void OpenBlasLapackBackend::cungqr(Layout layout, lapack_int m, lapack_int n,
                                   lapack_int k, lapack_complex_float *A,
                                   lapack_int lda,
                                   const lapack_complex_float *tau,
                                   lapack_int *info) {
  *info = clap_LAPACKE_cungqr(to_lapack_layout(layout), m, n, k, A, lda, tau);
}

void OpenBlasLapackBackend::zungqr(Layout layout, lapack_int m, lapack_int n,
                                   lapack_int k, lapack_complex_double *A,
                                   lapack_int lda,
                                   const lapack_complex_double *tau,
                                   lapack_int *info) {
  *info = clap_LAPACKE_zungqr(to_lapack_layout(layout), m, n, k, A, lda, tau);
}

void OpenBlasLapackBackend::sgels(Layout layout, Transpose trans, lapack_int m,
                                  lapack_int n, lapack_int nrhs, float *A,
                                  lapack_int lda, float *B, lapack_int ldb,
                                  lapack_int *info) {
  *info = clap_LAPACKE_sgels(to_lapack_layout(layout), to_lapack_trans(trans),
                             m, n, nrhs, A, lda, B, ldb);
}

void OpenBlasLapackBackend::dgels(Layout layout, Transpose trans, lapack_int m,
                                  lapack_int n, lapack_int nrhs, double *A,
                                  lapack_int lda, double *B, lapack_int ldb,
                                  lapack_int *info) {
  *info = clap_LAPACKE_dgels(to_lapack_layout(layout), to_lapack_trans(trans),
                             m, n, nrhs, A, lda, B, ldb);
}

void OpenBlasLapackBackend::cgels(Layout layout, Transpose trans, lapack_int m,
                                  lapack_int n, lapack_int nrhs,
                                  lapack_complex_float *A, lapack_int lda,
                                  lapack_complex_float *B, lapack_int ldb,
                                  lapack_int *info) {
  *info = clap_LAPACKE_cgels(to_lapack_layout(layout), to_lapack_trans(trans),
                             m, n, nrhs, A, lda, B, ldb);
}

void OpenBlasLapackBackend::zgels(Layout layout, Transpose trans, lapack_int m,
                                  lapack_int n, lapack_int nrhs,
                                  lapack_complex_double *A, lapack_int lda,
                                  lapack_complex_double *B, lapack_int ldb,
                                  lapack_int *info) {
  *info = clap_LAPACKE_zgels(to_lapack_layout(layout), to_lapack_trans(trans),
                             m, n, nrhs, A, lda, B, ldb);
}

void OpenBlasLapackBackend::ssyev(Layout layout, Job jobz, Uplo uplo,
                                  lapack_int n, float *A, lapack_int lda,
                                  float *w, lapack_int *info) {
  *info = clap_LAPACKE_ssyev(to_lapack_layout(layout), to_lapack_job(jobz),
                             to_lapack_uplo(uplo), n, A, lda, w);
}

void OpenBlasLapackBackend::dsyev(Layout layout, Job jobz, Uplo uplo,
                                  lapack_int n, double *A, lapack_int lda,
                                  double *w, lapack_int *info) {
  *info = clap_LAPACKE_dsyev(to_lapack_layout(layout), to_lapack_job(jobz),
                             to_lapack_uplo(uplo), n, A, lda, w);
}

void OpenBlasLapackBackend::cheev(Layout layout, Job jobz, Uplo uplo,
                                  lapack_int n, lapack_complex_float *A,
                                  lapack_int lda, float *w, lapack_int *info) {
  *info = clap_LAPACKE_cheev(to_lapack_layout(layout), to_lapack_job(jobz),
                             to_lapack_uplo(uplo), n, A, lda, w);
}

void OpenBlasLapackBackend::zheev(Layout layout, Job jobz, Uplo uplo,
                                  lapack_int n, lapack_complex_double *A,
                                  lapack_int lda, double *w, lapack_int *info) {
  *info = clap_LAPACKE_zheev(to_lapack_layout(layout), to_lapack_job(jobz),
                             to_lapack_uplo(uplo), n, A, lda, w);
}

void OpenBlasLapackBackend::sgeev(Layout layout, Job jobvl, Job jobvr,
                                  lapack_int n, float *A, lapack_int lda,
                                  float *wr, float *wi, float *VL,
                                  lapack_int ldvl, float *VR, lapack_int ldvr,
                                  lapack_int *info) {
  *info = clap_LAPACKE_sgeev(to_lapack_layout(layout), to_lapack_job(jobvl),
                             to_lapack_job(jobvr), n, A, lda, wr, wi, VL, ldvl,
                             VR, ldvr);
}

void OpenBlasLapackBackend::dgeev(Layout layout, Job jobvl, Job jobvr,
                                  lapack_int n, double *A, lapack_int lda,
                                  double *wr, double *wi, double *VL,
                                  lapack_int ldvl, double *VR, lapack_int ldvr,
                                  lapack_int *info) {
  *info = clap_LAPACKE_dgeev(to_lapack_layout(layout), to_lapack_job(jobvl),
                             to_lapack_job(jobvr), n, A, lda, wr, wi, VL, ldvl,
                             VR, ldvr);
}

void OpenBlasLapackBackend::cgeev(Layout layout, Job jobvl, Job jobvr,
                                  lapack_int n, lapack_complex_float *A,
                                  lapack_int lda, lapack_complex_float *w,
                                  lapack_complex_float *VL, lapack_int ldvl,
                                  lapack_complex_float *VR, lapack_int ldvr,
                                  lapack_int *info) {
  *info = clap_LAPACKE_cgeev(to_lapack_layout(layout), to_lapack_job(jobvl),
                             to_lapack_job(jobvr), n, A, lda, w, VL, ldvl, VR,
                             ldvr);
}

void OpenBlasLapackBackend::zgeev(Layout layout, Job jobvl, Job jobvr,
                                  lapack_int n, lapack_complex_double *A,
                                  lapack_int lda, lapack_complex_double *w,
                                  lapack_complex_double *VL, lapack_int ldvl,
                                  lapack_complex_double *VR, lapack_int ldvr,
                                  lapack_int *info) {
  *info = clap_LAPACKE_zgeev(to_lapack_layout(layout), to_lapack_job(jobvl),
                             to_lapack_job(jobvr), n, A, lda, w, VL, ldvl, VR,
                             ldvr);
}

void OpenBlasLapackBackend::sgesvd(Layout layout, Job jobu, Job jobvt,
                                   lapack_int m, lapack_int n, float *A,
                                   lapack_int lda, float *s, float *U,
                                   lapack_int ldu, float *VT, lapack_int ldvt,
                                   float *superb, lapack_int *info) {
  *info = clap_LAPACKE_sgesvd(to_lapack_layout(layout), to_lapack_job(jobu),
                              to_lapack_job(jobvt), m, n, A, lda, s, U, ldu, VT,
                              ldvt, superb);
}

void OpenBlasLapackBackend::dgesvd(Layout layout, Job jobu, Job jobvt,
                                   lapack_int m, lapack_int n, double *A,
                                   lapack_int lda, double *s, double *U,
                                   lapack_int ldu, double *VT, lapack_int ldvt,
                                   double *superb, lapack_int *info) {
  *info = clap_LAPACKE_dgesvd(to_lapack_layout(layout), to_lapack_job(jobu),
                              to_lapack_job(jobvt), m, n, A, lda, s, U, ldu, VT,
                              ldvt, superb);
}

void OpenBlasLapackBackend::cgesvd(Layout layout, Job jobu, Job jobvt,
                                   lapack_int m, lapack_int n,
                                   lapack_complex_float *A, lapack_int lda,
                                   float *s, lapack_complex_float *U,
                                   lapack_int ldu, lapack_complex_float *VT,
                                   lapack_int ldvt, float *superb,
                                   lapack_int *info) {
  *info = clap_LAPACKE_cgesvd(to_lapack_layout(layout), to_lapack_job(jobu),
                              to_lapack_job(jobvt), m, n, A, lda, s, U, ldu, VT,
                              ldvt, superb);
}

void OpenBlasLapackBackend::zgesvd(Layout layout, Job jobu, Job jobvt,
                                   lapack_int m, lapack_int n,
                                   lapack_complex_double *A, lapack_int lda,
                                   double *s, lapack_complex_double *U,
                                   lapack_int ldu, lapack_complex_double *VT,
                                   lapack_int ldvt, double *superb,
                                   lapack_int *info) {
  *info = clap_LAPACKE_zgesvd(to_lapack_layout(layout), to_lapack_job(jobu),
                              to_lapack_job(jobvt), m, n, A, lda, s, U, ldu, VT,
                              ldvt, superb);
}

void OpenBlasLapackBackend::strtrs(Layout layout, Uplo uplo, Transpose trans,
                                   Diag diag, lapack_int n, lapack_int nrhs,
                                   const float *A, lapack_int lda, float *B,
                                   lapack_int ldb, lapack_int *info) {
  *info = clap_LAPACKE_strtrs(to_lapack_layout(layout), to_lapack_uplo(uplo),
                              to_lapack_trans(trans), to_lapack_diag(diag), n,
                              nrhs, A, lda, B, ldb);
}

void OpenBlasLapackBackend::dtrtrs(Layout layout, Uplo uplo, Transpose trans,
                                   Diag diag, lapack_int n, lapack_int nrhs,
                                   const double *A, lapack_int lda, double *B,
                                   lapack_int ldb, lapack_int *info) {
  *info = clap_LAPACKE_dtrtrs(to_lapack_layout(layout), to_lapack_uplo(uplo),
                              to_lapack_trans(trans), to_lapack_diag(diag), n,
                              nrhs, A, lda, B, ldb);
}

void OpenBlasLapackBackend::ctrtrs(Layout layout, Uplo uplo, Transpose trans,
                                   Diag diag, lapack_int n, lapack_int nrhs,
                                   const lapack_complex_float *A,
                                   lapack_int lda, lapack_complex_float *B,
                                   lapack_int ldb, lapack_int *info) {
  *info = clap_LAPACKE_ctrtrs(to_lapack_layout(layout), to_lapack_uplo(uplo),
                              to_lapack_trans(trans), to_lapack_diag(diag), n,
                              nrhs, A, lda, B, ldb);
}

void OpenBlasLapackBackend::ztrtrs(Layout layout, Uplo uplo, Transpose trans,
                                   Diag diag, lapack_int n, lapack_int nrhs,
                                   const lapack_complex_double *A,
                                   lapack_int lda, lapack_complex_double *B,
                                   lapack_int ldb, lapack_int *info) {
  *info = clap_LAPACKE_ztrtrs(to_lapack_layout(layout), to_lapack_uplo(uplo),
                              to_lapack_trans(trans), to_lapack_diag(diag), n,
                              nrhs, A, lda, B, ldb);
}

void OpenBlasLapackBackend::sormqr(Layout layout, Side side, Transpose trans,
                                   lapack_int m, lapack_int n, lapack_int k,
                                   const float *a, lapack_int lda,
                                   const float *tau, float *c, lapack_int ldc,
                                   int *info) {
  *info =
      clap_LAPACKE_sormqr(to_lapack_layout(layout), to_lapack_side(side),
                          to_lapack_trans(trans), m, n, k, a, lda, tau, c, ldc);
}
void OpenBlasLapackBackend::dormqr(Layout layout, Side side, Transpose trans,
                                   lapack_int m, lapack_int n, lapack_int k,
                                   const double *a, lapack_int lda,
                                   const double *tau, double *c, lapack_int ldc,
                                   int *info) {
  *info =
      clap_LAPACKE_dormqr(to_lapack_layout(layout), to_lapack_side(side),
                          to_lapack_trans(trans), m, n, k, a, lda, tau, c, ldc);
}
void OpenBlasLapackBackend::cunmqr(Layout layout, Side side, Transpose trans,
                                   lapack_int m, lapack_int n, lapack_int k,
                                   const lapack_complex_float *a,
                                   lapack_int lda,
                                   const lapack_complex_float *tau,
                                   lapack_complex_float *c, lapack_int ldc,
                                   int *info) {
  *info =
      clap_LAPACKE_cunmqr(to_lapack_layout(layout), to_lapack_side(side),
                          to_lapack_trans(trans), m, n, k, a, lda, tau, c, ldc);
}
void OpenBlasLapackBackend::zunmqr(Layout layout, Side side, Transpose trans,
                                   lapack_int m, lapack_int n, lapack_int k,
                                   const lapack_complex_double *a,
                                   lapack_int lda,
                                   const lapack_complex_double *tau,
                                   lapack_complex_double *c, lapack_int ldc,
                                   int *info) {
  *info =
      clap_LAPACKE_zunmqr(to_lapack_layout(layout), to_lapack_side(side),
                          to_lapack_trans(trans), m, n, k, a, lda, tau, c, ldc);
}
} // namespace clap
