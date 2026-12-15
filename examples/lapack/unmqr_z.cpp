#include "clap/lapack_factory.hpp"
#include <chrono>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <vector>
#include <algorithm>

using namespace clap;
using namespace std::chrono;

using T = std::complex<double>;
using real_t = double;

int main() {
  int n;
  std::printf("Enter matrix size n: ");
  if (std::scanf("%d", &n) != 1 || n <= 0) {
    std::printf("Invalid n (must be positive).\n");
    return 1;
  }

  const int m = n;
  const int k = n;
  const int lda = m;
  const int ldc = m;
  const size_t countA = static_cast<size_t>(lda) * k;
  const size_t countC = static_cast<size_t>(ldc) * n;
  std::printf("n = %d\n", n);

  std::vector<T> A(countA);
  std::vector<T> C(countC);
  std::vector<T> tau(static_cast<size_t>(k));

  for (int j = 0; j < k; ++j) {
    for (int i = 0; i < m; ++i) {
      const double re = (i == j) ? static_cast<double>(n) + 2.0
                                 : 0.01 * ((i + 3LL * j) % 11 - 5);
      const double im = 0.02 * ((2LL * i + j) % 7 - 3);
      A[i + static_cast<size_t>(j) * lda] =
          T(static_cast<real_t>(re), static_cast<real_t>(im));
    }
  }

  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < m; ++i) {
      const double re = 0.1 * ((2LL * i + j) % 13 - 6);
      const double im = 0.05 * ((i + 2LL * j) % 9 - 4);
      C[i + static_cast<size_t>(j) * ldc] =
          T(static_cast<real_t>(re), static_cast<real_t>(im));
    }
  }

  auto backend = LapackFactory::create(BackendType::CPU);
  int info = 0;
  backend->zgeqrf(Layout::ColMajor, m, k, A.data(), lda, tau.data(), &info);
  if (info != 0) {
    std::printf("zgeqrf failed: info = %d\n", info);
    return 1;
  }

  info = 0;
  const auto start = high_resolution_clock::now();
  backend->zunmqr(Layout::ColMajor, Side::Left, Transpose::NoTrans, m, n, k,
                  A.data(), lda, tau.data(), C.data(), ldc, &info);
  const auto end = high_resolution_clock::now();

  if (info != 0) {
    std::printf("zunmqr failed: info = %d\n", info);
    return 1;
  }
  std::printf("info = %d (0 = success)\n", info);
  std::printf("  C[0] = %.8g %+.8gi\n", static_cast<double>(C[0].real()),
              static_cast<double>(C[0].imag()));
  const double elapsed = duration<double>(end - start).count();
  std::printf("Time = %.6f seconds\n", elapsed);
  return 0;
}
