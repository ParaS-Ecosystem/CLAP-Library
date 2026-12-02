#include "clap/lapack/device/device.hpp"
#include "clap/lapack_factory.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace clap;
using T = std::complex<double>;
using real_t = double;

namespace {

std::size_t matrix_elements(int leading_dimension, int columns) {
  const auto rows = static_cast<std::size_t>(leading_dimension);
  const auto cols = static_cast<std::size_t>(columns);
  if (cols > std::numeric_limits<std::size_t>::max() / sizeof(T) / rows)
    throw std::invalid_argument("Matrix allocation size is too large");
  return rows * cols;
}

double scaled_residual(const std::vector<T> &A, const std::vector<T> &B,
                       const std::vector<T> &X, int n, int nrhs, int lda,
                       int ldb, Transpose trans) {
  using Accumulator = std::complex<double>;
  auto matrix_entry = [&](int row, int column) {
    const std::size_t index =
        trans == Transpose::NoTrans
            ? row + static_cast<std::size_t>(column) * lda
            : column + static_cast<std::size_t>(row) * lda;
    Accumulator entry = static_cast<Accumulator>(A[index]);
    if (trans == Transpose::ConjTrans)
      entry = std::conj(entry);
    return entry;
  };

  double normA = 0.0;
  for (int row = 0; row < n; ++row) {
    double row_sum = 0.0;
    for (int column = 0; column < n; ++column)
      row_sum += std::abs(matrix_entry(row, column));
    normA = std::max(normA, row_sum);
  }

  double result = 0.0;
  for (int rhs = 0; rhs < nrhs; ++rhs) {
    double error = 0.0, normB = 0.0, normX = 0.0;
    for (int row = 0; row < n; ++row) {
      Accumulator product = 0.0;
      for (int column = 0; column < n; ++column) {
        const auto index = column + static_cast<std::size_t>(rhs) * ldb;
        product +=
            matrix_entry(row, column) * static_cast<Accumulator>(X[index]);
      }
      const auto index = row + static_cast<std::size_t>(rhs) * ldb;
      const double difference =
          std::abs(product - static_cast<Accumulator>(B[index]));
      if (!std::isfinite(difference) || !std::isfinite(std::abs(X[index])))
        throw std::runtime_error("Non-finite solution or residual");
      error = std::max(error, difference);
      normB = std::max(normB, static_cast<double>(std::abs(B[index])));
      normX = std::max(normX, static_cast<double>(std::abs(X[index])));
    }
    result = std::max(result, error / std::max(1.0, normA * normX + normB));
    for (int row = n; row < ldb; ++row) {
      const auto index = row + static_cast<std::size_t>(rhs) * ldb;
      if (X[index] != B[index])
        throw std::runtime_error("Modified RHS padding");
    }
  }
  return result;
}

} // namespace

int main(int argc, char **argv) {
  try {
    int n, nrhs = 1;
    std::printf("Enter matrix size n: ");
    if (std::scanf("%d", &n) != 1 || n <= 0) {
      std::printf("Invalid n (must be positive).\n");
      return 1;
    }
    std::printf("Enter number of right-hand sides nrhs: ");
    if (std::scanf("%d", &nrhs) != 1 || nrhs <= 0) {
      std::printf("Invalid nrhs (must be positive).\n");
      return 1;
    }

    bool custom_stream = false, padded = false;
    Transpose trans = Transpose::NoTrans;
    for (int i = 1; i < argc; ++i) {
      const std::string argument(argv[i]);
      if (argument == "-stream")
        custom_stream = true;
      if (argument == "-padded")
        padded = true;
      if (argument == "-trans")
        trans = Transpose::Trans;
      if (argument == "-conjtrans")
        trans = Transpose::ConjTrans;
    }

    if (padded && n > std::numeric_limits<int>::max() - 2)
      throw std::invalid_argument("Matrix size is too large");
    const int lda = n + (padded ? 2 : 0);
    const int ldb = lda;
    const std::size_t countA = matrix_elements(lda, n);
    const std::size_t countB = matrix_elements(ldb, nrhs);
    std::printf("n = %d  nrhs = %d\n", n, nrhs);

    std::vector<T> A(countA, T(777));
    std::vector<T> B(countB, T(777));
    std::vector<int> ipiv(static_cast<std::size_t>(n));
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        A[i + static_cast<std::size_t>(j) * lda] =
            (i == j) ? T(static_cast<real_t>(n + 2.0), 0)
                     : T(static_cast<real_t>(0.01 * ((i + 3LL * j) % 11 - 5)),
                         static_cast<real_t>(0.01 * ((2LL * i + j) % 9 - 4)));
    for (int rhs = 0; rhs < nrhs; ++rhs)
      for (int i = 0; i < n; ++i) {
        const std::size_t index = i + static_cast<std::size_t>(rhs) * n;
        B[i + static_cast<std::size_t>(rhs) * ldb] =
            T(static_cast<real_t>(1 + index % 7),
              static_cast<real_t>(static_cast<int>(index % 3) - 1));
      }

    auto backend = LapackFactory::create(BackendType::CPU);
    DeviceContext device(*backend, custom_stream);

    T *dA = static_cast<T *>(device.allocate(countA * sizeof(T)));
    T *dB = static_cast<T *>(device.allocate(countB * sizeof(T)));
    int *d_ipiv =
        static_cast<int *>(device.allocate(ipiv.size() * sizeof(int)));
    int *d_info = static_cast<int *>(device.allocate(sizeof(int)));
    device.upload(dA, A.data(), countA * sizeof(T));
    device.upload(dB, B.data(), countB * sizeof(T));
    device.synchronize();
    int info = -1;

    backend->getrf_device(Layout::ColMajor, n, n, dA, lda, d_ipiv, d_info,
                          device.stream());
    device.synchronize();
    device.download(&info, d_info, sizeof(int));
    if (info != 0) {
      std::printf("getrf_device setup failed: info = %d\n", info);
      return 1;
    }

    const auto start = std::chrono::steady_clock::now();
    backend->getrs_device(Layout::ColMajor, trans, n, nrhs, dA, lda, d_ipiv, dB,
                          ldb, d_info, device.stream());
    device.synchronize();
    const auto end = std::chrono::steady_clock::now();

    device.download(&info, d_info, sizeof(int));
    if (info != 0) {
      std::printf("getrs_device failed: info = %d\n", info);
      return 1;
    }
    std::vector<T> X(countB);
    device.download(X.data(), dB, countB * sizeof(T));
    device.download(ipiv.data(), d_ipiv, ipiv.size() * sizeof(int));
    const double error = scaled_residual(A, B, X, n, nrhs, lda, ldb, trans);
    if (error > 100.0 * n * std::numeric_limits<real_t>::epsilon())
      throw std::runtime_error("Numerical validation failed");

    std::printf("info = %d (0 = success)\n", info);
    std::printf("  B[0] = (%.12g, %.12g)\n", static_cast<double>(X[0].real()),
                static_cast<double>(X[0].imag()));
    const double elapsed = std::chrono::duration<double>(end - start).count();
    std::printf("Time = %.6f seconds\n", elapsed);
    std::printf("Scaled residual = %.6g (PASS)\n", error);

    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "getrs_device_z: %s\n", error.what());
    return 1;
  }
}
