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

} // namespace

int main(int argc, char **argv) {
  try {
    int n;
    std::printf("Enter matrix size n: ");
    if (std::scanf("%d", &n) != 1 || n <= 0) {
      std::printf("Invalid n (must be positive).\n");
      return 1;
    }

    bool custom_stream = false, padded = false;
    for (int i = 1; i < argc; ++i) {
      const std::string argument(argv[i]);
      if (argument == "-stream")
        custom_stream = true;
      if (argument == "-padded")
        padded = true;
    }
    if (padded && n > std::numeric_limits<int>::max() - 2)
      throw std::invalid_argument("Matrix size is too large");
    const int lda = n + (padded ? 2 : 0);
    const std::size_t countA = matrix_elements(lda, n);
    std::printf("n = %d\n", n);

    std::vector<T> A(countA, T(777));
    std::vector<int> ipiv(static_cast<std::size_t>(n));
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        A[i + static_cast<std::size_t>(j) * lda] =
            (i == j) ? T(static_cast<real_t>(n + 2.0), 0)
                     : T(static_cast<real_t>(0.01 * ((i + 3LL * j) % 11 - 5)),
                         static_cast<real_t>(0.01 * ((2LL * i + j) % 9 - 4)));

    auto backend = LapackFactory::create(BackendType::CPU);
    DeviceContext device(*backend, custom_stream);

    T *dA = static_cast<T *>(device.allocate(countA * sizeof(T)));
    int *d_ipiv =
        static_cast<int *>(device.allocate(ipiv.size() * sizeof(int)));
    int *d_info = static_cast<int *>(device.allocate(sizeof(int)));
    device.upload(dA, A.data(), countA * sizeof(T));
    device.synchronize();

    const auto start = std::chrono::steady_clock::now();
    backend->getrf_device(Layout::ColMajor, n, n, dA, lda, d_ipiv, d_info,
                          device.stream());
    device.synchronize();
    const auto end = std::chrono::steady_clock::now();

    int info = -1;
    device.download(&info, d_info, sizeof(int));
    if (info != 0) {
      std::printf("getrf_device failed: info = %d\n", info);
      return 1;
    }
    device.download(A.data(), dA, countA * sizeof(T));
    device.download(ipiv.data(), d_ipiv, ipiv.size() * sizeof(int));

    for (int i = 0; i < n; ++i)
      if (ipiv[i] < i + 1 || ipiv[i] > n)
        throw std::runtime_error("Invalid 1-based pivot index");
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i)
        if (!std::isfinite(std::abs(A[i + static_cast<std::size_t>(j) * lda])))
          throw std::runtime_error("Non-finite LU factor");
      for (int i = n; i < lda; ++i)
        if (A[i + static_cast<std::size_t>(j) * lda] != T(777))
          throw std::runtime_error("Modified matrix padding");
    }

    std::printf("info = %d (0 = success)\n", info);
    std::printf("  A[0] = (%.8g, %.8g)\n", static_cast<double>(A[0].real()),
                static_cast<double>(A[0].imag()));
    const double elapsed = std::chrono::duration<double>(end - start).count();
    std::printf("Time = %.6f seconds\n", elapsed);

    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "getrf_device_z: %s\n", error.what());
    return 1;
  }
}
