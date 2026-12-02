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

#include "clap/lapack/device/device.hpp"
#include "clap/detail/device_runtime.hpp"
#include "clap/lapack_factory.hpp"
#include <algorithm>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace clap {
namespace {

void check(int status, const char *operation) {
  if (status != 0)
    throw std::runtime_error(std::string(operation) +
                             " failed: status=" + std::to_string(status));
}

template <typename Function>
Function load_symbol(void *library, const std::string &name) {
  auto function = reinterpret_cast<Function>(dlsym(library, name.c_str()));
  if (!function)
    throw std::runtime_error("Missing GPU runtime symbol: " + name);
  return function;
}

void validate_copy(const void *destination, const void *source) {
  if (!destination || !source)
    throw std::invalid_argument("Nonzero device copies require valid pointers");
}

} // namespace

namespace detail {

DeviceRuntime::DeviceRuntime(BackendType selected) : backend(selected) {
  if (backend != BackendType::CUDA && backend != BackendType::AMD)
    throw std::invalid_argument("DeviceContext requires a CUDA or AMD backend");
  const char *cuda_libraries[] = {"libcudart.so", "libcudart.so.13",
                                  "libcudart.so.12", "libcudart.so.11.0",
                                  nullptr};
  const char *hip_libraries[] = {"libamdhip64.so", "libamdhip64.so.7",
                                 "libamdhip64.so.6", nullptr};
  const char **libraries =
      backend == BackendType::CUDA ? cuda_libraries : hip_libraries;
  for (int i = 0; libraries[i]; ++i) {
    library_ = dlopen(libraries[i], RTLD_LAZY | RTLD_LOCAL);
    if (library_)
      break;
  }
  if (!library_)
    throw std::runtime_error("Unable to load the selected GPU runtime");
  try {
    const std::string prefix = backend == BackendType::CUDA ? "cuda" : "hip";
    allocate = load_symbol<decltype(allocate)>(library_, prefix + "Malloc");
    release = load_symbol<decltype(release)>(library_, prefix + "Free");
    create_stream =
        load_symbol<decltype(create_stream)>(library_, prefix + "StreamCreate");
    destroy_stream = load_symbol<decltype(destroy_stream)>(
        library_, prefix + "StreamDestroy");
    synchronize_stream = load_symbol<decltype(synchronize_stream)>(
        library_, prefix + "StreamSynchronize");
    memset_async =
        load_symbol<decltype(memset_async)>(library_, prefix + "MemsetAsync");
    if (backend == BackendType::CUDA)
      cuda_copy_async =
          load_symbol<decltype(cuda_copy_async)>(library_, "cudaMemcpyAsync");
    else
      hip_copy_async =
          load_symbol<decltype(hip_copy_async)>(library_, "hipMemcpyAsync");
  } catch (...) {
    dlclose(library_);
    throw;
  }
}

DeviceRuntime::~DeviceRuntime() { dlclose(library_); }

const DeviceRuntime &device_runtime(BackendType backend) {
  switch (backend) {
  case BackendType::CUDA: {
    static const DeviceRuntime cuda(BackendType::CUDA);
    return cuda;
  }
  case BackendType::AMD: {
    static const DeviceRuntime hip(BackendType::AMD);
    return hip;
  }
  default:
    throw std::invalid_argument("DeviceContext requires a CUDA or AMD backend");
  }
}

void clear_device_info(BackendType backend, int *info, void *stream) {
  check(device_runtime(backend).memset_async(info, 0, sizeof(int), stream),
        "Device memset");
}

} // namespace detail

struct DeviceContext::Impl {
  explicit Impl(BackendType backend, bool custom_stream)
      : runtime(detail::device_runtime(backend)) {
    if (custom_stream)
      check(runtime.create_stream(&stream), "StreamCreate");
  }

  ~Impl() {
    runtime.synchronize_stream(stream);
    for (void *pointer : allocations)
      runtime.release(pointer);
    if (stream)
      runtime.destroy_stream(stream);
  }

  const detail::DeviceRuntime &runtime;
  void *stream = nullptr;
  std::vector<void *> allocations;
};

DeviceContext::DeviceContext(BackendType backend, bool custom_stream)
    : impl_(std::make_unique<Impl>(backend, custom_stream)) {}

DeviceContext::DeviceContext(const ILapackBackend &backend, bool custom_stream)
    : DeviceContext(backend.backend_type(), custom_stream) {}

DeviceContext::~DeviceContext() = default;

BackendType DeviceContext::backend_type() const noexcept {
  return impl_->runtime.backend;
}

void *DeviceContext::stream() const noexcept { return impl_->stream; }

void *DeviceContext::allocate(std::size_t bytes) {
  if (!bytes)
    return nullptr;
  void *pointer = nullptr;
  check(impl_->runtime.allocate(&pointer, bytes), "Device allocation");
  if (!pointer)
    throw std::runtime_error("GPU allocation returned a null pointer");
  try {
    impl_->allocations.push_back(pointer);
  } catch (...) {
    impl_->runtime.release(pointer);
    throw;
  }
  return pointer;
}

void DeviceContext::deallocate(void *pointer) {
  if (!pointer)
    return;
  auto &allocations = impl_->allocations;
  const auto found = std::find(allocations.begin(), allocations.end(), pointer);
  if (found == allocations.end())
    throw std::invalid_argument(
        "Device allocation is not owned by this context");
  synchronize();
  check(impl_->runtime.release(pointer), "Device deallocation");
  allocations.erase(found);
}

void DeviceContext::upload(void *destination, const void *source,
                           std::size_t bytes) const {
  if (!bytes)
    return;
  validate_copy(destination, source);
  const auto &runtime = impl_->runtime;
  if (runtime.backend == BackendType::CUDA)
    check(runtime.cuda_copy_async(destination, source, bytes,
                                  cudaMemcpyHostToDevice, impl_->stream),
          "cudaMemcpyAsync H2D");
  else
    check(runtime.hip_copy_async(destination, source, bytes,
                                 hipMemcpyHostToDevice, impl_->stream),
          "hipMemcpyAsync H2D");
  synchronize();
}

void DeviceContext::download(void *destination, const void *source,
                             std::size_t bytes) const {
  if (!bytes)
    return;
  validate_copy(destination, source);
  const auto &runtime = impl_->runtime;
  if (runtime.backend == BackendType::CUDA)
    check(runtime.cuda_copy_async(destination, source, bytes,
                                  cudaMemcpyDeviceToHost, impl_->stream),
          "cudaMemcpyAsync D2H");
  else
    check(runtime.hip_copy_async(destination, source, bytes,
                                 hipMemcpyDeviceToHost, impl_->stream),
          "hipMemcpyAsync D2H");
  synchronize();
}

void DeviceContext::synchronize() const {
  check(impl_->runtime.synchronize_stream(impl_->stream), "StreamSynchronize");
}

} // namespace clap
