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

#include "clap/blas_factory.hpp"
#include <cstddef>

namespace clap::detail {

struct DeviceRuntime {
  explicit DeviceRuntime(BackendType backend);
  ~DeviceRuntime();
  DeviceRuntime(const DeviceRuntime &) = delete;
  DeviceRuntime &operator=(const DeviceRuntime &) = delete;

  BackendType backend;
  int (*allocate)(void **, std::size_t) = nullptr;
  int (*release)(void *) = nullptr;
  int (*create_stream)(void **) = nullptr;
  int (*destroy_stream)(void *) = nullptr;
  int (*synchronize_stream)(void *) = nullptr;
  int (*memset_async)(void *, int, std::size_t, void *) = nullptr;
  int (*cuda_copy_async)(void *, const void *, std::size_t, cudaMemcpyKind,
                         void *) = nullptr;
  int (*hip_copy_async)(void *, const void *, std::size_t, hipMemcpyKind,
                        void *) = nullptr;

private:
  void *library_ = nullptr;
};

const DeviceRuntime &device_runtime(BackendType backend);
void clear_device_info(BackendType backend, int *info, void *stream);

} // namespace clap::detail
