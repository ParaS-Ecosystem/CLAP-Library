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
#include <memory>

namespace clap {

class ILapackBackend;

class DeviceContext {
public:
  explicit DeviceContext(BackendType backend, bool custom_stream = false);
  explicit DeviceContext(const ILapackBackend &backend,
                         bool custom_stream = false);
  ~DeviceContext();

  DeviceContext(const DeviceContext &) = delete;
  DeviceContext &operator=(const DeviceContext &) = delete;

  BackendType backend_type() const noexcept;
  void *stream() const noexcept;

  void *allocate(std::size_t bytes);
  void deallocate(void *pointer);

  void upload(void *device_destination, const void *host_source,
              std::size_t bytes) const;
  void download(void *host_destination, const void *device_source,
                std::size_t bytes) const;
  void synchronize() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace clap
