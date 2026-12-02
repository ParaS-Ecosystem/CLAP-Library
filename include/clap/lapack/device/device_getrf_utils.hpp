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
#include <algorithm>
#include <dlfcn.h>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace clap::device_getrf {

inline void validate(Layout layout, int m, int n, const void *A, int lda,
                     const int *ipiv, const int *info) {
  if (layout != Layout::ColMajor)
    throw std::invalid_argument("device GETRF requires column-major layout");
  if (m < 0 || n < 0)
    throw std::invalid_argument("Negative GETRF dimension");
  if (lda < std::max(1, m))
    throw std::invalid_argument("Invalid GETRF leading dimension");
  if (!info || (m && n && (!A || !ipiv)))
    throw std::invalid_argument("Null GETRF device pointer");
}

inline void check(int status, const char *operation) {
  if (status != 0)
    throw std::runtime_error(std::string(operation) +
                             " status=" + std::to_string(status));
}

template <typename Fn>
Fn symbol(std::initializer_list<const char *> libraries, const char *name) {
  for (const char *library : libraries) {
    void *handle = dlopen(library, RTLD_LAZY | RTLD_LOCAL);
    if (!handle)
      continue;
    auto fn = reinterpret_cast<Fn>(dlsym(handle, name));
    dlclose(handle);
    if (fn)
      return fn;
  }
  throw std::runtime_error(std::string("Missing device GETRF symbol: ") + name);
}

} // namespace clap::device_getrf
