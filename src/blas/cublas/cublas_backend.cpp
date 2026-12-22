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

#include "clap/blas/cublas/cublas_backend.hpp"
#include "clap/dyn_backends.hpp"

namespace clap {

CuBlasBackend::CuBlasBackend() : handle(nullptr), device_handle(nullptr) {
  if (!dyn::loadCudaAndCublas()) {
    throw std::runtime_error("Failed to load CUDA/cuBLAS dynamically.");
  }

  if (clap_cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("Failed to create cuBLAS host handle.");
  }

  if (clap_cublasCreate(&device_handle) != CUBLAS_STATUS_SUCCESS) {
    clap_cublasDestroy(handle);
    handle = nullptr;
    throw std::runtime_error("Failed to create cuBLAS device handle.");
  }
}

CuBlasBackend::~CuBlasBackend() {
  if (device_handle != nullptr)
    clap_cublasDestroy(device_handle);

  if (handle != nullptr)
    clap_cublasDestroy(handle);
}

} // namespace clap
