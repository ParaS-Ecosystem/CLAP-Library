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

namespace clap::dnn_kernels {

inline const char *eltwiseKernelSource() {
  return R"KERNEL(
struct alignas(16) ClapPack {
  unsigned int w[4];
};

struct ClapHalf {
  unsigned short bits;
};

struct ClapBf16 {
  unsigned short bits;
};

__device__ __forceinline__ float clapToFloat(float v) { return v; }

__device__ __forceinline__ float clapToFloat(ClapHalf v) {
  return clapHalfToFloat(v.bits);
}

__device__ __forceinline__ float clapToFloat(ClapBf16 v) {
  return clapBitsToFloat(((unsigned int)v.bits) << 16);
}

__device__ __forceinline__ void clapFromFloat(float f, float &out) { out = f; }

__device__ __forceinline__ void clapFromFloat(float f, ClapHalf &out) {
  out.bits = clapFloatToHalf(f);
}

__device__ __forceinline__ void clapFromFloat(float f, ClapBf16 &out) {
  const unsigned int u = clapFloatToBits(f);
  out.bits = (u & 0x7fffffffu) > 0x7f800000u
                 ? (unsigned short)((u >> 16) | 0x40u)
                 : (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

template <typename T, typename Op>
__device__ __forceinline__ void clapUnary(const T *x, T *y, long long n,
                                          int vec, Op op) {
  const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long stride = (long long)gridDim.x * blockDim.x;
  const int per = 16 / (int)sizeof(T);
  long long done = 0;
  if (vec) {
    const long long packs = n / per;
    const ClapPack *xp = reinterpret_cast<const ClapPack *>(x);
    ClapPack *yp = reinterpret_cast<ClapPack *>(y);
    for (long long p = tid; p < packs; p += stride) {
      const ClapPack a = xp[p];
      ClapPack r;
      const T *av = reinterpret_cast<const T *>(&a);
      T *rv = reinterpret_cast<T *>(&r);
#pragma unroll
      for (int k = 0; k < 16 / (int)sizeof(T); ++k)
        clapFromFloat(op(clapToFloat(av[k])), rv[k]);
      yp[p] = r;
    }
    done = packs * per;
  }
  for (long long i = done + tid; i < n; i += stride)
    clapFromFloat(op(clapToFloat(x[i])), y[i]);
}

template <typename T, typename Op>
__device__ __forceinline__ void clapBinary(const T *x, const T *dy, T *dx,
                                           long long n, int vec, Op op) {
  const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long stride = (long long)gridDim.x * blockDim.x;
  const int per = 16 / (int)sizeof(T);
  long long done = 0;
  if (vec) {
    const long long packs = n / per;
    const ClapPack *xp = reinterpret_cast<const ClapPack *>(x);
    const ClapPack *gp = reinterpret_cast<const ClapPack *>(dy);
    ClapPack *rp = reinterpret_cast<ClapPack *>(dx);
    for (long long p = tid; p < packs; p += stride) {
      const ClapPack a = xp[p];
      const ClapPack g = gp[p];
      ClapPack r;
      const T *av = reinterpret_cast<const T *>(&a);
      const T *gv = reinterpret_cast<const T *>(&g);
      T *rv = reinterpret_cast<T *>(&r);
#pragma unroll
      for (int k = 0; k < 16 / (int)sizeof(T); ++k)
        clapFromFloat(op(clapToFloat(av[k]), clapToFloat(gv[k])), rv[k]);
      rp[p] = r;
    }
    done = packs * per;
  }
  for (long long i = done + tid; i < n; i += stride)
    clapFromFloat(op(clapToFloat(x[i]), clapToFloat(dy[i])), dx[i]);
}

struct ClapSoftplusForward {
  __device__ __forceinline__ float operator()(float x) const {
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
  }
};

struct ClapSoftplusBackward {
  __device__ __forceinline__ float operator()(float x, float dy) const {
    return dy / (1.0f + expf(-x));
  }
};

struct ClapSiluForward {
  __device__ __forceinline__ float operator()(float x) const {
    return x / (1.0f + expf(-x));
  }
};

struct ClapSiluBackward {
  __device__ __forceinline__ float operator()(float x, float dy) const {
    const float s = 1.0f / (1.0f + expf(-x));
    return dy * s * (1.0f + x * (1.0f - s));
  }
};

struct ClapReluBackward {
  __device__ __forceinline__ float operator()(float x, float dy) const {
    return x > 0.0f ? dy : 0.0f;
  }
};

#define CLAP_UNARY_KERNEL(name, T, Op)                                         \
  extern "C" __global__ void name(const T *x, T *y, long long n, int vec) {    \
    clapUnary<T>(x, y, n, vec, Op());                                          \
  }

#define CLAP_BINARY_KERNEL(name, T, Op)                                        \
  extern "C" __global__ void name(const T *x, const T *dy, T *dx,              \
                                  long long n, int vec) {                      \
    clapBinary<T>(x, dy, dx, n, vec, Op());                                    \
  }

CLAP_UNARY_KERNEL(clap_softplus_forward_f32, float, ClapSoftplusForward)
CLAP_UNARY_KERNEL(clap_softplus_forward_f16, ClapHalf, ClapSoftplusForward)
CLAP_UNARY_KERNEL(clap_softplus_forward_bf16, ClapBf16, ClapSoftplusForward)
CLAP_BINARY_KERNEL(clap_softplus_backward_f32, float, ClapSoftplusBackward)
CLAP_BINARY_KERNEL(clap_softplus_backward_f16, ClapHalf, ClapSoftplusBackward)
CLAP_BINARY_KERNEL(clap_softplus_backward_bf16, ClapBf16, ClapSoftplusBackward)
CLAP_UNARY_KERNEL(clap_silu_forward_f32, float, ClapSiluForward)
CLAP_UNARY_KERNEL(clap_silu_forward_f16, ClapHalf, ClapSiluForward)
CLAP_UNARY_KERNEL(clap_silu_forward_bf16, ClapBf16, ClapSiluForward)
CLAP_BINARY_KERNEL(clap_silu_backward_f32, float, ClapSiluBackward)
CLAP_BINARY_KERNEL(clap_silu_backward_f16, ClapHalf, ClapSiluBackward)
CLAP_BINARY_KERNEL(clap_silu_backward_bf16, ClapBf16, ClapSiluBackward)
CLAP_BINARY_KERNEL(clap_relu_backward_f16, ClapHalf, ClapReluBackward)
)KERNEL";
}

} // namespace clap::dnn_kernels
