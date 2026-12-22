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

#include "clap/dnn_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace clap {
namespace dnn_contract {

[[noreturn]] inline void unsupported(const std::string &backend,
                                     const std::string &what) {
  throw DnnUnsupportedError("CLAP_DNN " + backend + ": " + what);
}

inline void requireBackend(const ExecutionContext &ctx,
                           ExecutionBackend expected, const char *backend_name,
                           const char *operation) {
  if (ctx.backend != expected) {
    throw std::runtime_error(
        std::string("CLAP_DNN ") + backend_name + " " + operation +
        ": ExecutionContext targets " + executionBackendName(ctx.backend) +
        " but this backend executes on " + executionBackendName(expected));
  }
}

inline bool traceEnabled() {
  static const bool enabled = std::getenv("CLAP_DNN_VERBOSE") != nullptr;
  return enabled;
}

inline void trace(const char *backend, const char *operation,
                  const char *vendor_call) {
  if (traceEnabled())
    std::cout << "[CLAP_DNN][" << backend << "] " << operation << " -> "
              << vendor_call << "\n";
}

inline void requireSameShape(const TensorDesc &a, const TensorDesc &b,
                             const char *where) {
  if (a.dims != b.dims)
    throw std::runtime_error(std::string(where) +
                             ": tensor shapes do not match");
}

inline void requireSameType(const TensorDesc &a, const TensorDesc &b,
                            const char *where) {
  if (a.type != b.type)
    throw std::runtime_error(
        std::string(where) + ": tensor datatypes do not match (" +
        dataTypeName(a.type) + " vs " + dataTypeName(b.type) + ")");
}

struct ScalarValue {
  unsigned char bytes[4] = {};
  const void *data() const noexcept { return bytes; }
};

inline ScalarValue scalarValue(float value, DataType type) {
  ScalarValue out;
  std::uint32_t u;
  std::memcpy(&u, &value, sizeof(u));
  if (type == DataType::Float32) {
    std::memcpy(out.bytes, &value, sizeof(value));
    return out;
  }
  std::uint16_t h;
  if (type == DataType::BFloat16) {
    if ((u & 0x7fffffffu) > 0x7f800000u)
      h = static_cast<std::uint16_t>((u >> 16) | 0x40u);
    else
      h = static_cast<std::uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
  } else {
    const std::uint32_t sign = (u >> 16) & 0x8000u;
    std::uint32_t mag = u & 0x7fffffffu;
    if (mag > 0x7f800000u) {
      h = static_cast<std::uint16_t>(sign | 0x7e00u);
    } else if (mag >= 0x477ff000u) {
      h = static_cast<std::uint16_t>(sign | 0x7c00u);
    } else if (mag < 0x38800000u) {
      float v;
      std::memcpy(&v, &mag, sizeof(v));
      h = static_cast<std::uint16_t>(
          sign | static_cast<std::uint32_t>(std::nearbyint(v * 16777216.0f)));
    } else {
      mag += 0xfffu + ((mag >> 13) & 1u);
      h = static_cast<std::uint16_t>(sign | ((mag - 0x38000000u) >> 13));
    }
  }
  std::memcpy(out.bytes, &h, sizeof(h));
  return out;
}

inline TensorDesc biasBroadcastDesc(const TensorDesc &x, const TensorDesc &bias,
                                    const char *where) {
  if (x.rank() < 2)
    throw std::runtime_error(std::string(where) +
                             ": x must have rank >= 2 with channels on axis 1");
  const std::int64_t channels = x.dims[1];
  if (bias.rank() == 1) {
    if (bias.dims[0] != channels)
      throw std::runtime_error(
          std::string(where) + ": bias length " + std::to_string(bias.dims[0]) +
          " does not match the channel count " + std::to_string(channels));
    const std::int64_t stride = bias.effectiveStrides()[0];
    std::vector<std::int64_t> dims(x.rank(), 1), strides(x.rank(), 1);
    dims[1] = channels;
    strides[1] = stride;
    strides[0] = channels * stride;
    return TensorDesc(bias.type, dims, strides);
  }
  if (bias.rank() != x.rank())
    throw std::runtime_error(
        std::string(where) +
        ": bias must be [C] or [1, C, 1, ...] with the rank of x");
  for (std::size_t i = 0; i < bias.rank(); ++i) {
    if (bias.dims[i] != (i == 1 ? channels : 1))
      throw std::runtime_error(
          std::string(where) +
          ": bias must be [C] or [1, C, 1, ...] with the rank of x");
  }
  return bias;
}

inline TensorDesc validateBiasAdd(const TensorDesc &x, const TensorDesc &bias,
                                  const TensorDesc &y, const char *where) {
  requireSameShape(x, y, where);
  requireSameType(x, y, where);
  requireSameType(x, bias, where);
  return biasBroadcastDesc(x, bias, where);
}

inline void validateScaledAdd(const TensorDesc &a, const TensorDesc &b,
                              const TensorDesc &y, const char *where) {
  requireSameShape(a, b, where);
  requireSameShape(a, y, where);
  requireSameType(a, b, where);
  requireSameType(a, y, where);
}

struct LayoutTransformViews {
  TensorDesc x;
  TensorDesc y;
};

inline std::string shapeText(const std::vector<std::int64_t> &dims) {
  std::string out = "[";
  for (std::size_t i = 0; i < dims.size(); ++i)
    out += (i ? ", " : "") + std::to_string(dims[i]);
  return out + "]";
}

inline TensorDesc layoutLogicalView(const TensorDesc &d, bool nhwc,
                                    const char *where) {
  if (d.rank() != 4)
    throw std::runtime_error(
        std::string(where) +
        ": layout transforms support 4D tensors only (got rank " +
        std::to_string(d.rank()) + ")");
  d.elements();
  const std::vector<std::int64_t> s = d.effectiveStrides();
  if (!nhwc)
    return TensorDesc(d.type, d.dims, s);
  return TensorDesc(
      d.type,
      std::vector<std::int64_t>{d.dims[0], d.dims[3], d.dims[1], d.dims[2]},
      std::vector<std::int64_t>{s[0], s[3], s[1], s[2]});
}

inline void requireNonOverlapping(const TensorDesc &d, const char *where) {
  const std::vector<std::int64_t> s = d.effectiveStrides();
  std::vector<std::pair<std::int64_t, std::int64_t>> axes;
  for (std::size_t i = 0; i < d.rank(); ++i) {
    if (d.dims[i] > 1)
      axes.emplace_back(s[i], d.dims[i]);
  }
  std::sort(axes.begin(), axes.end());
  std::int64_t need = 1;
  for (const auto &a : axes) {
    if (a.first < need)
      throw std::runtime_error(std::string(where) +
                               ": output strides overlap, so the destination "
                               "cannot hold every element");
    need = a.first * a.second;
  }
}

inline LayoutTransformViews
validateLayoutTransform(const TensorDesc &x, bool x_nhwc, const TensorDesc &y,
                        bool y_nhwc, const char *where) {
  requireSameType(x, y, where);
  LayoutTransformViews v{layoutLogicalView(x, x_nhwc, where),
                         layoutLogicalView(y, y_nhwc, where)};
  if (v.x.dims != v.y.dims)
    throw std::runtime_error(
        std::string(where) + ": logical NCHW shapes do not match (x " +
        shapeText(v.x.dims) + ", y " + shapeText(v.y.dims) + ")");
  requireNonOverlapping(v.y, where);
  return v;
}

inline LayoutTransformViews validateTensorLayoutTransform(const TensorDesc &x,
                                                          const TensorDesc &y,
                                                          const char *where) {
  return validateLayoutTransform(x, x.layout == TensorLayout::NHWC, y,
                                 y.layout == TensorLayout::NHWC, where);
}

inline LayoutTransformViews validateNchwToNhwc(const TensorDesc &x,
                                               const TensorDesc &y,
                                               const char *where) {
  if (x.layout == TensorLayout::NHWC)
    throw std::runtime_error(std::string(where) +
                             ": x is tagged TensorLayout::NHWC but nchwToNhwc "
                             "expects [N, C, H, W] input");
  return validateLayoutTransform(x, false, y, true, where);
}

inline LayoutTransformViews validateNhwcToNchw(const TensorDesc &x,
                                               const TensorDesc &y,
                                               const char *where) {
  if (y.layout == TensorLayout::NHWC)
    throw std::runtime_error(std::string(where) +
                             ": y is tagged TensorLayout::NHWC but nhwcToNchw "
                             "produces [N, C, H, W] output");
  return validateLayoutTransform(x, true, y, false, where);
}

inline void requireDistinctBuffers(const void *x, const void *y,
                                   const LayoutTransformViews &v,
                                   const char *where) {
  if (x == y && v.x.effectiveStrides() != v.y.effectiveStrides())
    throw std::runtime_error(
        std::string(where) +
        ": x and y must not share a buffer when their layouts differ");
}

struct ConvolutionGroups {
  std::int64_t groups = 1;
  std::int64_t in_per_group = 0;
  std::int64_t out_per_group = 0;
};

inline ConvolutionGroups validateConvolutionGroups(const TensorDesc &x,
                                                   const TensorDesc &w,
                                                   const TensorDesc &y,
                                                   const ConvolutionDesc &c,
                                                   const char *where) {
  if (c.groups < 1)
    throw std::runtime_error(std::string(where) +
                             ": convolution groups must be at least 1");
  ConvolutionGroups g;
  g.groups = c.groups;
  if (c.groups == 1)
    return g;
  if (x.rank() != 4 || w.rank() != 4 || y.rank() != 4)
    throw std::runtime_error(
        std::string(where) +
        ": grouped convolution expects 4D NCHW x and y and KCRS weights");
  if (x.type != w.type || x.type != y.type)
    throw std::runtime_error(
        std::string(where) +
        ": grouped convolution expects x, w and y of the same datatype");
  if (x.dims[0] != y.dims[0])
    throw std::runtime_error(std::string(where) +
                             ": x and y batch sizes differ");
  if (x.dims[1] % c.groups != 0)
    throw std::runtime_error(
        std::string(where) + ": input channels " + std::to_string(x.dims[1]) +
        " are not divisible by groups " + std::to_string(c.groups));
  if (y.dims[1] % c.groups != 0)
    throw std::runtime_error(
        std::string(where) + ": output channels " + std::to_string(y.dims[1]) +
        " are not divisible by groups " + std::to_string(c.groups));
  g.in_per_group = x.dims[1] / c.groups;
  g.out_per_group = y.dims[1] / c.groups;
  if (w.dims[0] != y.dims[1] || w.dims[1] != g.in_per_group)
    throw std::runtime_error(
        std::string(where) +
        ": grouped weights must be [K, C / groups, R, S] = [" +
        std::to_string(y.dims[1]) + ", " + std::to_string(g.in_per_group) +
        ", R, S]");
  return g;
}

inline void requireUngroupedConvolution(const ConvolutionDesc &c,
                                        const char *where) {
  if (c.groups < 1)
    throw std::runtime_error(std::string(where) +
                             ": convolution groups must be at least 1");
  if (c.groups != 1)
    throw DnnUnsupportedError(std::string(where) +
                              ": grouped convolution is supported for forward, "
                              "backward data and backward weights only");
}

inline void squeezeUnitDims(const TensorDesc &d,
                            std::vector<std::int64_t> &dims,
                            std::vector<std::int64_t> &strides) {
  const auto s = d.effectiveStrides();
  dims.clear();
  strides.clear();
  for (std::size_t i = 0; i < d.dims.size(); ++i) {
    if (d.dims[i] == 1)
      continue;
    dims.push_back(d.dims[i]);
    strides.push_back(s[i]);
  }
}

inline bool collapseRange(const TensorDesc &d, std::size_t first,
                          std::size_t last, std::int64_t &extent,
                          std::int64_t &stride) {
  const auto s = d.effectiveStrides();
  extent = 1;
  stride = 1;
  bool have_inner = false;
  std::int64_t expected = 0;

  for (std::size_t i = last; i-- > first;) {
    if (d.dims[i] == 1)
      continue;
    if (!have_inner) {
      stride = s[i];
      expected = s[i] * d.dims[i];
      have_inner = true;
    } else {
      if (s[i] != expected)
        return false;
      expected = s[i] * d.dims[i];
    }
    extent *= d.dims[i];
  }
  if (!have_inner)
    stride = 1;
  return true;
}

struct AxisView {
  std::int64_t outer = 1;
  std::int64_t axis = 1;
  std::int64_t inner = 1;
  std::int64_t outer_stride = 1;
  std::int64_t axis_stride = 1;
  std::int64_t inner_stride = 1;
};

inline bool makeAxisView(const TensorDesc &d, int axis, AxisView &view) {
  const auto s = d.effectiveStrides();
  const std::size_t a = static_cast<std::size_t>(axis);

  if (!collapseRange(d, 0, a, view.outer, view.outer_stride))
    return false;
  if (!collapseRange(d, a + 1, d.dims.size(), view.inner, view.inner_stride))
    return false;

  view.axis = d.dims[a];
  view.axis_stride = s[a];

  if (view.inner == 1)
    view.inner_stride = 1;
  if (view.outer == 1)
    view.outer_stride = view.axis * view.axis_stride;
  return true;
}

struct RowsView {
  std::int64_t rows = 1;
  std::int64_t inner = 1;
  std::int64_t row_stride = 1;
};

inline bool makeRowsView(const TensorDesc &d, RowsView &view) {
  if (d.dims.empty())
    return false;
  const auto s = d.effectiveStrides();
  view.inner = d.dims.back();
  if (view.inner != 1 && s.back() != 1)
    return false;
  if (!collapseRange(d, 0, d.dims.size() - 1, view.rows, view.row_stride))
    return false;
  if (view.rows == 1)
    view.row_stride = view.inner;
  return view.rows == 1 || view.row_stride >= view.inner;
}

inline int normalizeLastAxis(const TensorDesc &d, int axis, const char *where) {
  const int a = d.normalizeAxis(axis, where);
  if (a != static_cast<int>(d.dims.size()) - 1)
    throw DnnUnsupportedError(
        std::string(where) +
        ": only normalization over the last dimension is supported");
  return a;
}

struct AttentionShape {
  std::int64_t batch = 0;
  std::int64_t q_heads = 0;
  std::int64_t kv_heads = 0;
  std::int64_t q_len = 0;
  std::int64_t kv_len = 0;
  std::int64_t head_dim = 0;
  std::int64_t value_dim = 0;
  double scale = 1.0;
  bool has_mask = false;

  std::int64_t groupSize() const { return q_heads / kv_heads; }
};

inline AttentionShape
validateAttention(const AttentionDesc &a, const TensorDesc &q,
                  const TensorDesc &k, const TensorDesc &v,
                  const TensorDesc *mask, const TensorDesc &o) {
  const char *where = "scaledDotProductAttentionForward";

  if (q.rank() != 4 || k.rank() != 4 || v.rank() != 4 || o.rank() != 4)
    throw std::runtime_error(
        std::string(where) +
        ": Q, K, V and O must be rank-4 [B, H, S, D] tensors");

  AttentionShape shape;
  shape.batch = q.dims[0];
  shape.q_heads = q.dims[1];
  shape.q_len = q.dims[2];
  shape.head_dim = q.dims[3];
  shape.kv_heads = k.dims[1];
  shape.kv_len = k.dims[2];
  shape.value_dim = v.dims[3];

  if (k.dims[0] != shape.batch || v.dims[0] != shape.batch ||
      o.dims[0] != shape.batch)
    throw std::runtime_error(std::string(where) +
                             ": batch dimensions do not match");
  if (k.dims[3] != shape.head_dim)
    throw std::runtime_error(std::string(where) +
                             ": Q and K head dimensions do not match");
  if (v.dims[1] != shape.kv_heads || v.dims[2] != shape.kv_len)
    throw std::runtime_error(std::string(where) +
                             ": K and V must share [B, Hkv, Skv]");
  if (o.dims[1] != shape.q_heads || o.dims[2] != shape.q_len ||
      o.dims[3] != shape.value_dim)
    throw std::runtime_error(std::string(where) +
                             ": O must be [B, Hq, Sq, Dv]");
  if (shape.kv_heads <= 0 || shape.q_heads % shape.kv_heads != 0)
    throw std::runtime_error(
        std::string(where) +
        ": query heads must be a multiple of key/value heads");
  if (a.num_query_heads != 0 && a.num_query_heads != shape.q_heads)
    throw std::runtime_error(
        std::string(where) +
        ": AttentionDesc::num_query_heads does not match Q");
  if (a.num_kv_heads != 0 && a.num_kv_heads != shape.kv_heads)
    throw std::runtime_error(
        std::string(where) +
        ": AttentionDesc::num_kv_heads does not match K/V");
  if (q.type != k.type || q.type != v.type || q.type != o.type)
    throw std::runtime_error(std::string(where) +
                             ": Q, K, V and O must share one datatype");
  if (a.dropout < 0.0f || a.dropout >= 1.0f)
    throw std::runtime_error(std::string(where) +
                             ": dropout probability must be in [0, 1)");

  if (mask) {
    if (mask->rank() != 4)
      throw std::runtime_error(
          std::string(where) +
          ": mask must be rank-4 and broadcastable to [B, Hq, Sq, Skv]");
    const std::int64_t full[4] = {shape.batch, shape.q_heads, shape.q_len,
                                  shape.kv_len};
    for (int i = 0; i < 4; ++i) {
      if (mask->dims[i] != 1 && mask->dims[i] != full[i])
        throw std::runtime_error(
            std::string(where) +
            ": mask is not broadcastable to [B, Hq, Sq, Skv]");
    }
    shape.has_mask = true;
  }

  shape.scale = a.scale != 0.0
                    ? a.scale
                    : 1.0 / std::sqrt(static_cast<double>(shape.head_dim));
  return shape;
}

constexpr std::size_t kReductionStagedMinElements = std::size_t(1) << 20;
constexpr std::size_t kReductionStageMinOutputs = std::size_t(1) << 17;

inline std::vector<TensorDesc> reductionStages(const TensorDesc &x,
                                               const TensorDesc &y) {
  std::vector<TensorDesc> stages;
  std::vector<std::size_t> axes;
  if (x.rank() == y.rank() && x.elements() >= kReductionStagedMinElements) {
    for (std::size_t i = 0; i < x.rank(); ++i)
      if (y.dims[i] == 1 && x.dims[i] > 1)
        axes.push_back(i);
  }
  const auto s = x.effectiveStrides();
  std::stable_sort(axes.begin(), axes.end(),
                   [&](std::size_t a, std::size_t b) { return s[a] < s[b]; });

  std::vector<std::int64_t> dims = x.dims;
  const std::size_t outputs = y.elements();
  while (axes.size() > 1 && outputs < kReductionStageMinOutputs) {
    std::size_t kept = 1;
    for (std::size_t k = 1; k < axes.size(); ++k)
      kept *= static_cast<std::size_t>(dims[axes[k]]);
    std::size_t take = 1;
    while (take + 1 < axes.size() &&
           outputs * (kept / static_cast<std::size_t>(dims[axes[take]])) >=
               kReductionStageMinOutputs) {
      kept /= static_cast<std::size_t>(dims[axes[take]]);
      ++take;
    }
    for (std::size_t k = 0; k < take; ++k)
      dims[axes[k]] = 1;
    axes.erase(axes.begin(), axes.begin() + static_cast<std::ptrdiff_t>(take));
    std::sort(axes.begin(), axes.end(),
              [](std::size_t a, std::size_t b) { return a > b; });
    stages.emplace_back(y.type, dims);
  }
  stages.push_back(y);
  return stages;
}

inline TensorDesc batchSlice(const TensorDesc &d, std::int64_t count) {
  TensorDesc s(d.type, d.dims, d.effectiveStrides());
  s.dims[0] = count;
  return s;
}

} // namespace dnn_contract
} // namespace clap
