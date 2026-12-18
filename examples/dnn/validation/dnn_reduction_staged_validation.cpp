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

#include <dnn.hh>
#include "clap/examples/dnn_example_device.hh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;
int g_skip = 0;

void report(const std::string &name, bool ok, const std::string &detail) {
  std::cout << (ok ? "[PASS] " : "[FAIL] ") << name << "  (" << detail << ")\n";
  (ok ? g_pass : g_fail)++;
}

void skip(const std::string &name, const std::string &why) {
  std::cout << "[SKIP] " << name << "  (" << why << ")\n";
  g_skip++;
}

enum class Red { Sum, Max, Min, Mean, Norm1, Norm2, Amax };

const char *redName(Red r) {
  switch (r) {
  case Red::Sum:
    return "TensorReduceSum";
  case Red::Max:
    return "TensorReduceMax";
  case Red::Min:
    return "TensorReduceMin";
  case Red::Mean:
    return "TensorReduceMean";
  case Red::Norm1:
    return "TensorReduceNorm1";
  case Red::Norm2:
    return "TensorReduceNorm2";
  case Red::Amax:
    return "TensorReduceAmax";
  }
  return "";
}

clap::DnnOperation redOp(Red r) {
  switch (r) {
  case Red::Sum:
    return clap::DnnOperation::TensorReduceSum;
  case Red::Max:
    return clap::DnnOperation::TensorReduceMax;
  case Red::Min:
    return clap::DnnOperation::TensorReduceMin;
  case Red::Mean:
    return clap::DnnOperation::TensorReduceMean;
  case Red::Norm1:
    return clap::DnnOperation::TensorReduceNorm1;
  case Red::Norm2:
    return clap::DnnOperation::TensorReduceNorm2;
  case Red::Amax:
    return clap::DnnOperation::TensorReduceAmax;
  }
  return clap::DnnOperation::TensorReduceSum;
}

void runReduce(clap::IDnnBackend &backend, Red r, const clap::TensorDesc &xd,
               const void *x, const clap::TensorDesc &yd, void *y,
               const clap::ExecutionContext &ctx) {
  switch (r) {
  case Red::Sum:
    backend.tensorReduceSum(xd, x, yd, y, ctx);
    break;
  case Red::Max:
    backend.tensorReduceMax(xd, x, yd, y, ctx);
    break;
  case Red::Min:
    backend.tensorReduceMin(xd, x, yd, y, ctx);
    break;
  case Red::Mean:
    backend.tensorReduceMean(xd, x, yd, y, ctx);
    break;
  case Red::Norm1:
    backend.tensorReduceNorm1(xd, x, yd, y, ctx);
    break;
  case Red::Norm2:
    backend.tensorReduceNorm2(xd, x, yd, y, ctx);
    break;
  case Red::Amax:
    backend.tensorReduceAmax(xd, x, yd, y, ctx);
    break;
  }
}

std::vector<std::int64_t> packedStrides(const std::vector<std::int64_t> &d) {
  std::vector<std::int64_t> s(d.size(), 1);
  for (std::size_t i = d.size(); i-- > 1;)
    s[i - 1] = s[i] * d[i];
  return s;
}

std::vector<std::int64_t> nhwcStrides(const std::vector<std::int64_t> &d) {
  return {d[1] * d[2] * d[3], 1, d[3] * d[1], d[1]};
}

std::vector<float> refReduce(Red r, const std::vector<float> &mem,
                             const std::vector<std::int64_t> &xd,
                             const std::vector<std::int64_t> &xs,
                             const std::vector<std::int64_t> &yd) {
  const std::size_t rank = xd.size();
  std::size_t ny = 1;
  std::size_t nx = 1;
  for (std::size_t k = 0; k < rank; ++k) {
    ny *= static_cast<std::size_t>(yd[k]);
    nx *= static_cast<std::size_t>(xd[k]);
  }
  std::vector<double> acc(ny, 0.0);
  std::vector<std::size_t> cnt(ny, 0);
  std::vector<std::int64_t> idx(rank, 0);
  for (std::size_t n = 0; n < nx; ++n) {
    std::size_t o = 0;
    std::int64_t m = 0;
    for (std::size_t k = 0; k < rank; ++k) {
      o = o * static_cast<std::size_t>(yd[k]) +
          static_cast<std::size_t>(yd[k] == 1 ? 0 : idx[k]);
      m += idx[k] * xs[k];
    }
    const double v = mem[static_cast<std::size_t>(m)];
    switch (r) {
    case Red::Max:
      acc[o] = cnt[o] ? std::max(acc[o], v) : v;
      break;
    case Red::Min:
      acc[o] = cnt[o] ? std::min(acc[o], v) : v;
      break;
    case Red::Sum:
    case Red::Mean:
      acc[o] += v;
      break;
    case Red::Norm1:
      acc[o] += std::fabs(v);
      break;
    case Red::Norm2:
      acc[o] += v * v;
      break;
    case Red::Amax:
      acc[o] = std::max(acc[o], std::fabs(v));
      break;
    }
    cnt[o]++;
    for (std::size_t k = rank; k-- > 0;) {
      if (++idx[k] < xd[k])
        break;
      idx[k] = 0;
    }
  }
  std::vector<float> out(ny);
  for (std::size_t i = 0; i < ny; ++i) {
    double v = acc[i];
    if (r == Red::Mean)
      v /= static_cast<double>(cnt[i]);
    if (r == Red::Norm2)
      v = std::sqrt(v);
    out[i] = static_cast<float>(v);
  }
  return out;
}

bool close(const std::vector<float> &got, const std::vector<float> &ref,
           double tol, std::string &detail) {
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (std::isnan(got[i]) || std::isinf(got[i])) {
      detail = "non-finite at " + std::to_string(i);
      return false;
    }
    const double err = std::fabs(static_cast<double>(got[i]) - ref[i]) /
                       std::max(1.0, std::fabs(static_cast<double>(ref[i])));
    worst = std::max(worst, err);
  }
  detail = "max rel err " + std::to_string(worst);
  return worst <= tol;
}

double tolerance(clap::DataType type) {
  switch (type) {
  case clap::DataType::Float32:
    return 1.0e-4;
  case clap::DataType::Float16:
    return 3.2e-2;
  case clap::DataType::BFloat16:
    return 2.4e-1;
  }
  return 1.0e-4;
}

std::string shapeText(const std::vector<std::int64_t> &d) {
  std::string s = "[";
  for (std::size_t i = 0; i < d.size(); ++i)
    s += (i ? "," : "") + std::to_string(d[i]);
  return s + "]";
}

void checkStaged(clap::IDnnBackend &backend, clap_example::Device &dev, Red r,
                 clap::DataType type, const std::vector<std::int64_t> &xdims,
                 bool nhwc, const std::vector<std::int64_t> &ydims) {
  const std::string name = std::string(redName(r)) + " " +
                           clap::dataTypeName(type) + " " + shapeText(xdims) +
                           (nhwc ? " nhwc" : "") + "->" + shapeText(ydims);
  const auto xs = nhwc ? nhwcStrides(xdims) : packedStrides(xdims);
  clap::TensorDesc xd(type, xdims, xs), yd(type, ydims);

  const auto s = backend.supports(
      clap::DnnCapabilityQuery::forReduction(redOp(r), xd, yd), dev.ctx);
  if (!s) {
    skip(name, s.reason);
    return;
  }

  std::vector<float> mem(xd.elements());
  const float base = r == Red::Amax ? -1.0f : 1.0f;
  const float wave = r == Red::Amax ? 0.75f : 0.5f;
  for (std::size_t i = 0; i < mem.size(); ++i)
    mem[i] = base + wave * std::sin(0.37f * static_cast<float>(i) + 0.3f);
  mem = clap_example::decode(clap_example::encode(mem, type), type);
  const auto ref = refReduce(r, mem, xdims, xs, ydims);

  void *X = dev.uploadVector(clap_example::encode(mem, type));
  void *Y = dev.allocate(yd.bytes());
  try {
    runReduce(backend, r, xd, X, yd, Y, dev.ctx);
    std::string detail;
    report(name,
           close(clap_example::decode(
                     dev.downloadVector<std::uint8_t>(Y, yd.bytes()), type),
                 ref, tolerance(type), detail),
           detail);
  } catch (const clap::DnnUnsupportedError &e) {
    skip(name, e.what());
  } catch (const std::exception &e) {
    report(name, false, e.what());
  }
}

void checkLegacyAmax(clap::IDnnBackend &backend) {
  const std::vector<std::int64_t> xdims = {2, 3, 4, 5}, ydims = {2, 1, 4, 1};
  const std::string name = "Legacy float* TensorReduceAmax " +
                           shapeText(xdims) + "->" + shapeText(ydims);
  clap::TensorDesc xd(xdims), yd(ydims);
  std::vector<float> x(120);
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = -1.0f + 0.75f * std::sin(0.41f * static_cast<float>(i));
  const auto ref = refReduce(Red::Amax, x, xdims, packedStrides(xdims), ydims);
  std::vector<float> y(ref.size());
  try {
    backend.tensorReduceAmax(xd, x.data(), yd, y.data());
    std::string detail;
    report(name, close(y, ref, 1.0e-6, detail), detail);
  } catch (const clap::DnnUnsupportedError &e) {
    skip(name, e.what());
  } catch (const std::exception &e) {
    report(name, false, e.what());
  }
}

} // namespace

int main() {
  auto backend = clap::createDnnBackend();
  clap_example::Device dev(*backend);

  std::cout << "Backend: " << backend->name() << "  execution: "
            << clap::executionBackendName(backend->executionBackend())
            << "  caller stream: " << dev.ctx.stream << "\n\n";

  const std::vector<Red> all = {Red::Sum,   Red::Max,   Red::Min, Red::Mean,
                                Red::Norm1, Red::Norm2, Red::Amax};
  for (auto type : {clap::DataType::Float32, clap::DataType::Float16,
                    clap::DataType::BFloat16}) {
    for (Red r : all) {
      checkStaged(*backend, dev, r, type, {4, 32, 96, 96}, false,
                  {1, 32, 1, 1});
      checkStaged(*backend, dev, r, type, {4, 32, 96, 96}, true, {1, 32, 1, 1});
      checkStaged(*backend, dev, r, type, {8, 64, 48, 48}, false,
                  {8, 64, 1, 1});
      checkStaged(*backend, dev, r, type, {8, 64, 48, 48}, true, {8, 64, 1, 1});
      checkStaged(*backend, dev, r, type, {64, 128, 160}, false, {1, 128, 1});
      const bool fits =
          type != clap::DataType::Float16 || (r != Red::Sum && r != Red::Norm1);
      if (fits)
        checkStaged(*backend, dev, r, type, {4, 16, 128, 128}, false,
                    {1, 1, 1, 1});
    }
  }

  for (auto type : {clap::DataType::Float32, clap::DataType::Float16,
                    clap::DataType::BFloat16}) {
    checkStaged(*backend, dev, Red::Amax, type, {2, 3, 4, 5}, false,
                {2, 1, 4, 1});
    checkStaged(*backend, dev, Red::Amax, type, {2, 3, 4, 5}, true,
                {1, 3, 1, 1});
    checkStaged(*backend, dev, Red::Amax, type, {2, 3, 4, 5}, false,
                {1, 1, 1, 1});
  }
  checkLegacyAmax(*backend);

  std::cout << "\nSummary: " << g_pass << " passed, " << g_fail << " failed, "
            << g_skip << " skipped (unsupported natively)\n";
  return g_fail == 0 ? 0 : 1;
}
