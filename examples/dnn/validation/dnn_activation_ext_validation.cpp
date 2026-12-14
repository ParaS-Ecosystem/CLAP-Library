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

void report(const std::string &name, bool ok, const std::string &detail = {}) {
  std::cout << (ok ? "[PASS] " : "[FAIL] ") << name;
  if (!detail.empty())
    std::cout << "  (" << detail << ")";
  std::cout << '\n';
  (ok ? g_pass : g_fail)++;
}

void skip(const std::string &name, const std::string &why) {
  std::cout << "[SKIP] " << name << "  (" << why << ")\n";
  g_skip++;
}

bool close(const std::vector<float> &got, const std::vector<float> &ref,
           double tol, std::string &detail) {
  if (got.size() != ref.size()) {
    detail = "size mismatch";
    return false;
  }
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (std::isnan(got[i])) {
      detail = "NaN at " + std::to_string(i);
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
    return 1.0e-5;
  case clap::DataType::Float16:
    return 2.0e-3;
  case clap::DataType::BFloat16:
    return 1.6e-2;
  }
  return 1.0e-5;
}

std::vector<float> pattern(std::size_t n, float scale, float phase) {
  std::vector<float> v(n);
  for (std::size_t i = 0; i < n; ++i)
    v[i] = scale * std::sin(0.37f * static_cast<float>(i) + phase);
  return v;
}

std::vector<float> quantize(const std::vector<float> &v, clap::DataType type) {
  return clap_example::decode(clap_example::encode(v, type), type);
}

const char *modeName(clap::ActivationMode mode) {
  switch (mode) {
  case clap::ActivationMode::LeakyReLU:
    return "LeakyReLU";
  case clap::ActivationMode::Softplus:
    return "Softplus";
  case clap::ActivationMode::SiLU:
    return "SiLU";
  case clap::ActivationMode::ReLU:
    return "ReLU";
  default:
    return "Abs";
  }
}

std::string shapeName(const std::vector<std::int64_t> &dims) {
  std::string s = "[";
  for (std::size_t i = 0; i < dims.size(); ++i)
    s += (i ? "," : "") + std::to_string(dims[i]);
  return s + "]";
}

void refActivation(clap::ActivationMode mode, double alpha,
                   const std::vector<float> &x, const std::vector<float> &dy,
                   std::vector<float> &y, std::vector<float> &dx) {
  y.resize(x.size());
  dx.resize(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    const double v = x[i];
    const double g = dy[i];
    switch (mode) {
    case clap::ActivationMode::LeakyReLU:
      y[i] = static_cast<float>(v > 0.0 ? v : alpha * v);
      dx[i] = static_cast<float>(v > 0.0 ? g : alpha * g);
      break;
    case clap::ActivationMode::Softplus:
      y[i] = static_cast<float>(std::log1p(std::exp(v)));
      dx[i] = static_cast<float>(g / (1.0 + std::exp(-v)));
      break;
    case clap::ActivationMode::ReLU:
      y[i] = static_cast<float>(v > 0.0 ? v : 0.0);
      dx[i] = static_cast<float>(v > 0.0 ? g : 0.0);
      break;
    case clap::ActivationMode::SiLU: {
      const double sig = 1.0 / (1.0 + std::exp(-v));
      y[i] = static_cast<float>(v * sig);
      dx[i] = static_cast<float>(g * sig * (1.0 + v * (1.0 - sig)));
      break;
    }
    default:
      y[i] = static_cast<float>(std::fabs(v));
      dx[i] = static_cast<float>(v > 0.0 ? g : -g);
      break;
    }
  }
}

std::size_t offsetOf(const clap::TensorDesc &d, std::size_t index) {
  const auto s = d.effectiveStrides();
  std::size_t off = 0;
  for (std::size_t k = d.dims.size(); k-- > 0;) {
    const std::size_t extent = static_cast<std::size_t>(d.dims[k]);
    off += (index % extent) * static_cast<std::size_t>(s[k]);
    index /= extent;
  }
  return off;
}

std::vector<float> scatter(const clap::TensorDesc &d,
                           const std::vector<float> &v) {
  std::vector<float> span(d.spanElements(), 0.0f);
  for (std::size_t i = 0; i < v.size(); ++i)
    span[offsetOf(d, i)] = v[i];
  return span;
}

std::vector<float> gather(const clap::TensorDesc &d,
                          const std::vector<float> &span) {
  std::vector<float> v(d.elements());
  for (std::size_t i = 0; i < v.size(); ++i)
    v[i] = span[offsetOf(d, i)];
  return v;
}

struct Case {
  clap::ActivationMode mode = clap::ActivationMode::LeakyReLU;
  double alpha = 0.0;
  clap::DataType type = clap::DataType::Float32;
  std::vector<std::int64_t> dims;
  std::vector<std::int64_t> strides;
  std::size_t offset = 0;
  bool in_place = false;
  int repeats = 1;
  std::string label;
};

void *place(clap_example::Device &dev, const clap::TensorDesc &d,
            const std::vector<float> &values, std::size_t offset) {
  const auto bytes = clap_example::encode(scatter(d, values), d.type);
  char *base = static_cast<char *>(
      dev.allocate(bytes.size() + (offset + 1) * d.elementSize()));
  char *p = base + offset * d.elementSize();
  dev.upload(p, bytes.data(), bytes.size());
  return p;
}

std::vector<float> fetch(clap_example::Device &dev, const clap::TensorDesc &d,
                         const void *p) {
  return gather(d, clap_example::decode(
                       dev.downloadVector<std::uint8_t>(p, d.bytes()), d.type));
}

void runCase(clap::IDnnBackend &backend, clap_example::Device &dev,
             const Case &c) {
  std::string name = std::string(modeName(c.mode));
  if (c.mode == clap::ActivationMode::LeakyReLU)
    name += " alpha=" + std::to_string(c.alpha).substr(0, 4);
  name +=
      " " + std::string(clap::dataTypeName(c.type)) + " " + shapeName(c.dims);
  if (!c.label.empty())
    name += " " + c.label;

  const clap::TensorDesc d = c.strides.empty()
                                 ? clap::TensorDesc(c.type, c.dims)
                                 : clap::TensorDesc(c.type, c.dims, c.strides);
  clap::ActivationDesc act;
  act.mode = c.mode;
  act.alpha = c.alpha;

  const auto s =
      backend.supports(clap::DnnCapabilityQuery::forActivation(
                           clap::DnnOperation::ActivationForward, act, d),
                       dev.ctx);
  if (!s) {
    skip(name, s.reason);
    return;
  }

  const std::size_t n = d.elements();
  const auto x = quantize(pattern(n, 4.0f, 0.11f), c.type);
  const auto dy = quantize(pattern(n, 1.0f, 0.7f), c.type);
  std::vector<float> ry, rdx;
  refActivation(c.mode, c.alpha, x, dy, ry, rdx);
  const double tol = tolerance(c.type);

  void *X = place(dev, d, x, c.offset);
  void *Y = c.in_place ? X : place(dev, d, std::vector<float>(n), c.offset);

  try {
    bool ok = true;
    std::string detail;
    for (int r = 0; r < c.repeats && ok; ++r) {
      backend.activationForward(act, d, X, d, Y, dev.ctx);
      ok = close(fetch(dev, d, Y), ry, tol, detail);
    }
    report(name + " forward", ok, detail);
  } catch (const clap::DnnUnsupportedError &e) {
    skip(name + " forward", e.what());
  } catch (const std::exception &e) {
    report(name + " forward", false, e.what());
  }

  if (c.in_place)
    return;

  void *DY = place(dev, d, dy, c.offset);
  void *DX = place(dev, d, std::vector<float>(n), c.offset);
  try {
    bool ok = true;
    std::string detail;
    for (int r = 0; r < c.repeats && ok; ++r) {
      backend.activationBackward(act, d, X, d, DY, d, DX, dev.ctx);
      ok = close(fetch(dev, d, DX), rdx, tol, detail);
    }
    report(name + " backward", ok, detail);
  } catch (const clap::DnnUnsupportedError &e) {
    skip(name + " backward", e.what());
  } catch (const std::exception &e) {
    report(name + " backward", false, e.what());
  }
}

void checkLegacy(clap::IDnnBackend &backend, clap::ActivationMode mode,
                 double alpha) {
  const std::string name =
      std::string("Legacy float* ") + modeName(mode) + " [1,2,3,4]";
  clap::TensorDesc d({1, 2, 3, 4});
  clap::ActivationDesc act;
  act.mode = mode;
  act.alpha = alpha;
  const auto x = pattern(24, 3.0f, 0.23f);
  const auto dy = pattern(24, 1.0f, 0.5f);
  std::vector<float> ry, rdx, y(24), dx(24);
  refActivation(mode, alpha, x, dy, ry, rdx);
  try {
    backend.activationForward(act, d, x.data(), d, y.data());
    backend.activationBackward(act, d, x.data(), d, dy.data(), d, dx.data());
    std::string d1, d2;
    const bool ok1 = close(y, ry, 1.0e-5, d1);
    const bool ok2 = close(dx, rdx, 1.0e-5, d2);
    report(name, ok1 && ok2, d1 + ", " + d2);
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

  const clap::ActivationMode modes[] = {
      clap::ActivationMode::LeakyReLU, clap::ActivationMode::Softplus,
      clap::ActivationMode::Abs, clap::ActivationMode::SiLU};

  for (auto type : {clap::DataType::Float32, clap::DataType::Float16,
                    clap::DataType::BFloat16}) {
    for (auto mode : modes) {
      Case c;
      c.mode = mode;
      c.alpha = 0.1;
      c.type = type;
      c.dims = std::vector<std::int64_t>{2, 3, 7};
      runCase(*backend, dev, c);
    }
  }

  Case steep;
  steep.mode = clap::ActivationMode::LeakyReLU;
  steep.alpha = 1.5;
  steep.dims = std::vector<std::int64_t>{2, 3, 7};
  runCase(*backend, dev, steep);

  for (auto mode : modes) {
    Case tail;
    tail.mode = mode;
    tail.alpha = 0.1;
    tail.type = clap::DataType::Float16;
    tail.dims = std::vector<std::int64_t>{1027};
    runCase(*backend, dev, tail);

    Case unaligned;
    unaligned.mode = mode;
    unaligned.alpha = 0.1;
    unaligned.dims = std::vector<std::int64_t>{1027};
    unaligned.offset = 1;
    unaligned.label = "unaligned";
    runCase(*backend, dev, unaligned);

    Case strided;
    strided.mode = mode;
    strided.alpha = 0.1;
    strided.dims = std::vector<std::int64_t>{2, 3, 4};
    strided.strides = std::vector<std::int64_t>{24, 8, 2};
    strided.label = "strided";
    runCase(*backend, dev, strided);
  }

  Case repeat;
  repeat.mode = clap::ActivationMode::Softplus;
  repeat.dims = std::vector<std::int64_t>{2, 3, 7};
  repeat.repeats = 20;
  repeat.label = "20 repeat calls";
  runCase(*backend, dev, repeat);

  for (auto shape :
       {std::vector<std::int64_t>{2, 3, 7}, std::vector<std::int64_t>{1027}}) {
    Case relu;
    relu.mode = clap::ActivationMode::ReLU;
    relu.type = clap::DataType::Float16;
    relu.dims = shape;
    runCase(*backend, dev, relu);
  }

  Case relu_unaligned;
  relu_unaligned.mode = clap::ActivationMode::ReLU;
  relu_unaligned.type = clap::DataType::Float16;
  relu_unaligned.dims = std::vector<std::int64_t>{1027};
  relu_unaligned.offset = 1;
  relu_unaligned.label = "unaligned";
  runCase(*backend, dev, relu_unaligned);

  Case relu_strided;
  relu_strided.mode = clap::ActivationMode::ReLU;
  relu_strided.type = clap::DataType::Float16;
  relu_strided.dims = std::vector<std::int64_t>{2, 3, 4};
  relu_strided.strides = std::vector<std::int64_t>{24, 8, 2};
  relu_strided.label = "strided";
  runCase(*backend, dev, relu_strided);

  Case relu_repeat;
  relu_repeat.mode = clap::ActivationMode::ReLU;
  relu_repeat.type = clap::DataType::Float16;
  relu_repeat.dims = std::vector<std::int64_t>{1027};
  relu_repeat.repeats = 20;
  relu_repeat.label = "20 repeat calls";
  runCase(*backend, dev, relu_repeat);

  for (auto mode : modes) {
    Case c;
    c.mode = mode;
    c.alpha = 0.1;
    c.dims = std::vector<std::int64_t>{2, 3, 7};
    c.in_place = true;
    c.label = "in place";
    runCase(*backend, dev, c);
  }

  for (auto mode : modes)
    checkLegacy(*backend, mode, 0.1);

  std::cout << "\nSummary: " << g_pass << " passed, " << g_fail << " failed, "
            << g_skip << " skipped\n";
  return g_fail == 0 ? 0 : 1;
}
