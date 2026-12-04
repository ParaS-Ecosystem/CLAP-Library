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
#include <cstring>
#include <functional>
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

void guarded(const std::string &name, const std::function<void()> &body) {
  try {
    body();
  } catch (const clap::DnnUnsupportedError &e) {
    skip(name, e.what());
  } catch (const std::exception &e) {
    report(name, false, e.what());
  }
}

struct Case {
  std::string label;
  std::int64_t n, cin, h, w, cout, r, s;
  std::int64_t pad, stride, dilation;

  std::int64_t oh() const {
    return (h - 1) * stride - 2 * pad + dilation * (r - 1) + 1;
  }
  std::int64_t ow() const {
    return (w - 1) * stride - 2 * pad + dilation * (s - 1) + 1;
  }

  clap::ConvolutionDesc conv() const {
    clap::ConvolutionDesc d;
    d.pad_h = d.pad_w = pad;
    d.stride_h = d.stride_w = stride;
    d.dilation_h = d.dilation_w = dilation;
    return d;
  }

  std::string name() const {
    return label + " N" + std::to_string(n) + " Cin" + std::to_string(cin) +
           " Cout" + std::to_string(cout) + " " + std::to_string(h) + "x" +
           std::to_string(w) + " k" + std::to_string(r) + "x" +
           std::to_string(s) + " pad" + std::to_string(pad) + " stride" +
           std::to_string(stride) + " dil" + std::to_string(dilation);
  }
};

std::vector<float> pattern(std::size_t n, float phase, clap::DataType type) {
  std::vector<float> v(n);
  for (std::size_t i = 0; i < n; ++i)
    v[i] = std::sin(0.37f * static_cast<float>(i) + phase) +
           0.25f * std::cos(0.11f * static_cast<float>(i));
  return clap_example::decode(clap_example::encode(v, type), type);
}

void *place(clap_example::Device &dev, const std::vector<float> &host,
            clap::DataType type) {
  const auto raw = clap_example::encode(host, type);
  void *p = dev.allocate(raw.size());
  dev.upload(p, raw.data(), raw.size());
  return p;
}

std::vector<std::uint8_t> fetchRaw(clap_example::Device &dev, void *p,
                                   std::size_t elements, clap::DataType type) {
  std::vector<std::uint8_t> raw(elements * clap::dataTypeSize(type));
  dev.download(raw.data(), p, raw.size());
  return raw;
}

std::vector<float> fetch(clap_example::Device &dev, void *p,
                         std::size_t elements, clap::DataType type) {
  return clap_example::decode(fetchRaw(dev, p, elements, type), type);
}

enum class Direction { Forward, BackwardData, BackwardWeights };

std::vector<float> reference(const Case &t, Direction dir,
                             const std::vector<float> &x,
                             const std::vector<float> &w,
                             const std::vector<float> &dy) {
  const std::int64_t OH = t.oh(), OW = t.ow();
  std::vector<double> acc;
  if (dir == Direction::Forward)
    acc.assign(static_cast<std::size_t>(t.n * t.cout * OH * OW), 0.0);
  else if (dir == Direction::BackwardData)
    acc.assign(static_cast<std::size_t>(t.n * t.cin * t.h * t.w), 0.0);
  else
    acc.assign(static_cast<std::size_t>(t.cin * t.cout * t.r * t.s), 0.0);

  for (std::int64_t n = 0; n < t.n; ++n)
    for (std::int64_t ci = 0; ci < t.cin; ++ci)
      for (std::int64_t ih = 0; ih < t.h; ++ih)
        for (std::int64_t iw = 0; iw < t.w; ++iw) {
          const std::size_t xo = static_cast<std::size_t>(
              ((n * t.cin + ci) * t.h + ih) * t.w + iw);
          for (std::int64_t co = 0; co < t.cout; ++co)
            for (std::int64_t r = 0; r < t.r; ++r) {
              const std::int64_t oh = ih * t.stride - t.pad + r * t.dilation;
              if (oh < 0 || oh >= OH)
                continue;
              for (std::int64_t s = 0; s < t.s; ++s) {
                const std::int64_t ow = iw * t.stride - t.pad + s * t.dilation;
                if (ow < 0 || ow >= OW)
                  continue;
                const std::size_t yo = static_cast<std::size_t>(
                    ((n * t.cout + co) * OH + oh) * OW + ow);
                const std::size_t wo = static_cast<std::size_t>(
                    ((ci * t.cout + co) * t.r + r) * t.s + s);
                if (dir == Direction::Forward)
                  acc[yo] += static_cast<double>(x[xo]) * w[wo];
                else if (dir == Direction::BackwardData)
                  acc[xo] += static_cast<double>(dy[yo]) * w[wo];
                else
                  acc[wo] += static_cast<double>(x[xo]) * dy[yo];
              }
            }
        }
  return std::vector<float>(acc.begin(), acc.end());
}

double tolerance(clap::DataType type) {
  if (type == clap::DataType::Float16)
    return 1.0e-2;
  if (type == clap::DataType::BFloat16)
    return 5.0e-2;
  return 1.0e-4;
}

bool close(const std::vector<float> &got, const std::vector<float> &want,
           clap::DataType type, std::string &detail) {
  double scale = 1.0e-6, err = 0.0;
  for (float v : want)
    scale = std::max(scale, static_cast<double>(std::fabs(v)));
  for (std::size_t i = 0; i < want.size() && i < got.size(); ++i)
    err = std::max(err, std::fabs(static_cast<double>(got[i]) - want[i]));
  detail = "max rel err " + std::to_string(err / scale);
  return got.size() == want.size() && err / scale <= tolerance(type);
}

const clap::DnnOperation kOps[] = {
    clap::DnnOperation::ConvolutionTransposeForward,
    clap::DnnOperation::ConvolutionTransposeBackwardData,
    clap::DnnOperation::ConvolutionTransposeBackwardWeights,
};

const char *const kDirName[] = {"forward", "backward data", "backward weights"};

void execute(clap::IDnnBackend &backend, clap_example::Device &dev,
             Direction dir, const Case &t, const clap::TensorDesc &xd, void *X,
             const clap::TensorDesc &wd, void *W, const clap::TensorDesc &yd,
             void *Y, void *DY, void *DX, void *DW) {
  if (dir == Direction::Forward)
    backend.convolutionTransposeForward(xd, X, wd, W, t.conv(), yd, Y, dev.ctx);
  else if (dir == Direction::BackwardData)
    backend.convolutionTransposeBackwardData(yd, DY, wd, W, t.conv(), xd, DX,
                                             dev.ctx);
  else
    backend.convolutionTransposeBackwardWeights(xd, X, yd, DY, t.conv(), wd, DW,
                                                dev.ctx);
}

void run(clap::IDnnBackend &backend, clap_example::Device &dev,
         clap::DataType type, const Case &t, Direction dir) {
  const int d = static_cast<int>(dir);
  const std::string name =
      t.name() + " " + clap::dataTypeName(type) + " " + kDirName[d];

  const clap::TensorDesc xd(type, {t.n, t.cin, t.h, t.w});
  const clap::TensorDesc wd(type, {t.cin, t.cout, t.r, t.s});
  const clap::TensorDesc yd(type, {t.n, t.cout, t.oh(), t.ow()});

  const auto support = backend.supports(
      clap::DnnCapabilityQuery::forConvolution(kOps[d], t.conv(), xd, wd, yd),
      dev.ctx);
  if (!support) {
    skip(name, support.reason);
    return;
  }

  guarded(name, [&] {
    const auto x = pattern(xd.elements(), 0.3f, type);
    const auto w = pattern(wd.elements(), 1.1f, type);
    const auto dy = pattern(yd.elements(), 2.7f, type);
    const auto want = reference(t, dir, x, w, dy);
    void *X = place(dev, x, type);
    void *W = place(dev, w, type);
    void *DY = place(dev, dy, type);
    void *Y = dev.allocate(yd.bytes());
    void *DX = dev.allocate(xd.bytes());
    void *DW = dev.allocate(wd.bytes());
    execute(backend, dev, dir, t, xd, X, wd, W, yd, Y, DY, DX, DW);
    void *out = dir == Direction::Forward
                    ? Y
                    : (dir == Direction::BackwardData ? DX : DW);
    const std::size_t count =
        dir == Direction::Forward
            ? yd.elements()
            : (dir == Direction::BackwardData ? xd.elements() : wd.elements());
    const auto first = fetchRaw(dev, out, count, type);
    execute(backend, dev, dir, t, xd, X, wd, W, yd, Y, DY, DX, DW);
    const auto second = fetchRaw(dev, out, count, type);
    std::string detail, repeat_detail;
    const bool ok =
        close(clap_example::decode(first, type), want, type, detail);
    const bool repeat =
        close(clap_example::decode(second, type), want, type, repeat_detail);
    report(name, ok && repeat,
           detail + ", repeat call " + repeat_detail + ", " + support.reason);
  });
}

void checkLegacy(clap::IDnnBackend &backend) {
  const Case t{"legacy float*", 1, 3, 4, 4, 2, 3, 3, 1, 2, 1};
  const std::string name =
      "Legacy float* " + t.name() + " backward data + backward weights";
  guarded(name, [&] {
    const clap::DataType f32 = clap::DataType::Float32;
    const clap::TensorDesc xd(f32, {t.n, t.cin, t.h, t.w});
    const clap::TensorDesc wd(f32, {t.cin, t.cout, t.r, t.s});
    const clap::TensorDesc yd(f32, {t.n, t.cout, t.oh(), t.ow()});
    const auto x = pattern(xd.elements(), 0.3f, f32);
    const auto w = pattern(wd.elements(), 1.1f, f32);
    const auto dy = pattern(yd.elements(), 2.7f, f32);
    std::vector<float> dx(xd.elements()), dw(wd.elements());
    backend.convolutionTransposeBackwardData(yd, dy.data(), wd, w.data(),
                                             t.conv(), xd, dx.data());
    backend.convolutionTransposeBackwardWeights(xd, x.data(), yd, dy.data(),
                                                t.conv(), wd, dw.data());
    std::string a, b;
    const bool ok_dx =
        close(dx, reference(t, Direction::BackwardData, x, w, dy), f32, a);
    const bool ok_dw =
        close(dw, reference(t, Direction::BackwardWeights, x, w, dy), f32, b);
    report(name, ok_dx && ok_dw, "dx " + a + ", dw " + b);
  });
}

void checkAdjoint(clap::IDnnBackend &backend, clap_example::Device &dev) {
  const Case t{"adjoint", 2, 3, 5, 4, 4, 3, 3, 1, 2, 1};
  const std::string name =
      "Transposed backward data is the adjoint of transposed forward (" +
      t.name() + ")";
  guarded(name, [&] {
    const clap::DataType f32 = clap::DataType::Float32;
    const clap::TensorDesc xd(f32, {t.n, t.cin, t.h, t.w});
    const clap::TensorDesc wd(f32, {t.cin, t.cout, t.r, t.s});
    const clap::TensorDesc yd(f32, {t.n, t.cout, t.oh(), t.ow()});
    for (int d = 0; d < 2; ++d) {
      const auto support =
          backend.supports(clap::DnnCapabilityQuery::forConvolution(
                               kOps[d], t.conv(), xd, wd, yd),
                           dev.ctx);
      if (!support) {
        skip(name, support.reason);
        return;
      }
    }
    const auto x = pattern(xd.elements(), 0.3f, f32);
    const auto w = pattern(wd.elements(), 1.1f, f32);
    const auto dy = pattern(yd.elements(), 2.7f, f32);
    void *X = place(dev, x, f32);
    void *W = place(dev, w, f32);
    void *DY = place(dev, dy, f32);
    void *Y = dev.allocate(yd.bytes());
    void *DX = dev.allocate(xd.bytes());
    backend.convolutionTransposeForward(xd, X, wd, W, t.conv(), yd, Y, dev.ctx);
    backend.convolutionTransposeBackwardData(yd, DY, wd, W, t.conv(), xd, DX,
                                             dev.ctx);
    const auto y = fetch(dev, Y, yd.elements(), f32);
    const auto dx = fetch(dev, DX, xd.elements(), f32);
    double lhs = 0.0, rhs = 0.0;
    for (std::size_t i = 0; i < y.size(); ++i)
      lhs += static_cast<double>(y[i]) * dy[i];
    for (std::size_t i = 0; i < x.size(); ++i)
      rhs += static_cast<double>(x[i]) * dx[i];
    const double rel = std::fabs(lhs - rhs) / std::max(1.0, std::fabs(lhs));
    report(name, rel <= 1.0e-4,
           "<y, dy> " + std::to_string(lhs) + " vs <x, dx> " +
               std::to_string(rhs));
  });
}

void checkRejectsGroups(clap::IDnnBackend &backend, clap_example::Device &dev,
                        Direction dir) {
  const clap::DataType f32 = clap::DataType::Float32;
  const clap::TensorDesc xd(f32, {1, 4, 5, 5});
  const clap::TensorDesc wd(f32, {4, 2, 3, 3});
  const clap::TensorDesc yd(f32, {1, 4, 5, 5});
  Case t{"groups", 1, 4, 5, 5, 4, 3, 3, 1, 1, 1};
  clap::ConvolutionDesc c = t.conv();
  c.groups = 2;
  const int d = static_cast<int>(dir);
  const auto support = backend.supports(
      clap::DnnCapabilityQuery::forConvolution(kOps[d], c, xd, wd, yd),
      dev.ctx);
  bool unsupported = false;
  std::string what;
  try {
    void *X = dev.allocate(xd.bytes());
    void *W = dev.allocate(wd.bytes());
    void *Y = dev.allocate(yd.bytes());
    if (dir == Direction::BackwardData)
      backend.convolutionTransposeBackwardData(yd, Y, wd, W, c, xd, X, dev.ctx);
    else
      backend.convolutionTransposeBackwardWeights(xd, X, yd, Y, c, wd, W,
                                                  dev.ctx);
  } catch (const clap::DnnUnsupportedError &e) {
    unsupported = true;
    what = e.what();
  } catch (const std::exception &e) {
    what = e.what();
  }
  report(std::string("convolutionTranspose") +
             (dir == Direction::BackwardData ? "BackwardData"
                                             : "BackwardWeights") +
             " reports groups > 1 as unsupported",
         unsupported && !support, what);
}

} // namespace

int main() {
  auto backend = clap::createDnnBackend();
  clap_example::Device dev(*backend);

  std::cout << "Backend: " << backend->name() << "  execution: "
            << clap::executionBackendName(backend->executionBackend())
            << "  caller stream: " << dev.ctx.stream << "\n\n";

  const std::vector<Case> cases = {
      {"basic", 2, 3, 5, 4, 4, 3, 3, 1, 1, 1},
      {"strided", 1, 4, 4, 5, 2, 3, 3, 1, 2, 1},
      {"strided k4", 2, 2, 3, 3, 5, 4, 4, 1, 2, 1},
      {"dilated", 1, 3, 4, 4, 3, 3, 3, 2, 1, 2},
      {"no padding", 1, 2, 3, 3, 3, 3, 3, 0, 1, 1},
      {"1x1", 2, 6, 3, 3, 2, 1, 1, 0, 1, 1},
  };

  for (auto type : {clap::DataType::Float32, clap::DataType::Float16,
                    clap::DataType::BFloat16})
    for (const auto &t : cases)
      for (auto dir : {Direction::Forward, Direction::BackwardData,
                       Direction::BackwardWeights})
        run(*backend, dev, type, t, dir);

  checkLegacy(*backend);
  checkAdjoint(*backend, dev);
  checkRejectsGroups(*backend, dev, Direction::BackwardData);
  checkRejectsGroups(*backend, dev, Direction::BackwardWeights);

  std::cout << "\nSummary: " << g_pass << " passed, " << g_fail << " failed, "
            << g_skip << " skipped (unsupported natively)\n";
  return g_fail == 0 ? 0 : 1;
}
