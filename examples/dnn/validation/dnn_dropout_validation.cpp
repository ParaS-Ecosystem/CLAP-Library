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

std::vector<float> pattern(std::size_t n, float phase, clap::DataType type) {
  std::vector<float> v(n);
  for (std::size_t i = 0; i < n; ++i)
    v[i] = 1.0f + 0.5f * std::sin(0.37f * static_cast<float>(i) + phase);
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
                                   std::size_t bytes) {
  std::vector<std::uint8_t> raw(bytes);
  dev.download(raw.data(), p, raw.size());
  return raw;
}

double tolerance(clap::DataType type) {
  if (type == clap::DataType::Float16)
    return 2.0e-3;
  if (type == clap::DataType::BFloat16)
    return 1.6e-2;
  return 1.0e-6;
}

struct Pass {
  bool scaled = true;
  std::size_t kept = 0;
  std::vector<std::uint8_t> keep;
};

Pass inspect(const std::vector<float> &in, const std::vector<float> &out,
             float p, clap::DataType type) {
  Pass r;
  r.keep.resize(in.size());
  for (std::size_t i = 0; i < in.size(); ++i) {
    const bool kept = out[i] != 0.0f;
    r.keep[i] = kept;
    r.kept += kept;
    if (kept) {
      const double want = in[i] / (1.0 - p);
      if (std::fabs(out[i] - want) >
          tolerance(type) * std::max(1.0, std::fabs(want)))
        r.scaled = false;
    }
  }
  return r;
}

bool supported(clap::IDnnBackend &backend, clap_example::Device &dev,
               const clap::TensorDesc &d, const std::string &name) {
  for (auto op : {clap::DnnOperation::DropoutForward,
                  clap::DnnOperation::DropoutBackward}) {
    const auto support = backend.supports(
        clap::DnnCapabilityQuery::forOperation(op, d), dev.ctx);
    if (!support) {
      skip(name, support.reason);
      return false;
    }
  }
  return true;
}

void run(clap::IDnnBackend &backend, clap_example::Device &dev,
         clap::DataType type, float p) {
  const clap::TensorDesc d(type, {4, 8, 16, 8});
  const std::string base = std::string(clap::dataTypeName(type)) +
                           " p=" + std::to_string(p).substr(0, 4) + " ";
  if (!supported(backend, dev, d, base + "dropout"))
    return;

  guarded(base + "forward, backward and repeat calls", [&] {
    clap::DropoutDesc desc;
    desc.probability = p;
    desc.seed = 2026;
    const std::size_t n = d.elements();
    const std::size_t rs = backend.dropoutReserveSpaceSize(d, dev.ctx);
    const auto x = pattern(n, 0.3f, type);
    const auto dy = pattern(n, 1.7f, type);
    void *X = place(dev, x, type);
    void *DY = place(dev, dy, type);
    void *Y = dev.allocate(d.bytes());
    void *DX = dev.allocate(d.bytes());
    void *R = dev.allocate(rs);

    backend.dropoutForward(desc, d, X, d, Y, R, rs, dev.ctx);
    const auto y_raw = fetchRaw(dev, Y, d.bytes());
    const auto y = clap_example::decode(y_raw, type);
    const Pass fwd = inspect(x, y, p, type);
    const double kept = static_cast<double>(fwd.kept) / static_cast<double>(n);
    report(base + "forward keeps x / (1 - p) or zero", fwd.scaled,
           "kept fraction " + std::to_string(kept));
    report(base + "forward kept fraction near 1 - p",
           std::fabs(kept - (1.0 - p)) < 0.05, std::to_string(kept));

    backend.dropoutBackward(desc, d, DY, R, rs, d, DX, dev.ctx);
    const auto dx = clap_example::decode(fetchRaw(dev, DX, d.bytes()), type);
    bool grad = true;
    for (std::size_t i = 0; i < n; ++i) {
      const double want = fwd.keep[i] ? dy[i] / (1.0 - p) : 0.0;
      if (std::fabs(dx[i] - want) >
          tolerance(type) * std::max(1.0, std::fabs(want)))
        grad = false;
    }
    report(base + "backward uses the forward mask", grad);

    bool same = true;
    for (int it = 0; it < 20; ++it) {
      backend.dropoutForward(desc, d, X, d, Y, R, rs, dev.ctx);
      backend.dropoutBackward(desc, d, DY, R, rs, d, DX, dev.ctx);
      if (fetchRaw(dev, Y, d.bytes()) != y_raw)
        same = false;
    }
    report(base + "20 repeat calls with the same seed give the same output",
           same);

    clap::DropoutDesc other = desc;
    other.seed = 7;
    backend.dropoutForward(other, d, X, d, Y, R, rs, dev.ctx);
    const auto y_other = fetchRaw(dev, Y, d.bytes());
    backend.dropoutForward(desc, d, X, d, Y, R, rs, dev.ctx);
    const auto y_back = fetchRaw(dev, Y, d.bytes());
    report(base + "a different seed gives a different mask", y_other != y_raw);
    report(base + "switching back to the first seed gives the first output",
           y_back == y_raw);
  });
}

void checkStreams(clap::IDnnBackend &backend, clap_example::Device &dev) {
  const clap::DataType f32 = clap::DataType::Float32;
  const clap::TensorDesc d(f32, {2, 4, 8, 8});
  const std::string name = "Interleaved probabilities keep each result";
  if (!supported(backend, dev, d, name))
    return;
  guarded(name, [&] {
    const std::size_t rs = backend.dropoutReserveSpaceSize(d, dev.ctx);
    const auto x = pattern(d.elements(), 0.9f, f32);
    void *X = place(dev, x, f32);
    void *Y = dev.allocate(d.bytes());
    void *R = dev.allocate(rs);
    clap::DropoutDesc a, b;
    a.probability = 0.3f;
    b.probability = 0.6f;
    backend.dropoutForward(a, d, X, d, Y, R, rs, dev.ctx);
    const auto ya = fetchRaw(dev, Y, d.bytes());
    backend.dropoutForward(b, d, X, d, Y, R, rs, dev.ctx);
    const auto yb = fetchRaw(dev, Y, d.bytes());
    backend.dropoutForward(a, d, X, d, Y, R, rs, dev.ctx);
    const auto ya2 = fetchRaw(dev, Y, d.bytes());
    backend.dropoutForward(b, d, X, d, Y, R, rs, dev.ctx);
    const auto yb2 = fetchRaw(dev, Y, d.bytes());
    const Pass pa =
        inspect(x, clap_example::decode(ya, f32), a.probability, f32);
    const Pass pb =
        inspect(x, clap_example::decode(yb, f32), b.probability, f32);
    report(name, ya == ya2 && yb == yb2 && pa.scaled && pb.scaled,
           "kept " + std::to_string(pa.kept) + " and " +
               std::to_string(pb.kept) + " of " + std::to_string(d.elements()));
  });
}

void checkLegacy(clap::IDnnBackend &backend, clap_example::Device &dev) {
  const clap::DataType f32 = clap::DataType::Float32;
  const clap::TensorDesc d(f32, {2, 4, 8, 8});
  const std::string name = "Legacy float* forward + backward";
  if (!supported(backend, dev, d, name))
    return;
  guarded(name, [&] {
    clap::DropoutDesc desc;
    desc.probability = 0.4f;
    const auto x = pattern(d.elements(), 0.5f, f32);
    const auto dy = pattern(d.elements(), 2.1f, f32);
    std::vector<float> y(d.elements()), y2(d.elements()), dx(d.elements());
    std::vector<std::uint8_t> mask(d.elements());
    backend.dropoutForward(desc, d, x.data(), d, y.data(), mask.data());
    backend.dropoutBackward(desc, d, dy.data(), mask.data(), d, dx.data());
    backend.dropoutForward(desc, d, x.data(), d, y2.data(), mask.data());
    const Pass fwd = inspect(x, y, desc.probability, f32);
    bool grad = true;
    for (std::size_t i = 0; i < x.size(); ++i) {
      const double want = fwd.keep[i] ? dy[i] / (1.0 - desc.probability) : 0.0;
      if (std::fabs(dx[i] - want) > 1.0e-5 * std::max(1.0, std::fabs(want)))
        grad = false;
    }
    report(name, fwd.scaled && grad && y == y2,
           "kept " + std::to_string(fwd.kept) + " of " +
               std::to_string(x.size()));
  });
}

} // namespace

int main() {
  auto backend = clap::createDnnBackend();
  clap_example::Device dev(*backend);

  std::cout << "Backend: " << backend->name() << "  execution: "
            << clap::executionBackendName(backend->executionBackend())
            << "  caller stream: " << dev.ctx.stream << "\n\n";

  for (auto type : {clap::DataType::Float32, clap::DataType::Float16,
                    clap::DataType::BFloat16})
    for (float p : {0.5f, 0.2f})
      run(*backend, dev, type, p);

  checkStreams(*backend, dev);
  checkLegacy(*backend, dev);

  std::cout << "\nSummary: " << g_pass << " passed, " << g_fail << " failed, "
            << g_skip << " skipped (unsupported natively)\n";
  return g_fail == 0 ? 0 : 1;
}
