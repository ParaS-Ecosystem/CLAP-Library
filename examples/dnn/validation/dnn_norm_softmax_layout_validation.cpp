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

bool close(const std::vector<float> &got, const std::vector<double> &ref,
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
    worst = std::max(worst, std::fabs(got[i] - ref[i]) /
                                std::max(1.0, std::fabs(ref[i])));
  }
  detail = "max rel err " + std::to_string(worst);
  return worst <= tol;
}

std::vector<float> pattern(std::size_t n, float scale, float phase,
                           float offset) {
  std::vector<float> v(n);
  for (std::size_t i = 0; i < n; ++i)
    v[i] = offset + scale * std::sin(0.37f * static_cast<float>(i) + phase) +
           0.25f * scale * std::cos(0.011f * static_cast<float>(i));
  return v;
}

std::string shapeName(const std::vector<std::int64_t> &dims) {
  std::string s = "[";
  for (auto v : dims)
    s += std::to_string(v) + ",";
  s.back() = ']';
  return s;
}

void checkLayerNorm(clap::IDnnBackend &backend, clap_example::Device &dev,
                    const std::vector<std::int64_t> &dims) {
  const std::string name = "LayerNorm Float32 " + shapeName(dims);
  clap::TensorDesc d(clap::DataType::Float32, dims);
  const std::int64_t inner = dims.back();
  const std::size_t n = d.elements();
  const std::size_t rows = n / static_cast<std::size_t>(inner);
  clap::TensorDesc sd(clap::DataType::Float32, {inner});
  clap::LayerNormDesc ln;

  const auto s = backend.supports(clap::DnnCapabilityQuery::forOperation(
                                      clap::DnnOperation::LayerNormForward, d),
                                  dev.ctx);
  if (!s) {
    skip(name, s.reason);
    return;
  }

  const auto x = pattern(n, 2.0f, 0.9f, 0.5f);
  const auto sc = pattern(static_cast<std::size_t>(inner), 0.5f, 0.2f, 1.0f);
  const auto bi = pattern(static_cast<std::size_t>(inner), 0.3f, 1.7f, 0.0f);
  const auto dy = pattern(n, 1.0f, 0.5f, 0.1f);

  std::vector<double> ry(n), rmean(rows), rrstd(rows), rdx(n),
      rds(static_cast<std::size_t>(inner), 0.0),
      rdb(static_cast<std::size_t>(inner), 0.0);
  for (std::size_t r = 0; r < rows; ++r) {
    const std::size_t base = r * static_cast<std::size_t>(inner);
    double mu = 0.0, var = 0.0;
    for (std::int64_t j = 0; j < inner; ++j)
      mu += x[base + j];
    mu /= static_cast<double>(inner);
    for (std::int64_t j = 0; j < inner; ++j)
      var += (x[base + j] - mu) * (x[base + j] - mu);
    var /= static_cast<double>(inner);
    const double rs = 1.0 / std::sqrt(var + ln.epsilon);
    rmean[r] = mu;
    rrstd[r] = rs;
    double sum_g = 0.0, sum_gx = 0.0;
    for (std::int64_t j = 0; j < inner; ++j) {
      const double xh = (x[base + j] - mu) * rs;
      ry[base + j] = xh * sc[j] + bi[j];
      const double g = static_cast<double>(dy[base + j]) * sc[j];
      sum_g += g;
      sum_gx += g * xh;
      rds[j] += dy[base + j] * xh;
      rdb[j] += dy[base + j];
    }
    for (std::int64_t j = 0; j < inner; ++j) {
      const double xh = (x[base + j] - mu) * rs;
      const double g = static_cast<double>(dy[base + j]) * sc[j];
      rdx[base + j] = rs / inner * (inner * g - sum_g - xh * sum_gx);
    }
  }

  void *X = dev.uploadVector(x);
  void *S = dev.uploadVector(sc);
  void *B = dev.uploadVector(bi);
  void *Y = dev.allocate(d.bytes());
  void *M = dev.allocate(rows * sizeof(float));
  void *R = dev.allocate(rows * sizeof(float));

  try {
    backend.layerNormForward(ln, d, X, sd, S, B, d, Y, M, R, dev.ctx);
    std::string yd, md, rd;
    const bool ok =
        close(dev.downloadVector<float>(Y, n), ry, 1.0e-4, yd) &
        close(dev.downloadVector<float>(M, rows), rmean, 1.0e-4, md) &
        close(dev.downloadVector<float>(R, rows), rrstd, 1.0e-4, rd);
    report(name + " forward", ok, "y " + yd + ", mean " + md + ", rstd " + rd);
  } catch (const clap::DnnUnsupportedError &e) {
    skip(name + " forward", e.what());
    return;
  } catch (const std::exception &e) {
    report(name + " forward", false, e.what());
    return;
  }

  void *DY = dev.uploadVector(dy);
  void *DX = dev.allocate(d.bytes());
  void *DS = dev.allocate(sd.bytes());
  void *DB = dev.allocate(sd.bytes());
  try {
    backend.layerNormBackward(ln, d, X, d, DY, sd, S, M, R, d, DX, DS, DB,
                              dev.ctx);
    std::string a, b, c;
    const bool ok =
        close(dev.downloadVector<float>(DX, n), rdx, 1.0e-4, a) &
        close(dev.downloadVector<float>(DS, static_cast<std::size_t>(inner)),
              rds, 1.0e-4, b) &
        close(dev.downloadVector<float>(DB, static_cast<std::size_t>(inner)),
              rdb, 1.0e-4, c);
    report(name + " backward", ok,
           "dx " + a + ", dscale " + b + ", dbias " + c);
  } catch (const clap::DnnUnsupportedError &e) {
    skip(name + " backward", e.what());
  } catch (const std::exception &e) {
    report(name + " backward", false, e.what());
  }
}

void checkRmsNorm(clap::IDnnBackend &backend, clap_example::Device &dev,
                  const std::vector<std::int64_t> &dims) {
  const std::string name = "RMSNorm Float32 " + shapeName(dims);
  clap::TensorDesc d(clap::DataType::Float32, dims);
  const std::int64_t inner = dims.back();
  const std::size_t n = d.elements();
  const std::size_t rows = n / static_cast<std::size_t>(inner);
  clap::TensorDesc wd(clap::DataType::Float32, {inner});
  clap::RmsNormDesc norm;
  norm.epsilon = 1.0e-6;

  const auto s =
      backend.supports(clap::DnnCapabilityQuery::forRmsNorm(
                           clap::DnnOperation::RmsNormForward, norm, d, wd),
                       dev.ctx);
  if (!s) {
    skip(name, s.reason);
    return;
  }

  const auto x = pattern(n, 2.0f, 0.4f, 0.3f);
  const auto w = pattern(static_cast<std::size_t>(inner), 0.5f, 1.3f, 1.0f);
  const auto dy = pattern(n, 1.0f, 2.1f, 0.0f);

  std::vector<double> ry(n), rrstd(rows), rdx(n),
      rdw(static_cast<std::size_t>(inner), 0.0);
  for (std::size_t r = 0; r < rows; ++r) {
    const std::size_t base = r * static_cast<std::size_t>(inner);
    double ms = 0.0, dot = 0.0;
    for (std::int64_t j = 0; j < inner; ++j) {
      ms += static_cast<double>(x[base + j]) * x[base + j];
      dot += static_cast<double>(dy[base + j]) * w[j] * x[base + j];
    }
    ms /= static_cast<double>(inner);
    const double rs = 1.0 / std::sqrt(ms + norm.epsilon);
    rrstd[r] = rs;
    for (std::int64_t j = 0; j < inner; ++j) {
      ry[base + j] = x[base + j] * rs * w[j];
      const double g = static_cast<double>(dy[base + j]) * w[j];
      rdx[base + j] = rs * g - rs * rs * rs * x[base + j] * dot / inner;
      rdw[j] += dy[base + j] * x[base + j] * rs;
    }
  }

  void *X = dev.uploadVector(x);
  void *W = dev.uploadVector(w);
  void *Y = dev.allocate(d.bytes());
  void *R = dev.allocate(rows * sizeof(float));

  try {
    backend.rmsNormForward(norm, d, X, wd, W, d, Y, R, dev.ctx);
    std::string yd, rd;
    const bool ok =
        close(dev.downloadVector<float>(Y, n), ry, 1.0e-4, yd) &
        close(dev.downloadVector<float>(R, rows), rrstd, 1.0e-4, rd);
    report(name + " forward", ok, "y " + yd + ", rstd " + rd);
  } catch (const clap::DnnUnsupportedError &e) {
    skip(name + " forward", e.what());
    return;
  } catch (const std::exception &e) {
    report(name + " forward", false, e.what());
    return;
  }

  const auto sb =
      backend.supports(clap::DnnCapabilityQuery::forRmsNorm(
                           clap::DnnOperation::RmsNormBackward, norm, d, wd),
                       dev.ctx);
  if (!sb) {
    skip(name + " backward", sb.reason);
    return;
  }

  void *DY = dev.uploadVector(dy);
  void *DX = dev.allocate(d.bytes());
  void *DW = dev.allocate(wd.bytes());
  try {
    backend.rmsNormBackward(norm, d, X, d, DY, wd, W, R, d, DX, DW, dev.ctx);
    std::string a, b;
    const bool ok =
        close(dev.downloadVector<float>(DX, n), rdx, 1.0e-4, a) &
        close(dev.downloadVector<float>(DW, static_cast<std::size_t>(inner)),
              rdw, 1.0e-4, b);
    report(name + " backward", ok, "dx " + a + ", dweight " + b);
  } catch (const clap::DnnUnsupportedError &e) {
    skip(name + " backward", e.what());
  } catch (const std::exception &e) {
    report(name + " backward", false, e.what());
  }
}

void checkChannelSoftmax(clap::IDnnBackend &backend, clap_example::Device &dev,
                         std::int64_t N, std::int64_t C, std::int64_t H,
                         std::int64_t W, bool nhwc, bool log_softmax) {
  const std::string name = std::string(log_softmax ? "LogSoftmax" : "Softmax") +
                           " Float32 " + (nhwc ? "NHWC " : "NCHW ") +
                           shapeName({N, C, H, W}) + " axis 1";
  const std::vector<std::int64_t> dims = {N, C, H, W};
  const std::vector<std::int64_t> strides =
      nhwc ? std::vector<std::int64_t>{H * W * C, 1, W * C, C}
           : std::vector<std::int64_t>{C * H * W, H * W, W, 1};
  clap::TensorDesc d(clap::DataType::Float32, dims, strides);
  clap::SoftmaxDesc sm;
  sm.axis = 1;
  sm.log_softmax = log_softmax;

  const auto s =
      backend.supports(clap::DnnCapabilityQuery::forSoftmax(
                           clap::DnnOperation::SoftmaxForward, sm, d),
                       dev.ctx);
  if (!s) {
    skip(name, s.reason);
    return;
  }

  const std::size_t n = d.elements();
  const auto x = pattern(n, 2.0f, 0.3f, 0.0f);
  const auto dy = pattern(n, 1.0f, 1.1f, 0.2f);
  std::vector<double> ry(n), rdx(n);
  for (std::int64_t b = 0; b < N; ++b)
    for (std::int64_t h = 0; h < H; ++h)
      for (std::int64_t w = 0; w < W; ++w) {
        auto at = [&](std::int64_t c) {
          return static_cast<std::size_t>(b * strides[0] + c * strides[1] +
                                          h * strides[2] + w * strides[3]);
        };
        double mx = x[at(0)];
        for (std::int64_t c = 1; c < C; ++c)
          mx = std::max(mx, static_cast<double>(x[at(c)]));
        double sum = 0.0;
        for (std::int64_t c = 0; c < C; ++c)
          sum += std::exp(x[at(c)] - mx);
        for (std::int64_t c = 0; c < C; ++c)
          ry[at(c)] = log_softmax ? x[at(c)] - mx - std::log(sum)
                                  : std::exp(x[at(c)] - mx) / sum;
        double acc = 0.0;
        for (std::int64_t c = 0; c < C; ++c)
          acc += log_softmax ? dy[at(c)] : dy[at(c)] * ry[at(c)];
        for (std::int64_t c = 0; c < C; ++c)
          rdx[at(c)] = log_softmax ? dy[at(c)] - std::exp(ry[at(c)]) * acc
                                   : ry[at(c)] * (dy[at(c)] - acc);
      }

  void *X = dev.uploadVector(x);
  void *Y = dev.allocate(d.bytes());
  try {
    backend.softmaxForward(sm, d, X, d, Y, dev.ctx);
    std::string detail;
    report(name + " forward",
           close(dev.downloadVector<float>(Y, n), ry, 2.0e-5, detail), detail);
  } catch (const clap::DnnUnsupportedError &e) {
    skip(name + " forward", e.what());
    return;
  } catch (const std::exception &e) {
    report(name + " forward", false, e.what());
    return;
  }

  const auto sb =
      backend.supports(clap::DnnCapabilityQuery::forSoftmax(
                           clap::DnnOperation::SoftmaxBackward, sm, d),
                       dev.ctx);
  if (!sb) {
    skip(name + " backward", sb.reason);
    return;
  }

  std::vector<float> yv(n);
  for (std::size_t i = 0; i < n; ++i)
    yv[i] = static_cast<float>(ry[i]);
  void *YR = dev.uploadVector(yv);
  void *DY = dev.uploadVector(dy);
  void *DX = dev.allocate(d.bytes());
  try {
    backend.softmaxBackward(sm, d, YR, d, DY, d, DX, dev.ctx);
    std::string detail;
    report(name + " backward",
           close(dev.downloadVector<float>(DX, n), rdx, 1.0e-4, detail),
           detail);
  } catch (const clap::DnnUnsupportedError &e) {
    skip(name + " backward", e.what());
  } catch (const std::exception &e) {
    report(name + " backward", false, e.what());
  }
}

} // namespace

int main() {
  auto backend = clap::createDnnBackend();
  clap_example::Device dev(*backend);

  std::cout << "Backend: " << backend->name() << "  execution: "
            << clap::executionBackendName(backend->executionBackend())
            << "\n\n";

  for (const auto &dims :
       std::vector<std::vector<std::int64_t>>{{6, 8},
                                              {4, 768},
                                              {3, 1000},
                                              {2, 3, 4097},
                                              {2000, 64},
                                              {1, 33},
                                              {2, 2, 5, 130},
                                              {2, 2, 2, 3, 40},
                                              {8, 64, 768}})
    checkLayerNorm(*backend, dev, dims);

  for (const auto &dims : std::vector<std::vector<std::int64_t>>{
           {4, 768}, {2, 3, 130}, {2, 2, 5, 130}, {2, 2, 2, 3, 40}})
    checkRmsNorm(*backend, dev, dims);

  for (bool log_softmax : {false, true}) {
    checkChannelSoftmax(*backend, dev, 2, 5, 3, 4, true, log_softmax);
    checkChannelSoftmax(*backend, dev, 2, 5, 3, 4, false, log_softmax);
    checkChannelSoftmax(*backend, dev, 1, 7, 2, 3, true, log_softmax);
    checkChannelSoftmax(*backend, dev, 4, 64, 8, 8, true, log_softmax);
    checkChannelSoftmax(*backend, dev, 4, 64, 8, 8, false, log_softmax);
  }

  std::cout << "\nSummary: " << g_pass << " passed, " << g_fail << " failed, "
            << g_skip << " skipped (unsupported natively)\n";
  return g_fail == 0 ? 0 : 1;
}
