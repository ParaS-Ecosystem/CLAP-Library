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

#include "clap/miopen_backend.hpp"
#include "clap/dnn_dyn_backends.hpp"

#include "clap/dnn_contract_utils.hpp"
#include "clap/dnn_eltwise_kernels.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace clap {
namespace {
using namespace abi;
void check(miopenStatus_t s, const char *what) {
  if (s == miopenStatusNotImplemented || s == miopenStatusUnsupportedOp)
    throw DnnUnsupportedError(
        std::string("CLAP_DNN MIOpen: no native support in ") + what +
        " status=" + std::to_string(s));
  if (s != miopenStatusSuccess)
    throw std::runtime_error(std::string("MIOpen call failed: ") + what +
                             " status=" + std::to_string(s));
}
void checkHip(hipError_t s, const char *what) {
  if (s != 0)
    throw std::runtime_error(std::string("HIP call failed: ") + what +
                             " status=" + std::to_string(s));
}
miopenDataType_t miopenType(DataType t) {
  switch (t) {
  case DataType::Float32:
    return miopenFloat;
  case DataType::Float16:
    return miopenHalf;
  case DataType::BFloat16:
    return miopenBFloat16;
  }
  return miopenFloat;
}
int toInt(std::int64_t v, const char *what) {
  if (v < 0 || v > INT_MAX)
    throw DnnUnsupportedError(
        std::string("CLAP_DNN MIOpen ") + what +
        ": tensor extent or stride does not fit the MIOpen int descriptor");
  return (int)v;
}
struct Tensor {
  miopenTensorDescriptor_t v{};
  explicit Tensor(const TensorDesc &d) {
    if (d.dims.empty() || d.dims.size() > 5)
      throw DnnUnsupportedError("CLAP_DNN MIOpen: tensors must have rank 1..5");
    const auto s = d.effectiveStrides();
    std::vector<int> dims, strides;
    for (std::size_t i = 0; i < d.dims.size(); ++i) {
      dims.push_back(toInt(d.dims[i], "Tensor"));
      strides.push_back(toInt(s[i], "Tensor"));
    }
    init(miopenType(d.type), dims, strides);
  }
  Tensor(DataType t, const std::vector<std::int64_t> &dims,
         const std::vector<std::int64_t> &strides) {
    std::vector<int> d32, s32;
    for (std::size_t i = 0; i < dims.size(); ++i) {
      d32.push_back(toInt(dims[i], "Tensor"));
      s32.push_back(toInt(strides[i], "Tensor"));
    }
    init(miopenType(t), d32, s32);
  }
  ~Tensor() {
    if (v)
      dnn_dyn::p_miopenDestroyTensorDescriptor(v);
  }
  Tensor(const Tensor &) = delete;
  Tensor &operator=(const Tensor &) = delete;

private:
  void init(miopenDataType_t type, const std::vector<int> &dims,
            const std::vector<int> &strides) {
    check(dnn_dyn::p_miopenCreateTensorDescriptor(&v),
          "miopenCreateTensorDescriptor");
    const miopenStatus_t s = dnn_dyn::p_miopenSetTensorDescriptor(
        v, type, (int)dims.size(), dims.data(), strides.data());
    if (s != miopenStatusSuccess) {
      dnn_dyn::p_miopenDestroyTensorDescriptor(v);
      v = nullptr;
      check(s, "miopenSetTensorDescriptor");
    }
  }
};
std::vector<std::int64_t> packedStrides(const std::vector<std::int64_t> &dims) {
  std::vector<std::int64_t> s(dims.size(), 1);
  std::int64_t running = 1;
  for (std::size_t i = dims.size(); i-- > 0;) {
    s[i] = running;
    running *= dims[i];
  }
  return s;
}
struct Conv {
  miopenConvolutionDescriptor_t v{};
  Conv(const ConvolutionDesc &c,
       miopenConvolutionMode_t mode = miopenConvolution) {
    check(dnn_dyn::p_miopenCreateConvolutionDescriptor(&v),
          "miopenCreateConvolutionDescriptor");
    check(dnn_dyn::p_miopenInitConvolutionDescriptor(
              v, mode, (int)c.pad_h, (int)c.pad_w, (int)c.stride_h,
              (int)c.stride_w, (int)c.dilation_h, (int)c.dilation_w),
          "miopenInitConvolutionDescriptor");
    if (c.groups != 1)
      check(dnn_dyn::p_miopenSetConvolutionGroupCount(v, (int)c.groups),
            "miopenSetConvolutionGroupCount");
  }
  ~Conv() {
    if (v)
      dnn_dyn::p_miopenDestroyConvolutionDescriptor(v);
  }
};
miopenActivationMode_t actMode(ActivationMode m) {
  if (m == ActivationMode::ReLU)
    return miopenActivationRELU;
  if (m == ActivationMode::Tanh)
    return miopenActivationTANH;
  if (m == ActivationMode::ELU)
    return miopenActivationELU;
  if (m == ActivationMode::ClippedReLU)
    return miopenActivationCLIPPEDRELU;
  if (m == ActivationMode::LeakyReLU)
    return miopenActivationLEAKYRELU;
  if (m == ActivationMode::Softplus)
    return miopenActivationSOFTRELU;
  if (m == ActivationMode::Abs)
    return miopenActivationABS;
  return miopenActivationLOGISTIC;
}
struct Act {
  miopenActivationDescriptor_t v{};
  explicit Act(const ActivationDesc &a) {
    check(dnn_dyn::p_miopenCreateActivationDescriptor(&v),
          "miopenCreateActivationDescriptor");
    miopenActivationMode_t m = actMode(a.mode);
    check(dnn_dyn::p_miopenSetActivationDescriptor(
              v, m, a.mode == ActivationMode::SiLU ? 0.0 : a.alpha, 0, 0),
          "miopenSetActivationDescriptor");
  }
  ~Act() {
    if (v)
      dnn_dyn::p_miopenDestroyActivationDescriptor(v);
  }
};
miopenPoolingMode_t poolMode(PoolingMode m) {
  if (m == PoolingMode::Max)
    return miopenPoolingMax;
  if (m == PoolingMode::AverageExcludePadding)
    return miopenPoolingAverage;
  return miopenPoolingAverageInclusive;
}
struct Pool {
  miopenPoolingDescriptor_t v{};
  explicit Pool(const PoolingDesc &p) {
    check(dnn_dyn::p_miopenCreatePoolingDescriptor(&v),
          "miopenCreatePoolingDescriptor");
    check(dnn_dyn::p_miopenSet2dPoolingDescriptor(
              v, poolMode(p.mode), (int)p.window_h, (int)p.window_w,
              (int)p.pad_h, (int)p.pad_w, (int)p.stride_h, (int)p.stride_w),
          "miopenSet2dPoolingDescriptor");
  }
  ~Pool() {
    if (v)
      dnn_dyn::p_miopenDestroyPoolingDescriptor(v);
  }
};
struct Buf {
  void *p{};
  std::size_t n{};
  explicit Buf(std::size_t bytes) : n(bytes) {
    if (n)
      checkHip(dnn_dyn::p_hipMalloc(&p, n), "hipMalloc");
  }
  ~Buf() {
    if (p)
      dnn_dyn::p_hipFree(p);
  }
  void h2d(const void *src) {
    if (n)
      checkHip(dnn_dyn::p_hipMemcpy(p, src, n, hipMemcpyHostToDevice),
               "hipMemcpy H2D");
  }
  void d2h(void *dst) {
    if (n)
      checkHip(dnn_dyn::p_hipMemcpy(dst, p, n, hipMemcpyDeviceToHost),
               "hipMemcpy D2H");
  }
};
struct Scratch {
  hipStream_t stream{};
  char *base{};
  std::size_t capacity{};
  std::size_t offset{};
  std::vector<void *> owned;
  explicit Scratch(const ExecutionContext &ctx)
      : stream(ctx.stream), base(static_cast<char *>(ctx.workspace)),
        capacity(ctx.workspace ? ctx.workspace_bytes : 0) {}
  ~Scratch() {
    for (void *p : owned)
      dnn_dyn::p_hipFreeAsync(p, stream);
  }
  Scratch(const Scratch &) = delete;
  Scratch &operator=(const Scratch &) = delete;
  void *get(std::size_t bytes) {
    if (!bytes)
      return nullptr;
    const std::size_t aligned = (offset + 255) & ~static_cast<std::size_t>(255);
    if (base && aligned + bytes <= capacity) {
      offset = aligned + bytes;
      return base + aligned;
    }
    void *p = nullptr;
    checkHip(dnn_dyn::p_hipMallocAsync(&p, bytes, stream), "hipMallocAsync");
    owned.push_back(p);
    return p;
  }
};
std::size_t bytes(const TensorDesc &d) {
  if (d.type != DataType::Float32)
    throw std::runtime_error(
        "CLAP_DNN MIOpen: the float* host API requires Float32 descriptors; "
        "use the ExecutionContext overloads for Float16/BFloat16");
  return d.bytes();
}
TensorDesc channelDesc(const TensorDesc &d) {
  return TensorDesc({1, d.dims.at(1), 1, 1});
}
ExecutionContext legacyContext() { return ExecutionContext::rocm(nullptr); }
void syncLegacy() {
  checkHip(dnn_dyn::p_hipStreamSynchronize(nullptr), "hipStreamSynchronize");
}
void requireRocm(const ExecutionContext &ctx, const char *operation) {
  dnn_contract::requireBackend(ctx, ExecutionBackend::ROCM, "MIOpen",
                               operation);
}
struct Handle {
  std::lock_guard<std::recursive_mutex> lock;
  miopenHandle_t v{};
  Handle(std::recursive_mutex &m, std::map<int, miopenHandle_t> &handles,
         const ExecutionContext &ctx)
      : lock(m) {
    int device = 0;
    checkHip(dnn_dyn::p_hipGetDevice(&device), "hipGetDevice");
    auto it = handles.find(device);
    if (it == handles.end()) {
      miopenHandle_t h = nullptr;
      check(dnn_dyn::p_miopenCreate(&h), "miopenCreate");
      it = handles.emplace(device, h).first;
    }
    v = it->second;
    check(dnn_dyn::p_miopenSetStream(v, ctx.stream), "miopenSetStream");
  }
};
using ConvAlgoCache = std::map<std::string, miopenConvAlgoPerf_t>;
std::string convKey(const char *direction, miopenHandle_t h,
                    miopenConvolutionMode_t mode, const ConvolutionDesc &c,
                    std::initializer_list<const TensorDesc *> tensors) {
  std::ostringstream k;
  k << direction << '|' << h << '|' << mode << '|' << c.pad_h << ',' << c.pad_w
    << ',' << c.stride_h << ',' << c.stride_w << ',' << c.dilation_h << ','
    << c.dilation_w << ',' << c.groups;
  for (const TensorDesc *t : tensors) {
    k << '|' << static_cast<int>(t->type);
    for (auto d : t->dims)
      k << ',' << d;
    k << ':';
    for (auto st : t->effectiveStrides())
      k << ',' << st;
  }
  return k.str();
}
template <class Size, class Find, class Run>
void runConvolution(ConvAlgoCache &cache, const ExecutionContext &ctx,
                    const std::string &key, const char *what, Size size,
                    Find find, Run run) {
  Scratch scratch(ctx);
  auto it = cache.find(key);
  if (it == cache.end()) {
    std::size_t bytes = 0;
    check(size(&bytes), what);
    void *ws = scratch.get(bytes);
    miopenConvAlgoPerf_t perf[4] = {};
    int count = 0;
    check(find(4, &count, perf, ws, bytes), what);
    if (count < 1)
      throw std::runtime_error(std::string("CLAP_DNN MIOpen: ") + what +
                               " Find returned no algorithm");
    it = cache.emplace(key, perf[0]).first;
  }
  check(run(it->second.algo, scratch.get(it->second.memory), it->second.memory),
        what);
}
void forwardConvolution(ConvAlgoCache &cache, const ExecutionContext &ctx,
                        miopenHandle_t h, miopenConvolutionMode_t mode,
                        const ConvolutionDesc &c, const TensorDesc &xd,
                        const Tensor &Xd, const void *x, const TensorDesc &wd,
                        const Tensor &Wd, const void *w, const Conv &cd,
                        const TensorDesc &yd, const Tensor &Yd, void *y,
                        const char *what) {
  const float a = 1, b = 0;
  runConvolution(
      cache, ctx, convKey("fwd", h, mode, c, {&xd, &wd, &yd}), what,
      [&](std::size_t *bytes) {
        return dnn_dyn::p_miopenConvolutionForwardGetWorkSpaceSize(
            h, Wd.v, Xd.v, cd.v, Yd.v, bytes);
      },
      [&](int n, int *count, miopenConvAlgoPerf_t *perf, void *ws,
          std::size_t bytes) {
        return dnn_dyn::p_miopenFindConvolutionForwardAlgorithm(
            h, Xd.v, x, Wd.v, w, cd.v, Yd.v, y, n, count, perf, ws, bytes,
            false);
      },
      [&](int algo, void *ws, std::size_t bytes) {
        return dnn_dyn::p_miopenConvolutionForward(
            h, &a, Xd.v, x, Wd.v, w, cd.v, algo, &b, Yd.v, y, ws, bytes);
      });
}
const char *hipHalfConversions() {
  return R"KERNEL(
__device__ __forceinline__ float clapHalfToFloat(unsigned short h) {
  return (float)__builtin_bit_cast(_Float16, h);
}

__device__ __forceinline__ unsigned short clapFloatToHalf(float f) {
  return __builtin_bit_cast(unsigned short, (_Float16)f);
}

__device__ __forceinline__ float clapBitsToFloat(unsigned int u) {
  return __builtin_bit_cast(float, u);
}

__device__ __forceinline__ unsigned int clapFloatToBits(float f) {
  return __builtin_bit_cast(unsigned int, f);
}
)KERNEL";
}
struct EltwiseModule {
  hipModule_t module = nullptr;
  std::map<std::string, hipFunction_t> functions;
};
using EltwiseModules = std::map<int, EltwiseModule>;
hipModule_t compileEltwiseModule() {
  if (!dnn_dyn::loadHipJit())
    throw DnnUnsupportedError(
        std::string("CLAP_DNN MIOpen: HIP runtime compilation is "
                    "unavailable: ") +
        dnn_dyn::lastError());
  const std::string source =
      std::string(hipHalfConversions()) + dnn_kernels::eltwiseKernelSource();
  const char *opts[] = {"-O3"};
  hiprtcProgram prog = nullptr;
  if (dnn_dyn::p_hiprtcCreateProgram(&prog, source.c_str(), "clap_eltwise.hip",
                                     0, nullptr, nullptr) != HIPRTC_SUCCESS)
    throw std::runtime_error("hiprtcCreateProgram failed for the CLAP "
                             "elementwise kernels");
  if (dnn_dyn::p_hiprtcCompileProgram(prog, 1, opts) != HIPRTC_SUCCESS) {
    std::size_t log_size = 0;
    dnn_dyn::p_hiprtcGetProgramLogSize(prog, &log_size);
    std::vector<char> log(log_size + 1, '\0');
    if (log_size)
      dnn_dyn::p_hiprtcGetProgramLog(prog, log.data());
    dnn_dyn::p_hiprtcDestroyProgram(&prog);
    throw std::runtime_error(
        std::string("hiprtc compilation of the CLAP elementwise kernels "
                    "failed: ") +
        log.data());
  }
  std::size_t code_size = 0;
  std::vector<char> code;
  if (dnn_dyn::p_hiprtcGetCodeSize(prog, &code_size) == HIPRTC_SUCCESS &&
      code_size) {
    code.resize(code_size);
    if (dnn_dyn::p_hiprtcGetCode(prog, code.data()) != HIPRTC_SUCCESS)
      code.clear();
  }
  dnn_dyn::p_hiprtcDestroyProgram(&prog);
  if (code.empty())
    throw std::runtime_error("hiprtcGetCode failed for the CLAP elementwise "
                             "kernels");
  hipModule_t module = nullptr;
  checkHip(dnn_dyn::p_hipModuleLoadData(&module, code.data()),
           "hipModuleLoadData(CLAP elementwise kernels)");
  return module;
}
hipFunction_t eltwiseFunction(EltwiseModules &modules,
                              const std::string &name) {
  int device = 0;
  checkHip(dnn_dyn::p_hipGetDevice(&device), "hipGetDevice");
  EltwiseModule &m = modules[device];
  if (!m.module)
    m.module = compileEltwiseModule();
  const auto it = m.functions.find(name);
  if (it != m.functions.end())
    return it->second;
  hipFunction_t f = nullptr;
  checkHip(dnn_dyn::p_hipModuleGetFunction(&f, m.module, name.c_str()),
           "hipModuleGetFunction");
  m.functions.emplace(name, f);
  return f;
}
const char *eltwiseSuffix(DataType type) {
  switch (type) {
  case DataType::Float32:
    return "f32";
  case DataType::Float16:
    return "f16";
  case DataType::BFloat16:
    return "bf16";
  }
  return "f32";
}
bool aligned16(const void *p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0;
}
void launchEltwise(EltwiseModules &modules, const char *op, DataType type,
                   const ExecutionContext &ctx, const void *a, const void *b,
                   void *out, std::size_t n) {
  const std::string name =
      std::string("clap_") + op + "_" + eltwiseSuffix(type);
  hipFunction_t f = eltwiseFunction(modules, name);
  long long count = static_cast<long long>(n);
  int vec = aligned16(a) && aligned16(out) && (!b || aligned16(b)) ? 1 : 0;
  const long long per = 16 / static_cast<long long>(dataTypeSize(type));
  const long long items = vec ? std::max(count / per, count % per) : count;
  const long long blocks =
      std::min<long long>(std::max<long long>((items + 255) / 256, 1), 65535);
  void *pa = const_cast<void *>(a);
  void *pb = const_cast<void *>(b);
  void *po = out;
  void *unary[] = {&pa, &po, &count, &vec};
  void *binary[] = {&pa, &pb, &po, &count, &vec};
  checkHip(dnn_dyn::p_hipModuleLaunchKernel(f, static_cast<unsigned>(blocks), 1,
                                            1, 256, 1, 1, 0, ctx.stream,
                                            b ? binary : unary, nullptr),
           "hipModuleLaunchKernel");
}
bool packedSameType(std::initializer_list<const TensorDesc *> tensors) {
  const TensorDesc *first = *tensors.begin();
  for (const TensorDesc *t : tensors) {
    if (!t->isPacked() || t->type != first->type)
      return false;
  }
  return true;
}
} // namespace

namespace miopen_detail {
struct DropoutState {
  miopenDropoutDescriptor_t desc = nullptr;
  void *states = nullptr;
  void *initial = nullptr;
  std::size_t bytes = 0;
  float probability = 0.0f;
  std::uint64_t seed = 0;
  bool ready = false;
  bool fresh = false;
};
using DropoutCache = std::map<std::pair<int, void *>, DropoutState>;
DropoutState &cachedDropout(DropoutCache &cache, miopenHandle_t h,
                            const ExecutionContext &ctx, const DropoutDesc &d) {
  int device = 0;
  checkHip(dnn_dyn::p_hipGetDevice(&device), "hipGetDevice");
  DropoutState &s = cache[{device, ctx.stream}];
  if (!s.desc)
    check(dnn_dyn::p_miopenCreateDropoutDescriptor(&s.desc),
          "miopenCreateDropoutDescriptor");
  if (!s.states) {
    std::size_t bytes = 0;
    check(dnn_dyn::p_miopenDropoutGetStatesSize(h, &bytes),
          "miopenDropoutGetStatesSize");
    void *states = nullptr;
    void *initial = nullptr;
    checkHip(dnn_dyn::p_hipMalloc(&states, bytes), "hipMalloc(dropout states)");
    const hipError_t status = dnn_dyn::p_hipMalloc(&initial, bytes);
    if (status != 0) {
      dnn_dyn::p_hipFree(states);
      checkHip(status, "hipMalloc(dropout initial states)");
    }
    s.states = states;
    s.initial = initial;
    s.bytes = bytes;
    s.ready = false;
  }
  if (!s.ready || s.probability != d.probability || s.seed != d.seed) {
    s.ready = false;
    check(dnn_dyn::p_miopenSetDropoutDescriptor(s.desc, h, d.probability,
                                                s.states, s.bytes, d.seed,
                                                false, false, 0),
          "miopenSetDropoutDescriptor");
    checkHip(dnn_dyn::p_hipMemcpyAsync(s.initial, s.states, s.bytes,
                                       hipMemcpyDeviceToDevice, ctx.stream),
             "hipMemcpyAsync(save dropout states)");
    s.probability = d.probability;
    s.seed = d.seed;
    s.ready = true;
    s.fresh = true;
  }
  return s;
}
struct MhaSolution {
  miopenSolution_t solution = nullptr;
  std::size_t workspace = 0;
  ~MhaSolution() {
    if (solution && dnn_dyn::p_miopenDestroySolution)
      dnn_dyn::p_miopenDestroySolution(solution);
  }
};
} // namespace miopen_detail

struct MiOpenBackend::NativeState {
  std::recursive_mutex mutex;
  std::map<int, miopenHandle_t> handles;
  std::map<std::string, std::unique_ptr<miopen_detail::MhaSolution>> mha;
  std::map<int, void *> mha_constants;
  ConvAlgoCache conv_algos;
  miopen_detail::DropoutCache dropouts;
  EltwiseModules eltwise;

  ~NativeState() {
    mha.clear();
    for (auto &m : eltwise)
      if (m.second.module && dnn_dyn::p_hipModuleUnload)
        dnn_dyn::p_hipModuleUnload(m.second.module);
    for (auto &d : dropouts) {
      if (d.second.desc && dnn_dyn::p_miopenDestroyDropoutDescriptor)
        dnn_dyn::p_miopenDestroyDropoutDescriptor(d.second.desc);
      if (dnn_dyn::p_hipFree) {
        if (d.second.states)
          dnn_dyn::p_hipFree(d.second.states);
        if (d.second.initial)
          dnn_dyn::p_hipFree(d.second.initial);
      }
    }
    for (auto &c : mha_constants)
      if (c.second && dnn_dyn::p_hipFree)
        dnn_dyn::p_hipFree(c.second);
    for (auto &h : handles)
      if (h.second && dnn_dyn::p_miopenDestroy)
        dnn_dyn::p_miopenDestroy(h.second);
  }
};

MiOpenBackend::MiOpenBackend() {
  if (!dnn_dyn::loadHipAndMiopen())
    throw std::runtime_error(std::string("MIOpen/AMD runtime load failed: ") +
                             dnn_dyn::lastError());
  native_.reset(new NativeState());
}
MiOpenBackend::~MiOpenBackend() = default;

const char *MiOpenBackend::name() const noexcept { return "MIOpen/AMD"; }

ExecutionBackend MiOpenBackend::executionBackend() const noexcept {
  return ExecutionBackend::ROCM;
}

void MiOpenBackend::convolutionForward(const TensorDesc &xd, const float *x,
                                       const TensorDesc &wd, const float *w,
                                       const ConvolutionDesc &c,
                                       const TensorDesc &yd, float *y) {
  std::cerr
      << "[MY CLAP] ROCm convolution called through MIOpen function pointers\n";
  Buf X(bytes(xd)), W(bytes(wd)), Y(bytes(yd));
  X.h2d(x);
  W.h2d(w);
  convolutionForward(xd, X.p, wd, W.p, c, yd, Y.p, legacyContext());
  syncLegacy();
  Y.d2h(y);
}

void MiOpenBackend::convolutionBackwardData(const TensorDesc &dyd,
                                            const float *dy,
                                            const TensorDesc &wd,
                                            const float *w,
                                            const ConvolutionDesc &c,
                                            const TensorDesc &dxd, float *dx) {
  Buf DY(bytes(dyd)), W(bytes(wd)), DX(bytes(dxd));
  DY.h2d(dy);
  W.h2d(w);
  convolutionBackwardData(dyd, DY.p, wd, W.p, c, dxd, DX.p, legacyContext());
  syncLegacy();
  DX.d2h(dx);
}

void MiOpenBackend::convolutionBackwardWeights(
    const TensorDesc &xd, const float *x, const TensorDesc &dyd,
    const float *dy, const ConvolutionDesc &c, const TensorDesc &dwd,
    float *dw) {
  Buf X(bytes(xd)), DY(bytes(dyd)), DW(bytes(dwd));
  X.h2d(x);
  DY.h2d(dy);
  convolutionBackwardWeights(xd, X.p, dyd, DY.p, c, dwd, DW.p, legacyContext());
  syncLegacy();
  DW.d2h(dw);
}

void MiOpenBackend::activationForward(const ActivationDesc &a,
                                      const TensorDesc &xd, const float *x,
                                      const TensorDesc &yd, float *y) {
  Buf X(bytes(xd)), Y(bytes(yd));
  X.h2d(x);
  activationForward(a, xd, X.p, yd, Y.p, legacyContext());
  syncLegacy();
  Y.d2h(y);
}

void MiOpenBackend::activationBackward(const ActivationDesc &a,
                                       const TensorDesc &xd, const float *x,
                                       const TensorDesc &dyd, const float *dy,
                                       const TensorDesc &dxd, float *dx) {
  Buf X(bytes(xd)), DY(bytes(dyd)), DX(bytes(dxd));
  X.h2d(x);
  DY.h2d(dy);
  activationBackward(a, xd, X.p, dyd, DY.p, dxd, DX.p, legacyContext());
  syncLegacy();
  DX.d2h(dx);
}

void MiOpenBackend::poolingForward(const PoolingDesc &p, const TensorDesc &xd,
                                   const float *x, const TensorDesc &yd,
                                   float *y) {
  Buf X(bytes(xd)), Y(bytes(yd));
  X.h2d(x);
  poolingForward(p, xd, X.p, yd, Y.p, legacyContext());
  syncLegacy();
  Y.d2h(y);
}

void MiOpenBackend::poolingBackward(const PoolingDesc &p, const TensorDesc &xd,
                                    const float *x, const TensorDesc &yd,
                                    const float *y, const TensorDesc &dyd,
                                    const float *dy, const TensorDesc &dxd,
                                    float *dx) {
  Buf X(bytes(xd)), Y(bytes(yd)), DY(bytes(dyd)), DX(bytes(dxd));
  X.h2d(x);
  Y.h2d(y);
  DY.h2d(dy);
  poolingBackward(p, xd, X.p, yd, Y.p, dyd, DY.p, dxd, DX.p, legacyContext());
  syncLegacy();
  DX.d2h(dx);
}

void MiOpenBackend::softmaxForward(const TensorDesc &xd, const float *x,
                                   const TensorDesc &yd, float *y) {
  Buf X(bytes(xd)), Y(bytes(yd));
  X.h2d(x);
  SoftmaxDesc softmax;
  softmax.axis = 1;
  softmaxForward(softmax, xd, X.p, yd, Y.p, legacyContext());
  syncLegacy();
  Y.d2h(y);
}

void MiOpenBackend::softmaxBackward(const TensorDesc &yd, const float *y,
                                    const TensorDesc &dyd, const float *dy,
                                    const TensorDesc &dxd, float *dx) {
  Buf Y(bytes(yd)), DY(bytes(dyd)), DX(bytes(dxd));
  Y.h2d(y);
  DY.h2d(dy);
  SoftmaxDesc softmax;
  softmax.axis = 1;
  softmaxBackward(softmax, yd, Y.p, dyd, DY.p, dxd, DX.p, legacyContext());
  syncLegacy();
  DX.d2h(dx);
}

void MiOpenBackend::batchNormForwardTraining(const BatchNormDesc &bn,
                                             const TensorDesc &xd,
                                             const float *x, const float *scale,
                                             const float *bias, float *rm,
                                             float *rv, float *sm, float *sv,
                                             const TensorDesc &yd, float *y) {
  TensorDesc cd = channelDesc(xd);
  Buf X(bytes(xd)), Y(bytes(yd)), S(bytes(cd)), B(bytes(cd)), RM(bytes(cd)),
      RV(bytes(cd)), SM(bytes(cd)), SV(bytes(cd));
  X.h2d(x);
  S.h2d(scale);
  B.h2d(bias);
  if (rm)
    RM.h2d(rm);
  if (rv)
    RV.h2d(rv);
  batchNormForwardTraining(bn, xd, X.p, S.p, B.p, RM.p, RV.p, SM.p, SV.p, yd,
                           Y.p, legacyContext());
  syncLegacy();
  Y.d2h(y);
  if (rm)
    RM.d2h(rm);
  if (rv)
    RV.d2h(rv);
  SM.d2h(sm);
  SV.d2h(sv);
}

void MiOpenBackend::batchNormForwardInference(
    const BatchNormDesc &bn, const TensorDesc &xd, const float *x,
    const float *scale, const float *bias, const float *mean, const float *var,
    const TensorDesc &yd, float *y) {
  TensorDesc cd = channelDesc(xd);
  Buf X(bytes(xd)), Y(bytes(yd)), S(bytes(cd)), B(bytes(cd)), M(bytes(cd)),
      V(bytes(cd));
  X.h2d(x);
  S.h2d(scale);
  B.h2d(bias);
  M.h2d(mean);
  V.h2d(var);
  batchNormForwardInference(bn, xd, X.p, S.p, B.p, M.p, V.p, yd, Y.p,
                            legacyContext());
  syncLegacy();
  Y.d2h(y);
}

void MiOpenBackend::batchNormBackward(const BatchNormDesc &bn,
                                      const TensorDesc &xd, const float *x,
                                      const TensorDesc &dyd, const float *dy,
                                      const float *scale, const float *mean,
                                      const float *var, const TensorDesc &dxd,
                                      float *dx, float *ds, float *db) {
  TensorDesc cd = channelDesc(xd);
  Buf X(bytes(xd)), DY(bytes(dyd)), DX(bytes(dxd)), S(bytes(cd)), M(bytes(cd)),
      V(bytes(cd)), DS(bytes(cd)), DB(bytes(cd));
  X.h2d(x);
  DY.h2d(dy);
  S.h2d(scale);
  M.h2d(mean);
  V.h2d(var);
  batchNormBackward(bn, xd, X.p, dyd, DY.p, S.p, M.p, V.p, dxd, DX.p, DS.p,
                    DB.p, legacyContext());
  syncLegacy();
  DX.d2h(dx);
  DS.d2h(ds);
  DB.d2h(db);
}

void MiOpenBackend::convolutionBackwardBias(const TensorDesc &dyd,
                                            const float *dy,
                                            const TensorDesc &dbd, float *db) {
  Buf DY(bytes(dyd)), DB(bytes(dbd));
  DY.h2d(dy);
  convolutionBackwardBias(dyd, DY.p, dbd, DB.p, legacyContext());
  syncLegacy();
  DB.d2h(db);
}

void MiOpenBackend::convolutionTransposeForward(
    const TensorDesc &xd, const float *x, const TensorDesc &wd, const float *w,
    const ConvolutionDesc &c, const TensorDesc &yd, float *y) {
  Buf X(bytes(xd)), W(bytes(wd)), Y(bytes(yd));
  X.h2d(x);
  W.h2d(w);
  convolutionTransposeForward(xd, X.p, wd, W.p, c, yd, Y.p, legacyContext());
  syncLegacy();
  Y.d2h(y);
}

void MiOpenBackend::convolutionTransposeBackwardData(
    const TensorDesc &dyd, const float *dy, const TensorDesc &wd,
    const float *w, const ConvolutionDesc &c, const TensorDesc &dxd,
    float *dx) {
  Buf DY(bytes(dyd)), W(bytes(wd)), DX(bytes(dxd));
  DY.h2d(dy);
  W.h2d(w);
  convolutionTransposeBackwardData(dyd, DY.p, wd, W.p, c, dxd, DX.p,
                                   legacyContext());
  syncLegacy();
  DX.d2h(dx);
}

void MiOpenBackend::convolutionTransposeBackwardWeights(
    const TensorDesc &xd, const float *x, const TensorDesc &dyd,
    const float *dy, const ConvolutionDesc &c, const TensorDesc &dwd,
    float *dw) {
  Buf X(bytes(xd)), DY(bytes(dyd)), DW(bytes(dwd));
  X.h2d(x);
  DY.h2d(dy);
  convolutionTransposeBackwardWeights(xd, X.p, dyd, DY.p, c, dwd, DW.p,
                                      legacyContext());
  syncLegacy();
  DW.d2h(dw);
}

void MiOpenBackend::fusedConvolutionBiasActivation(
    const TensorDesc &xd, const float *x, const TensorDesc &wd, const float *w,
    const float *bias, const ConvolutionDesc &c, const ActivationDesc &a,
    const TensorDesc &yd, float *y) {
  TensorDesc bd = channelDesc(yd);
  Buf X(bytes(xd)), W(bytes(wd)), Y(bytes(yd)), B(bytes(bd));
  X.h2d(x);
  W.h2d(w);
  B.h2d(bias);
  fusedConvolutionBiasActivation(xd, X.p, wd, W.p, B.p, c, a, yd, Y.p,
                                 legacyContext());
  syncLegacy();
  Y.d2h(y);
}

void MiOpenBackend::layerNormForward(const LayerNormDesc &ln,
                                     const TensorDesc &xd, const float *x,
                                     const float *scale, const float *bias,
                                     const TensorDesc &yd, float *y,
                                     float *mean, float *rstd) {
  TensorDesc sd({(std::int64_t)xd.dims.back()});
  const std::size_t rows = xd.elements() / xd.dims.back();
  Buf X(bytes(xd)), Y(bytes(yd)), S(bytes(sd)), B(bytes(sd)),
      M(rows * sizeof(float)), R(rows * sizeof(float));
  X.h2d(x);
  S.h2d(scale);
  B.h2d(bias);
  layerNormForward(ln, xd, X.p, sd, S.p, B.p, yd, Y.p, M.p, R.p,
                   legacyContext());
  syncLegacy();
  Y.d2h(y);
  if (mean)
    M.d2h(mean);
  if (rstd)
    R.d2h(rstd);
}

void MiOpenBackend::layerNormBackward(const LayerNormDesc &ln,
                                      const TensorDesc &xd, const float *x,
                                      const TensorDesc &dyd, const float *dy,
                                      const float *scale, const float *mean,
                                      const float *rstd, const TensorDesc &dxd,
                                      float *dx, float *dscale, float *dbias) {
  TensorDesc sd({(std::int64_t)xd.dims.back()});
  const std::size_t rows = xd.elements() / xd.dims.back();
  Buf X(bytes(xd)), DY(bytes(dyd)), S(bytes(sd)), M(rows * sizeof(float)),
      R(rows * sizeof(float)), DX(bytes(dxd)), DS(bytes(sd)), DB(bytes(sd));
  X.h2d(x);
  DY.h2d(dy);
  S.h2d(scale);
  M.h2d(mean);
  R.h2d(rstd);
  layerNormBackward(ln, xd, X.p, dyd, DY.p, sd, S.p, M.p, R.p, dxd, DX.p, DS.p,
                    DB.p, legacyContext());
  syncLegacy();
  DX.d2h(dx);
  DS.d2h(dscale);
  DB.d2h(dbias);
}

void MiOpenBackend::dropoutForward(const DropoutDesc &dropout,
                                   const TensorDesc &xd, const float *x,
                                   const TensorDesc &yd, float *y,
                                   std::uint8_t *mask) {
  const std::size_t rs = dropoutReserveSpaceSize(xd, legacyContext());
  Buf reserve(rs), X(bytes(xd)), Y(bytes(yd));
  X.h2d(x);
  dropoutForward(dropout, xd, X.p, yd, Y.p, reserve.p, rs, legacyContext());
  syncLegacy();
  Y.d2h(y);
  if (mask) {
    std::vector<std::uint8_t> tmp(rs);
    reserve.d2h(tmp.data());
    std::copy_n(tmp.data(), std::min<std::size_t>(rs, xd.elements()), mask);
  }
}

void MiOpenBackend::dropoutBackward(const DropoutDesc &dropout,
                                    const TensorDesc &dyd, const float *dy,
                                    const std::uint8_t *mask,
                                    const TensorDesc &dxd, float *dx) {
  const std::size_t rs = dropoutReserveSpaceSize(dyd, legacyContext());
  Buf reserve(rs), DY(bytes(dyd)), DX(bytes(dxd));
  DY.h2d(dy);
  if (mask) {
    std::vector<std::uint8_t> tmp(rs, 0);
    std::copy_n(mask, std::min<std::size_t>(rs, dyd.elements()), tmp.data());
    reserve.h2d(tmp.data());
  }
  dropoutBackward(dropout, dyd, DY.p, reserve.p, rs, dxd, DX.p,
                  legacyContext());
  syncLegacy();
  DX.d2h(dx);
}
void MiOpenBackend::lrnForward(const LrnDesc &lrn, const TensorDesc &xd,
                               const float *x, const TensorDesc &yd, float *y) {
  Buf X(bytes(xd)), Y(bytes(yd));
  X.h2d(x);
  lrnForward(lrn, xd, X.p, yd, Y.p, legacyContext());
  syncLegacy();
  Y.d2h(y);
}

void MiOpenBackend::lrnBackward(const LrnDesc &lrn, const TensorDesc &xd,
                                const float *x, const TensorDesc &yd,
                                const float *y, const TensorDesc &dyd,
                                const float *dy, const TensorDesc &dxd,
                                float *dx) {
  Buf X(bytes(xd)), Y(bytes(yd)), DY(bytes(dyd)), DX(bytes(dxd));
  X.h2d(x);
  Y.h2d(y);
  DY.h2d(dy);
  lrnBackward(lrn, xd, X.p, yd, Y.p, dyd, DY.p, dxd, DX.p, legacyContext());
  syncLegacy();
  DX.d2h(dx);
}

void MiOpenBackend::tensorAdd(const TensorDesc &ad, const float *a,
                              const TensorDesc &bd, const float *b,
                              const TensorDesc &yd, float *y) {
  Buf A0(bytes(ad)), B0(bytes(bd)), C0(bytes(yd));
  A0.h2d(a);
  B0.h2d(b);
  tensorAdd(ad, A0.p, bd, B0.p, yd, C0.p, legacyContext());
  syncLegacy();
  C0.d2h(y);
}

void MiOpenBackend::tensorMultiply(const TensorDesc &ad, const float *a,
                                   const TensorDesc &bd, const float *b,
                                   const TensorDesc &yd, float *y) {
  Buf A0(bytes(ad)), B0(bytes(bd)), C0(bytes(yd));
  A0.h2d(a);
  B0.h2d(b);
  tensorMultiply(ad, A0.p, bd, B0.p, yd, C0.p, legacyContext());
  syncLegacy();
  C0.d2h(y);
}

void MiOpenBackend::tensorMin(const TensorDesc &ad, const float *a,
                              const TensorDesc &bd, const float *b,
                              const TensorDesc &yd, float *y) {
  Buf A0(bytes(ad)), B0(bytes(bd)), C0(bytes(yd));
  A0.h2d(a);
  B0.h2d(b);
  tensorMin(ad, A0.p, bd, B0.p, yd, C0.p, legacyContext());
  syncLegacy();
  C0.d2h(y);
}

void MiOpenBackend::tensorMax(const TensorDesc &ad, const float *a,
                              const TensorDesc &bd, const float *b,
                              const TensorDesc &yd, float *y) {
  Buf A0(bytes(ad)), B0(bytes(bd)), C0(bytes(yd));
  A0.h2d(a);
  B0.h2d(b);
  tensorMax(ad, A0.p, bd, B0.p, yd, C0.p, legacyContext());
  syncLegacy();
  C0.d2h(y);
}

void MiOpenBackend::tensorReduceSum(const TensorDesc &xd, const float *x,
                                    const TensorDesc &yd, float *y) {
  Buf X0(bytes(xd)), Y0(bytes(yd));
  X0.h2d(x);
  tensorReduceSum(xd, X0.p, yd, Y0.p, legacyContext());
  syncLegacy();
  Y0.d2h(y);
}

void MiOpenBackend::tensorReduceProduct(const TensorDesc &xd, const float *x,
                                        const TensorDesc &yd, float *y) {
  Buf X0(bytes(xd)), Y0(bytes(yd));
  X0.h2d(x);
  tensorReduceProduct(xd, X0.p, yd, Y0.p, legacyContext());
  syncLegacy();
  Y0.d2h(y);
}

void MiOpenBackend::tensorReduceMax(const TensorDesc &xd, const float *x,
                                    const TensorDesc &yd, float *y) {
  Buf X0(bytes(xd)), Y0(bytes(yd));
  X0.h2d(x);
  tensorReduceMax(xd, X0.p, yd, Y0.p, legacyContext());
  syncLegacy();
  Y0.d2h(y);
}

void MiOpenBackend::tensorReduceMin(const TensorDesc &xd, const float *x,
                                    const TensorDesc &yd, float *y) {
  Buf X0(bytes(xd)), Y0(bytes(yd));
  X0.h2d(x);
  tensorReduceMin(xd, X0.p, yd, Y0.p, legacyContext());
  syncLegacy();
  Y0.d2h(y);
}

void MiOpenBackend::tensorReduceMean(const TensorDesc &xd, const float *x,
                                     const TensorDesc &yd, float *y) {
  Buf X0(bytes(xd)), Y0(bytes(yd));
  X0.h2d(x);
  tensorReduceMean(xd, X0.p, yd, Y0.p, legacyContext());
  syncLegacy();
  Y0.d2h(y);
}

void MiOpenBackend::tensorReduceNorm1(const TensorDesc &xd, const float *x,
                                      const TensorDesc &yd, float *y) {
  Buf X0(bytes(xd)), Y0(bytes(yd));
  X0.h2d(x);
  tensorReduceNorm1(xd, X0.p, yd, Y0.p, legacyContext());
  syncLegacy();
  Y0.d2h(y);
}

void MiOpenBackend::tensorReduceNorm2(const TensorDesc &xd, const float *x,
                                      const TensorDesc &yd, float *y) {
  Buf X0(bytes(xd)), Y0(bytes(yd));
  X0.h2d(x);
  tensorReduceNorm2(xd, X0.p, yd, Y0.p, legacyContext());
  syncLegacy();
  Y0.d2h(y);
}

void MiOpenBackend::tensorReduceAmax(const TensorDesc &xd, const float *x,
                                     const TensorDesc &yd, float *y) {
  Buf X0(bytes(xd)), Y0(bytes(yd));
  X0.h2d(x);
  tensorReduceAmax(xd, X0.p, yd, Y0.p, legacyContext());
  syncLegacy();
  Y0.d2h(y);
}

void MiOpenBackend::tensorFill(const TensorDesc &yd, float *y, float value) {
  Buf Y0(bytes(yd));
  Y0.h2d(y);
  tensorFill(yd, Y0.p, value, legacyContext());
  syncLegacy();
  Y0.d2h(y);
}

void MiOpenBackend::tensorScale(const TensorDesc &yd, float *y, float alpha) {
  Buf Y0(bytes(yd));
  Y0.h2d(y);
  tensorScale(yd, Y0.p, alpha, legacyContext());
  syncLegacy();
  Y0.d2h(y);
}

void MiOpenBackend::biasAdd(const TensorDesc &xd, const float *x,
                            const TensorDesc &bd, const float *b,
                            const TensorDesc &yd, float *y) {
  Buf X0(bytes(xd)), B0(bytes(bd)), Y0(bytes(yd));
  X0.h2d(x);
  B0.h2d(b);
  biasAdd(xd, X0.p, bd, B0.p, yd, Y0.p, legacyContext());
  syncLegacy();
  Y0.d2h(y);
}

void MiOpenBackend::tensorSubtract(const TensorDesc &ad, const float *a,
                                   const TensorDesc &bd, const float *b,
                                   const TensorDesc &yd, float *y) {
  Buf A0(bytes(ad)), B0(bytes(bd)), C0(bytes(yd));
  A0.h2d(a);
  B0.h2d(b);
  tensorSubtract(ad, A0.p, bd, B0.p, yd, C0.p, legacyContext());
  syncLegacy();
  C0.d2h(y);
}

void MiOpenBackend::tensorScaledAdd(const TensorDesc &ad, const float *a,
                                    const TensorDesc &bd, const float *b,
                                    const TensorDesc &yd, float *y, float alpha,
                                    float beta) {
  Buf A0(bytes(ad)), B0(bytes(bd)), C0(bytes(yd));
  A0.h2d(a);
  B0.h2d(b);
  tensorScaledAdd(ad, A0.p, bd, B0.p, yd, C0.p, alpha, beta, legacyContext());
  syncLegacy();
  C0.d2h(y);
}

void MiOpenBackend::tensorLayoutTransform(const TensorDesc &xd, const float *x,
                                          const TensorDesc &yd, float *y) {
  Buf X0(bytes(xd)), Y0(bytes(yd));
  X0.h2d(x);
  tensorLayoutTransform(xd, X0.p, yd, Y0.p, legacyContext());
  syncLegacy();
  Y0.d2h(y);
}

void MiOpenBackend::nchwToNhwc(const TensorDesc &xd, const float *x,
                               const TensorDesc &yd, float *y) {
  Buf X0(bytes(xd)), Y0(bytes(yd));
  X0.h2d(x);
  nchwToNhwc(xd, X0.p, yd, Y0.p, legacyContext());
  syncLegacy();
  Y0.d2h(y);
}

void MiOpenBackend::nhwcToNchw(const TensorDesc &xd, const float *x,
                               const TensorDesc &yd, float *y) {
  Buf X0(bytes(xd)), Y0(bytes(yd));
  X0.h2d(x);
  nhwcToNchw(xd, X0.p, yd, Y0.p, legacyContext());
  syncLegacy();
  Y0.d2h(y);
}

void MiOpenBackend::convolutionForward(const TensorDesc &xd, const void *x,
                                       const TensorDesc &wd, const void *w,
                                       const ConvolutionDesc &c,
                                       const TensorDesc &yd, void *y,
                                       const ExecutionContext &ctx) {
  requireRocm(ctx, "convolutionForward");
  xd.require4d("convolutionForward");
  dnn_contract::validateConvolutionGroups(xd, wd, yd, c, "convolutionForward");
  Handle h(native_->mutex, native_->handles, ctx);
  Tensor Xd(xd), Wd(wd), Yd(yd);
  Conv cd(c);
  dnn_contract::trace(
      "ROCM", "convolutionForward",
      "miopenFindConvolutionForwardAlgorithm + miopenConvolutionForward");
  forwardConvolution(native_->conv_algos, ctx, h.v, miopenConvolution, c, xd,
                     Xd, x, wd, Wd, w, cd, yd, Yd, y,
                     "miopenConvolutionForward");
}

void MiOpenBackend::convolutionBackwardData(const TensorDesc &dyd,
                                            const void *dy,
                                            const TensorDesc &wd, const void *w,
                                            const ConvolutionDesc &c,
                                            const TensorDesc &dxd, void *dx,
                                            const ExecutionContext &ctx) {
  requireRocm(ctx, "convolutionBackwardData");
  dyd.require4d("convolutionBackwardData");
  dnn_contract::validateConvolutionGroups(dxd, wd, dyd, c,
                                          "convolutionBackwardData");
  Handle h(native_->mutex, native_->handles, ctx);
  Tensor DYd(dyd), Wd(wd), DXd(dxd);
  Conv cd(c);
  const float a = 1, b = 0;
  dnn_contract::trace("ROCM", "convolutionBackwardData",
                      "miopenFindConvolutionBackwardDataAlgorithm + "
                      "miopenConvolutionBackwardData");
  runConvolution(
      native_->conv_algos, ctx,
      convKey("bwd_data", h.v, miopenConvolution, c, {&dyd, &wd, &dxd}),
      "miopenConvolutionBackwardData",
      [&](std::size_t *bytes) {
        return dnn_dyn::p_miopenConvolutionBackwardDataGetWorkSpaceSize(
            h.v, DYd.v, Wd.v, cd.v, DXd.v, bytes);
      },
      [&](int n, int *count, miopenConvAlgoPerf_t *perf, void *ws,
          std::size_t bytes) {
        return dnn_dyn::p_miopenFindConvolutionBackwardDataAlgorithm(
            h.v, DYd.v, dy, Wd.v, w, cd.v, DXd.v, dx, n, count, perf, ws, bytes,
            false);
      },
      [&](int algo, void *ws, std::size_t bytes) {
        return dnn_dyn::p_miopenConvolutionBackwardData(
            h.v, &a, DYd.v, dy, Wd.v, w, cd.v, algo, &b, DXd.v, dx, ws, bytes);
      });
}

void MiOpenBackend::convolutionBackwardWeights(
    const TensorDesc &xd, const void *x, const TensorDesc &dyd, const void *dy,
    const ConvolutionDesc &c, const TensorDesc &dwd, void *dw,
    const ExecutionContext &ctx) {
  requireRocm(ctx, "convolutionBackwardWeights");
  xd.require4d("convolutionBackwardWeights");
  dnn_contract::validateConvolutionGroups(xd, dwd, dyd, c,
                                          "convolutionBackwardWeights");
  Handle h(native_->mutex, native_->handles, ctx);
  Tensor Xd(xd), DYd(dyd), DWd(dwd);
  Conv cd(c);
  const float a = 1, b = 0;
  dnn_contract::trace("ROCM", "convolutionBackwardWeights",
                      "miopenFindConvolutionBackwardWeightsAlgorithm + "
                      "miopenConvolutionBackwardWeights");
  runConvolution(
      native_->conv_algos, ctx,
      convKey("bwd_weights", h.v, miopenConvolution, c, {&xd, &dyd, &dwd}),
      "miopenConvolutionBackwardWeights",
      [&](std::size_t *bytes) {
        return dnn_dyn::p_miopenConvolutionBackwardWeightsGetWorkSpaceSize(
            h.v, DYd.v, Xd.v, cd.v, DWd.v, bytes);
      },
      [&](int n, int *count, miopenConvAlgoPerf_t *perf, void *ws,
          std::size_t bytes) {
        return dnn_dyn::p_miopenFindConvolutionBackwardWeightsAlgorithm(
            h.v, DYd.v, dy, Xd.v, x, cd.v, DWd.v, dw, n, count, perf, ws, bytes,
            false);
      },
      [&](int algo, void *ws, std::size_t bytes) {
        return dnn_dyn::p_miopenConvolutionBackwardWeights(
            h.v, &a, DYd.v, dy, Xd.v, x, cd.v, algo, &b, DWd.v, dw, ws, bytes);
      });
}

void MiOpenBackend::convolutionBackwardBias(const TensorDesc &dyd,
                                            const void *dy,
                                            const TensorDesc &dbd, void *db,
                                            const ExecutionContext &ctx) {
  requireRocm(ctx, "convolutionBackwardBias");
  dyd.require4d("convolutionBackwardBias");
  if (dbd.elements() != static_cast<std::size_t>(dyd.dims[1]))
    throw std::runtime_error(
        "convolutionBackwardBias: db must hold one value per channel");
  Handle h(native_->mutex, native_->handles, ctx);
  const std::vector<std::int64_t> bdims = {1, dyd.dims[1], 1, 1};
  Tensor DYd(dyd), DBd(dbd.type, bdims, packedStrides(bdims));
  float a = 1, b = 0;
  dnn_contract::trace("ROCM", "convolutionBackwardBias",
                      "miopenConvolutionBackwardBias");
  check(dnn_dyn::p_miopenConvolutionBackwardBias(h.v, &a, DYd.v, dy, &b, DBd.v,
                                                 db),
        "miopenConvolutionBackwardBias");
}

void MiOpenBackend::convolutionTransposeForward(
    const TensorDesc &xd, const void *x, const TensorDesc &wd, const void *w,
    const ConvolutionDesc &c, const TensorDesc &yd, void *y,
    const ExecutionContext &ctx) {
  requireRocm(ctx, "convolutionTransposeForward");
  xd.require4d("convolutionTransposeForward");
  dnn_contract::requireUngroupedConvolution(c, "convolutionTransposeForward");
  Handle h(native_->mutex, native_->handles, ctx);
  Tensor Xd(xd), Wd(wd), Yd(yd);
  Conv cd(c, miopenTranspose);
  dnn_contract::trace("ROCM", "convolutionTransposeForward",
                      "miopenFindConvolutionForwardAlgorithm + "
                      "miopenConvolutionForward(miopenTranspose)");
  forwardConvolution(native_->conv_algos, ctx, h.v, miopenTranspose, c, xd, Xd,
                     x, wd, Wd, w, cd, yd, Yd, y,
                     "miopenConvolutionForward(transpose)");
}

void MiOpenBackend::convolutionTransposeBackwardData(
    const TensorDesc &dyd, const void *dy, const TensorDesc &wd, const void *w,
    const ConvolutionDesc &c, const TensorDesc &dxd, void *dx,
    const ExecutionContext &ctx) {
  requireRocm(ctx, "convolutionTransposeBackwardData");
  dyd.require4d("convolutionTransposeBackwardData");
  dxd.require4d("convolutionTransposeBackwardData");
  dnn_contract::requireUngroupedConvolution(c,
                                            "convolutionTransposeBackwardData");
  Handle h(native_->mutex, native_->handles, ctx);
  Tensor DYd(dyd), Wd(wd), DXd(dxd);
  Conv cd(c);
  dnn_contract::trace(
      "ROCM", "convolutionTransposeBackwardData",
      "miopenFindConvolutionForwardAlgorithm + miopenConvolutionForward");
  forwardConvolution(native_->conv_algos, ctx, h.v, miopenConvolution, c, dyd,
                     DYd, dy, wd, Wd, w, cd, dxd, DXd, dx,
                     "miopenConvolutionForward(transpose backward data)");
}

void MiOpenBackend::convolutionTransposeBackwardWeights(
    const TensorDesc &xd, const void *x, const TensorDesc &dyd, const void *dy,
    const ConvolutionDesc &c, const TensorDesc &dwd, void *dw,
    const ExecutionContext &ctx) {
  requireRocm(ctx, "convolutionTransposeBackwardWeights");
  xd.require4d("convolutionTransposeBackwardWeights");
  dyd.require4d("convolutionTransposeBackwardWeights");
  dnn_contract::requireUngroupedConvolution(
      c, "convolutionTransposeBackwardWeights");
  Handle h(native_->mutex, native_->handles, ctx);
  Tensor Xd(xd), DYd(dyd), DWd(dwd);
  Conv cd(c);
  const float a = 1, b = 0;
  dnn_contract::trace("ROCM", "convolutionTransposeBackwardWeights",
                      "miopenFindConvolutionBackwardWeightsAlgorithm + "
                      "miopenConvolutionBackwardWeights");
  runConvolution(
      native_->conv_algos, ctx,
      convKey("bwd_weights", h.v, miopenConvolution, c, {&dyd, &xd, &dwd}),
      "miopenConvolutionBackwardWeights(transpose)",
      [&](std::size_t *bytes) {
        return dnn_dyn::p_miopenConvolutionBackwardWeightsGetWorkSpaceSize(
            h.v, Xd.v, DYd.v, cd.v, DWd.v, bytes);
      },
      [&](int n, int *count, miopenConvAlgoPerf_t *perf, void *ws,
          std::size_t bytes) {
        return dnn_dyn::p_miopenFindConvolutionBackwardWeightsAlgorithm(
            h.v, Xd.v, x, DYd.v, dy, cd.v, DWd.v, dw, n, count, perf, ws, bytes,
            false);
      },
      [&](int algo, void *ws, std::size_t bytes) {
        return dnn_dyn::p_miopenConvolutionBackwardWeights(
            h.v, &a, Xd.v, x, DYd.v, dy, cd.v, algo, &b, DWd.v, dw, ws, bytes);
      });
}

void MiOpenBackend::fusedConvolutionBiasActivation(
    const TensorDesc &xd, const void *x, const TensorDesc &wd, const void *w,
    const void *bias, const ConvolutionDesc &c, const ActivationDesc &a,
    const TensorDesc &yd, void *y, const ExecutionContext &ctx) {
  requireRocm(ctx, "fusedConvolutionBiasActivation");
  xd.require4d("fusedConvolutionBiasActivation");
  dnn_contract::requireUngroupedConvolution(c,
                                            "fusedConvolutionBiasActivation");
  if (a.mode == ActivationMode::SiLU)
    dnn_contract::unsupported(
        "MIOpen",
        "fusedConvolutionBiasActivation: MIOpen has no SiLU activation mode");
  Handle h(native_->mutex, native_->handles, ctx);
  const std::vector<std::int64_t> bdims = {1, yd.dims.at(1), 1, 1};
  Tensor Xd(xd), Wd(wd), Yd(yd), Bd(yd.type, bdims, packedStrides(bdims));
  Conv cd(c);
  Act ad(a);
  float one = 1, zero = 0;
  dnn_contract::trace("ROCM", "fusedConvolutionBiasActivation",
                      "miopenConvolutionForward + miopenConvolutionForwardBias "
                      "+ miopenActivationForward");
  forwardConvolution(native_->conv_algos, ctx, h.v, miopenConvolution, c, xd,
                     Xd, x, wd, Wd, w, cd, yd, Yd, y,
                     "miopenConvolutionForward(fused)");
  check(dnn_dyn::p_miopenConvolutionForwardBias(h.v, &one, Bd.v, bias, &one,
                                                Yd.v, y),
        "miopenConvolutionForwardBias");
  check(dnn_dyn::p_miopenActivationForward(h.v, ad.v, &one, Yd.v, y, &zero,
                                           Yd.v, y),
        "miopenActivationForward(fused)");
}

void MiOpenBackend::activationForward(const ActivationDesc &a,
                                      const TensorDesc &xd, const void *x,
                                      const TensorDesc &yd, void *y,
                                      const ExecutionContext &ctx) {
  requireRocm(ctx, "activationForward");
  dnn_contract::requireSameShape(xd, yd, "activationForward");
  if (a.mode == ActivationMode::SiLU && packedSameType({&xd, &yd})) {
    std::lock_guard<std::recursive_mutex> lock(native_->mutex);
    dnn_contract::trace("ROCM", "activationForward(SiLU)",
                        "CLAP runtime-compiled HIP kernel");
    launchEltwise(native_->eltwise, "silu_forward", xd.type, ctx, x, nullptr, y,
                  xd.elements());
    return;
  }
  Handle h(native_->mutex, native_->handles, ctx);
  Tensor Xd(xd), Yd(yd);
  Act ad(a);
  float one = 1, zero = 0;

  if (a.mode != ActivationMode::SiLU) {
    dnn_contract::trace("ROCM", "activationForward", "miopenActivationForward");
    check(dnn_dyn::p_miopenActivationForward(h.v, ad.v, &one, Xd.v, x, &zero,
                                             Yd.v, y),
          "miopenActivationForward");
    return;
  }

  Scratch scratch(ctx);
  void *s = scratch.get(yd.bytes());

  dnn_contract::trace(
      "ROCM", "activationForward(SiLU)",
      "miopenActivationForward(LOGISTIC) + miopenOpTensor(Mul)");
  check(dnn_dyn::p_miopenActivationForward(h.v, ad.v, &one, Xd.v, x, &zero,
                                           Yd.v, s),
        "miopenActivationForward(SiLU sigmoid)");
  check(dnn_dyn::p_miopenOpTensor(h.v, miopenTensorOpMul, &one, Yd.v, s, &one,
                                  Xd.v, x, &zero, Yd.v, y),
        "miopenOpTensor(SiLU multiply)");
}

void MiOpenBackend::activationBackward(const ActivationDesc &a,
                                       const TensorDesc &xd, const void *x,
                                       const TensorDesc &dyd, const void *dy,
                                       const TensorDesc &dxd, void *dx,
                                       const ExecutionContext &ctx) {
  requireRocm(ctx, "activationBackward");
  dnn_contract::requireSameShape(xd, dyd, "activationBackward");
  dnn_contract::requireSameShape(xd, dxd, "activationBackward");
  if (a.mode == ActivationMode::SiLU && packedSameType({&xd, &dyd, &dxd})) {
    std::lock_guard<std::recursive_mutex> lock(native_->mutex);
    dnn_contract::trace("ROCM", "activationBackward(SiLU)",
                        "CLAP runtime-compiled HIP kernel");
    launchEltwise(native_->eltwise, "silu_backward", xd.type, ctx, x, dy, dx,
                  xd.elements());
    return;
  }
  if (a.mode == ActivationMode::ReLU && xd.type == DataType::Float16 &&
      packedSameType({&xd, &dyd, &dxd})) {
    std::lock_guard<std::recursive_mutex> lock(native_->mutex);
    dnn_contract::trace("ROCM", "activationBackward(ReLU Float16)",
                        "CLAP runtime-compiled HIP kernel");
    launchEltwise(native_->eltwise, "relu_backward", xd.type, ctx, x, dy, dx,
                  xd.elements());
    return;
  }
  Handle h(native_->mutex, native_->handles, ctx);
  Scratch scratch(ctx);
  Tensor Xd(xd), DYd(dyd), DXd(dxd);
  Act ad(a);
  float one = 1, zero = 0;

  void *s = scratch.get(xd.bytes());
  check(dnn_dyn::p_miopenActivationForward(h.v, ad.v, &one, Xd.v, x, &zero,
                                           Xd.v, s),
        "miopenActivationForward(for backward)");

  if (a.mode != ActivationMode::SiLU) {
    dnn_contract::trace("ROCM", "activationBackward",
                        "miopenActivationBackward");
    check(dnn_dyn::p_miopenActivationBackward(h.v, ad.v, &one, Xd.v, s, DYd.v,
                                              dy, Xd.v, x, &zero, DXd.v, dx),
          "miopenActivationBackward");
    return;
  }

  void *t = scratch.get(xd.bytes());

  dnn_contract::trace(
      "ROCM", "activationBackward(SiLU)",
      "miopenActivationForward/Backward(LOGISTIC) + miopenOpTensor(Mul)");
  check(dnn_dyn::p_miopenOpTensor(h.v, miopenTensorOpMul, &one, Xd.v, x, &one,
                                  DYd.v, dy, &zero, Xd.v, t),
        "miopenOpTensor(SiLU x * dy)");
  check(dnn_dyn::p_miopenActivationBackward(h.v, ad.v, &one, Xd.v, s, Xd.v, t,
                                            Xd.v, x, &zero, DXd.v, dx),
        "miopenActivationBackward(SiLU sigmoid')");
  check(dnn_dyn::p_miopenOpTensor(h.v, miopenTensorOpMul, &one, Xd.v, s, &one,
                                  DYd.v, dy, &one, DXd.v, dx),
        "miopenOpTensor(SiLU accumulate s * dy)");
}

void MiOpenBackend::poolingForward(const PoolingDesc &p, const TensorDesc &xd,
                                   const void *x, const TensorDesc &yd, void *y,
                                   const ExecutionContext &ctx) {
  requireRocm(ctx, "poolingForward");
  xd.require4d("poolingForward");
  Handle h(native_->mutex, native_->handles, ctx);
  Tensor Xd(xd), Yd(yd);
  Pool pd(p);
  float al = 1, be = 0;
  dnn_contract::trace("ROCM", "poolingForward", "miopenPoolingForward");
  check(dnn_dyn::p_miopenPoolingForward(h.v, pd.v, &al, Xd.v, x, &be, Yd.v, y,
                                        false, nullptr, 0),
        "miopenPoolingForward");
}

void MiOpenBackend::poolingBackward(const PoolingDesc &p, const TensorDesc &xd,
                                    const void *x, const TensorDesc &yd,
                                    const void *y, const TensorDesc &dyd,
                                    const void *dy, const TensorDesc &dxd,
                                    void *dx, const ExecutionContext &ctx) {
  requireRocm(ctx, "poolingBackward");
  xd.require4d("poolingBackward");
  Handle h(native_->mutex, native_->handles, ctx);
  Tensor Xd(xd), Yd(yd), DYd(dyd), DXd(dxd);
  Pool pd(p);
  float al = 1, be = 0;
  dnn_contract::trace("ROCM", "poolingBackward", "miopenPoolingBackward");
  check(dnn_dyn::p_miopenPoolingBackward(h.v, pd.v, &al, Yd.v, y, DYd.v, dy,
                                         Xd.v, x, &be, DXd.v, dx, nullptr),
        "miopenPoolingBackward");
}

namespace {

struct SoftmaxView {
  dnn_contract::AxisView v;
  DataType type;
  std::unique_ptr<Tensor> t;
  SoftmaxView(const TensorDesc &d, int axis, const char *where) : type(d.type) {
    if (!dnn_contract::makeAxisView(d, axis, v))
      throw DnnUnsupportedError(
          std::string("CLAP_DNN MIOpen ") + where +
          ": the dimensions around the softmax axis cannot be collapsed into "
          "an MIOpen [N, C, H, 1] view");
  }

  bool contiguousAxis() const {
    return v.inner > 1 && v.axis_stride == 1 && v.inner_stride == v.axis &&
           (v.outer == 1 || v.outer_stride == v.inner * v.axis);
  }

  void build(bool rows) {
    if (rows)
      t.reset(new Tensor(type, {v.outer * v.inner, v.axis, 1, 1},
                         {v.axis, 1, 1, 1}));
    else
      t.reset(new Tensor(type, {v.outer, v.axis, v.inner, 1},
                         {v.outer_stride, v.axis_stride, v.inner_stride, 1}));
  }
};

void buildSoftmaxViews(std::initializer_list<SoftmaxView *> views) {
  bool rows = true;
  for (auto *view : views)
    rows = rows && view->contiguousAxis();
  for (auto *view : views)
    view->build(rows);
}

void requireSameView(const SoftmaxView &a, const SoftmaxView &b,
                     const char *where) {
  if (a.v.outer != b.v.outer || a.v.axis != b.v.axis || a.v.inner != b.v.inner)
    throw std::runtime_error(std::string(where) +
                             ": tensor shapes do not match");
}

} // namespace

void MiOpenBackend::softmaxForward(const SoftmaxDesc &softmax,
                                   const TensorDesc &xd, const void *x,
                                   const TensorDesc &yd, void *y,
                                   const ExecutionContext &ctx) {
  requireRocm(ctx, "softmaxForward");
  SoftmaxView xv(xd, xd.normalizeAxis(softmax.axis, "softmaxForward"),
                 "softmaxForward");
  SoftmaxView yv(yd, yd.normalizeAxis(softmax.axis, "softmaxForward"),
                 "softmaxForward");
  requireSameView(xv, yv, "softmaxForward");
  buildSoftmaxViews({&xv, &yv});
  Handle h(native_->mutex, native_->handles, ctx);
  float a = 1, b = 0;
  dnn_contract::trace(
      "ROCM", softmax.log_softmax ? "logSoftmaxForward" : "softmaxForward",
      "miopenSoftmaxForward_V2");
  check(dnn_dyn::p_miopenSoftmaxForward_V2(
            h.v, &a, xv.t->v, x, &b, yv.t->v, y,
            softmax.log_softmax ? MIOPEN_SOFTMAX_LOG : MIOPEN_SOFTMAX_ACCURATE,
            MIOPEN_SOFTMAX_MODE_CHANNEL),
        "miopenSoftmaxForward_V2");
}

void MiOpenBackend::softmaxBackward(const SoftmaxDesc &softmax,
                                    const TensorDesc &yd, const void *y,
                                    const TensorDesc &dyd, const void *dy,
                                    const TensorDesc &dxd, void *dx,
                                    const ExecutionContext &ctx) {
  requireRocm(ctx, "softmaxBackward");
  SoftmaxView yv(yd, yd.normalizeAxis(softmax.axis, "softmaxBackward"),
                 "softmaxBackward");
  SoftmaxView dyv(dyd, dyd.normalizeAxis(softmax.axis, "softmaxBackward"),
                  "softmaxBackward");
  SoftmaxView dxv(dxd, dxd.normalizeAxis(softmax.axis, "softmaxBackward"),
                  "softmaxBackward");
  requireSameView(yv, dyv, "softmaxBackward");
  requireSameView(yv, dxv, "softmaxBackward");
  buildSoftmaxViews({&yv, &dyv, &dxv});
  Handle h(native_->mutex, native_->handles, ctx);
  float a = 1, b = 0;
  dnn_contract::trace(
      "ROCM", softmax.log_softmax ? "logSoftmaxBackward" : "softmaxBackward",
      "miopenSoftmaxBackward_V2");
  check(dnn_dyn::p_miopenSoftmaxBackward_V2(
            h.v, &a, yv.t->v, y, dyv.t->v, dy, &b, dxv.t->v, dx,
            softmax.log_softmax ? MIOPEN_SOFTMAX_LOG : MIOPEN_SOFTMAX_ACCURATE,
            MIOPEN_SOFTMAX_MODE_CHANNEL),
        "miopenSoftmaxBackward_V2");
}

void MiOpenBackend::batchNormForwardTraining(
    const BatchNormDesc &bn, const TensorDesc &xd, const void *x,
    const void *scale, const void *bias, void *rm, void *rv, void *sm, void *sv,
    const TensorDesc &yd, void *y, const ExecutionContext &ctx) {
  requireRocm(ctx, "batchNormForwardTraining");
  xd.require4d("batchNormForwardTraining");
  Handle h(native_->mutex, native_->handles, ctx);
  TensorDesc cd = channelDesc(xd);
  Tensor Xd(xd), Yd(yd), Bd(cd);
  float a = 1, b = 0;
  dnn_contract::trace("ROCM", "batchNormForwardTraining",
                      "miopenBatchNormalizationForwardTraining");
  check(dnn_dyn::p_miopenBatchNormalizationForwardTraining(
            h.v, miopenBNSpatial, &a, &b, Xd.v, x, Yd.v, y, Bd.v,
            const_cast<void *>(scale), const_cast<void *>(bias), 1.0, rm, rv,
            bn.epsilon, sm, sv),
        "miopenBatchNormalizationForwardTraining");
}

void MiOpenBackend::batchNormForwardInference(
    const BatchNormDesc &bn, const TensorDesc &xd, const void *x,
    const void *scale, const void *bias, const void *mean, const void *var,
    const TensorDesc &yd, void *y, const ExecutionContext &ctx) {
  requireRocm(ctx, "batchNormForwardInference");
  xd.require4d("batchNormForwardInference");
  Handle h(native_->mutex, native_->handles, ctx);
  TensorDesc cd = channelDesc(xd);
  Tensor Xd(xd), Yd(yd), Bd(cd);
  float a = 1, b = 0;
  dnn_contract::trace("ROCM", "batchNormForwardInference",
                      "miopenBatchNormalizationForwardInference");
  check(dnn_dyn::p_miopenBatchNormalizationForwardInference(
            h.v, miopenBNSpatial, &a, &b, Xd.v, x, Yd.v, y, Bd.v,
            const_cast<void *>(scale), const_cast<void *>(bias),
            const_cast<void *>(mean), const_cast<void *>(var), bn.epsilon),
        "miopenBatchNormalizationForwardInference");
}

void MiOpenBackend::batchNormBackward(const BatchNormDesc &bn,
                                      const TensorDesc &xd, const void *x,
                                      const TensorDesc &dyd, const void *dy,
                                      const void *scale, const void *mean,
                                      const void *var, const TensorDesc &dxd,
                                      void *dx, void *ds, void *db,
                                      const ExecutionContext &ctx) {
  requireRocm(ctx, "batchNormBackward");
  xd.require4d("batchNormBackward");
  Handle h(native_->mutex, native_->handles, ctx);
  TensorDesc cd = channelDesc(xd);
  Tensor Xd(xd), DYd(dyd), DXd(dxd), Bd(cd);
  float a = 1, b = 0;
  dnn_contract::trace("ROCM", "batchNormBackward",
                      "miopenBatchNormalizationBackward");
  check(dnn_dyn::p_miopenBatchNormalizationBackward(
            h.v, miopenBNSpatial, &a, &b, &a, &b, Xd.v, x, DYd.v, dy, DXd.v, dx,
            Bd.v, scale, ds, db, bn.epsilon, mean, var),
        "miopenBatchNormalizationBackward");
}

namespace {

std::size_t rowCount(const TensorDesc &d) {
  return d.elements() / static_cast<std::size_t>(d.dims.back());
}

std::vector<std::int64_t> normDataDims(const TensorDesc &d) {
  return {static_cast<std::int64_t>(rowCount(d)), 1, 1, d.dims.back()};
}

std::vector<std::int64_t> normStatDims(const TensorDesc &d) {
  return {static_cast<std::int64_t>(rowCount(d)), 1, 1, 1};
}

constexpr std::int32_t kNormalizedDim = 3;

void requirePackedNorm(const TensorDesc &d, const char *where) {
  if (!d.isPacked())
    throw DnnUnsupportedError(
        std::string("CLAP_DNN MIOpen ") + where +
        ": MIOpen normalization kernels require packed tensors");
}

void requireFloat32Stats(const TensorDesc &d, const char *where) {
  if (d.type != DataType::Float32)
    throw DnnUnsupportedError(
        std::string("CLAP_DNN MIOpen ") + where +
        ": MIOpen stores normalization statistics in the tensor datatype; "
        "the CLAP Float32 statistics contract is met for Float32 tensors only");
}

void requireDropoutType(const TensorDesc &d, const char *where) {
  if (d.type != DataType::Float32 && d.type != DataType::Float16)
    throw DnnUnsupportedError(std::string("CLAP_DNN MIOpen ") + where +
                              ": MIOpen dropout supports Float32 and Float16 "
                              "tensors only");
}

} // namespace

void MiOpenBackend::layerNormForward(const LayerNormDesc &ln,
                                     const TensorDesc &xd, const void *x,
                                     const TensorDesc &sd, const void *scale,
                                     const void *bias, const TensorDesc &yd,
                                     void *y, void *mean, void *rstd,
                                     const ExecutionContext &ctx) {
  requireRocm(ctx, "layerNormForward");
  dnn_contract::requireSameShape(xd, yd, "layerNormForward");
  requirePackedNorm(xd, "layerNormForward");
  requirePackedNorm(yd, "layerNormForward");
  if (mean || rstd)
    requireFloat32Stats(xd, "layerNormForward");
  if (sd.elements() != static_cast<std::size_t>(xd.dims.back()) ||
      !sd.isPacked())
    throw std::runtime_error("layerNormForward: scale/bias must be packed with "
                             "one value per normalized element");

  Handle h(native_->mutex, native_->handles, ctx);
  Scratch scratch(ctx);
  const std::vector<std::int64_t> wdims = {xd.dims.back()};
  const std::vector<std::int64_t> ndims = normDataDims(xd);
  const std::vector<std::int64_t> mdims = normStatDims(xd);
  Tensor Xd(xd.type, ndims, packedStrides(ndims)),
      Yd(yd.type, ndims, packedStrides(ndims)),
      Sd(sd.type, wdims, packedStrides(wdims)),
      Md(xd.type, mdims, packedStrides(mdims));

  const std::size_t stat_bytes = rowCount(xd) * xd.elementSize();
  if (!mean)
    mean = scratch.get(stat_bytes);
  if (!rstd)
    rstd = scratch.get(stat_bytes);

  dnn_contract::trace("ROCM", "layerNormForward", "miopenLayerNormForward");
  check(dnn_dyn::p_miopenLayerNormForward(
            h.v, MIOPEN_WEIGHT_BIAS, Xd.v, x, Sd.v, scale, Sd.v, bias,
            (float)ln.epsilon, kNormalizedDim, Yd.v, y, Md.v, mean, Md.v, rstd),
        "miopenLayerNormForward");
}

void MiOpenBackend::layerNormBackward(const LayerNormDesc &,
                                      const TensorDesc &xd, const void *x,
                                      const TensorDesc &dyd, const void *dy,
                                      const TensorDesc &sd, const void *scale,
                                      const void *mean, const void *rstd,
                                      const TensorDesc &dxd, void *dx,
                                      void *dscale, void *dbias,
                                      const ExecutionContext &ctx) {
  requireRocm(ctx, "layerNormBackward");
  dnn_contract::requireSameShape(xd, dyd, "layerNormBackward");
  dnn_contract::requireSameShape(xd, dxd, "layerNormBackward");
  requirePackedNorm(xd, "layerNormBackward");
  requirePackedNorm(dyd, "layerNormBackward");
  requirePackedNorm(dxd, "layerNormBackward");
  requireFloat32Stats(xd, "layerNormBackward");
  if (!mean || !rstd)
    throw std::runtime_error("layerNormBackward requires saved_mean and "
                             "saved_rstd from layerNormForward");

  Handle h(native_->mutex, native_->handles, ctx);
  Scratch scratch(ctx);
  const std::vector<std::int64_t> wdims = {xd.dims.back()};
  const std::vector<std::int64_t> ndims = normDataDims(xd);
  const std::vector<std::int64_t> mdims = normStatDims(xd);
  Tensor Xd(xd.type, ndims, packedStrides(ndims)),
      DYd(dyd.type, ndims, packedStrides(ndims)),
      DXd(dxd.type, ndims, packedStrides(ndims)),
      Sd(sd.type, wdims, packedStrides(wdims)),
      Md(xd.type, mdims, packedStrides(mdims));
  const std::int32_t normalized_dim = kNormalizedDim;

  if (!dscale)
    dscale = scratch.get(sd.bytes());
  if (!dbias)
    dbias = scratch.get(sd.bytes());

  std::size_t ws = 0;
  check(dnn_dyn::p_miopenGetLayerNormBackwardWorkspaceSize(
            h.v, MIOPEN_WEIGHT_BIAS, DYd.v, Xd.v, Sd.v, Md.v, Md.v,
            normalized_dim, DXd.v, Sd.v, Sd.v, &ws),
        "miopenGetLayerNormBackwardWorkspaceSize");
  void *W = scratch.get(ws);

  dnn_contract::trace("ROCM", "layerNormBackward", "miopenLayerNormBackward");
  check(dnn_dyn::p_miopenLayerNormBackward(
            h.v, MIOPEN_WEIGHT_BIAS, W, ws, DYd.v, dy, Xd.v, x, Sd.v, scale,
            Md.v, mean, Md.v, rstd, normalized_dim, DXd.v, dx, Sd.v, dscale,
            Sd.v, dbias),
        "miopenLayerNormBackward");
}

void MiOpenBackend::rmsNormForward(const RmsNormDesc &norm,
                                   const TensorDesc &xd, const void *x,
                                   const TensorDesc &wd, const void *weight,
                                   const TensorDesc &yd, void *y,
                                   void *saved_rstd,
                                   const ExecutionContext &ctx) {
  requireRocm(ctx, "rmsNormForward");
  if (!dnn_dyn::hasMiopenT5LayerNorm())
    dnn_contract::unsupported(
        "MIOpen",
        "the installed MIOpen does not export miopenT5LayerNorm* (RMSNorm)");
  dnn_contract::normalizeLastAxis(xd, norm.axis, "rmsNormForward");
  dnn_contract::requireSameShape(xd, yd, "rmsNormForward");
  requirePackedNorm(xd, "rmsNormForward");
  requirePackedNorm(yd, "rmsNormForward");
  if (saved_rstd)
    requireFloat32Stats(yd, "rmsNormForward");
  if (wd.elements() != static_cast<std::size_t>(xd.dims.back()) ||
      !wd.isPacked())
    throw std::runtime_error("rmsNormForward: weight must be packed with one "
                             "value per normalized element");

  Handle h(native_->mutex, native_->handles, ctx);
  Scratch scratch(ctx);
  const std::vector<std::int64_t> wdims = {xd.dims.back()};
  const std::vector<std::int64_t> ndims = normDataDims(xd);
  const std::vector<std::int64_t> rdims = normStatDims(xd);
  Tensor Xd(xd.type, ndims, packedStrides(ndims)),
      Yd(yd.type, ndims, packedStrides(ndims)),
      Wd(wd.type, wdims, packedStrides(wdims)),
      Rd(yd.type, rdims, packedStrides(rdims));

  if (!saved_rstd)
    saved_rstd = scratch.get(rowCount(xd) * yd.elementSize());

  dnn_contract::trace("ROCM", "rmsNormForward", "miopenT5LayerNormForward");
  check(dnn_dyn::p_miopenT5LayerNormForward(h.v, MIOPEN_WEIGHT_BIAS_T5, Xd.v, x,
                                            Wd.v, weight, (float)norm.epsilon,
                                            Yd.v, y, Rd.v, saved_rstd),
        "miopenT5LayerNormForward");
}

void MiOpenBackend::rmsNormBackward(
    const RmsNormDesc &norm, const TensorDesc &xd, const void *x,
    const TensorDesc &dyd, const void *dy, const TensorDesc &wd,
    const void *weight, const void *saved_rstd, const TensorDesc &dxd, void *dx,
    void *dweight, const ExecutionContext &ctx) {
  requireRocm(ctx, "rmsNormBackward");
  if (!dnn_dyn::hasMiopenT5LayerNorm())
    dnn_contract::unsupported(
        "MIOpen",
        "the installed MIOpen does not export miopenT5LayerNorm* (RMSNorm)");
  dnn_contract::normalizeLastAxis(xd, norm.axis, "rmsNormBackward");
  dnn_contract::requireSameShape(xd, dyd, "rmsNormBackward");
  dnn_contract::requireSameShape(xd, dxd, "rmsNormBackward");
  requirePackedNorm(xd, "rmsNormBackward");
  requirePackedNorm(dyd, "rmsNormBackward");
  requirePackedNorm(dxd, "rmsNormBackward");
  requireFloat32Stats(dyd, "rmsNormBackward");
  if (!saved_rstd)
    throw std::runtime_error(
        "rmsNormBackward requires saved_rstd from rmsNormForward");

  Handle h(native_->mutex, native_->handles, ctx);
  Scratch scratch(ctx);
  const std::vector<std::int64_t> wdims = {xd.dims.back()};
  const std::vector<std::int64_t> ndims = normDataDims(xd);
  const std::vector<std::int64_t> rdims = normStatDims(xd);
  Tensor Xd(xd.type, ndims, packedStrides(ndims)),
      DYd(dyd.type, ndims, packedStrides(ndims)),
      DXd(dxd.type, ndims, packedStrides(ndims)),
      Wd(wd.type, wdims, packedStrides(wdims)),
      Rd(dyd.type, rdims, packedStrides(rdims));

  if (!dweight)
    dweight = scratch.get(wd.bytes());

  std::size_t ws = 0;
  check(dnn_dyn::p_miopenGetT5LayerNormBackwardWorkspaceSize(
            h.v, MIOPEN_WEIGHT_BIAS_T5, DYd.v, Xd.v, Wd.v, Rd.v, DXd.v, Wd.v,
            &ws),
        "miopenGetT5LayerNormBackwardWorkspaceSize");
  void *W = scratch.get(ws);

  dnn_contract::trace("ROCM", "rmsNormBackward", "miopenT5LayerNormBackward");
  check(dnn_dyn::p_miopenT5LayerNormBackward(
            h.v, MIOPEN_WEIGHT_BIAS_T5, W, ws, DYd.v, dy, Xd.v, x, Wd.v, weight,
            Rd.v, saved_rstd, DXd.v, dx, Wd.v, dweight),
        "miopenT5LayerNormBackward");
}

std::size_t
MiOpenBackend::dropoutReserveSpaceSize(const TensorDesc &xd,
                                       const ExecutionContext &ctx) {
  requireRocm(ctx, "dropoutReserveSpaceSize");
  Tensor Xd(xd);
  std::size_t rs = 0;
  check(dnn_dyn::p_miopenDropoutGetReserveSpaceSize(Xd.v, &rs),
        "miopenDropoutGetReserveSpaceSize");
  return rs;
}

void MiOpenBackend::dropoutForward(const DropoutDesc &dropout,
                                   const TensorDesc &xd, const void *x,
                                   const TensorDesc &yd, void *y, void *reserve,
                                   std::size_t reserve_bytes,
                                   const ExecutionContext &ctx) {
  requireRocm(ctx, "dropoutForward");
  requireDropoutType(xd, "dropoutForward");
  Handle h(native_->mutex, native_->handles, ctx);
  Tensor Xd(xd), Yd(yd);
  miopen_detail::DropoutState &state =
      miopen_detail::cachedDropout(native_->dropouts, h.v, ctx, dropout);
  if (!state.fresh)
    checkHip(dnn_dyn::p_hipMemcpyAsync(state.states, state.initial, state.bytes,
                                       hipMemcpyDeviceToDevice, ctx.stream),
             "hipMemcpyAsync(restore dropout states)");
  state.fresh = false;
  dnn_contract::trace("ROCM", "dropoutForward", "miopenDropoutForward");
  check(dnn_dyn::p_miopenDropoutForward(h.v, state.desc, Xd.v, Xd.v, x, Yd.v, y,
                                        reserve, reserve_bytes),
        "miopenDropoutForward");
}

void MiOpenBackend::dropoutBackward(const DropoutDesc &dropout,
                                    const TensorDesc &dyd, const void *dy,
                                    const void *reserve,
                                    std::size_t reserve_bytes,
                                    const TensorDesc &dxd, void *dx,
                                    const ExecutionContext &ctx) {
  requireRocm(ctx, "dropoutBackward");
  requireDropoutType(dyd, "dropoutBackward");
  Handle h(native_->mutex, native_->handles, ctx);
  Tensor DYd(dyd), DXd(dxd);
  miopen_detail::DropoutState &state =
      miopen_detail::cachedDropout(native_->dropouts, h.v, ctx, dropout);
  dnn_contract::trace("ROCM", "dropoutBackward", "miopenDropoutBackward");
  check(dnn_dyn::p_miopenDropoutBackward(h.v, state.desc, DYd.v, DYd.v, dy,
                                         DXd.v, dx, const_cast<void *>(reserve),
                                         reserve_bytes),
        "miopenDropoutBackward");
}

void MiOpenBackend::lrnForward(const LrnDesc &lrn, const TensorDesc &xd,
                               const void *x, const TensorDesc &yd, void *y,
                               const ExecutionContext &ctx) {
  requireRocm(ctx, "lrnForward");
  xd.require4d("lrnForward");
  Handle h(native_->mutex, native_->handles, ctx);
  Tensor Xd(xd), Yd(yd);
  abi::miopenLRNDescriptor_t d = nullptr;
  check(dnn_dyn::p_miopenCreateLRNDescriptor(&d), "miopenCreateLRNDescriptor");
  try {
    check(dnn_dyn::p_miopenSetLRNDescriptor(d, miopenLRNCrossChannel,
                                            (unsigned)lrn.local_size, lrn.alpha,
                                            lrn.beta, lrn.k),
          "miopenSetLRNDescriptor");

    float one = 1, zero = 0;
    dnn_contract::trace("ROCM", "lrnForward", "miopenLRNForward");
    check(dnn_dyn::p_miopenLRNForward(h.v, d, &one, Xd.v, x, &zero, Yd.v, y,
                                      false, nullptr),
          "miopenLRNForward");
    dnn_dyn::p_miopenDestroyLRNDescriptor(d);
  } catch (...) {
    if (d)
      dnn_dyn::p_miopenDestroyLRNDescriptor(d);
    throw;
  }
}

void MiOpenBackend::lrnBackward(const LrnDesc &lrn, const TensorDesc &xd,
                                const void *x, const TensorDesc &yd,
                                const void *y, const TensorDesc &dyd,
                                const void *dy, const TensorDesc &dxd, void *dx,
                                const ExecutionContext &ctx) {
  requireRocm(ctx, "lrnBackward");
  xd.require4d("lrnBackward");
  Handle h(native_->mutex, native_->handles, ctx);
  Tensor Xd(xd), Yd(yd), DYd(dyd), DXd(dxd);
  abi::miopenLRNDescriptor_t d = nullptr;
  check(dnn_dyn::p_miopenCreateLRNDescriptor(&d), "miopenCreateLRNDescriptor");
  try {
    check(dnn_dyn::p_miopenSetLRNDescriptor(d, miopenLRNCrossChannel,
                                            (unsigned)lrn.local_size, lrn.alpha,
                                            lrn.beta, lrn.k),
          "miopenSetLRNDescriptor");

    Scratch scratch(ctx);
    std::size_t ws_bytes = 0;
    check(dnn_dyn::p_miopenLRNGetWorkSpaceSize(Yd.v, &ws_bytes),
          "miopenLRNGetWorkSpaceSize");
    void *workspace = scratch.get(ws_bytes);
    void *y_regen = scratch.get(yd.bytes());

    float one = 1, zero = 0;
    dnn_contract::trace("ROCM", "lrnBackward", "miopenLRNForward(do_backward)");
    check(dnn_dyn::p_miopenLRNForward(h.v, d, &one, Xd.v, x, &zero, Yd.v,
                                      y_regen, true, workspace),
          "miopenLRNForward");

    dnn_contract::trace("ROCM", "lrnBackward", "miopenLRNBackward");
    check(dnn_dyn::p_miopenLRNBackward(h.v, d, &one, Yd.v, y, DYd.v, dy, Xd.v,
                                       x, &zero, DXd.v, dx, workspace),
          "miopenLRNBackward");
    dnn_dyn::p_miopenDestroyLRNDescriptor(d);
  } catch (...) {
    if (d)
      dnn_dyn::p_miopenDestroyLRNDescriptor(d);
    throw;
  }
}

static void requireMiopenKernelType(const TensorDesc &d, const char *what) {
  if (d.type == DataType::BFloat16)
    throw DnnUnsupportedError(
        std::string("CLAP_DNN MIOpen: no BFloat16 kernel for ") + what);
}

static bool memoryOrdered(const TensorDesc &d) {
  const auto s = d.effectiveStrides();
  std::int64_t prev = -1;
  for (std::size_t i = 0; i < d.rank(); ++i) {
    if (d.dims[i] == 1)
      continue;
    if (prev >= 0 && s[i] > prev)
      return false;
    prev = s[i];
  }
  return true;
}

static TensorDesc permuteDims(const TensorDesc &d,
                              const std::vector<std::size_t> &order) {
  const auto s = d.effectiveStrides();
  std::vector<std::int64_t> dims(order.size()), strides(order.size());
  for (std::size_t i = 0; i < order.size(); ++i) {
    dims[i] = d.dims[order[i]];
    strides[i] = s[order[i]];
  }
  for (std::size_t i = order.size(); i-- > 0;) {
    if (dims[i] == 1)
      strides[i] = i + 1 < order.size() ? strides[i + 1] * dims[i + 1] : 1;
  }
  return TensorDesc(d.type, dims, strides);
}

struct ElementwiseViews {
  TensorDesc a;
  TensorDesc b;
  TensorDesc y;
};

static ElementwiseViews elementwiseViews(const TensorDesc &ad,
                                         const TensorDesc &bd,
                                         const TensorDesc &yd,
                                         const char *what) {
  if (memoryOrdered(ad) && memoryOrdered(bd) && memoryOrdered(yd))
    return {ad, bd, yd};
  if (ad.rank() != yd.rank() || bd.rank() != yd.rank())
    throw DnnUnsupportedError(
        std::string("CLAP_DNN MIOpen ") + what +
        ": operands of different rank must use outer-to-inner strides");
  const auto s = yd.effectiveStrides();
  std::vector<std::size_t> order(yd.rank());
  for (std::size_t i = 0; i < order.size(); ++i)
    order[i] = i;
  std::stable_sort(order.begin(), order.end(),
                   [&](std::size_t i, std::size_t j) { return s[i] > s[j]; });
  ElementwiseViews v{permuteDims(ad, order), permuteDims(bd, order),
                     permuteDims(yd, order)};
  if (!memoryOrdered(v.a) || !memoryOrdered(v.b) || !memoryOrdered(v.y))
    throw DnnUnsupportedError(std::string("CLAP_DNN MIOpen ") + what +
                              ": operands do not share one memory order");
  return v;
}

static void miopenOp(abi::miopenHandle_t h, abi::miopenTensorOp_t op,
                     const TensorDesc &ad, const void *a, const TensorDesc &bd,
                     const void *b, const TensorDesc &yd, void *y) {
  requireMiopenKernelType(yd, "miopenOpTensor");
  const ElementwiseViews v = elementwiseViews(ad, bd, yd, "tensorOp");
  Tensor A(v.a), B(v.b), C(v.y);
  float one = 1, zero = 0;
  dnn_contract::trace("ROCM", "tensorOp", "miopenOpTensor");
  check(dnn_dyn::p_miopenOpTensor(h, op, &one, A.v, a, &one, B.v, b, &zero, C.v,
                                  y),
        "miopenOpTensor");
}

void MiOpenBackend::tensorAdd(const TensorDesc &ad, const void *a,
                              const TensorDesc &bd, const void *b,
                              const TensorDesc &yd, void *y,
                              const ExecutionContext &ctx) {
  requireRocm(ctx, "tensorAdd");
  Handle h(native_->mutex, native_->handles, ctx);
  miopenOp(h.v, miopenTensorOpAdd, ad, a, bd, b, yd, y);
}

void MiOpenBackend::tensorMultiply(const TensorDesc &ad, const void *a,
                                   const TensorDesc &bd, const void *b,
                                   const TensorDesc &yd, void *y,
                                   const ExecutionContext &ctx) {
  requireRocm(ctx, "tensorMultiply");
  Handle h(native_->mutex, native_->handles, ctx);
  miopenOp(h.v, miopenTensorOpMul, ad, a, bd, b, yd, y);
}

void MiOpenBackend::tensorMin(const TensorDesc &ad, const void *a,
                              const TensorDesc &bd, const void *b,
                              const TensorDesc &yd, void *y,
                              const ExecutionContext &ctx) {
  requireRocm(ctx, "tensorMin");
  Handle h(native_->mutex, native_->handles, ctx);
  miopenOp(h.v, miopenTensorOpMin, ad, a, bd, b, yd, y);
}

void MiOpenBackend::tensorMax(const TensorDesc &ad, const void *a,
                              const TensorDesc &bd, const void *b,
                              const TensorDesc &yd, void *y,
                              const ExecutionContext &ctx) {
  requireRocm(ctx, "tensorMax");
  Handle h(native_->mutex, native_->handles, ctx);
  miopenOp(h.v, miopenTensorOpMax, ad, a, bd, b, yd, y);
}

static void miopenReduceOnce(abi::miopenHandle_t h, Scratch &scratch,
                             abi::miopenReduceTensorOp_t op,
                             const TensorDesc &xd, const void *x,
                             const TensorDesc &yd, void *y) {
  Tensor X(xd), Y(yd);

  abi::miopenReduceTensorDescriptor_t d = nullptr;
  check(dnn_dyn::p_miopenCreateReduceTensorDescriptor(&d),
        "miopenCreateReduceTensorDescriptor");
  try {
    check(dnn_dyn::p_miopenSetReduceTensorDescriptor(
              d, op, miopenFloat, miopenNotPropagateNaN,
              miopenReduceTensorNoIndices, miopen32BitIndices),
          "miopenSetReduceTensorDescriptor");

    std::size_t ws = 0;
    check(dnn_dyn::p_miopenGetReductionWorkspaceSize(h, d, X.v, Y.v, &ws),
          "miopenGetReductionWorkspaceSize");
    void *W = scratch.get(ws);
    float one = 1, zero = 0;
    dnn_contract::trace("ROCM", "tensorReduce", "miopenReduceTensor");
    check(dnn_dyn::p_miopenReduceTensor(h, d, nullptr, 0, W, ws, &one, X.v, x,
                                        &zero, Y.v, y),
          "miopenReduceTensor");
    dnn_dyn::p_miopenDestroyReduceTensorDescriptor(d);
  } catch (...) {
    dnn_dyn::p_miopenDestroyReduceTensorDescriptor(d);
    throw;
  }
}

constexpr std::size_t kMiopenReduceChunkElements = std::size_t(1) << 29;

static void miopenReduceStage(abi::miopenHandle_t h, Scratch &scratch,
                              abi::miopenReduceTensorOp_t op,
                              const TensorDesc &xd, const void *x,
                              const TensorDesc &yd, void *y) {
  const std::int64_t n = xd.dims[0];
  const std::size_t total = xd.elements();
  if (xd.rank() != yd.rank() || n <= 1 || yd.dims[0] != n ||
      total <= kMiopenReduceChunkElements) {
    miopenReduceOnce(h, scratch, op, xd, x, yd, y);
    return;
  }
  const std::size_t per_item = total / static_cast<std::size_t>(n);
  const std::int64_t chunk = static_cast<std::int64_t>(
      std::max<std::size_t>(1, kMiopenReduceChunkElements / per_item));
  const std::int64_t xs = xd.effectiveStrides()[0];
  const std::int64_t ys = yd.effectiveStrides()[0];
  for (std::int64_t n0 = 0; n0 < n; n0 += chunk) {
    const std::int64_t count = std::min(chunk, n - n0);
    const TensorDesc xc = dnn_contract::batchSlice(xd, count);
    const TensorDesc yc = dnn_contract::batchSlice(yd, count);
    miopenReduceOnce(h, scratch, op, xc,
                     static_cast<const char *>(x) +
                         static_cast<std::size_t>(n0 * xs) * xd.elementSize(),
                     yc,
                     static_cast<char *>(y) +
                         static_cast<std::size_t>(n0 * ys) * yd.elementSize());
  }
}

static void miopenReduce(abi::miopenHandle_t h, Scratch &scratch,
                         abi::miopenReduceTensorOp_t op, const TensorDesc &xd,
                         const void *x, const TensorDesc &yd, void *y) {
  requireMiopenKernelType(xd, "miopenReduceTensor");
  if (xd.rank() != yd.rank() || xd.rank() < 2 ||
      xd.elements() <= kMiopenReduceChunkElements || xd.dims[0] <= 1 ||
      yd.dims[0] == xd.dims[0]) {
    miopenReduceStage(h, scratch, op, xd, x, yd, y);
    return;
  }
  TensorDesc td(yd.type, yd.dims);
  td.dims[0] = xd.dims[0];
  if (td.dims == xd.dims) {
    miopenReduceOnce(h, scratch, op, xd, x, yd, y);
    return;
  }
  void *t = scratch.get(td.bytes());
  miopenReduceStage(h, scratch, op, xd, x, td, t);
  miopenReduceOnce(h, scratch, op, td, t, yd, y);
}

void MiOpenBackend::tensorReduceSum(const TensorDesc &xd, const void *x,
                                    const TensorDesc &yd, void *y,
                                    const ExecutionContext &ctx) {
  requireRocm(ctx, "tensorReduceSum");
  Handle h(native_->mutex, native_->handles, ctx);
  Scratch scratch(ctx);
  miopenReduce(h.v, scratch, miopenReduceTensorAdd, xd, x, yd, y);
}

void MiOpenBackend::tensorReduceProduct(const TensorDesc &xd, const void *x,
                                        const TensorDesc &yd, void *y,
                                        const ExecutionContext &ctx) {
  requireRocm(ctx, "tensorReduceProduct");
  Handle h(native_->mutex, native_->handles, ctx);
  Scratch scratch(ctx);
  miopenReduce(h.v, scratch, miopenReduceTensorMul, xd, x, yd, y);
}

void MiOpenBackend::tensorReduceMax(const TensorDesc &xd, const void *x,
                                    const TensorDesc &yd, void *y,
                                    const ExecutionContext &ctx) {
  requireRocm(ctx, "tensorReduceMax");
  Handle h(native_->mutex, native_->handles, ctx);
  Scratch scratch(ctx);
  miopenReduce(h.v, scratch, miopenReduceTensorMax, xd, x, yd, y);
}

void MiOpenBackend::tensorReduceMin(const TensorDesc &xd, const void *x,
                                    const TensorDesc &yd, void *y,
                                    const ExecutionContext &ctx) {
  requireRocm(ctx, "tensorReduceMin");
  Handle h(native_->mutex, native_->handles, ctx);
  Scratch scratch(ctx);
  miopenReduce(h.v, scratch, miopenReduceTensorMin, xd, x, yd, y);
}

void MiOpenBackend::tensorReduceMean(const TensorDesc &xd, const void *x,
                                     const TensorDesc &yd, void *y,
                                     const ExecutionContext &ctx) {
  requireRocm(ctx, "tensorReduceMean");
  Handle h(native_->mutex, native_->handles, ctx);
  Scratch scratch(ctx);
  miopenReduce(h.v, scratch, miopenReduceTensorAvg, xd, x, yd, y);
}

void MiOpenBackend::tensorReduceNorm1(const TensorDesc &xd, const void *x,
                                      const TensorDesc &yd, void *y,
                                      const ExecutionContext &ctx) {
  requireRocm(ctx, "tensorReduceNorm1");
  Handle h(native_->mutex, native_->handles, ctx);
  Scratch scratch(ctx);
  miopenReduce(h.v, scratch, miopenReduceTensorNorm1, xd, x, yd, y);
}

void MiOpenBackend::tensorReduceNorm2(const TensorDesc &xd, const void *x,
                                      const TensorDesc &yd, void *y,
                                      const ExecutionContext &ctx) {
  requireRocm(ctx, "tensorReduceNorm2");
  Handle h(native_->mutex, native_->handles, ctx);
  Scratch scratch(ctx);
  miopenReduce(h.v, scratch, miopenReduceTensorNorm2, xd, x, yd, y);
}

void MiOpenBackend::tensorReduceAmax(const TensorDesc &xd, const void *x,
                                     const TensorDesc &yd, void *y,
                                     const ExecutionContext &ctx) {
  requireRocm(ctx, "tensorReduceAmax");
  Handle h(native_->mutex, native_->handles, ctx);
  Scratch scratch(ctx);
  miopenReduce(h.v, scratch, miopenReduceTensorAmax, xd, x, yd, y);
}

void MiOpenBackend::tensorFill(const TensorDesc &yd, void *y, float value,
                               const ExecutionContext &ctx) {
  requireRocm(ctx, "tensorFill");
  Handle h(native_->mutex, native_->handles, ctx);
  Tensor Y(yd);
  const dnn_contract::ScalarValue v = dnn_contract::scalarValue(value, yd.type);
  dnn_contract::trace("ROCM", "tensorFill", "miopenSetTensor");
  check(dnn_dyn::p_miopenSetTensor(h.v, Y.v, y, v.data()), "miopenSetTensor");
}

void MiOpenBackend::tensorScale(const TensorDesc &yd, void *y, float alpha,
                                const ExecutionContext &ctx) {
  requireRocm(ctx, "tensorScale");
  if (yd.type == DataType::BFloat16)
    dnn_contract::unsupported(
        "MIOpen", "miopenScaleTensor supports Float32/Float16 tensors only");
  Handle h(native_->mutex, native_->handles, ctx);
  Tensor Y(yd);
  const dnn_contract::ScalarValue v = dnn_contract::scalarValue(alpha, yd.type);
  dnn_contract::trace("ROCM", "tensorScale", "miopenScaleTensor");
  check(dnn_dyn::p_miopenScaleTensor(h.v, Y.v, y, v.data()),
        "miopenScaleTensor");
}

static void miopenScaledAdd(abi::miopenHandle_t h, float alpha1,
                            const TensorDesc &ad, const void *a, float alpha2,
                            const TensorDesc &bd, const void *b,
                            const TensorDesc &yd, void *y,
                            const char *operation, const char *vendor_call) {
  requireMiopenKernelType(yd, "miopenOpTensor");
  const ElementwiseViews v = elementwiseViews(ad, bd, yd, operation);
  Tensor A(v.a), B(v.b), C(v.y);
  float zero = 0;
  dnn_contract::trace("ROCM", operation, vendor_call);
  check(dnn_dyn::p_miopenOpTensor(h, miopenTensorOpAdd, &alpha1, A.v, a,
                                  &alpha2, B.v, b, &zero, C.v, y),
        "miopenOpTensor");
}

void MiOpenBackend::biasAdd(const TensorDesc &xd, const void *x,
                            const TensorDesc &bd, const void *b,
                            const TensorDesc &yd, void *y,
                            const ExecutionContext &ctx) {
  requireRocm(ctx, "biasAdd");
  const TensorDesc bias =
      dnn_contract::validateBiasAdd(xd, bd, yd, "MIOpen biasAdd");
  Handle h(native_->mutex, native_->handles, ctx);
  miopenScaledAdd(h.v, 1.0f, xd, x, 1.0f, bias, b, yd, y, "biasAdd",
                  "miopenOpTensor (miopenTensorOpAdd, broadcast bias)");
}

void MiOpenBackend::tensorSubtract(const TensorDesc &ad, const void *a,
                                   const TensorDesc &bd, const void *b,
                                   const TensorDesc &yd, void *y,
                                   const ExecutionContext &ctx) {
  requireRocm(ctx, "tensorSubtract");
  Handle h(native_->mutex, native_->handles, ctx);
  miopenScaledAdd(h.v, 1.0f, ad, a, -1.0f, bd, b, yd, y, "tensorSubtract",
                  "miopenOpTensor (miopenTensorOpAdd, alpha2 = -1)");
}

void MiOpenBackend::tensorScaledAdd(const TensorDesc &ad, const void *a,
                                    const TensorDesc &bd, const void *b,
                                    const TensorDesc &yd, void *y, float alpha,
                                    float beta, const ExecutionContext &ctx) {
  requireRocm(ctx, "tensorScaledAdd");
  dnn_contract::validateScaledAdd(ad, bd, yd, "MIOpen tensorScaledAdd");
  Handle h(native_->mutex, native_->handles, ctx);
  miopenScaledAdd(
      h.v, alpha, ad, a, beta, bd, b, yd, y, "tensorScaledAdd",
      "miopenOpTensor (miopenTensorOpAdd, alpha1 = alpha, alpha2 = beta)");
}

static void miopenLayoutTransform(abi::miopenHandle_t h,
                                  const dnn_contract::LayoutTransformViews &v,
                                  const void *x, void *y,
                                  const char *operation) {
  requireMiopenKernelType(v.x, "miopenTransformTensor");
  Tensor X(v.x), Y(v.y);
  const float one = 1.0f;
  const float zero = 0.0f;
  dnn_contract::trace("ROCM", operation, "miopenTransformTensor");
  check(dnn_dyn::p_miopenTransformTensor(h, &one, X.v, x, &zero, Y.v, y),
        "miopenTransformTensor");
}

void MiOpenBackend::tensorLayoutTransform(const TensorDesc &xd, const void *x,
                                          const TensorDesc &yd, void *y,
                                          const ExecutionContext &ctx) {
  requireRocm(ctx, "tensorLayoutTransform");
  const auto v = dnn_contract::validateTensorLayoutTransform(
      xd, yd, "MIOpen tensorLayoutTransform");
  dnn_contract::requireDistinctBuffers(x, y, v, "MIOpen tensorLayoutTransform");
  Handle h(native_->mutex, native_->handles, ctx);
  miopenLayoutTransform(h.v, v, x, y, "tensorLayoutTransform");
}

void MiOpenBackend::nchwToNhwc(const TensorDesc &xd, const void *x,
                               const TensorDesc &yd, void *y,
                               const ExecutionContext &ctx) {
  requireRocm(ctx, "nchwToNhwc");
  const auto v = dnn_contract::validateNchwToNhwc(xd, yd, "MIOpen nchwToNhwc");
  dnn_contract::requireDistinctBuffers(x, y, v, "MIOpen nchwToNhwc");
  Handle h(native_->mutex, native_->handles, ctx);
  miopenLayoutTransform(h.v, v, x, y, "nchwToNhwc");
}

void MiOpenBackend::nhwcToNchw(const TensorDesc &xd, const void *x,
                               const TensorDesc &yd, void *y,
                               const ExecutionContext &ctx) {
  requireRocm(ctx, "nhwcToNchw");
  const auto v = dnn_contract::validateNhwcToNchw(xd, yd, "MIOpen nhwcToNchw");
  dnn_contract::requireDistinctBuffers(x, y, v, "MIOpen nhwcToNchw");
  Handle h(native_->mutex, native_->handles, ctx);
  miopenLayoutTransform(h.v, v, x, y, "nhwcToNchw");
}

namespace {

struct MhaConstants {
  float descale_k = 1.0f;
  float descale_q = 1.0f;
  float descale_v = 1.0f;
  float descale_s = 1.0f;
  float scale_s = 1.0f;
  float scale_o = 1.0f;
  float dropout_probability = 0.0f;
  float padding = 0.0f;
  std::int64_t dropout_seed = 0;
  std::int64_t dropout_offset = 0;
};

std::string mhaUnsupportedReason(const dnn_contract::AttentionShape &shape,
                                 const AttentionDesc &attention,
                                 const TensorDesc &qd, const TensorDesc &kd,
                                 const TensorDesc &vd, const TensorDesc &od) {
  if (!dnn_dyn::hasMiopenMha())
    return "the installed MIOpen does not export the MHA Find-2.0 API";
  if (qd.type != DataType::Float32)
    return "the MIOpen MHA forward solver supports Float32 (and FP8) only";
  if (shape.has_mask)
    return "the MIOpen MHA forward solver has no additive attention mask";
  if (attention.causal)
    return "the MIOpen MHA forward solver does not implement causal masking";
  if (attention.dropout > 0.0f)
    return "attention dropout is not wired for the MIOpen MHA path in this "
           "release";
  if (shape.q_heads != shape.kv_heads)
    return "the MIOpen MHA forward solver requires equal query and key/value "
           "head counts (no GQA/MQA)";
  if (shape.q_len != shape.kv_len)
    return "the MIOpen MHA forward solver requires equal query and key/value "
           "sequence lengths";
  if (shape.head_dim != shape.value_dim)
    return "the MIOpen MHA forward solver requires equal Q/K and V head "
           "dimensions";
  if (!qd.isPacked() || !kd.isPacked() || !vd.isPacked() || !od.isPacked())
    return "the MIOpen MHA forward solver requires packed [B, H, S, D] tensors";
  return {};
}

} // namespace

void MiOpenBackend::scaledDotProductAttentionForward(
    const AttentionDesc &attention, const TensorDesc &qd, const void *q,
    const TensorDesc &kd, const void *k, const TensorDesc &vd, const void *v,
    const TensorDesc *mask_desc, const void *mask, const TensorDesc &od,
    void *o, const ExecutionContext &ctx) {
  requireRocm(ctx, "scaledDotProductAttentionForward");

  if ((mask_desc == nullptr) != (mask == nullptr))
    throw std::runtime_error("scaledDotProductAttentionForward: mask_desc and "
                             "mask must both be set or both be null");

  const auto shape =
      dnn_contract::validateAttention(attention, qd, kd, vd, mask_desc, od);
  const std::string reason =
      mhaUnsupportedReason(shape, attention, qd, kd, vd, od);
  if (!reason.empty())
    dnn_contract::unsupported("MIOpen", reason);

  Handle h(native_->mutex, native_->handles, ctx);
  Scratch scratch(ctx);

  int device = 0;
  checkHip(dnn_dyn::p_hipGetDevice(&device), "hipGetDevice");

  void *&constants = native_->mha_constants[device];
  if (!constants) {
    const MhaConstants init;
    checkHip(dnn_dyn::p_hipMalloc(&constants, sizeof(MhaConstants)),
             "hipMalloc(MHA constants)");
    checkHip(dnn_dyn::p_hipMemcpy(constants, &init, sizeof(MhaConstants),
                                  hipMemcpyHostToDevice),
             "hipMemcpy(MHA constants)");
  }

  const std::vector<std::int64_t> bhsd = {shape.batch, shape.q_heads,
                                          shape.q_len, shape.head_dim};
  const std::vector<std::int64_t> bhs1 = {shape.batch, shape.q_heads,
                                          shape.q_len, 1};
  const std::vector<std::int64_t> one = {1, 1, 1, 1};

  Tensor T_qkvo(DataType::Float32, bhsd, packedStrides(bhsd));
  Tensor T_stats(DataType::Float32, bhs1, packedStrides(bhs1));
  Tensor T_scalar(DataType::Float32, one, one);

  miopenTensorDescriptor_t T_index = nullptr;
  check(dnn_dyn::p_miopenCreateTensorDescriptor(&T_index),
        "miopenCreateTensorDescriptor");
  struct IndexGuard {
    miopenTensorDescriptor_t v;
    ~IndexGuard() {
      if (v)
        dnn_dyn::p_miopenDestroyTensorDescriptor(v);
    }
  } index_guard{T_index};
  const int one_dims[4] = {1, 1, 1, 1};
  check(dnn_dyn::p_miopenSetTensorDescriptor(T_index, miopenInt64, 4, one_dims,
                                             one_dims),
        "miopenSetTensorDescriptor(int64 scalar)");

  std::ostringstream key;
  key << "mha|" << h.v << '|' << shape.batch << ',' << shape.q_heads << ','
      << shape.q_len << ',' << shape.head_dim << '|' << shape.scale;

  auto &slot = native_->mha[key.str()];
  if (!slot) {
    miopenMhaDescriptor_t mha = nullptr;
    check(dnn_dyn::p_miopenCreateMhaDescriptor(&mha),
          "miopenCreateMhaDescriptor");
    check(dnn_dyn::p_miopenSetMhaDescriptor(mha, (float)shape.scale),
          "miopenSetMhaDescriptor");

    miopenProblem_t problem = nullptr;
    check(dnn_dyn::p_miopenCreateMhaProblem(&problem, mha,
                                            miopenProblemDirectionForward),
          "miopenCreateMhaProblem");

    struct ProblemGuard {
      miopenProblem_t v;
      ~ProblemGuard() {
        if (v)
          dnn_dyn::p_miopenDestroyProblem(v);
      }
    } problem_guard{problem};

    const struct {
      int id;
      miopenTensorDescriptor_t desc;
    } layout[] = {{miopenTensorMhaK, T_qkvo.v},
                  {miopenTensorMhaQ, T_qkvo.v},
                  {miopenTensorMhaV, T_qkvo.v},
                  {miopenTensorMhaDescaleK, T_scalar.v},
                  {miopenTensorMhaDescaleQ, T_scalar.v},
                  {miopenTensorMhaDescaleV, T_scalar.v},
                  {miopenTensorMhaDescaleS, T_scalar.v},
                  {miopenTensorMhaScaleS, T_scalar.v},
                  {miopenTensorMhaScaleO, T_scalar.v},
                  {miopenTensorMhaDropoutProbability, T_scalar.v},
                  {miopenTensorMhaDropoutSeed, T_index},
                  {miopenTensorMhaDropoutOffset, T_index},
                  {miopenTensorMhaO, T_qkvo.v},
                  {miopenTensorMhaAmaxO, T_scalar.v},
                  {miopenTensorMhaAmaxS, T_scalar.v},
                  {miopenTensorMhaM, T_stats.v},
                  {miopenTensorMhaZInv, T_stats.v}};

    for (const auto &entry : layout) {
      check(dnn_dyn::p_miopenSetProblemTensorDescriptor(problem, entry.id,
                                                        entry.desc),
            "miopenSetProblemTensorDescriptor");
    }

    std::unique_ptr<miopen_detail::MhaSolution> found(
        new miopen_detail::MhaSolution());
    std::size_t count = 0;
    check(dnn_dyn::p_miopenFindSolutions(h.v, problem, nullptr,
                                         &found->solution, &count, 1),
          "miopenFindSolutions(MHA)");
    if (count == 0 || !found->solution)
      dnn_contract::unsupported(
          "MIOpen",
          "miopenFindSolutions found no MHA forward solver for this problem");

    check(dnn_dyn::p_miopenGetSolutionWorkspaceSize(found->solution,
                                                    &found->workspace),
          "miopenGetSolutionWorkspaceSize");
    slot = std::move(found);
  }

  char *c = static_cast<char *>(constants);
  const std::size_t stat_bytes =
      static_cast<std::size_t>(shape.batch * shape.q_heads * shape.q_len) *
      sizeof(float);
  void *m_stats = scratch.get(stat_bytes);
  void *z_inv = scratch.get(stat_bytes);
  void *amax_o = scratch.get(sizeof(float));
  void *amax_s = scratch.get(sizeof(float));
  void *workspace = scratch.get(slot->workspace);

  const miopenTensorArgument_t args[] = {
      {miopenTensorMhaK, nullptr, const_cast<void *>(k)},
      {miopenTensorMhaQ, nullptr, const_cast<void *>(q)},
      {miopenTensorMhaV, nullptr, const_cast<void *>(v)},
      {miopenTensorMhaDescaleK, nullptr, c + offsetof(MhaConstants, descale_k)},
      {miopenTensorMhaDescaleQ, nullptr, c + offsetof(MhaConstants, descale_q)},
      {miopenTensorMhaDescaleV, nullptr, c + offsetof(MhaConstants, descale_v)},
      {miopenTensorMhaDescaleS, nullptr, c + offsetof(MhaConstants, descale_s)},
      {miopenTensorMhaScaleS, nullptr, c + offsetof(MhaConstants, scale_s)},
      {miopenTensorMhaScaleO, nullptr, c + offsetof(MhaConstants, scale_o)},
      {miopenTensorMhaDropoutProbability, nullptr,
       c + offsetof(MhaConstants, dropout_probability)},
      {miopenTensorMhaDropoutSeed, nullptr,
       c + offsetof(MhaConstants, dropout_seed)},
      {miopenTensorMhaDropoutOffset, nullptr,
       c + offsetof(MhaConstants, dropout_offset)},
      {miopenTensorMhaO, nullptr, o},
      {miopenTensorMhaAmaxO, nullptr, amax_o},
      {miopenTensorMhaAmaxS, nullptr, amax_s},
      {miopenTensorMhaM, nullptr, m_stats},
      {miopenTensorMhaZInv, nullptr, z_inv}};

  dnn_contract::trace("ROCM", "scaledDotProductAttentionForward",
                      "miopenRunSolution(MHA forward)");
  check(dnn_dyn::p_miopenRunSolution(h.v, slot->solution,
                                     sizeof(args) / sizeof(args[0]), args,
                                     workspace, slot->workspace),
        "miopenRunSolution(MHA)");
}

DnnSupport MiOpenBackend::supports(const DnnCapabilityQuery &query,
                                   const ExecutionContext &ctx) const {
  if (ctx.backend != ExecutionBackend::ROCM)
    return DnnSupport::no("the MIOpen backend executes on HIP device memory "
                          "(ExecutionBackend::ROCM)");

  try {
    const TensorDesc &x = query.tensor(0);

    for (const auto &t : query.tensors) {
      if (t.dims.empty() || t.dims.size() > 5)
        return DnnSupport::no("MIOpen tensors must have rank 1..5");
      t.spanElements();
    }

    switch (query.operation) {
    case DnnOperation::ActivationForward:
    case DnnOperation::ActivationBackward:
      if (query.activation.mode == ActivationMode::SiLU) {
        if (x.isPacked())
          return DnnSupport::yes("CLAP runtime-compiled HIP kernel (MIOpen "
                                 "has no SiLU mode)");
        if (x.type == DataType::BFloat16)
          return DnnSupport::no("strided BFloat16 SiLU needs miopenOpTensor, "
                                "which has no BFloat16 kernel");
        return DnnSupport::yes(
            "composed from native MIOpen primitives: LOGISTIC activation + "
            "miopenOpTensor (MIOpen has no SiLU mode)");
      }
      if (query.operation == DnnOperation::ActivationBackward &&
          query.activation.mode == ActivationMode::ReLU &&
          x.type == DataType::Float16 && x.isPacked())
        return DnnSupport::yes("CLAP runtime-compiled HIP kernel for packed "
                               "Float16 ReLU backward");
      if (query.activation.mode == ActivationMode::LeakyReLU)
        return DnnSupport::yes(
            "miopenActivation* with miopenActivationLEAKYRELU");
      if (query.activation.mode == ActivationMode::Softplus)
        return DnnSupport::yes(
            "miopenActivation* with miopenActivationSOFTRELU");
      if (query.activation.mode == ActivationMode::Abs)
        return DnnSupport::yes("miopenActivation* with miopenActivationABS");
      return DnnSupport::yes("miopenActivation*");

    case DnnOperation::SoftmaxForward:
    case DnnOperation::SoftmaxBackward: {
      const int axis = x.normalizeAxis(query.softmax.axis, "supports(softmax)");
      dnn_contract::AxisView view;
      if (!dnn_contract::makeAxisView(x, axis, view))
        return DnnSupport::no("the dimensions around the softmax axis cannot "
                              "be collapsed into an MIOpen [N, C, H, 1] view");
      return DnnSupport::yes(
          query.softmax.log_softmax
              ? "miopenSoftmax*_V2 with MIOPEN_SOFTMAX_LOG"
              : "miopenSoftmax*_V2 with MIOPEN_SOFTMAX_ACCURATE");
    }

    case DnnOperation::LayerNormForward:
    case DnnOperation::LayerNormBackward:
      if (!x.isPacked())
        return DnnSupport::no("MIOpen LayerNorm requires packed tensors");
      if (query.operation == DnnOperation::LayerNormBackward &&
          x.type != DataType::Float32)
        return DnnSupport::no(
            "MIOpen stores LayerNorm statistics in the tensor datatype; "
            "Float32 statistics require Float32 tensors");
      if (x.type != DataType::Float32)
        return DnnSupport::yes(
            "miopenLayerNormForward (MIOPEN_WEIGHT_BIAS), inference only: "
            "saved_mean and saved_rstd must be null because MIOpen stores "
            "statistics in the tensor datatype");
      return DnnSupport::yes("miopenLayerNorm* (MIOPEN_WEIGHT_BIAS)");

    case DnnOperation::RmsNormForward:
    case DnnOperation::RmsNormBackward:
      if (!dnn_dyn::hasMiopenT5LayerNorm())
        return DnnSupport::no("the installed MIOpen does not export "
                              "miopenT5LayerNorm* (RMSNorm)");
      dnn_contract::normalizeLastAxis(x, query.rms_norm.axis,
                                      "supports(rmsNorm)");
      if (!x.isPacked())
        return DnnSupport::no("MIOpen T5LayerNorm requires packed tensors");
      if (query.operation == DnnOperation::RmsNormBackward &&
          x.type != DataType::Float32)
        return DnnSupport::no(
            "MIOpen stores RMSNorm statistics in the tensor datatype; Float32 "
            "statistics require Float32 tensors");
      if (x.type != DataType::Float32)
        return DnnSupport::yes(
            "miopenT5LayerNormForward (MIOPEN_WEIGHT_BIAS_T5), inference only: "
            "saved_rstd must be null because MIOpen stores statistics in the "
            "tensor datatype");
      return DnnSupport::yes("miopenT5LayerNorm* (MIOPEN_WEIGHT_BIAS_T5)");

    case DnnOperation::ScaledDotProductAttentionForward: {
      const TensorDesc *mask = query.has_mask ? &query.tensor(4) : nullptr;
      const auto shape = dnn_contract::validateAttention(
          query.attention, query.tensor(0), query.tensor(1), query.tensor(2),
          mask, query.tensor(3));
      const std::string reason = mhaUnsupportedReason(
          shape, query.attention, query.tensor(0), query.tensor(1),
          query.tensor(2), query.tensor(3));
      if (!reason.empty())
        return DnnSupport::no(reason);
      return DnnSupport::yes("MIOpen MHA Find-2.0 forward solver (solver "
                             "availability is checked by miopenFindSolutions)");
    }

    case DnnOperation::ConvolutionForward:
    case DnnOperation::ConvolutionBackwardData:
    case DnnOperation::ConvolutionBackwardWeights:
      if (x.rank() != 4)
        return DnnSupport::no("convolution expects 4D NCHW tensors");
      if (query.tensors.size() < 3) {
        if (query.convolution.groups != 1)
          return DnnSupport::no("grouped convolution capability queries need "
                                "{x, w, y} descriptors");
        return DnnSupport::yes();
      }
      dnn_contract::validateConvolutionGroups(
          query.tensor(0), query.tensor(1), query.tensor(2), query.convolution,
          "supports(convolution)");
      return DnnSupport::yes(
          query.convolution.groups == 1
              ? "miopenConvolution*"
              : "miopenConvolution* with miopenSetConvolutionGroupCount");

    case DnnOperation::ConvolutionTransposeForward:
    case DnnOperation::ConvolutionTransposeBackwardData:
    case DnnOperation::ConvolutionTransposeBackwardWeights:
      if (query.convolution.groups != 1)
        return DnnSupport::no("grouped convolution is supported for forward, "
                              "backward data and backward weights only");
      if (x.rank() != 4)
        return DnnSupport::no("convolution expects 4D NCHW tensors");
      return DnnSupport::yes();

    case DnnOperation::FusedConvolutionBiasActivation:
      if (query.convolution.groups != 1)
        return DnnSupport::no("grouped convolution is supported for forward, "
                              "backward data and backward weights only");
      if (query.activation.mode == ActivationMode::SiLU)
        return DnnSupport::no("MIOpen has no SiLU activation mode for the "
                              "fused convolution path");
      if (x.rank() != 4)
        return DnnSupport::no("convolution expects 4D NCHW tensors");
      return DnnSupport::yes(
          "miopenConvolutionForward + miopenConvolutionForwardBias + "
          "miopenActivationForward");

    case DnnOperation::DropoutForward:
    case DnnOperation::DropoutBackward:
      if (x.type != DataType::Float32 && x.type != DataType::Float16)
        return DnnSupport::no(
            "MIOpen dropout supports Float32 and Float16 tensors only");
      return DnnSupport::yes("miopenDropout* with caller-owned reserve space");

    case DnnOperation::TensorAdd:
    case DnnOperation::TensorMultiply:
    case DnnOperation::TensorMin:
    case DnnOperation::TensorMax:
      if (x.type == DataType::BFloat16)
        return DnnSupport::no(
            "MIOpen has no BFloat16 kernel for miopenOpTensor");
      return DnnSupport::yes("miopenOpTensor");

    case DnnOperation::TensorReduceSum:
    case DnnOperation::TensorReduceProduct:
    case DnnOperation::TensorReduceMax:
    case DnnOperation::TensorReduceMin:
    case DnnOperation::TensorReduceMean:
    case DnnOperation::TensorReduceNorm1:
    case DnnOperation::TensorReduceNorm2:
    case DnnOperation::TensorReduceAmax:
      if (x.type == DataType::BFloat16)
        return DnnSupport::no(
            "MIOpen has no BFloat16 kernel for miopenReduceTensor");
      return DnnSupport::yes("miopenReduceTensor");

    case DnnOperation::TensorFill:
      return DnnSupport::yes("miopenSetTensor");

    case DnnOperation::TensorScale:
      if (x.type == DataType::BFloat16)
        return DnnSupport::no(
            "miopenScaleTensor supports Float32/Float16 tensors only");
      return DnnSupport::yes("miopenScaleTensor");

    case DnnOperation::BiasAdd:
      if (query.tensors.size() < 3)
        return DnnSupport::no(
            "BiasAdd capability queries need {x, bias, y} descriptors");
      if (x.type == DataType::BFloat16)
        return DnnSupport::no(
            "MIOpen has no BFloat16 kernel for miopenOpTensor");
      elementwiseViews(
          query.tensor(0),
          dnn_contract::validateBiasAdd(query.tensor(0), query.tensor(1),
                                        query.tensor(2), "supports(biasAdd)"),
          query.tensor(2), "supports(biasAdd)");
      return DnnSupport::yes(
          "miopenOpTensor (miopenTensorOpAdd, broadcast bias)");

    case DnnOperation::TensorSubtract:
      if (x.type == DataType::BFloat16)
        return DnnSupport::no(
            "MIOpen has no BFloat16 kernel for miopenOpTensor");
      return DnnSupport::yes("miopenOpTensor (miopenTensorOpAdd, alpha2 = -1)");

    case DnnOperation::TensorScaledAdd:
      if (query.tensors.size() < 3)
        return DnnSupport::no(
            "TensorScaledAdd capability queries need {a, b, y} descriptors");
      if (x.type == DataType::BFloat16)
        return DnnSupport::no(
            "MIOpen has no BFloat16 kernel for miopenOpTensor");
      dnn_contract::validateScaledAdd(query.tensor(0), query.tensor(1),
                                      query.tensor(2),
                                      "supports(tensorScaledAdd)");
      elementwiseViews(query.tensor(0), query.tensor(1), query.tensor(2),
                       "supports(tensorScaledAdd)");
      return DnnSupport::yes(
          "miopenOpTensor (miopenTensorOpAdd, alpha1 = alpha, alpha2 = beta)");

    case DnnOperation::LayoutTransform:
      if (query.tensors.size() < 2)
        return DnnSupport::no(
            "LayoutTransform capability queries need {x, y} descriptors");
      if (x.type == DataType::BFloat16)
        return DnnSupport::no(
            "MIOpen has no BFloat16 kernel for miopenTransformTensor");
      dnn_contract::validateTensorLayoutTransform(
          query.tensor(0), query.tensor(1), "supports(layoutTransform)");
      return DnnSupport::yes("miopenTransformTensor (alpha = 1, beta = 0)");

    default:
      if (x.rank() != 4)
        return DnnSupport::no(std::string(dnnOperationName(query.operation)) +
                              " expects 4D NCHW tensors");
      return DnnSupport::yes();
    }
  } catch (const std::exception &e) {
    return DnnSupport::no(e.what());
  }
}

} // namespace clap
