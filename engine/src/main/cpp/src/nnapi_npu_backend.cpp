// src/nnapi_npu_backend.cpp - Qualcomm Hexagon NPU offload backend for
// NoteDream, targeting the Hexagon 698 DSP (v66, HVX + HTA) via dynamic
// Android NNAPI NDK symbols (API 29+, <android/NeuralNetworks.h>).
//
// Compiles cleanly on Windows MSVC (host stub) and Android NDK Clang 17+
// (arm64-v8a). All NNAPI symbols are resolved via dlopen("libneuralnetworks.so")
// with exact official NDK C ABI signatures.

#include "notedream/npu_backend.hpp"

#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef __ANDROID__
#include <android/NeuralNetworks.h>
#include <android/log.h>
#include <dlfcn.h>
#define HM_NPU_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "NoteDreamNPU", __VA_ARGS__)
#define HM_NPU_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "NoteDreamNPU", __VA_ARGS__)
#else
#define HM_NPU_LOGI(...) ((void)0)
#define HM_NPU_LOGE(...) ((void)0)
#endif

namespace notedream {
namespace {

inline std::uint64_t now_us() {
    using clock = std::chrono::steady_clock;
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            clock::now().time_since_epoch())
            .count());
}

// Quantized int8 x fp32 reference fallback:
// out[t][o] = (sum_i w[o][i] * in[t][i]) * weight_scales[o] + bias[o]
void reference_linear_microbatch(const QuantizedLinearOp& op,
                                 const float* input_fp32,
                                 float* output_fp32) {
    const std::uint32_t T = op.batch_tokens;
    const std::uint32_t I = op.in_features;
    const std::uint32_t O = op.out_features;
    if (!op.weights || !op.weight_scales || !input_fp32 || !output_fp32) {
        return;
    }
    for (std::uint32_t t = 0; t < T; ++t) {
        const float* in_row = input_fp32 + static_cast<std::size_t>(t) * I;
        float* out_row = output_fp32 + static_cast<std::size_t>(t) * O;
        for (std::uint32_t o = 0; o < O; ++o) {
            const std::int8_t* w_row = op.weights + static_cast<std::size_t>(o) * I;
            float acc = 0.0f;
            for (std::uint32_t i = 0; i < I; ++i) {
                acc += static_cast<float>(w_row[i]) * in_row[i];
            }
            acc *= op.weight_scales[o];
            if (op.bias) {
                acc += op.bias[o];
            }
            out_row[o] = acc;
        }
    }
}

#ifdef __ANDROID__

std::string to_lower(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

// Exact official Android NDK API 29+ NNAPI C ABI signatures.
struct NnapiSyms {
    bool loaded = false;
    void* handle = nullptr;

    // Device discovery (API 29+)
    int (*getDeviceCount)(uint32_t* numDevices) = nullptr;
    int (*getDevice)(uint32_t devIndex, ANeuralNetworksDevice** device) = nullptr;
    int (*Device_getName)(const ANeuralNetworksDevice* device, const char** name) = nullptr;
    int (*Device_getType)(const ANeuralNetworksDevice* device, int32_t* type) = nullptr;

    // Model construction
    int (*Model_create)(ANeuralNetworksModel** model) = nullptr;
    void (*Model_free)(ANeuralNetworksModel* model) = nullptr;
    int (*Model_finish)(ANeuralNetworksModel* model) = nullptr;
    int (*Model_addOperand)(ANeuralNetworksModel* model,
                            const ANeuralNetworksOperandType* type) = nullptr;
    int (*Model_setOperandValue)(ANeuralNetworksModel* model, int32_t index,
                                 const void* buffer, size_t length) = nullptr;
    int (*Model_addOperation)(ANeuralNetworksModel* model,
                              ANeuralNetworksOperationType type,
                              uint32_t inputCount, const uint32_t* inputs,
                              uint32_t outputCount, const uint32_t* outputs) = nullptr;
    int (*Model_identifyInputsAndOutputs)(ANeuralNetworksModel* model,
                                          uint32_t inputCount, const uint32_t* inputs,
                                          uint32_t outputCount, const uint32_t* outputs) = nullptr;

    // Compilation (API 29+)
    int (*Compilation_createForDevices)(ANeuralNetworksModel* model,
                                        const ANeuralNetworksDevice* const* devices,
                                        uint32_t numDevices,
                                        ANeuralNetworksCompilation** compilation) = nullptr;
    int (*Compilation_setPreference)(ANeuralNetworksCompilation* compilation,
                                     int32_t preference) = nullptr;
    int (*Compilation_finish)(ANeuralNetworksCompilation* compilation) = nullptr;
    void (*Compilation_free)(ANeuralNetworksCompilation* compilation) = nullptr;

    // Execution
    int (*Execution_create)(ANeuralNetworksCompilation* compilation,
                            ANeuralNetworksExecution** execution) = nullptr;
    int (*Execution_setInput)(ANeuralNetworksExecution* execution, int32_t index,
                              const ANeuralNetworksOperandType* type,
                              const void* buffer, size_t length) = nullptr;
    int (*Execution_setOutput)(ANeuralNetworksExecution* execution, int32_t index,
                               const ANeuralNetworksOperandType* type,
                               void* buffer, size_t length) = nullptr;
    int (*Execution_startCompute)(ANeuralNetworksExecution* execution,
                                  ANeuralNetworksEvent** event) = nullptr;
    void (*Execution_free)(ANeuralNetworksExecution* execution) = nullptr;

    // Event
    int (*Event_wait)(ANeuralNetworksEvent* event) = nullptr;
    void (*Event_free)(ANeuralNetworksEvent* event) = nullptr;
};

template <typename T>
T resolve(void* h, const char* name) {
    return reinterpret_cast<T>(dlsym(h, name));
}

void load_nnapi_syms(NnapiSyms& s) {
    // Pin libneuralnetworks.so for process lifetime: dlclose() unmaps Qualcomm
    // HIDL client code while HwBinder threads remain active -> SIGSEGV.
    static void* pinned_handle = dlopen("libneuralnetworks.so", RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    s.handle = pinned_handle;
    if (!s.handle) return;

    s.getDeviceCount = resolve<decltype(s.getDeviceCount)>(s.handle, "ANeuralNetworks_getDeviceCount");
    s.getDevice = resolve<decltype(s.getDevice)>(s.handle, "ANeuralNetworks_getDevice");
    s.Device_getName = resolve<decltype(s.Device_getName)>(s.handle, "ANeuralNetworksDevice_getName");
    s.Device_getType = resolve<decltype(s.Device_getType)>(s.handle, "ANeuralNetworksDevice_getType");

    s.Model_create = resolve<decltype(s.Model_create)>(s.handle, "ANeuralNetworksModel_create");
    s.Model_free = resolve<decltype(s.Model_free)>(s.handle, "ANeuralNetworksModel_free");
    s.Model_finish = resolve<decltype(s.Model_finish)>(s.handle, "ANeuralNetworksModel_finish");
    s.Model_addOperand = resolve<decltype(s.Model_addOperand)>(s.handle, "ANeuralNetworksModel_addOperand");
    s.Model_setOperandValue = resolve<decltype(s.Model_setOperandValue)>(s.handle, "ANeuralNetworksModel_setOperandValue");
    s.Model_addOperation = resolve<decltype(s.Model_addOperation)>(s.handle, "ANeuralNetworksModel_addOperation");
    s.Model_identifyInputsAndOutputs = resolve<decltype(s.Model_identifyInputsAndOutputs)>(
        s.handle, "ANeuralNetworksModel_identifyInputsAndOutputs");

    s.Compilation_createForDevices = resolve<decltype(s.Compilation_createForDevices)>(
        s.handle, "ANeuralNetworksCompilation_createForDevices");
    s.Compilation_setPreference = resolve<decltype(s.Compilation_setPreference)>(
        s.handle, "ANeuralNetworksCompilation_setPreference");
    s.Compilation_finish = resolve<decltype(s.Compilation_finish)>(
        s.handle, "ANeuralNetworksCompilation_finish");
    s.Compilation_free = resolve<decltype(s.Compilation_free)>(
        s.handle, "ANeuralNetworksCompilation_free");

    s.Execution_create = resolve<decltype(s.Execution_create)>(s.handle, "ANeuralNetworksExecution_create");
    s.Execution_setInput = resolve<decltype(s.Execution_setInput)>(s.handle, "ANeuralNetworksExecution_setInput");
    s.Execution_setOutput = resolve<decltype(s.Execution_setOutput)>(s.handle, "ANeuralNetworksExecution_setOutput");
    s.Execution_startCompute = resolve<decltype(s.Execution_startCompute)>(
        s.handle, "ANeuralNetworksExecution_startCompute");
    s.Execution_free = resolve<decltype(s.Execution_free)>(s.handle, "ANeuralNetworksExecution_free");

    s.Event_wait = resolve<decltype(s.Event_wait)>(s.handle, "ANeuralNetworksEvent_wait");
    s.Event_free = resolve<decltype(s.Event_free)>(s.handle, "ANeuralNetworksEvent_free");

    s.loaded = s.getDeviceCount && s.getDevice && s.Device_getName &&
               s.Model_create && s.Model_free && s.Model_finish &&
               s.Model_addOperand && s.Model_setOperandValue &&
               s.Model_addOperation && s.Model_identifyInputsAndOutputs &&
               s.Compilation_createForDevices && s.Compilation_finish &&
               s.Compilation_free && s.Execution_create &&
               s.Execution_setInput && s.Execution_setOutput &&
               s.Execution_startCompute && s.Execution_free &&
               s.Event_wait && s.Event_free;
}

enum class FcPrecision : std::uint8_t {
    FP32 = 0,
    FP16 = 1,
    QUANT8_ASYMM = 2,
};

struct CompiledGraph {
    ANeuralNetworksModel* model = nullptr;
    ANeuralNetworksCompilation* compilation = nullptr;
    FcPrecision precision = FcPrecision::FP32;
    std::vector<std::uint8_t> w_buf; // Keep alive for NNAPI Model lifetime (>128B).
    std::vector<std::uint8_t> b_buf;
};

struct CompiledMlp {
    ANeuralNetworksModel* model = nullptr;
    ANeuralNetworksCompilation* compilation = nullptr;
    FcPrecision precision = FcPrecision::QUANT8_ASYMM;
    std::uint32_t batch_tokens = 0;
    std::uint32_t in_dim = 0;
    std::uint32_t out_dim = 0;
    float in_scale = 1.0f / 64.0f;
    float out_scale = 1.0f / 16.0f;
    std::vector<std::vector<std::uint8_t>> const_bufs;
};

const char* precision_name(FcPrecision p) {
    switch (p) {
        case FcPrecision::FP32: return "FP32";
        case FcPrecision::FP16: return "FP16";
        case FcPrecision::QUANT8_ASYMM: return "QUANT8_ASYMM";
    }
    return "?";
}

inline std::string graph_cache_key(const std::string& graph_id,
                                     std::uint32_t batch_tokens,
                                     std::uint32_t in_features,
                                     std::uint32_t out_features) {
    return graph_id + ":" + std::to_string(batch_tokens) + "x" +
           std::to_string(in_features) + "x" + std::to_string(out_features);
}

class NnapiHexagonBackend final : public NpuOffloadBackend {
public:
    NnapiHexagonBackend() = default;
    ~NnapiHexagonBackend() override { shutdown(); }

    NpuBackendType backend_type() const override { return NpuBackendType::NNAPI_HEXAGON; }

    std::string device_name() const override {
        std::lock_guard<std::mutex> lk(mutex_);
        return chosen_name_.empty() ? "Qualcomm Hexagon 698 (HTA/DSP) via NNAPI" : chosen_name_;
    }

    bool is_available() const override {
        std::lock_guard<std::mutex> lk(mutex_);
        return available_;
    }

    bool initialize() override {
        std::lock_guard<std::mutex> lk(mutex_);
        return initialize_locked();
    }

    void shutdown() override {
        std::lock_guard<std::mutex> lk(mutex_);
        for (auto& kv : graphs_) {
            if (kv.second.compilation && syms_.Compilation_free) {
                syms_.Compilation_free(kv.second.compilation);
            }
            if (kv.second.model && syms_.Model_free) {
                syms_.Model_free(kv.second.model);
            }
        }
        graphs_.clear();
        for (auto& kv : mlps_) {
            if (kv.second.compilation && syms_.Compilation_free) {
                syms_.Compilation_free(kv.second.compilation);
            }
            if (kv.second.model && syms_.Model_free) {
                syms_.Model_free(kv.second.model);
            }
        }
        mlps_.clear();
        // Intentionally do NOT dlclose(syms_.handle); keep libneuralnetworks.so pinned.
        syms_.handle = nullptr;
        syms_ = NnapiSyms{};
        hexagon_device_ = nullptr;
        chosen_name_.clear();
        available_ = false;
        initialized_ = false;
    }

    NpuDispatchResult run_linear_microbatch(const QuantizedLinearOp& op,
                                            const float* input_fp32,
                                            float* output_fp32) override {
        NpuDispatchResult res;
        const std::uint64_t t0 = now_us();

        if (!op.weights || !op.weight_scales || !input_fp32 || !output_fp32) {
            res.error = "null operand pointer";
            return res;
        }
        if (op.in_features == 0 || op.out_features == 0 || op.batch_tokens == 0) {
            res.error = "zero-sized linear op";
            return res;
        }

        std::lock_guard<std::mutex> lk(mutex_);
        if (!initialized_) {
            initialize_locked();
        }
        if (!available_) {
            reference_linear_microbatch(op, input_fp32, output_fp32);
            res.ok = true;
            res.exec_us = now_us() - t0;
            res.error = "nnapi-hexagon-unavailable: reference fallback";
            return res;
        }

        // Dequantize int8 weights to FP32 for NNAPI FULLY_CONNECTED when compiling
        // a shape-cached graph; note QNN/HTA INT8 per-channel execution can replace
        // this once static weights are bound ahead of time.
        const std::string key = graph_cache_key(
            "fc:" + std::to_string(reinterpret_cast<std::uintptr_t>(op.weights)),
            op.batch_tokens, op.in_features, op.out_features);
        auto it = graphs_.find(key);
        if (it == graphs_.end()) {
            CompiledGraph built;
            if (!build_fc_graph(op, built)) {
                reference_linear_microbatch(op, input_fp32, output_fp32);
                res.ok = true;
                res.exec_us = now_us() - t0;
                res.error = "nnapi-compile-fallback: " + last_error_;
                return res;
            }
            it = graphs_.emplace(key, std::move(built)).first;
        }

        ANeuralNetworksExecution* exec = nullptr;
        const int create_rc = syms_.Execution_create(it->second.compilation, &exec);
        if (create_rc != ANEURALNETWORKS_NO_ERROR || !exec) {
            reference_linear_microbatch(op, input_fp32, output_fp32);
            res.ok = true;
            res.exec_us = now_us() - t0;
            res.error = "nnapi-exec-create-fallback rc=" + std::to_string(create_rc);
            return res;
        }

        const FcPrecision prec = it->second.precision;
        const std::size_t in_count = static_cast<std::size_t>(op.batch_tokens) * op.in_features;
        const std::size_t out_count = static_cast<std::size_t>(op.batch_tokens) * op.out_features;

        int rc = ANEURALNETWORKS_NO_ERROR;
        if (prec == FcPrecision::FP32) {
            rc = syms_.Execution_setInput(exec, 0, nullptr, input_fp32, sizeof(float) * in_count);
            if (rc == ANEURALNETWORKS_NO_ERROR)
                rc = syms_.Execution_setOutput(exec, 0, nullptr, output_fp32, sizeof(float) * out_count);
        } else if (prec == FcPrecision::FP16) {
            std::vector<_Float16> in_fp16(in_count);
            for (std::size_t i = 0; i < in_count; ++i) in_fp16[i] = static_cast<_Float16>(input_fp32[i]);
            std::vector<_Float16> out_fp16(out_count);
            rc = syms_.Execution_setInput(exec, 0, nullptr, in_fp16.data(), sizeof(_Float16) * in_count);
            if (rc == ANEURALNETWORKS_NO_ERROR)
                rc = syms_.Execution_setOutput(exec, 0, nullptr, out_fp16.data(), sizeof(_Float16) * out_count);
            ANeuralNetworksEvent* event = nullptr;
            if (rc == ANEURALNETWORKS_NO_ERROR) rc = syms_.Execution_startCompute(exec, &event);
            if (rc == ANEURALNETWORKS_NO_ERROR && event) {
                rc = syms_.Event_wait(event);
                syms_.Event_free(event);
            }
            syms_.Execution_free(exec);
            if (rc == ANEURALNETWORKS_NO_ERROR) {
                for (std::size_t i = 0; i < out_count; ++i) output_fp32[i] = static_cast<float>(out_fp16[i]);
                res.ok = true;
                res.exec_us = now_us() - t0;
                return res;
            }
            reference_linear_microbatch(op, input_fp32, output_fp32);
            res.ok = true;
            res.exec_us = now_us() - t0;
            res.error = "nnapi-fp16-compute-fallback rc=" + std::to_string(rc);
            return res;
        } else {
            // QUANT8_ASYMM (uint8, zero_point=128) for Hexagon 698 HVX/HTA.
            constexpr float kInScale = 1.0f / 64.0f;
            constexpr float kOutScale = 1.0f / 16.0f;
            auto q_u8 = [](float v, float scale) -> std::uint8_t {
                int q = static_cast<int>(v / scale) + 128;
                if (q < 0) q = 0;
                if (q > 255) q = 255;
                return static_cast<std::uint8_t>(q);
            };
            std::vector<std::uint8_t> in_q(in_count);
            for (std::size_t i = 0; i < in_count; ++i) in_q[i] = q_u8(input_fp32[i], kInScale);
            std::vector<std::uint8_t> out_q(out_count);
            rc = syms_.Execution_setInput(exec, 0, nullptr, in_q.data(), in_q.size());
            if (rc == ANEURALNETWORKS_NO_ERROR)
                rc = syms_.Execution_setOutput(exec, 0, nullptr, out_q.data(), out_q.size());
            ANeuralNetworksEvent* event = nullptr;
            if (rc == ANEURALNETWORKS_NO_ERROR) rc = syms_.Execution_startCompute(exec, &event);
            if (rc == ANEURALNETWORKS_NO_ERROR && event) {
                rc = syms_.Event_wait(event);
                syms_.Event_free(event);
            }
            syms_.Execution_free(exec);
            if (rc == ANEURALNETWORKS_NO_ERROR) {
                for (std::size_t i = 0; i < out_count; ++i) {
                    output_fp32[i] = (static_cast<float>(out_q[i]) - 128.0f) * kOutScale;
                }
                res.ok = true;
                res.exec_us = now_us() - t0;
                return res;
            }
            reference_linear_microbatch(op, input_fp32, output_fp32);
            res.ok = true;
            res.exec_us = now_us() - t0;
            res.error = "nnapi-q8-compute-fallback rc=" + std::to_string(rc);
            return res;
        }

        ANeuralNetworksEvent* event = nullptr;
        if (rc == ANEURALNETWORKS_NO_ERROR) {
            rc = syms_.Execution_startCompute(exec, &event);
        }
        if (rc == ANEURALNETWORKS_NO_ERROR && event) {
            rc = syms_.Event_wait(event);
            syms_.Event_free(event);
        }
        syms_.Execution_free(exec);

        if (rc != ANEURALNETWORKS_NO_ERROR) {
            reference_linear_microbatch(op, input_fp32, output_fp32);
            res.ok = true;
            res.exec_us = now_us() - t0;
            res.error = "nnapi-compute-fallback rc=" + std::to_string(rc);
            HM_NPU_LOGE("NNAPI compute failed on %s rc=%d", chosen_name_.c_str(), rc);
            return res;
        }

        res.ok = true;
        res.exec_us = now_us() - t0;
        res.device_name = chosen_name_;
        return res;
    }

    bool compile_static_mlp(const std::string& graph_id,
                            std::uint32_t batch_tokens,
                            const std::vector<HexagonStaticLayer>& layers,
                            float input_abs_max,
                            std::string* err) override {
        if (graph_id.empty() || batch_tokens == 0 || layers.empty()) {
            if (err) *err = "invalid static MLP parameters";
            return false;
        }
        for (std::size_t i = 0; i < layers.size(); ++i) {
            const auto& l = layers[i];
            if (l.in_dim == 0 || l.out_dim == 0 ||
                l.weights.size() != static_cast<std::size_t>(l.out_dim) * l.in_dim ||
                (!l.bias.empty() && l.bias.size() != l.out_dim)) {
                if (err) *err = "invalid layer dimensions in static MLP";
                return false;
            }
            if (i > 0 && l.in_dim != layers[i - 1].out_dim) {
                if (err) *err = "mismatched layer dimensions in static MLP";
                return false;
            }
        }

        std::lock_guard<std::mutex> lk(mutex_);
        if (!initialized_) {
            initialize_locked();
        }
        if (!available_) {
            if (err) *err = last_error_.empty() ? "NNAPI Hexagon unavailable" : last_error_;
            return false;
        }

        const std::string key = graph_cache_key(
            graph_id, batch_tokens, layers.front().in_dim, layers.back().out_dim);
        auto old = mlps_.find(key);
        if (old != mlps_.end()) {
            if (old->second.compilation && syms_.Compilation_free) {
                syms_.Compilation_free(old->second.compilation);
            }
            if (old->second.model && syms_.Model_free) {
                syms_.Model_free(old->second.model);
            }
            mlps_.erase(old);
        }

        CompiledMlp built;
        for (FcPrecision prec : {FcPrecision::QUANT8_ASYMM, FcPrecision::FP16, FcPrecision::FP32}) {
            if (build_mlp_graph_prec(batch_tokens, layers, input_abs_max, prec, built)) {
                HM_NPU_LOGI("NNAPI compiled static MLP '%s' (%zu layers, B=%u, %u->%u) on %s precision=%s",
                            graph_id.c_str(), layers.size(), batch_tokens,
                            layers.front().in_dim, layers.back().out_dim,
                            chosen_name_.c_str(), precision_name(prec));
                mlps_.emplace(key, std::move(built));
                return true;
            }
        }
        if (err) *err = last_error_;
        return false;
    }

    NpuDispatchResult run_static_mlp(const std::string& graph_id,
                                     const float* input_fp32,
                                     std::uint32_t batch_tokens,
                                     float* output_fp32) override {
        NpuDispatchResult res;
        const std::uint64_t t0 = now_us();
        if (!input_fp32 || !output_fp32 || batch_tokens == 0) {
            res.error = "invalid static MLP input/output";
            return res;
        }

        std::lock_guard<std::mutex> lk(mutex_);
        if (!available_) {
            res.fallback_to_cpu = true;
            res.error = "nnapi-hexagon-unavailable";
            return res;
        }

        const std::string prefix = graph_id + ":" + std::to_string(batch_tokens) + "x";
        auto it = mlps_.end();
        for (auto iter = mlps_.begin(); iter != mlps_.end(); ++iter) {
            if (iter->first.compare(0, prefix.size(), prefix) == 0) {
                it = iter;
                break;
            }
        }
        if (it == mlps_.end()) {
            res.fallback_to_cpu = true;
            res.error = "compiled MLP not found for " + prefix;
            return res;
        }

        const CompiledMlp& g = it->second;
        ANeuralNetworksExecution* exec = nullptr;
        const int create_rc = syms_.Execution_create(g.compilation, &exec);
        if (create_rc != ANEURALNETWORKS_NO_ERROR || !exec) {
            res.fallback_to_cpu = true;
            res.error = "nnapi-mlp-exec-create rc=" + std::to_string(create_rc);
            return res;
        }

        const std::size_t in_count = static_cast<std::size_t>(g.batch_tokens) * g.in_dim;
        const std::size_t out_count = static_cast<std::size_t>(g.batch_tokens) * g.out_dim;
        int rc = ANEURALNETWORKS_NO_ERROR;

        std::vector<_Float16> in_fp16, out_fp16;
        std::vector<std::uint8_t> in_q, out_q;
        if (g.precision == FcPrecision::FP32) {
            rc = syms_.Execution_setInput(exec, 0, nullptr, input_fp32, sizeof(float) * in_count);
            if (rc == ANEURALNETWORKS_NO_ERROR)
                rc = syms_.Execution_setOutput(exec, 0, nullptr, output_fp32, sizeof(float) * out_count);
        } else if (g.precision == FcPrecision::FP16) {
            in_fp16.resize(in_count);
            out_fp16.resize(out_count);
            for (std::size_t i = 0; i < in_count; ++i) in_fp16[i] = static_cast<_Float16>(input_fp32[i]);
            rc = syms_.Execution_setInput(exec, 0, nullptr, in_fp16.data(), sizeof(_Float16) * in_count);
            if (rc == ANEURALNETWORKS_NO_ERROR)
                rc = syms_.Execution_setOutput(exec, 0, nullptr, out_fp16.data(), sizeof(_Float16) * out_count);
        } else {
            in_q.resize(in_count);
            out_q.resize(out_count);
            const float inv_in = 1.0f / std::max(1e-6f, g.in_scale);
            for (std::size_t i = 0; i < in_count; ++i) {
                int q = static_cast<int>(std::lround(input_fp32[i] * inv_in)) + 128;
                in_q[i] = static_cast<std::uint8_t>(std::clamp(q, 0, 255));
            }
            rc = syms_.Execution_setInput(exec, 0, nullptr, in_q.data(), in_q.size());
            if (rc == ANEURALNETWORKS_NO_ERROR)
                rc = syms_.Execution_setOutput(exec, 0, nullptr, out_q.data(), out_q.size());
        }

        ANeuralNetworksEvent* event = nullptr;
        if (rc == ANEURALNETWORKS_NO_ERROR) rc = syms_.Execution_startCompute(exec, &event);
        if (rc == ANEURALNETWORKS_NO_ERROR && event) {
            rc = syms_.Event_wait(event);
            syms_.Event_free(event);
        }
        syms_.Execution_free(exec);

        if (rc != ANEURALNETWORKS_NO_ERROR) {
            res.fallback_to_cpu = true;
            res.error = "nnapi-mlp-compute rc=" + std::to_string(rc);
            return res;
        }

        if (g.precision == FcPrecision::FP16) {
            for (std::size_t i = 0; i < out_count; ++i) output_fp32[i] = static_cast<float>(out_fp16[i]);
        } else if (g.precision == FcPrecision::QUANT8_ASYMM) {
            for (std::size_t i = 0; i < out_count; ++i) {
                output_fp32[i] = (static_cast<float>(out_q[i]) - 128.0f) * g.out_scale;
            }
        }

        res.ok = true;
        res.fallback_to_cpu = false;
        res.exec_us = now_us() - t0;
        res.device_name = chosen_name_ + " (" + precision_name(g.precision) + ")";
        return res;
    }

private:
    bool initialize_locked() {
        if (initialized_) return available_;
        initialized_ = true;

        load_nnapi_syms(syms_);
        if (!syms_.loaded) {
            last_error_ = "libneuralnetworks.so or required API 29+ NNAPI symbols unavailable";
            return false;
        }

        uint32_t n_devices = 0;
        if (syms_.getDeviceCount(&n_devices) != ANEURALNETWORKS_NO_ERROR || n_devices == 0) {
            last_error_ = "no NNAPI devices registered";
            return false;
        }

        // Prefer Qualcomm Hexagon HTA/DSP ("qti-hta" / "qti-dsp"), fallback to any ACCELERATOR.
        ANeuralNetworksDevice* chosen = nullptr;
        std::string chosen_name;
        for (uint32_t i = 0; i < n_devices; ++i) {
            ANeuralNetworksDevice* dev = nullptr;
            if (syms_.getDevice(i, &dev) != ANEURALNETWORKS_NO_ERROR || !dev) continue;
            const char* raw_name = nullptr;
            if (syms_.Device_getName(dev, &raw_name) != ANEURALNETWORKS_NO_ERROR || !raw_name) {
                continue;
            }
            const std::string lower = to_lower(raw_name);
            if (lower.find("qti-hta") != std::string::npos ||
                lower.find("qti-dsp") != std::string::npos) {
                chosen = dev;
                chosen_name = raw_name;
                break;
            }
            if (!chosen && syms_.Device_getType) {
                int32_t type = ANEURALNETWORKS_DEVICE_UNKNOWN;
                if (syms_.Device_getType(dev, &type) == ANEURALNETWORKS_NO_ERROR &&
                    type == ANEURALNETWORKS_DEVICE_ACCELERATOR) {
                    chosen = dev;
                    chosen_name = raw_name;
                }
            }
        }

        if (!chosen) {
            last_error_ = "no Hexagon/accelerator NNAPI device found";
            return false;
        }

        hexagon_device_ = chosen;
        chosen_name_ = std::move(chosen_name);
        available_ = true;
        last_error_.clear();
        HM_NPU_LOGI("NNAPI initialized device=%s (n_devices=%u)", chosen_name_.c_str(), n_devices);
        return true;
    }

    bool build_fc_graph(const QuantizedLinearOp& op, CompiledGraph& g) {
        for (FcPrecision prec : {FcPrecision::QUANT8_ASYMM, FcPrecision::FP16, FcPrecision::FP32}) {
            if (build_fc_graph_prec(op, prec, g)) {
                HM_NPU_LOGI("NNAPI compiled FC (%ux%ux%u) on %s precision=%s",
                            op.batch_tokens, op.in_features, op.out_features,
                            chosen_name_.c_str(), precision_name(prec));
                return true;
            }
        }
        return false;
    }

    bool build_fc_graph_prec(const QuantizedLinearOp& op, FcPrecision prec, CompiledGraph& g) {
        ANeuralNetworksModel* model = nullptr;
        if (syms_.Model_create(&model) != ANEURALNETWORKS_NO_ERROR || !model) {
            return false;
        }

        auto fail = [&](const char* step, int rc) {
            last_error_ = std::string(precision_name(prec)) + ":" + step + " rc=" + std::to_string(rc);
            HM_NPU_LOGE("NNAPI build_fc_graph(%s) %s failed on %s rc=%d",
                        precision_name(prec), step, chosen_name_.c_str(), rc);
            if (model) syms_.Model_free(model);
            return false;
        };

        int32_t t_in = ANEURALNETWORKS_TENSOR_FLOAT32;
        int32_t t_w = ANEURALNETWORKS_TENSOR_FLOAT32;
        int32_t t_b = ANEURALNETWORKS_TENSOR_FLOAT32;
        int32_t t_out = ANEURALNETWORKS_TENSOR_FLOAT32;
        float s_in = 0.0f, s_w = 0.0f, s_b = 0.0f, s_out = 0.0f;
        int32_t z_in = 0, z_w = 0, z_b = 0, z_out = 0;

        if (prec == FcPrecision::FP16) {
            t_in = t_w = t_b = t_out = ANEURALNETWORKS_TENSOR_FLOAT16;
        } else if (prec == FcPrecision::QUANT8_ASYMM) {
            t_in = t_w = t_out = ANEURALNETWORKS_TENSOR_QUANT8_ASYMM;
            t_b = ANEURALNETWORKS_TENSOR_INT32;
            s_in = 1.0f / 64.0f; z_in = 128;
            s_w = 1.0f / 127.0f; z_w = 128;
            s_b = s_in * s_w;    z_b = 0;
            s_out = 1.0f / 16.0f; z_out = 128;
        }

        const uint32_t in_dims[2] = {op.batch_tokens, op.in_features};
        const ANeuralNetworksOperandType in_type{t_in, 2, in_dims, s_in, z_in};

        const uint32_t w_dims[2] = {op.out_features, op.in_features};
        const ANeuralNetworksOperandType w_type{t_w, 2, w_dims, s_w, z_w};

        const uint32_t b_dims[1] = {op.out_features};
        const ANeuralNetworksOperandType b_type{t_b, 1, b_dims, s_b, z_b};

        const ANeuralNetworksOperandType act_type{
            ANEURALNETWORKS_INT32, 0, nullptr, 0.0f, 0};

        const uint32_t out_dims[2] = {op.batch_tokens, op.out_features};
        const ANeuralNetworksOperandType out_type{t_out, 2, out_dims, s_out, z_out};

        // Operands: 0=input, 1=weights, 2=bias, 3=activation(NONE), 4=output.
        int rc = 0;
        if ((rc = syms_.Model_addOperand(model, &in_type)) != ANEURALNETWORKS_NO_ERROR) return fail("add_in", rc);
        if ((rc = syms_.Model_addOperand(model, &w_type)) != ANEURALNETWORKS_NO_ERROR) return fail("add_w", rc);
        if ((rc = syms_.Model_addOperand(model, &b_type)) != ANEURALNETWORKS_NO_ERROR) return fail("add_b", rc);
        if ((rc = syms_.Model_addOperand(model, &act_type)) != ANEURALNETWORKS_NO_ERROR) return fail("add_act", rc);
        if ((rc = syms_.Model_addOperand(model, &out_type)) != ANEURALNETWORKS_NO_ERROR) return fail("add_out", rc);

        // Bind static weights & bias as constant operands (required by Qualcomm
        // Hexagon qti-dsp compiler for FULLY_CONNECTED; dynamic weights yield rc=4).
        const std::size_t w_count = static_cast<std::size_t>(op.out_features) * op.in_features;
        std::vector<std::uint8_t> w_buf;
        std::vector<std::uint8_t> b_buf;
        if (prec == FcPrecision::FP32) {
            std::vector<float> w(w_count);
            for (std::uint32_t o = 0; o < op.out_features; ++o) {
                const float sc = op.weight_scales[o];
                const std::int8_t* src = op.weights + static_cast<std::size_t>(o) * op.in_features;
                for (std::uint32_t i = 0; i < op.in_features; ++i) w[o * op.in_features + i] = static_cast<float>(src[i]) * sc;
            }
            std::vector<float> b(op.out_features, 0.0f);
            if (op.bias) std::memcpy(b.data(), op.bias, sizeof(float) * op.out_features);
            w_buf.assign(reinterpret_cast<const std::uint8_t*>(w.data()),
                         reinterpret_cast<const std::uint8_t*>(w.data() + w.size()));
            b_buf.assign(reinterpret_cast<const std::uint8_t*>(b.data()),
                         reinterpret_cast<const std::uint8_t*>(b.data() + b.size()));
        } else if (prec == FcPrecision::FP16) {
            std::vector<_Float16> w(w_count);
            for (std::uint32_t o = 0; o < op.out_features; ++o) {
                const float sc = op.weight_scales[o];
                const std::int8_t* src = op.weights + static_cast<std::size_t>(o) * op.in_features;
                for (std::uint32_t i = 0; i < op.in_features; ++i)
                    w[o * op.in_features + i] = static_cast<_Float16>(static_cast<float>(src[i]) * sc);
            }
            std::vector<_Float16> b(op.out_features, static_cast<_Float16>(0.0f));
            if (op.bias) {
                for (std::uint32_t o = 0; o < op.out_features; ++o) b[o] = static_cast<_Float16>(op.bias[o]);
            }
            w_buf.assign(reinterpret_cast<const std::uint8_t*>(w.data()),
                         reinterpret_cast<const std::uint8_t*>(w.data() + w.size()));
            b_buf.assign(reinterpret_cast<const std::uint8_t*>(b.data()),
                         reinterpret_cast<const std::uint8_t*>(b.data() + b.size()));
        } else {
            auto q_u8 = [](float v, float scale) -> std::uint8_t {
                int q = static_cast<int>(v / scale) + 128;
                if (q < 0) q = 0;
                if (q > 255) q = 255;
                return static_cast<std::uint8_t>(q);
            };
            w_buf.resize(w_count);
            for (std::uint32_t o = 0; o < op.out_features; ++o) {
                const float sc = op.weight_scales[o];
                const std::int8_t* src = op.weights + static_cast<std::size_t>(o) * op.in_features;
                for (std::uint32_t i = 0; i < op.in_features; ++i)
                    w_buf[o * op.in_features + i] = q_u8(static_cast<float>(src[i]) * sc, s_w);
            }
            std::vector<std::int32_t> b(op.out_features, 0);
            if (op.bias) {
                for (std::uint32_t o = 0; o < op.out_features; ++o)
                    b[o] = static_cast<std::int32_t>(op.bias[o] / s_b);
            }
            b_buf.assign(reinterpret_cast<const std::uint8_t*>(b.data()),
                         reinterpret_cast<const std::uint8_t*>(b.data() + b.size()));
        }
        if ((rc = syms_.Model_setOperandValue(model, 1, w_buf.data(), w_buf.size())) !=
            ANEURALNETWORKS_NO_ERROR) {
            return fail("set_w", rc);
        }
        if ((rc = syms_.Model_setOperandValue(model, 2, b_buf.data(), b_buf.size())) !=
            ANEURALNETWORKS_NO_ERROR) {
            return fail("set_b", rc);
        }

        const int32_t activation = ANEURALNETWORKS_FUSED_NONE;
        if ((rc = syms_.Model_setOperandValue(model, 3, &activation, sizeof(activation))) !=
            ANEURALNETWORKS_NO_ERROR) {
            return fail("set_act", rc);
        }

        const uint32_t fc_inputs[4] = {0, 1, 2, 3};
        const uint32_t fc_outputs[1] = {4};
        if ((rc = syms_.Model_addOperation(model, ANEURALNETWORKS_FULLY_CONNECTED,
                                           4, fc_inputs, 1, fc_outputs)) != ANEURALNETWORKS_NO_ERROR) {
            return fail("add_op_fc", rc);
        }

        const uint32_t model_inputs[1] = {0};
        const uint32_t model_outputs[1] = {4};
        if ((rc = syms_.Model_identifyInputsAndOutputs(model, 1, model_inputs, 1, model_outputs)) !=
            ANEURALNETWORKS_NO_ERROR) {
            return fail("identify_io", rc);
        }
        if ((rc = syms_.Model_finish(model)) != ANEURALNETWORKS_NO_ERROR) {
            return fail("model_finish", rc);
        }

        const ANeuralNetworksDevice* devs[1] = {hexagon_device_};
        ANeuralNetworksCompilation* comp = nullptr;
        if ((rc = syms_.Compilation_createForDevices(model, devs, 1, &comp)) != ANEURALNETWORKS_NO_ERROR ||
            !comp) {
            return fail("comp_create", rc);
        }
        if (syms_.Compilation_setPreference) {
            syms_.Compilation_setPreference(comp, ANEURALNETWORKS_PREFER_FAST_SINGLE_ANSWER);
        }
        if ((rc = syms_.Compilation_finish(comp)) != ANEURALNETWORKS_NO_ERROR) {
            syms_.Compilation_free(comp);
            return fail("comp_finish", rc);
        }

        g.model = model;
        g.compilation = comp;
        g.precision = prec;
        g.w_buf = std::move(w_buf);
        g.b_buf = std::move(b_buf);
        return true;
    }

    bool build_mlp_graph_prec(std::uint32_t batch_tokens,
                              const std::vector<HexagonStaticLayer>& layers,
                              float input_abs_max,
                              FcPrecision prec,
                              CompiledMlp& g) {
        ANeuralNetworksModel* model = nullptr;
        if (syms_.Model_create(&model) != ANEURALNETWORKS_NO_ERROR || !model) {
            return false;
        }

        auto fail = [&](const char* step, int rc) {
            last_error_ = std::string(precision_name(prec)) + ":mlp:" + step + " rc=" + std::to_string(rc);
            HM_NPU_LOGE("NNAPI build_mlp_graph(%s) %s failed on %s rc=%d",
                        precision_name(prec), step, chosen_name_.c_str(), rc);
            if (model) syms_.Model_free(model);
            return false;
        };

        std::vector<std::vector<std::uint8_t>> const_bufs;
        const_bufs.reserve(layers.size() * 2);

        float cur_act_abs = std::max(0.5f, input_abs_max);
        const float in_scale = cur_act_abs / 127.0f;

        int32_t t_act = ANEURALNETWORKS_TENSOR_FLOAT32;
        int32_t t_w = ANEURALNETWORKS_TENSOR_FLOAT32;
        int32_t t_b = ANEURALNETWORKS_TENSOR_FLOAT32;
        if (prec == FcPrecision::FP16) {
            t_act = t_w = t_b = ANEURALNETWORKS_TENSOR_FLOAT16;
        } else if (prec == FcPrecision::QUANT8_ASYMM) {
            t_act = t_w = ANEURALNETWORKS_TENSOR_QUANT8_ASYMM;
            t_b = ANEURALNETWORKS_TENSOR_INT32;
        }
        const int32_t z_act = (prec == FcPrecision::QUANT8_ASYMM) ? 128 : 0;
        const int32_t z_w = (prec == FcPrecision::QUANT8_ASYMM) ? 128 : 0;

        uint32_t op_idx = 0;
        const uint32_t in_dims[2] = {batch_tokens, layers.front().in_dim};
        const ANeuralNetworksOperandType in_type{
            t_act, 2, in_dims, (prec == FcPrecision::QUANT8_ASYMM) ? in_scale : 0.0f, z_act};
        int rc = syms_.Model_addOperand(model, &in_type);
        if (rc != ANEURALNETWORKS_NO_ERROR) return fail("add_in", rc);
        uint32_t cur_act_op = op_idx++;
        float cur_act_scale = in_scale;
        float final_out_scale = in_scale;

        for (std::size_t li = 0; li < layers.size(); ++li) {
            const auto& l = layers[li];
            float w_abs = 0.01f;
            for (float v : l.weights) w_abs = std::max(w_abs, std::fabs(v));
            const float w_scale = w_abs / 127.0f;
            const float b_scale = cur_act_scale * w_scale;

            // Estimate output range conservatively using L1 row norm * cur_act_abs.
            float max_row_l1 = 0.1f;
            for (std::uint32_t o = 0; o < l.out_dim; ++o) {
                float row_sum = 0.0f;
                const float* row = l.weights.data() + static_cast<std::size_t>(o) * l.in_dim;
                for (std::uint32_t i = 0; i < l.in_dim; ++i) row_sum += std::fabs(row[i]);
                if (o < l.bias.size()) row_sum += std::fabs(l.bias[o]);
                max_row_l1 = std::max(max_row_l1, row_sum);
            }
            const float next_act_abs = std::max(1.0f, std::min(64.0f, max_row_l1 * cur_act_abs * 0.35f));
            const float next_act_scale = next_act_abs / 127.0f;
            final_out_scale = next_act_scale;

            const uint32_t w_dims[2] = {l.out_dim, l.in_dim};
            const ANeuralNetworksOperandType w_type{
                t_w, 2, w_dims, (prec == FcPrecision::QUANT8_ASYMM) ? w_scale : 0.0f, z_w};
            const uint32_t b_dims[1] = {l.out_dim};
            const ANeuralNetworksOperandType b_type{
                t_b, 1, b_dims, (prec == FcPrecision::QUANT8_ASYMM) ? b_scale : 0.0f, 0};
            const ANeuralNetworksOperandType act_fn_type{ANEURALNETWORKS_INT32, 0, nullptr, 0.0f, 0};
            const uint32_t out_dims[2] = {batch_tokens, l.out_dim};
            const ANeuralNetworksOperandType out_type{
                t_act, 2, out_dims, (prec == FcPrecision::QUANT8_ASYMM) ? next_act_scale : 0.0f, z_act};

            if ((rc = syms_.Model_addOperand(model, &w_type)) != ANEURALNETWORKS_NO_ERROR) return fail("add_w", rc);
            const uint32_t w_op = op_idx++;
            if ((rc = syms_.Model_addOperand(model, &b_type)) != ANEURALNETWORKS_NO_ERROR) return fail("add_b", rc);
            const uint32_t b_op = op_idx++;
            if ((rc = syms_.Model_addOperand(model, &act_fn_type)) != ANEURALNETWORKS_NO_ERROR) return fail("add_act", rc);
            const uint32_t act_op = op_idx++;
            if ((rc = syms_.Model_addOperand(model, &out_type)) != ANEURALNETWORKS_NO_ERROR) return fail("add_out", rc);
            const uint32_t out_op = op_idx++;

            std::vector<std::uint8_t> w_buf, b_buf;
            const std::size_t w_count = l.weights.size();
            if (prec == FcPrecision::FP32) {
                w_buf.assign(reinterpret_cast<const std::uint8_t*>(l.weights.data()),
                             reinterpret_cast<const std::uint8_t*>(l.weights.data() + w_count));
                std::vector<float> b(l.out_dim, 0.0f);
                if (!l.bias.empty()) std::memcpy(b.data(), l.bias.data(), sizeof(float) * l.out_dim);
                b_buf.assign(reinterpret_cast<const std::uint8_t*>(b.data()),
                             reinterpret_cast<const std::uint8_t*>(b.data() + b.size()));
            } else if (prec == FcPrecision::FP16) {
                std::vector<_Float16> w(w_count);
                for (std::size_t i = 0; i < w_count; ++i) w[i] = static_cast<_Float16>(l.weights[i]);
                std::vector<_Float16> b(l.out_dim, static_cast<_Float16>(0.0f));
                for (std::size_t o = 0; o < l.bias.size() && o < l.out_dim; ++o) b[o] = static_cast<_Float16>(l.bias[o]);
                w_buf.assign(reinterpret_cast<const std::uint8_t*>(w.data()),
                             reinterpret_cast<const std::uint8_t*>(w.data() + w.size()));
                b_buf.assign(reinterpret_cast<const std::uint8_t*>(b.data()),
                             reinterpret_cast<const std::uint8_t*>(b.data() + b.size()));
            } else {
                w_buf.resize(w_count);
                const float inv_w = 1.0f / std::max(1e-7f, w_scale);
                for (std::size_t i = 0; i < w_count; ++i) {
                    int q = static_cast<int>(std::lround(l.weights[i] * inv_w)) + 128;
                    w_buf[i] = static_cast<std::uint8_t>(std::clamp(q, 0, 255));
                }
                std::vector<std::int32_t> b(l.out_dim, 0);
                const float inv_b = 1.0f / std::max(1e-9f, b_scale);
                for (std::size_t o = 0; o < l.bias.size() && o < l.out_dim; ++o) {
                    b[o] = static_cast<std::int32_t>(std::lround(l.bias[o] * inv_b));
                }
                b_buf.assign(reinterpret_cast<const std::uint8_t*>(b.data()),
                             reinterpret_cast<const std::uint8_t*>(b.data() + b.size()));
            }

            if ((rc = syms_.Model_setOperandValue(model, w_op, w_buf.data(), w_buf.size())) != ANEURALNETWORKS_NO_ERROR)
                return fail("set_w", rc);
            if ((rc = syms_.Model_setOperandValue(model, b_op, b_buf.data(), b_buf.size())) != ANEURALNETWORKS_NO_ERROR)
                return fail("set_b", rc);
            const_bufs.push_back(std::move(w_buf));
            const_bufs.push_back(std::move(b_buf));

            const int32_t activation = l.relu ? ANEURALNETWORKS_FUSED_RELU : ANEURALNETWORKS_FUSED_NONE;
            if ((rc = syms_.Model_setOperandValue(model, act_op, &activation, sizeof(activation))) != ANEURALNETWORKS_NO_ERROR)
                return fail("set_act", rc);

            const uint32_t fc_inputs[4] = {cur_act_op, w_op, b_op, act_op};
            const uint32_t fc_outputs[1] = {out_op};
            if ((rc = syms_.Model_addOperation(model, ANEURALNETWORKS_FULLY_CONNECTED,
                                               4, fc_inputs, 1, fc_outputs)) != ANEURALNETWORKS_NO_ERROR)
                return fail("add_op_fc", rc);

            cur_act_op = out_op;
            cur_act_abs = next_act_abs;
            cur_act_scale = next_act_scale;
        }

        const uint32_t model_inputs[1] = {0};
        const uint32_t model_outputs[1] = {cur_act_op};
        if ((rc = syms_.Model_identifyInputsAndOutputs(model, 1, model_inputs, 1, model_outputs)) != ANEURALNETWORKS_NO_ERROR)
            return fail("identify_io", rc);
        if ((rc = syms_.Model_finish(model)) != ANEURALNETWORKS_NO_ERROR)
            return fail("model_finish", rc);

        const ANeuralNetworksDevice* devs[1] = {hexagon_device_};
        ANeuralNetworksCompilation* comp = nullptr;
        if ((rc = syms_.Compilation_createForDevices(model, devs, 1, &comp)) != ANEURALNETWORKS_NO_ERROR || !comp)
            return fail("comp_create", rc);
        if (syms_.Compilation_setPreference) {
            syms_.Compilation_setPreference(comp, ANEURALNETWORKS_PREFER_FAST_SINGLE_ANSWER);
        }
        if ((rc = syms_.Compilation_finish(comp)) != ANEURALNETWORKS_NO_ERROR) {
            syms_.Compilation_free(comp);
            return fail("comp_finish", rc);
        }

        g.model = model;
        g.compilation = comp;
        g.precision = prec;
        g.batch_tokens = batch_tokens;
        g.in_dim = layers.front().in_dim;
        g.out_dim = layers.back().out_dim;
        g.in_scale = in_scale;
        g.out_scale = final_out_scale;
        g.const_bufs = std::move(const_bufs);
        return true;
    }

    mutable std::mutex mutex_;
    NnapiSyms syms_;
    ANeuralNetworksDevice* hexagon_device_ = nullptr;
    std::string chosen_name_;
    bool initialized_ = false;
    bool available_ = false;
    std::string last_error_;
    std::unordered_map<std::string, CompiledGraph> graphs_;
    std::unordered_map<std::string, CompiledMlp> mlps_;
};

#endif // __ANDROID__

} // namespace

std::unique_ptr<NpuOffloadBackend> create_nnapi_hexagon_backend() {
#ifdef __ANDROID__
    return std::make_unique<NnapiHexagonBackend>();
#else
    struct HostStub final : NpuOffloadBackend {
        NpuBackendType backend_type() const override { return NpuBackendType::NNAPI_HEXAGON; }
        std::string device_name() const override { return "nnapi-hexagon (host stub)"; }
        bool is_available() const override { return false; }
        bool initialize() override { return false; }
        void shutdown() override {}
        NpuDispatchResult run_linear_microbatch(const QuantizedLinearOp& op,
                                                const float* input_fp32,
                                                float* output_fp32) override {
            NpuDispatchResult res;
            reference_linear_microbatch(op, input_fp32, output_fp32);
            res.ok = true;
            res.error = "host-stub: reference fallback";
            return res;
        }
    };
    return std::make_unique<HostStub>();
#endif
}

} // namespace notedream
