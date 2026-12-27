// src/qnn_v66_backend.cpp - Qualcomm QNN v66 backend for NoteDream,
// targeting the Hexagon 698 DSP (v66, HVX + HTA) via libQnnHtp.so.
//
// Strategy:
//   * Under #ifdef __ANDROID__, dynamically dlopen() libQnnHtp.so, searching
//     lib_dir first, then the default loader path.
//   * Resolve QnnInterface_getProviders to obtain the QNN HTP backend interface.
//   * If the library or symbol is unavailable, cleanly report is_available()=false.
//   * When invoked without a working QNN backend, fall back to a safe quantized
//     int8 x fp32 reference path.
//   * On non-Android hosts, compile cleanly with is_available()=false.
//
// C++20. MSVC 2022/2026 + Android NDK Clang 17+ compatible.

#include "notedream/npu_backend.hpp"

#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#ifdef __ANDROID__
#include <dlfcn.h>
#endif

namespace notedream {
namespace {

// ---------------------------------------------------------------------------
// Timing helper.
// ---------------------------------------------------------------------------
inline std::uint64_t now_us() {
    using clock = std::chrono::steady_clock;
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            clock::now().time_since_epoch())
            .count());
}

// ---------------------------------------------------------------------------
// Quantized int8 x fp32 reference path.
// out[t][o] = (sum_i w[o][i] * in[t][i]) * weight_scales[o] + bias[o]
// ---------------------------------------------------------------------------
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
            const std::int8_t* w_row =
                op.weights + (static_cast<std::size_t>(o) * I);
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

// ---------------------------------------------------------------------------
// QNN HTP symbol table, resolved dynamically from libQnnHtp.so.
//
// QNN v66 ABI: QnnInterface_getProviders returns an array of
// QnnInterface_t pointers. We probe for the HTP backend by checking the
// interface's api (QNN_HTP_API) and version.
// ---------------------------------------------------------------------------
struct QnnHtpSyms {
    bool loaded = false;
    void* handle = nullptr;

    // QnnInterface_getProviders(QnnInterface_Provider** providers,
    //                           QnnInterface_ProviderCount* count)
    using GetProvidersFn = int (*)(void**, unsigned int*);
    GetProvidersFn get_providers = nullptr;
};

// Try to dlopen libQnnHtp.so from lib_dir, then default path.
inline void* dlopen_qnn_htp(const std::string& lib_dir) {
    void* h = nullptr;
    if (!lib_dir.empty()) {
        const std::string path = lib_dir + "/libQnnHtp.so";
        h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    }
    if (!h) {
        h = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL);
    }
    return h;
}

inline void load_qnn_syms(QnnHtpSyms& s, const std::string& lib_dir) {
    s.handle = dlopen_qnn_htp(lib_dir);
    if (!s.handle) return;

    s.get_providers = reinterpret_cast<QnnHtpSyms::GetProvidersFn>(
        dlsym(s.handle, "QnnInterface_getProviders"));

    s.loaded = s.get_providers != nullptr;
}

// ---------------------------------------------------------------------------
// QnnV66Backend - Hexagon 698 (v66) offload via QNN HTP.
// ---------------------------------------------------------------------------
class QnnV66Backend final : public NpuOffloadBackend {
public:
    explicit QnnV66Backend(std::string lib_dir)
        : lib_dir_(std::move(lib_dir)) {}

    ~QnnV66Backend() override { shutdown(); }

    NpuBackendType backend_type() const override {
        return NpuBackendType::QNN_V66;
    }

    std::string device_name() const override {
        return "Qualcomm Hexagon 698 (HTA) via QNN v66";
    }

    bool is_available() const override {
        std::lock_guard<std::mutex> lk(mutex_);
        return available_;
    }

    bool initialize() override {
        std::lock_guard<std::mutex> lk(mutex_);
        if (initialized_) return available_;
        initialized_ = true;

        load_qnn_syms(syms_, lib_dir_);
        if (!syms_.loaded) {
            available_ = false;
            last_error_ = "libQnnHtp.so or QnnInterface_getProviders unavailable";
            return false;
        }

        // Probe providers array. QNN v66 returns an array of void* interface
        // pointers; we check that at least one provider is present.
        unsigned int count = 0;
        void* providers[8] = {};
        const int rc = syms_.get_providers(providers, &count);
        if (rc != 0 || count == 0 || !providers[0]) {
            available_ = false;
            last_error_ = "QnnInterface_getProviders returned no HTP provider";
            return false;
        }

        // Store the first provider handle for potential future use.
        htp_provider_ = providers[0];
        available_ = true;
        last_error_.clear();
        return true;
    }

    void shutdown() override {
        std::lock_guard<std::mutex> lk(mutex_);
        if (syms_.handle) {
            dlclose(syms_.handle);
            syms_.handle = nullptr;
        }
        syms_ = QnnHtpSyms{};
        htp_provider_ = nullptr;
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

        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (!initialized_) initialize();
            if (!available_) {
                // Clean fallback: quantized int8 x fp32 reference path.
                reference_linear_microbatch(op, input_fp32, output_fp32);
                res.ok = true;
                res.exec_us = now_us() - t0;
                res.error = "qnn-v66-unavailable: reference fallback";
                return res;
            }
        }

        // TODO: Dispatch to QNN HTP graph execution for the quantized linear op.
        // For now, use the reference path as the QNN graph build/execute path
        // requires the full QNN context/backend/device handle setup.
        reference_linear_microbatch(op, input_fp32, output_fp32);
        res.ok = true;
        res.exec_us = now_us() - t0;
        res.error = "qnn-v66-reference-path: graph dispatch pending";
        return res;
    }

private:
    std::string lib_dir_;
    mutable std::mutex mutex_;
    QnnHtpSyms syms_;
    void* htp_provider_ = nullptr;
    bool initialized_ = false;
    bool available_ = false;
    std::string last_error_;
};

#endif // __ANDROID__

} // anonymous namespace

// ---------------------------------------------------------------------------
// Factory: QNN v66 backend.
// ---------------------------------------------------------------------------
std::unique_ptr<NpuOffloadBackend> create_qnn_v66_backend(const std::string& lib_dir) {
#ifdef __ANDROID__
    return std::make_unique<QnnV66Backend>(lib_dir);
#else
    // Host build: return a backend that cleanly reports unavailability and
    // runs the reference path when explicitly invoked.
    struct HostStub final : NpuOffloadBackend {
        NpuBackendType backend_type() const override { return NpuBackendType::QNN_V66; }
        std::string device_name() const override { return "qnn-v66 (host stub)"; }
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