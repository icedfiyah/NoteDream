// notedream/npu_backend.hpp - NPU offload backend interface for the
// NoteDream heterogeneous inference engine (Qualcomm Hexagon 698 / HTA).
// C++20, standard library only. MSVC 2022/2026 + Android NDK Clang 17+ compatible.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "notedream/types.hpp"

namespace notedream {

// ---------------------------------------------------------------------------
// Quantized linear operator descriptor (int8 weights, fp32 activations).
// ---------------------------------------------------------------------------
struct QuantizedLinearOp {
    const std::int8_t* weights      = nullptr; // [out_features * in_features], row-major.
    const float*       weight_scales = nullptr; // [out_features], per-output-channel scale.
    const float*       bias          = nullptr; // [out_features], may be nullptr.
    std::uint32_t      in_features   = 0;
    std::uint32_t      out_features  = 0;
    std::uint32_t      batch_tokens  = 0;
};

// ---------------------------------------------------------------------------
// Static multi-layer MLP layer descriptor for Hexagon 698 NNAPI sidecars.
// ---------------------------------------------------------------------------
struct HexagonStaticLayer {
    std::vector<float> weights; // [out_dim * in_dim], row-major.
    std::vector<float> bias;    // [out_dim].
    std::uint32_t in_dim = 0;
    std::uint32_t out_dim = 0;
    bool relu = false;
};

// ---------------------------------------------------------------------------
// Result of one NPU micro-batch dispatch.
// ---------------------------------------------------------------------------
struct NpuDispatchResult {
    bool        ok              = false;
    bool        fallback_to_cpu = false;
    std::uint64_t exec_us       = 0; // Wall-clock execution time in microseconds.
    std::string device_name;         // Accelerator or CPU fallback name.
    std::string error;               // Empty when ok == true.
};

// ---------------------------------------------------------------------------
// Abstract NPU offload backend.
// ---------------------------------------------------------------------------
class NpuOffloadBackend {
public:
    virtual ~NpuOffloadBackend() = default;

    virtual NpuBackendType backend_type() const = 0;
    virtual std::string    device_name()  const = 0;
    virtual bool           is_available() const = 0;
    virtual bool           initialize() = 0;
    virtual void           shutdown() = 0;

    // Runs one quantized linear micro-batch: out = W(int8) * in(fp32) * scale + bias.
    virtual NpuDispatchResult run_linear_microbatch(const QuantizedLinearOp& op,
                                                    const float* input_fp32,
                                                    float* output_fp32) = 0;

    // Compiles a multi-layer static MLP graph onto the NPU (e.g. Hexagon 698 qti-dsp).
    // Default implementation returns false so backends without static-graph support
    // fall back cleanly.
    virtual bool compile_static_mlp(const std::string& /*graph_id*/,
                                    std::uint32_t /*batch_tokens*/,
                                    const std::vector<HexagonStaticLayer>& /*layers*/,
                                    float /*input_abs_max*/,
                                    std::string* err = nullptr) {
        if (err) *err = "static MLP not supported on this NPU backend";
        return false;
    }

    // Executes a previously compiled static MLP graph.
    virtual NpuDispatchResult run_static_mlp(const std::string& /*graph_id*/,
                                             const float* /*input_fp32*/,
                                             std::uint32_t /*batch_tokens*/,
                                             float* /*output_fp32*/) {
        NpuDispatchResult r;
        r.error = "static MLP not supported on this NPU backend";
        return r;
    }
};

// ---------------------------------------------------------------------------
// Factory declarations.
// ---------------------------------------------------------------------------

// Qualcomm Hexagon backend via dynamic NNAPI NDK symbols (qti-hta / qti-dsp).
std::unique_ptr<NpuOffloadBackend> create_nnapi_hexagon_backend();

// Qualcomm QNN v66 backend (libQnnHtp etc.); lib_dir overrides the search path.
std::unique_ptr<NpuOffloadBackend> create_qnn_v66_backend(const std::string& lib_dir = "");

} // namespace notedream