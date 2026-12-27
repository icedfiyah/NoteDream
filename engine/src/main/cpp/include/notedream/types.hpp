// notedream/types.hpp - Core types for the NoteDream heterogeneous inference engine.
// C++20, standard library only. MSVC 2022/2026 + Android NDK Clang 17+ compatible.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace notedream {

// ---------------------------------------------------------------------------
// Enums
// ---------------------------------------------------------------------------

enum class AcceleratorType : std::uint8_t {
    CPU = 0,
    GPU = 1,
    NPU = 2,
};

enum class ExecutionMode : std::uint8_t {
    AUTO_ROOFLINE = 0,      // Engine auto-selects the best roofline plan.
    CUSTOM_CPU_GPU_NPU = 1, // User-defined split across all three accelerators.
    GPU_CPU = 2,            // GPU + CPU only (no NPU).
    CPU_ONLY = 3,
};

enum class ThermalLevel : std::uint8_t {
    NONE = 0,
    LIGHT = 1,
    MODERATE = 2,
    SEVERE = 3,
    CRITICAL = 4,
    EMERGENCY = 5,
    SHUTDOWN = 6,
};

enum class GpuBackendType : std::uint8_t {
    VULKAN = 0,
    OPENCL = 1,
    NONE = 2,
};

enum class NpuBackendType : std::uint8_t {
    NNAPI_HEXAGON = 0,
    QNN_V66 = 1,
    NONE = 2,
};

enum class KvCacheQuant : std::uint8_t {
    F16 = 0,
    Q8_0 = 1,
    Q4_0 = 2,
};

enum class MicroBatchStage : std::uint8_t {
    G1_PRE_ATTN = 0,   // Stage 1: pre-attention (group 1 cores).
    CAUSAL_ATTN = 1,   // Stage 2: causal attention.
    G2_POST_ATTN = 2,  // Stage 3: post-attention (group 2 cores).
};

// ---------------------------------------------------------------------------
// Structs
// ---------------------------------------------------------------------------

struct ModelMetadata {
    std::string path;              // On-disk path of the GGUF file.
    std::string name;              // general.name
    std::string arch;              // general.architecture (e.g. "llama")
    std::string quant_type;        // Derived from general.file_type.
    std::uint64_t param_count = 0; // Estimated parameter count.
    std::uint32_t n_layers = 0;    // <arch>.block_count
    std::uint32_t n_heads = 0;     // <arch>.attention.head_count
    std::uint32_t n_kv_heads = 0;  // <arch>.attention.head_count_kv
    std::uint32_t n_embd = 0;      // <arch>.embedding_length
    std::uint32_t context_length = 0; // <arch>.context_length
    std::uint64_t file_size_bytes = 0;
    std::uint64_t estimated_ram_bytes = 0;
    std::uint64_t kv_cache_bytes_per_token = 0;
};

struct EngineConfig {
    ExecutionMode mode = ExecutionMode::CPU_ONLY;
    GpuBackendType gpu_backend = GpuBackendType::NONE;
    NpuBackendType npu_backend = NpuBackendType::NONE;
    std::int32_t n_gpu_layers = 0;          // Layers offloaded to GPU (0 = auto).
    float npu_prefill_ratio = 0.0f;         // [0,1] share of prefill on NPU.
    std::uint32_t micro_batch_size = 256;
    std::uint32_t big_core_affinity = 0xF0u; // Bitmask of big-core CPU indices.
    std::uint32_t n_threads = 4;            // 0 = auto-detect.
    std::uint32_t context_size = 4096;
    KvCacheQuant kv_quant = KvCacheQuant::Q8_0;
    bool flash_attention = true;
    bool use_mmap = false;
    bool use_mlock = false;
    bool speculative_decoding = false;
    std::string draft_model_path;           // GGUF used by the draft model.
    std::uint64_t ram_ceiling_bytes = 0;    // 0 = unlimited.
    bool thermal_guard = true;
};

struct ExecutionPlan {
    float prefill_cpu_ratio = 0.0f;   // [0,1], ratios sum to ~1.
    float prefill_gpu_ratio = 0.0f;
    float prefill_npu_ratio = 0.0f;
    std::uint32_t micro_batch_size = 1;
    AcceleratorType decode_accelerator = AcceleratorType::CPU;
    bool use_speculative_verify = false;
    float contention_factor = 1.0f;   // >1.0 indicates resource contention.
};

struct TelemetrySnapshot {
    float prefill_tok_s = 0.0f;
    float decode_tok_s = 0.0f;
    float cpu_util_pct = 0.0f;
    float gpu_util_pct = 0.0f;
    float npu_util_pct = 0.0f;
    std::uint64_t ram_used_bytes = 0;
    ThermalLevel thermal_level = ThermalLevel::NONE;
    std::uint32_t active_micro_batch_size = 0;
    float contention_factor = 1.0f;
};

} // namespace notedream