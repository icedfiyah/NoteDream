// notedream/heteroinfer_partitioner.hpp - HeteroInfer (SOSP '25) operator
// partitioner adapted for the Snapdragon 865+ mobile SoC (Adreno 650 GPU +
// Hexagon 698 v66 NPU, LPDDR5 UMA).
//
// C++20, standard library only. MSVC 2022/2026 + Android NDK Clang 17+ compatible.
//
// Techniques adapted from HeteroInfer:
//   * NPU-2 order-sensitive matmul rule: [M,N]x[N,K] -> [[K,N]x[N,M]]^T when
//     k > m so the larger operand stays stationary in the NPU scratchpad.
//   * Static padded sequence lengths for the NPU (standard seq-length set).
//   * Fast synchronization: UMA flag-bit polling on a Silver core instead of
//     clFinish/fence blocking, with usleep floor and safety margin.
//   * UMA shared buffer pool (zero-copy between GPU and NPU under unified
//     LPDDR5 addressing).
//   * HeteroInfer latency equation:
//     T_total = min(max(T_GPU(p1), T_NPU(p2)) + T_sync + T_copy,
//                   T_GPU(all), T_NPU(all) + T_sync + T_copy)
#pragma once

#include <cstdint>
#include <vector>

#include "notedream/roofline_model.hpp"
#include "notedream/types.hpp"

namespace notedream {

// Partition strategy selected by the solver for one operator.
enum class PartitionStrategy : uint8_t {
    GPU_ONLY,
    NPU_ONLY,
    WEIGHT_CENTRIC,
    ACTIVATION_CENTRIC,
    HYBRID,
    PADDING_NPU,
};

// Transformer inference phase.
enum class InferencePhase : uint8_t {
    PREFILL,
    DECODE,
};

// Matmul operand shape: [M,N] x [N,K].
struct MatmulShape {
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;
};

// NPU-2 order-sensitive rule: [M,N]x[N,K] -> [[K,N]x[N,M]]^T when k > m so
// the larger operand stays stationary in the NPU scratchpad.
bool should_transpose_matmul_for_npu(const MatmulShape& shape);

// Solver tuning knobs (SD865+ defaults).
struct SolverConfig {
    uint32_t npu_tile_align = 32;
    std::vector<uint32_t> std_seq_lengths = {64, 128, 256, 512, 1024};
    bool fast_sync_enabled = true;
    double fast_sync_overhead_us = 12.0;   // UMA flag-bit polling
    double fence_sync_overhead_us = 400.0; // clFinish / fence baseline
    double copy_overhead_us = 0.0;         // 0 under UMA shared buffer pool
    double usleep_granularity_us = 100.0;  // mobile usleep floor (80-100 us)
    double sync_safety_margin_us = 25.0;
    double bytes_per_weight = 0.5625;      // W4A16 (INT4 weight + scale overhead)
    double dual_bw_uplift = 1.32;          // Conservative SD865+ UMA dual-unit BW gain
    uint32_t control_core_mask = 0x0Fu;    // SM8250-AB Silver cores (CPUs 0-3)
};

// One operator to partition (a matmul inside a transformer block).
struct OperatorShape {
    uint32_t weight_rows = 4096;
    uint32_t weight_cols = 4096;
    uint32_t seq_len = 1;
    InferencePhase phase = InferencePhase::DECODE;
};

// Solver output for one operator.
struct PartitionDecision {
    PartitionStrategy strategy = PartitionStrategy::GPU_ONLY;
    float gpu_ratio = 1.0f;
    float npu_ratio = 0.0f;
    uint32_t npu_static_seq_len = 0;
    uint32_t gpu_dynamic_seq_len = 0;
    uint32_t padding_tokens = 0;
    bool transpose_for_npu = false;
    double estimated_total_us = 0.0;
    double estimated_gpu_only_us = 0.0;
    double estimated_npu_only_us = 0.0;
    double estimated_bandwidth_gb_s = 0.0;
};

// Fast-sync plan: sleep on a Silver core, then poll the UMA flag bit.
struct FastSyncPlan {
    bool enabled = true;
    InferencePhase phase = InferencePhase::DECODE;
    bool npu_dominant = false;
    double predicted_kernel_us = 0.0;
    double sleep_us = 0.0;
    double poll_budget_us = 0.0;
    uint32_t control_core_mask = 0x0Fu;
};

// UMA shared buffer pool layout (zero-copy GPU<->NPU under unified LPDDR5).
struct UmaBufferPoolPlan {
    size_t slot_count = 4;
    size_t bytes_per_slot = 0;
    size_t total_bytes = 0;
    size_t flag_offset_bytes = 0;
    bool include_sync_flag = true;
};

// HeteroInfer solver for the SD865+ SoC.
class HeteroInferSolver {
public:
    static PartitionDecision solve(const OperatorShape& op, const SolverConfig& cfg, const RooflineProfile& profile);
    static FastSyncPlan plan_fast_sync(InferencePhase phase, double predicted_kernel_us, const SolverConfig& cfg);
    static UmaBufferPoolPlan plan_uma_buffer_pool(size_t max_tensor_bytes, size_t slot_count = 4);
};

} // namespace notedream