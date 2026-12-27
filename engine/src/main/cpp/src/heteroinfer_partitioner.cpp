// notedream/heteroinfer_partitioner.cpp - HeteroInfer (SOSP '25) operator
// partitioner for the Snapdragon 865+ (Adreno 650 + Hexagon 698 v66, LPDDR5).
//
// C++20, standard library only. MSVC 2022/2026 + Android NDK Clang 17+ compatible.
#include "notedream/heteroinfer_partitioner.hpp"

#include <algorithm>
#include <cmath>

namespace notedream {
namespace {

// NPU shape-sensitivity penalty applied when the transposed operand order
// leaves cols > rows (less efficient HVX tile utilization).
constexpr double kNpuShapePenalty = 1.15;

// Alignment helpers.
inline uint32_t align_up(uint32_t value, uint32_t alignment) {
    if (alignment == 0u) return value;
    const uint32_t rem = value % alignment;
    return rem == 0u ? value : value + (alignment - rem);
}

inline size_t align_up_size(size_t value, size_t alignment) {
    if (alignment == 0u) return value;
    const size_t rem = value % alignment;
    return rem == 0u ? value : value + (alignment - rem);
}

// Largest standard seq length <= seq_len (0 if none).
inline uint32_t largest_std_seq_le(const std::vector<uint32_t>& std_seq_lengths, uint32_t seq_len) {
    uint32_t best = 0u;
    for (const uint32_t s : std_seq_lengths) {
        if (s <= seq_len && s > best) best = s;
    }
    return best;
}

// Smallest standard seq length >= seq_len (0 if none).
inline uint32_t smallest_std_seq_ge(const std::vector<uint32_t>& std_seq_lengths, uint32_t seq_len) {
    uint32_t best = 0u;
    for (const uint32_t s : std_seq_lengths) {
        if (s >= seq_len && (best == 0u || s < best)) best = s;
    }
    return best;
}

// Latency of one accelerator running `flops` ops over `bytes` bytes.
// compute_us = flops / (peak_gops * 1e3); mem_us = bytes / (mem_bw_gb_s * 1e3).
// Roofline latency = max(compute, memory), derated by thermal_scale, plus
// fixed dispatch overhead.
inline double accel_latency_us(const AcceleratorCaps& caps,
                               double thermal_scale,
                               double flops,
                               double bytes,
                               double bw_gb_s_override = 0.0) {
    if (!caps.available) return INFINITY;
    const double peak_gops = caps.peak_gops > 0.0 ? caps.peak_gops : 1e-9;
    const double bw = bw_gb_s_override > 0.0 ? bw_gb_s_override
                                             : (caps.mem_bw_gb_s > 0.0 ? caps.mem_bw_gb_s : 1e-9);
    const double compute_us = flops / (peak_gops * 1e3);
    const double mem_us = bytes / (bw * 1e3);
    const double roofline_us = std::max(compute_us, mem_us);
    const double derated = thermal_scale > 0.0 ? roofline_us / thermal_scale : roofline_us;
    return derated + caps.dispatch_overhead_us;
}

// Per-operator traffic model (W4A16): FP16 activations, INT4 weights + scales.
struct TrafficModel {
    double flops = 0.0;
    double weight_bytes = 0.0;
    double activation_bytes = 0.0;
};

inline TrafficModel make_traffic(const OperatorShape& op, const SolverConfig& cfg, uint32_t seq_len) {
    TrafficModel t;
    t.flops = 2.0 * static_cast<double>(op.weight_rows) * static_cast<double>(op.weight_cols) *
              static_cast<double>(seq_len);
    t.weight_bytes = static_cast<double>(op.weight_rows) * static_cast<double>(op.weight_cols) *
                     cfg.bytes_per_weight;
    t.activation_bytes =
        (static_cast<double>(op.weight_rows) + static_cast<double>(op.weight_cols)) *
        static_cast<double>(seq_len) * 2.0; // FP16 activations.
    return t;
}

} // namespace

// ---------------------------------------------------------------------------
// NPU-2 order-sensitive rule.
// ---------------------------------------------------------------------------
bool should_transpose_matmul_for_npu(const MatmulShape& shape) {
    // [M,N]x[N,K] -> [[K,N]x[N,M]]^T when k > m so the larger operand stays
    // stationary in the NPU scratchpad.
    return shape.k > shape.m;
}

// ---------------------------------------------------------------------------
// HeteroInferSolver::solve
// ---------------------------------------------------------------------------
PartitionDecision HeteroInferSolver::solve(const OperatorShape& op,
                                           const SolverConfig& cfg,
                                           const RooflineProfile& profile) {
    PartitionDecision out;
    out.strategy = PartitionStrategy::GPU_ONLY;
    out.gpu_ratio = 1.0f;
    out.npu_ratio = 0.0f;

    const double thermal = profile.thermal_scale > 0.0 ? profile.thermal_scale : 1.0;
    const double sync_us = cfg.fast_sync_enabled ? cfg.fast_sync_overhead_us : cfg.fence_sync_overhead_us;
    const bool transpose = should_transpose_matmul_for_npu(MatmulShape{op.weight_rows, op.weight_cols, op.seq_len});
    out.transpose_for_npu = transpose;

    // ---- GPU-only and NPU-only baselines (full operator on one unit). ----
    const TrafficModel full = make_traffic(op, cfg, op.seq_len);

    // NPU runs the tile-aligned seq length and pays the shape-sensitivity penalty.
    const uint32_t npu_aligned_seq = align_up(op.seq_len, cfg.npu_tile_align);
    const TrafficModel npu_traffic = make_traffic(op, cfg, npu_aligned_seq);
    double npu_penalty = 1.0;
    if (transpose && op.weight_cols > op.weight_rows) npu_penalty = kNpuShapePenalty;

    out.estimated_gpu_only_us =
        accel_latency_us(profile.gpu, thermal, full.flops, full.weight_bytes + full.activation_bytes);
    out.estimated_npu_only_us =
        accel_latency_us(profile.npu, thermal, npu_traffic.flops,
                         npu_traffic.weight_bytes + npu_traffic.activation_bytes) *
        npu_penalty;

    // ---- Degenerate cases: only one accelerator available. ----
    if (!profile.npu.available) {
        out.strategy = PartitionStrategy::GPU_ONLY;
        out.gpu_ratio = 1.0f;
        out.npu_ratio = 0.0f;
        out.estimated_total_us = out.estimated_gpu_only_us;
        out.estimated_bandwidth_gb_s = profile.gpu.mem_bw_gb_s;
        return out;
    }
    if (!profile.gpu.available) {
        out.strategy = PartitionStrategy::NPU_ONLY;
        out.gpu_ratio = 0.0f;
        out.npu_ratio = 1.0f;
        out.npu_static_seq_len = npu_aligned_seq;
        out.estimated_total_us = out.estimated_npu_only_us;
        out.estimated_bandwidth_gb_s = profile.npu.mem_bw_gb_s;
        return out;
    }

    // ---- Candidate evaluation. ----
    auto consider = [&](const PartitionDecision& cand) {
        if (cand.estimated_total_us < out.estimated_total_us || out.estimated_total_us == 0.0) {
            out = cand;
        }
    };

    // Baseline: whole operator on GPU, whole operator on NPU.
    {
        PartitionDecision d;
        d.strategy = PartitionStrategy::GPU_ONLY;
        d.gpu_ratio = 1.0f;
        d.npu_ratio = 0.0f;
        d.transpose_for_npu = transpose;
        d.estimated_gpu_only_us = out.estimated_gpu_only_us;
        d.estimated_npu_only_us = out.estimated_npu_only_us;
        d.estimated_total_us = out.estimated_gpu_only_us;
        d.estimated_bandwidth_gb_s = profile.gpu.mem_bw_gb_s;
        consider(d);
    }
    {
        PartitionDecision d;
        d.strategy = PartitionStrategy::NPU_ONLY;
        d.gpu_ratio = 0.0f;
        d.npu_ratio = 1.0f;
        d.npu_static_seq_len = npu_aligned_seq;
        d.transpose_for_npu = transpose;
        d.estimated_gpu_only_us = out.estimated_gpu_only_us;
        d.estimated_npu_only_us = out.estimated_npu_only_us;
        d.estimated_total_us = out.estimated_npu_only_us;
        d.estimated_bandwidth_gb_s = profile.npu.mem_bw_gb_s;
        consider(d);
    }

    // ---- WEIGHT_CENTRIC sweep: split weights (and activations) by ratio.
    //      GPU and NPU hang off one LPDDR5 port, so the shared bandwidth is the
    //      single-unit peak (never the sum of the two), uplifted by
    //      dual_bw_uplift and floored at the 44 GB/s mobile LPDDR5 peak. ----
    const double single_bw = std::max(profile.gpu.mem_bw_gb_s, profile.npu.mem_bw_gb_s);
    const double concurrent_bw =
        std::min(std::max(44.0, single_bw * 1.1), single_bw * cfg.dual_bw_uplift);
    for (double r = 0.05; r <= 0.95 + 1e-9; r += 0.05) {
        const double gpu_r = r;
        const double npu_r = 1.0 - r;
        const double gpu_flops = full.flops * gpu_r;
        const double npu_flops = npu_traffic.flops * npu_r;
        const double gpu_bytes =
            (full.weight_bytes + full.activation_bytes) * gpu_r;
        const double npu_bytes =
            (npu_traffic.weight_bytes + npu_traffic.activation_bytes) * npu_r;

        const double t_gpu = accel_latency_us(profile.gpu, thermal, gpu_flops, gpu_bytes, concurrent_bw);
        const double t_npu = accel_latency_us(profile.npu, thermal, npu_flops, npu_bytes, concurrent_bw) *
                             npu_penalty;

        // Share-aware memory pressure: the two units stream concurrently over
        // the same port, so aggregate traffic plus the slower unit's dispatch
        // overhead forms a floor on the split latency.
        const double shared_mem_us = (gpu_bytes + npu_bytes) /
                                     (std::max(concurrent_bw, 1e-9) * 1e3) /
                                     (thermal > 0.0 ? thermal : 1.0);
        const double t_split =
            std::max({t_gpu, t_npu,
                      shared_mem_us + std::max(profile.gpu.dispatch_overhead_us,
                                               profile.npu.dispatch_overhead_us)}) +
            sync_us + cfg.copy_overhead_us;

        PartitionDecision d;
        d.strategy = PartitionStrategy::WEIGHT_CENTRIC;
        d.gpu_ratio = static_cast<float>(gpu_r);
        d.npu_ratio = static_cast<float>(npu_r);
        d.transpose_for_npu = transpose;
        d.estimated_gpu_only_us = out.estimated_gpu_only_us;
        d.estimated_npu_only_us = out.estimated_npu_only_us;
        d.estimated_total_us = t_split;
        d.estimated_bandwidth_gb_s = concurrent_bw;
        consider(d);
    }

    // ---- PREFILL-only candidates when seq_len is not a standard length. ----
    if (op.phase == InferencePhase::PREFILL &&
        std::find(cfg.std_seq_lengths.begin(), cfg.std_seq_lengths.end(), op.seq_len) ==
            cfg.std_seq_lengths.end()) {
        // PADDING_NPU: pad to the next standard length and run entirely on NPU.
        const uint32_t padded = smallest_std_seq_ge(cfg.std_seq_lengths, op.seq_len);
        if (padded > 0u) {
            const TrafficModel pad_traffic = make_traffic(op, cfg, padded);
            const double t_npu = accel_latency_us(profile.npu, thermal, pad_traffic.flops,
                                                  pad_traffic.weight_bytes + pad_traffic.activation_bytes) *
                                 npu_penalty;
            PartitionDecision d;
            d.strategy = PartitionStrategy::PADDING_NPU;
            d.npu_ratio = 1.0f;
            d.gpu_ratio = 0.0f;
            d.npu_static_seq_len = padded;
            d.padding_tokens = padded - op.seq_len;
            d.transpose_for_npu = transpose;
            d.estimated_gpu_only_us = out.estimated_gpu_only_us;
            d.estimated_npu_only_us = out.estimated_npu_only_us;
            d.estimated_total_us = t_npu;
            d.estimated_bandwidth_gb_s = profile.npu.mem_bw_gb_s;
            consider(d);
        }

        // ACTIVATION_CENTRIC: largest std <= seq_len on NPU, remainder on GPU in parallel.
        const uint32_t npu_seq = largest_std_seq_le(cfg.std_seq_lengths, op.seq_len);
        if (npu_seq > 0u && npu_seq < op.seq_len) {
            const uint32_t gpu_seq = op.seq_len - npu_seq;
            const TrafficModel npu_t = make_traffic(op, cfg, npu_seq);
            const TrafficModel gpu_t = make_traffic(op, cfg, gpu_seq);
            const double t_npu = accel_latency_us(profile.npu, thermal, npu_t.flops,
                                                  npu_t.weight_bytes + npu_t.activation_bytes) *
                                 npu_penalty;
            const double t_gpu = accel_latency_us(profile.gpu, thermal, gpu_t.flops,
                                                  gpu_t.weight_bytes + gpu_t.activation_bytes);
            const double shared_mem_us =
                (gpu_t.weight_bytes + gpu_t.activation_bytes +
                 npu_t.weight_bytes + npu_t.activation_bytes) /
                (std::max(concurrent_bw, 1e-9) * 1e3) / (thermal > 0.0 ? thermal : 1.0);
            const double t_split =
                std::max({t_gpu, t_npu,
                          shared_mem_us + std::max(profile.gpu.dispatch_overhead_us,
                                                   profile.npu.dispatch_overhead_us)}) +
                sync_us + cfg.copy_overhead_us;
            PartitionDecision d;
            d.strategy = PartitionStrategy::ACTIVATION_CENTRIC;
            d.gpu_ratio = static_cast<float>(static_cast<double>(gpu_seq) / static_cast<double>(op.seq_len));
            d.npu_ratio = static_cast<float>(static_cast<double>(npu_seq) / static_cast<double>(op.seq_len));
            d.npu_static_seq_len = npu_seq;
            d.gpu_dynamic_seq_len = gpu_seq;
            d.transpose_for_npu = transpose;
            d.estimated_gpu_only_us = out.estimated_gpu_only_us;
            d.estimated_npu_only_us = out.estimated_npu_only_us;
            d.estimated_total_us = t_split;
            d.estimated_bandwidth_gb_s = concurrent_bw;
            consider(d);
        }

        // HYBRID: padded multi-std NPU segment + weight split with the GPU.
        if (padded > 0u && padded >= op.seq_len) {
            const double gpu_r = 0.30;
            const double npu_r = 0.70;
            const TrafficModel pad_traffic = make_traffic(op, cfg, padded);
            const double gpu_bytes = (pad_traffic.weight_bytes + pad_traffic.activation_bytes) * gpu_r;
            const double npu_bytes = (pad_traffic.weight_bytes + pad_traffic.activation_bytes) * npu_r;
            const double t_gpu = accel_latency_us(profile.gpu, thermal, pad_traffic.flops * gpu_r, gpu_bytes);
            const double t_npu = accel_latency_us(profile.npu, thermal, pad_traffic.flops * npu_r, npu_bytes) *
                                 npu_penalty;
            const double shared_mem_us = (gpu_bytes + npu_bytes) /
                                         (std::max(concurrent_bw, 1e-9) * 1e3) /
                                         (thermal > 0.0 ? thermal : 1.0);
            const double t_split =
                std::max({t_gpu, t_npu,
                          shared_mem_us + std::max(profile.gpu.dispatch_overhead_us,
                                                   profile.npu.dispatch_overhead_us)}) +
                sync_us + cfg.copy_overhead_us;
            PartitionDecision d;
            d.strategy = PartitionStrategy::HYBRID;
            d.gpu_ratio = static_cast<float>(gpu_r);
            d.npu_ratio = static_cast<float>(npu_r);
            d.npu_static_seq_len = padded;
            d.gpu_dynamic_seq_len = op.seq_len;
            d.padding_tokens = padded - op.seq_len;
            d.transpose_for_npu = transpose;
            d.estimated_gpu_only_us = out.estimated_gpu_only_us;
            d.estimated_npu_only_us = out.estimated_npu_only_us;
            d.estimated_total_us = t_split;
            d.estimated_bandwidth_gb_s = concurrent_bw;
            consider(d);
        }
    }

    return out;
}

// ---------------------------------------------------------------------------
// HeteroInferSolver::plan_fast_sync
// ---------------------------------------------------------------------------
FastSyncPlan HeteroInferSolver::plan_fast_sync(InferencePhase phase,
                                               double predicted_kernel_us,
                                               const SolverConfig& cfg) {
    FastSyncPlan plan;
    plan.enabled = cfg.fast_sync_enabled;
    plan.phase = phase;
    plan.npu_dominant = (phase == InferencePhase::PREFILL);
    plan.predicted_kernel_us = predicted_kernel_us;
    plan.control_core_mask = cfg.control_core_mask;

    if (!plan.enabled) {
        plan.sleep_us = 0.0;
        plan.poll_budget_us = 0.0;
        return plan;
    }

    plan.sleep_us = std::max(0.0, predicted_kernel_us - cfg.usleep_granularity_us - cfg.sync_safety_margin_us);
    plan.poll_budget_us = std::max(0.0, predicted_kernel_us - plan.sleep_us);
    return plan;
}

// ---------------------------------------------------------------------------
// HeteroInferSolver::plan_uma_buffer_pool
// ---------------------------------------------------------------------------
UmaBufferPoolPlan HeteroInferSolver::plan_uma_buffer_pool(size_t max_tensor_bytes, size_t slot_count) {
    UmaBufferPoolPlan plan;
    plan.slot_count = slot_count == 0u ? 1u : slot_count;

    // Payload aligned to 64 bytes; flag cacheline follows the payload.
    plan.include_sync_flag = true;
    plan.flag_offset_bytes = align_up_size(max_tensor_bytes, 64u);

    // Each slot carries payload + 64-byte flag cacheline, aligned to 4096 bytes.
    const size_t slot_payload = plan.flag_offset_bytes + (plan.include_sync_flag ? 64u : 0u);
    plan.bytes_per_slot = align_up_size(slot_payload, 4096u);
    plan.total_bytes = plan.bytes_per_slot * plan.slot_count;
    return plan;
}

} // namespace notedream