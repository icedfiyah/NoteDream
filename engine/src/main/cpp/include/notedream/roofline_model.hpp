// notedream/roofline_model.hpp - Heterogeneous Roofline Model for NoteDream.
// C++20, standard library only. MSVC 2022/2026 + Android NDK Clang 17+ compatible.
//
// Models the Samsung Note 20 Ultra Snapdragon 865+ SoC:
//   4x Cortex-A77 big cores, Adreno 650 GPU, Hexagon 698 DSP (v66 HTA/HVX),
//   12 GB LPDDR5 (~44 GB/s) shared by all three accelerators.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>

#include "notedream/types.hpp"

namespace notedream {

// ---------------------------------------------------------------------------
// AcceleratorCaps - measured peak capabilities of one accelerator.
// ---------------------------------------------------------------------------
struct AcceleratorCaps {
    double peak_gops = 0.0;             // Peak compute in giga-ops/second.
    double mem_bw_gb_s = 0.0;           // Share of achievable memory bandwidth in GB/s.
    double dispatch_overhead_us = 0.0;  // Fixed per-kernel dispatch latency in microseconds.
    bool available = false;             // True if the accelerator is usable at runtime.
};

// ---------------------------------------------------------------------------
// ContentionEntry - LPDDR5 bus contention for a subset of active accelerators.
// alpha_mem <= 1.0: fraction of aggregate LPDDR5 bandwidth the subset achieves
// when it shares the bus with other active accelerators.
// alpha_compute: fraction of standalone compute retained under contention.
// ---------------------------------------------------------------------------
struct ContentionEntry {
    double alpha_mem = 1.0;
    double alpha_compute = 1.0;
};

// ---------------------------------------------------------------------------
// RooflineProfile - full SoC roofline characterization.
// subset_contention is indexed by a 3-bit mask: bit0=CPU, bit1=GPU, bit2=NPU.
// ---------------------------------------------------------------------------
struct RooflineProfile {
    AcceleratorCaps cpu;
    AcceleratorCaps gpu;
    AcceleratorCaps npu;
    std::array<ContentionEntry, 8> subset_contention{};
    double thermal_scale = 1.0; // Smooth DVFS derating applied on top of caps.

    // Snapdragon 865+ defaults (4x Cortex-A77 big cores, Adreno 650,
    // Hexagon 698 DSP, 12 GB LPDDR5 ~44 GB/s unified).
    static RooflineProfile snapdragon_865_plus_default();
};

// ---------------------------------------------------------------------------
// RooflineModel - latency estimator + execution-plan advisor.
// ---------------------------------------------------------------------------
class RooflineModel {
public:
    explicit RooflineModel(const RooflineProfile& profile = RooflineProfile::snapdragon_865_plus_default());

    // Apply smooth DVFS derating for a thermal level.
    void update_thermal(ThermalLevel level);

    // EWMA correction of the memory-contention factor for the active subset.
    // observed_alpha_mem is the measured alpha_mem for the subset given by
    // active_mask (bit0=CPU, bit1=GPU, bit2=NPU).
    void update_measured_contention(std::uint8_t active_mask, double observed_alpha_mem);

    // Effective memory bandwidth for the subset described by active_mask.
    double effective_bandwidth_gb_s(std::uint8_t active_mask) const;

    // Effective compute throughput for one accelerator under the given subset.
    double effective_compute_gops(AcceleratorType accel, std::uint8_t active_mask) const;

    // Estimated latency of one forward step (prefill or decode batch).
    double estimate_step_latency_ms(const ModelMetadata& meta,
                                    std::uint32_t batch_tokens,
                                    std::uint32_t kv_len,
                                    std::uint8_t active_mask,
                                    const std::array<float, 3>& split_ratios) const;

    // Recommend a full execution plan for the given workload and config.
    ExecutionPlan recommend_execution_plan(const ModelMetadata& meta,
                                           std::uint32_t prompt_len,
                                           std::uint32_t kv_len,
                                           ThermalLevel thermal,
                                           const EngineConfig& config) const;

    // Fast (~20 ms) synthetic compute + memory micro-benchmark on the CPU;
    // updates cpu caps in-place, leaves GPU/NPU calibrated or default.
    RooflineProfile run_host_calibration_benchmark();

    // Read-only access to the active (calibrated) profile.
    const RooflineProfile& profile() const { return profile_; }

    // Zero-dependency JSON serialization.
    std::string to_json() const;
    static std::optional<RooflineProfile> from_json(const std::string& json);

private:
    RooflineProfile profile_;
    double thermal_scale_ = 1.0;

    static constexpr double kEwmaAlpha = 0.25; // EWMA smoothing factor.

    // Internal helpers.
    static double thermal_derate(ThermalLevel level);
    static double estimate_flops(const ModelMetadata& meta,
                                 std::uint32_t batch_tokens,
                                 std::uint32_t kv_len);
    static double estimate_kv_bytes(const ModelMetadata& meta, std::uint32_t kv_len);
    double subset_latency_ms(std::uint8_t mask,
                             const std::array<float, 3>& ratios,
                             double total_flops,
                             double total_bytes,
                             std::uint32_t batch_tokens) const;
};

} // namespace notedream