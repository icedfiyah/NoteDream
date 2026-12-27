// NoteDream Trace-Guided Co-Optimizer (arXiv:2607.12839)
// C++20, MSVC + Android NDK Clang 17+ compatible. Standard library only.
#include "notedream/trace_optimizer.hpp"

#include <algorithm>
#include <numeric>

namespace notedream {

// ---------------------------------------------------------------------------
// TraceGuidedCoOptimizer
// ---------------------------------------------------------------------------

void TraceGuidedCoOptimizer::record_event(const TraceEvent& ev) noexcept {
    ring_.push(ev);
}

TraceSummary TraceGuidedCoOptimizer::analyze_and_drain() {
    std::vector<TraceEvent> events;
    events.reserve(LockFreeTraceRingBuffer::kCapacity);
    const std::size_t n = ring_.drain(events);

    TraceSummary summary;
    summary.event_count = n;
    if (n == 0) {
        return summary;
    }

    // Per-accelerator accumulators indexed by AcceleratorType ordinal
    // (CPU=0, GPU=1, NPU=2).
    double exec_us[3] = {0.0, 0.0, 0.0};
    double wait_us[3] = {0.0, 0.0, 0.0};
    std::size_t count[3] = {0, 0, 0};
    double contention_samples[3] = {0.0, 0.0, 0.0};
    std::size_t contention_n[3] = {0, 0, 0};

    for (const TraceEvent& ev : events) {
        const int a = static_cast<int>(ev.accel);
        if (a < 0 || a > 2) {
            continue;
        }
        const double end = static_cast<double>(ev.end_us);
        const double start = static_cast<double>(ev.start_us);
        const double enq = static_cast<double>(ev.enqueue_us);
        exec_us[a] += std::max(0.0, end - start);
        wait_us[a] += std::max(0.0, start - enq);
        ++count[a];
        // Contention proxy: wait time relative to exec time per event.
        if (end - start > 0.0) {
            contention_samples[a] += std::max(1.0, start - enq) / std::max(1.0, end - start);
            ++contention_n[a];
        }
    }

    double busy_total = 0.0;
    for (int a = 0; a < 3; ++a) {
        summary.total_exec_us[static_cast<std::size_t>(a)] = exec_us[a];
        busy_total += exec_us[a];
    }

    // Utilization: share of total busy time per accelerator (percent).
    if (busy_total > 0.0) {
        for (int a = 0; a < 3; ++a) {
            summary.util_pct[static_cast<std::size_t>(a)] =
                100.0 * exec_us[a] / busy_total;
        }
    }

    // Average wait per accelerator.
    for (int a = 0; a < 3; ++a) {
        summary.avg_wait_us[static_cast<std::size_t>(a)] =
            count[a] > 0 ? wait_us[a] / static_cast<double>(count[a]) : 0.0;
    }

    // Critical-path skew: relative imbalance between the hottest and the
    // coldest accelerator that actually ran events.
    double hottest = 0.0;
    double coldest = -1.0;
    for (int a = 0; a < 3; ++a) {
        if (count[a] == 0) {
            continue;
        }
        hottest = std::max(hottest, exec_us[a]);
        coldest = coldest < 0.0 ? exec_us[a] : std::min(coldest, exec_us[a]);
    }
    if (hottest > 0.0 && coldest >= 0.0) {
        summary.critical_path_skew = (hottest - coldest) / hottest;
    }

    // Estimated contention: mean per-accelerator wait/exec ratio, floored
    // at 1.0 (1.0 == no contention).
    double contention_sum = 0.0;
    std::size_t contention_total = 0;
    for (int a = 0; a < 3; ++a) {
        if (contention_n[a] > 0) {
            contention_sum += contention_samples[a];
            contention_total += contention_n[a];
        }
    }
    if (contention_total > 0) {
        summary.estimated_contention =
            std::max(1.0, contention_sum / static_cast<double>(contention_total));
    }

    return summary;
}

ExecutionPlan TraceGuidedCoOptimizer::co_optimize_plan(const ExecutionPlan& current_plan,
                                                       const TraceSummary& summary,
                                                       bool npu_available,
                                                       bool gpu_available) const {
    ExecutionPlan plan = current_plan;

    // ---------------------------------------------------------------
    // 1) Bottleneck rebalancing: shift bounded step (5-10% ratio) from
    //    the dominant accelerator to underutilized available ones when
    //    critical-path skew exceeds the threshold.
    // ---------------------------------------------------------------
    if (summary.critical_path_skew > kSkewThreshold) {
        // Identify bottleneck (max total_exec_us) and underutilized
        // available accelerators.
        int bottleneck = 0;
        for (int a = 1; a < 3; ++a) {
            if (summary.total_exec_us[static_cast<std::size_t>(a)] >
                summary.total_exec_us[static_cast<std::size_t>(bottleneck)]) {
                bottleneck = a;
            }
        }

        float* ratios[3] = {&plan.prefill_cpu_ratio, &plan.prefill_gpu_ratio,
                            &plan.prefill_npu_ratio};
        bool available[3] = {true, gpu_available, npu_available};

        float shift = *ratios[bottleneck] * static_cast<float>(kRatioShiftStep); // bounded 5-10%
        if (shift > 0.0) {
            // Distribute the shift among available, underutilized accelerators.
            std::vector<int> targets;
            for (int a = 0; a < 3; ++a) {
                if (a != bottleneck && available[a]) {
                    targets.push_back(a);
                }
            }
            if (!targets.empty()) {
                const float per = shift / static_cast<float>(targets.size());
                *ratios[bottleneck] = std::max(0.0f, *ratios[bottleneck] - shift);
                for (int t : targets) {
                    *ratios[t] += per;
                }
            }
        }

        // Re-normalize prefill ratios to sum to 1.0.
        const float sum = plan.prefill_cpu_ratio + plan.prefill_gpu_ratio +
                          plan.prefill_npu_ratio;
        if (sum > 0.0) {
            plan.prefill_cpu_ratio /= sum;
            plan.prefill_gpu_ratio /= sum;
            plan.prefill_npu_ratio /= sum;
        }
    }

    // ---------------------------------------------------------------
    // 2) Micro-batch sizing:
    //    - High avg_wait relative to exec time (dispatch overhead) ->
    //      increase micro_batch_size.
    //    - High pipeline bubbles/skew with small latency -> reduce
    //      micro_batch_size.
    //    Both clamped to [32, 256].
    // ---------------------------------------------------------------
    double total_exec = 0.0;
    double total_wait = 0.0;
    for (int a = 0; a < 3; ++a) {
        total_exec += summary.total_exec_us[static_cast<std::size_t>(a)];
        total_wait += summary.avg_wait_us[static_cast<std::size_t>(a)];
    }
    const double avg_exec = summary.event_count > 0
                                ? total_exec / 3.0
                                : 0.0;
    const double avg_wait = summary.event_count > 0 ? total_wait / 3.0 : 0.0;

    const bool wait_ratio_high =
        avg_exec > 0.0 && (avg_wait / avg_exec) > kWaitToExecHigh;
    const bool bubbles_with_small_latency =
        summary.critical_path_skew > kSkewThreshold && avg_exec < avg_wait;

    if (wait_ratio_high) {
        plan.micro_batch_size =
            std::clamp<uint32_t>(plan.micro_batch_size * 2, kMicroBatchMin, kMicroBatchMax);
    } else if (bubbles_with_small_latency) {
        plan.micro_batch_size =
            std::clamp<uint32_t>(plan.micro_batch_size / 2, kMicroBatchMin, kMicroBatchMax);
    }

    // ---------------------------------------------------------------
    // 3) Contention factor from trace estimate.
    // ---------------------------------------------------------------
    plan.contention_factor = summary.estimated_contention;

    return plan;
}

} // namespace notedream