// NoteDream Trace-Guided Co-Optimizer (arXiv:2607.12839)
// C++20, MSVC + Android NDK Clang 17+ compatible. Standard library only.
#pragma once

#include <atomic>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "notedream/types.hpp"

namespace notedream {

// ---------------------------------------------------------------------------
// TraceEvent: one accelerator micro-batch execution record.
// ---------------------------------------------------------------------------
struct TraceEvent {
    std::uint32_t task_id = 0;
    AcceleratorType accel = AcceleratorType::CPU;
    MicroBatchStage stage = MicroBatchStage::G1_PRE_ATTN;
    std::uint64_t enqueue_us = 0;
    std::uint64_t start_us = 0;
    std::uint64_t end_us = 0;
};

// ---------------------------------------------------------------------------
// LockFreeTraceRingBuffer: SPSC-friendly lock-free ring buffer for trace
// events. Fixed power-of-two capacity; atomic head (write) / tail (read)
// indices with acquire/release ordering.
// ---------------------------------------------------------------------------
class LockFreeTraceRingBuffer {
public:
    static constexpr std::size_t kCapacity = 4096; // power of two
    static_assert((kCapacity & (kCapacity - 1)) == 0, "capacity must be power of two");

    LockFreeTraceRingBuffer() noexcept {
        head_.store(0, std::memory_order_relaxed);
        tail_.store(0, std::memory_order_relaxed);
    }

    // Push one event. Returns false if the buffer is full (event dropped).
    bool push(const TraceEvent& ev) noexcept {
        const std::size_t head = head_.load(std::memory_order_relaxed);
        const std::size_t tail = tail_.load(std::memory_order_acquire);
        if (head - tail >= kCapacity) {
            return false; // full
        }
        slots_[head & kMask_] = ev;
        head_.store(head + 1, std::memory_order_release);
        return true;
    }

    // Drain all available events into 'out'. Returns number drained.
    std::size_t drain(std::vector<TraceEvent>& out) noexcept {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        const std::size_t head = head_.load(std::memory_order_acquire);
        std::size_t count = 0;
        for (std::size_t i = tail; i != head; ++i) {
            out.push_back(slots_[i & kMask_]);
            ++count;
        }
        tail_.store(head, std::memory_order_release);
        return count;
    }

    // Reset buffer (producer-side reset; safe when no concurrent push/drain).
    void clear() noexcept {
        head_.store(0, std::memory_order_relaxed);
        tail_.store(0, std::memory_order_relaxed);
    }

private:
    static constexpr std::size_t kMask_ = kCapacity - 1;

    std::array<TraceEvent, kCapacity> slots_{};
    std::atomic<std::size_t> head_;
    std::atomic<std::size_t> tail_;
};

// ---------------------------------------------------------------------------
// TraceSummary: aggregate statistics computed from drained trace events.
// ---------------------------------------------------------------------------
struct TraceSummary {
    std::array<double, 3> util_pct{};        // per-accelerator utilization (CPU, GPU, NPU)
    std::array<double, 3> avg_wait_us{};     // per-accelerator average wait (enqueue->start)
    std::array<double, 3> total_exec_us{};   // per-accelerator total execution time
    double critical_path_skew = 0.0;         // imbalance between hottest and coldest accel
    double estimated_contention = 1.0;       // contention estimate (1.0 = none)
    std::size_t event_count = 0;
};

// ---------------------------------------------------------------------------
// TraceGuidedCoOptimizer: consumes trace events and co-optimizes the
// ExecutionPlan (accelerator ratios, micro-batch size, contention factor).
// ---------------------------------------------------------------------------
class TraceGuidedCoOptimizer {
public:
    TraceGuidedCoOptimizer() = default;

    // Record a trace event into the lock-free ring buffer.
    void record_event(const TraceEvent& ev) noexcept;

    // Drain the ring buffer and compute aggregate trace statistics.
    TraceSummary analyze_and_drain();

    // Co-optimize the execution plan based on the trace summary.
    //  - Dominant bottleneck (skew > 0.15): shift 5-10% of prefill ratio from
    //    the bottleneck accelerator to available underutilized ones,
    //    re-normalizing prefill_cpu/gpu/npu ratios to sum to 1.0.
    //  - High avg_wait relative to exec time: increase micro_batch_size.
    //  - High pipeline bubbles/skew with small latency: reduce
    //    micro_batch_size. Both clamped to [32, 256].
    //  - contention_factor updated from summary.estimated_contention.
    ExecutionPlan co_optimize_plan(const ExecutionPlan& current_plan,
                                   const TraceSummary& summary,
                                   bool npu_available,
                                   bool gpu_available) const;

    // Tunables (exposed for tests).
    static constexpr double kSkewThreshold = 0.15;
    static constexpr double kRatioShiftStep = 0.075;   // 5-10% bounded step
    static constexpr double kWaitToExecHigh = 0.50;    // wait/exec ratio considered high
    static constexpr double kWaitToExecLow = 0.10;
    static constexpr std::uint32_t kMicroBatchMin = 32;
    static constexpr std::uint32_t kMicroBatchMax = 256;

private:
    LockFreeTraceRingBuffer ring_;
};

} // namespace notedream