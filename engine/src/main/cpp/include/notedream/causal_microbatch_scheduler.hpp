// notedream/causal_microbatch_scheduler.hpp
// NoteDream Causal Parallel Micro-Batching scheduler (arXiv:2607.12839).
//
// Builds a DAG of micro-batch tasks (G1_PRE_ATTN -> CAUSAL_ATTN -> G2_POST_ATTN
// per layer per micro-batch, with KV-causality chains across micro-batches and
// layer-to-layer dependencies), assigns tasks across NPU/GPU/CPU proportional
// to the ExecutionPlan prefill ratios so different micro-batches overlap
// concurrently, executes the DAG on per-accelerator worker queues, and provides
// exact speculative-token prefix verification.
//
// C++20, standard library only. MSVC 2022/2026 + Android NDK Clang 17+ compatible.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "notedream/types.hpp"

namespace notedream {

// ---------------------------------------------------------------------------
// MicroBatchTask - one schedulable unit of work in the causal DAG.
// ---------------------------------------------------------------------------
struct MicroBatchTask {
    std::uint32_t task_id = 0;          // Unique task id within the DAG.
    std::uint32_t layer_idx = 0;        // Transformer layer this task belongs to.
    std::uint32_t micro_batch_idx = 0;  // Causal micro-batch index.
    std::uint32_t token_offset = 0;     // First token offset covered by this task.
    std::uint32_t token_count = 0;      // Number of tokens covered by this task.
    MicroBatchStage stage = MicroBatchStage::G1_PRE_ATTN;
    AcceleratorType assigned_accel = AcceleratorType::CPU;
    std::vector<std::uint32_t> depends_on; // Task ids that must complete first.
};

// ---------------------------------------------------------------------------
// ScheduleDag - DAG of micro-batch tasks with causal-dependency validation.
// ---------------------------------------------------------------------------
struct ScheduleDag {
    std::vector<MicroBatchTask> tasks;
    std::uint32_t num_micro_batches = 0;
    std::uint32_t num_layers = 0;

    // Verifies topological ordering of the causal DAG:
    //  - For each layer l and micro-batch b: G1(l,b) -> CAUSAL_ATTN(l,b) -> G2(l,b).
    //  - CAUSAL_ATTN(l,b) depends on CAUSAL_ATTN(l,b-1) for KV causality.
    //  - G1(l+1,b) depends on G2(l,b).
    //  - Zero cycles (all tasks reachable in topological order).
    // On failure, *error_out (if provided) receives a description.
    bool validate_causal_dependencies(std::string* error_out = nullptr) const;
};

// ---------------------------------------------------------------------------
// SpeculativeBatch - draft tokens and verification result.
// ---------------------------------------------------------------------------
struct SpeculativeBatch {
    std::vector<std::int32_t> draft_tokens;
    std::uint32_t verified_prefix_len = 0; // Number of leading draft tokens accepted.
    double acceptance_rate = 0.0;          // verified_prefix_len / draft_tokens.size().
};

// ---------------------------------------------------------------------------
// CausalMicroBatchScheduler
// ---------------------------------------------------------------------------
class CausalMicroBatchScheduler {
public:
    using TaskExecutor = std::function<void(const MicroBatchTask&)>;

    struct ExecutionStats {
        std::uint64_t total_us = 0;                     // Wall-clock execution time.
        std::uint32_t max_parallel_accels = 0;          // Max accelerators busy simultaneously.
        std::array<std::uint64_t, 3> busy_us{};         // Busy time per accelerator: [CPU, GPU, NPU].
    };

    // Partitions total_tokens into causal micro-batches of plan.micro_batch_size
    // and builds the full prefill DAG. Stages are assigned across NPU/GPU/CPU
    // proportionally to plan.prefill_npu_ratio / prefill_gpu_ratio /
    // prefill_cpu_ratio: NPU favored for G1/G2 quantized linear projections,
    // GPU for CAUSAL_ATTN and overflow G1/G2, CPU for tail/remaining tasks, so
    // different micro-batches overlap concurrently across accelerators.
    ScheduleDag build_prefill_dag(std::uint32_t total_tokens,
                                  std::uint32_t n_layers,
                                  const ExecutionPlan& plan) const;

    // Executes the DAG across 3 per-accelerator worker queues (CPU, GPU, NPU)
    // concurrently, running ready tasks whose dependencies are satisfied.
    // Tracks busy_us per accelerator and max_parallel_accels.
    ExecutionStats execute_dag(const ScheduleDag& dag, const TaskExecutor& executor) const;

    // Standard exact speculative prefix acceptance check: compares draft tokens
    // against target tokens and returns the verified prefix length and rate.
    SpeculativeBatch verify_speculative_tokens(const std::vector<std::int32_t>& draft_tokens,
                                               const std::vector<std::int32_t>& target_tokens) const;
};

} // namespace notedream