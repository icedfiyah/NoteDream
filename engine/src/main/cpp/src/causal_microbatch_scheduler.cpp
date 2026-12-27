// notedream/causal_microbatch_scheduler.cpp
// Implementation of the NoteDream Causal Parallel Micro-Batching scheduler.
// C++20, standard library only. MSVC 2022/2026 + Android NDK Clang 17+ compatible.

#include "notedream/causal_microbatch_scheduler.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include <chrono>

namespace notedream {

namespace {

constexpr std::size_t kNumAccels = 3; // CPU=0, GPU=1, NPU=2 (matches AcceleratorType).

std::uint64_t now_us() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

} // namespace

// ---------------------------------------------------------------------------
// ScheduleDag::validate_causal_dependencies
// ---------------------------------------------------------------------------
bool ScheduleDag::validate_causal_dependencies(std::string* error_out) const {
    auto fail = [&](const std::string& msg) {
        if (error_out) *error_out = msg;
        return false;
    };

    // Grid of tasks by (layer, micro_batch) with per-stage slots.
    std::unordered_map<std::uint32_t, const MicroBatchTask*> by_id;
    by_id.reserve(tasks.size());
    std::unordered_map<std::uint64_t, std::array<const MicroBatchTask*, 3>> grid;
    grid.reserve(tasks.size());

    for (const auto& t : tasks) {
        by_id.emplace(t.task_id, &t);
        auto& slot = grid[(static_cast<std::uint64_t>(t.layer_idx) << 32) | t.micro_batch_idx];
        const auto si = static_cast<std::size_t>(t.stage);
        if (si >= slot.size()) return fail("task stage out of range");
        slot[si] = &t;
    }

    auto depends = [&](const MicroBatchTask* from, const MicroBatchTask* to) {
        return std::find(from->depends_on.begin(), from->depends_on.end(), to->task_id) !=
               from->depends_on.end();
    };

    // Intra-cell chain: G1 -> CAUSAL_ATTN -> G2 for each (l, b).
    for (const auto& [pos, slot] : grid) {
        const auto* g1 = slot[0];
        const auto* ca = slot[1];
        const auto* g2 = slot[2];
        if (!g1 || !ca || !g2)
            return fail("missing stage task at layer " + std::to_string(pos >> 32) +
                        " micro-batch " + std::to_string(static_cast<std::uint32_t>(pos)));
        if (!depends(ca, g1)) return fail("CAUSAL_ATTN missing dependency on G1_PRE_ATTN");
        if (!depends(g2, ca)) return fail("G2_POST_ATTN missing dependency on CAUSAL_ATTN");
    }

    // KV causality: CAUSAL_ATTN(l,b) depends on CAUSAL_ATTN(l,b-1).
    // Layer chaining: G1(l+1,b) depends on G2(l,b).
    for (const auto& [pos, slot] : grid) {
        const std::uint64_t layer = pos >> 32;
        const std::uint64_t mb = pos & 0xFFFFFFFFull;
        const auto* ca = slot[1];
        const auto* g2 = slot[2];
        if (!ca || !g2) continue;
        if (mb > 0) {
            auto prev_it = grid.find((layer << 32) | (mb - 1));
            if (prev_it == grid.end() || !prev_it->second[1])
                return fail("missing predecessor micro-batch for KV causality");
            if (!depends(ca, prev_it->second[1]))
                return fail("CAUSAL_ATTN(l," + std::to_string(mb) +
                            ") missing KV dependency on CAUSAL_ATTN(l," + std::to_string(mb - 1) + ")");
        }
        if (layer + 1 < num_layers) {
            auto next_it = grid.find(((layer + 1) << 32) | mb);
            if (next_it == grid.end() || !next_it->second[0])
                return fail("missing next-layer task for layer chaining");
            if (!depends(next_it->second[0], g2))
                return fail("G1(layer " + std::to_string(layer + 1) + ",mb " + std::to_string(mb) +
                            ") missing dependency on G2(layer " + std::to_string(layer) + ")");
        }
    }

    // Zero-cycle check via Kahn's algorithm over the full task set.
    std::unordered_map<std::uint32_t, std::uint32_t> indeg;
    std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> succ;
    indeg.reserve(tasks.size());
    succ.reserve(tasks.size());
    for (const auto& t : tasks) {
        auto& d = indeg[t.task_id];
        for (std::uint32_t dep : t.depends_on) {
            if (by_id.find(dep) == by_id.end())
                return fail("task " + std::to_string(t.task_id) + " depends on unknown task " +
                            std::to_string(dep));
            succ[dep].push_back(t.task_id);
            ++d;
        }
    }
    std::vector<std::uint32_t> queue;
    queue.reserve(tasks.size());
    for (const auto& [id, deg] : indeg)
        if (deg == 0) queue.push_back(id);
    std::uint32_t visited = 0;
    for (std::size_t i = 0; i < queue.size(); ++i) {
        const std::uint32_t id = queue[i];
        ++visited;
        auto it = succ.find(id);
        if (it == succ.end()) continue;
        for (std::uint32_t s : it->second)
            if (--indeg[s] == 0) queue.push_back(s);
    }
    if (visited != tasks.size())
        return fail("dependency cycle detected among " + std::to_string(tasks.size() - visited) +
                    " task(s)");
    return true;
}

// ---------------------------------------------------------------------------
// CausalMicroBatchScheduler::build_prefill_dag
// ---------------------------------------------------------------------------
ScheduleDag CausalMicroBatchScheduler::build_prefill_dag(std::uint32_t total_tokens,
                                                         std::uint32_t n_layers,
                                                         const ExecutionPlan& plan) const {
    ScheduleDag dag;
    dag.num_layers = n_layers;
    const std::uint32_t mb_size = plan.micro_batch_size == 0 ? 1 : plan.micro_batch_size;
    const std::uint32_t n_mb = total_tokens == 0 ? 0 : (total_tokens + mb_size - 1) / mb_size;
    dag.num_micro_batches = n_mb;
    if (n_layers == 0 || n_mb == 0) return dag;

    // Proportional per-accelerator quotas for the quantized linear stages (G1/G2).
    // NPU is favored for G1/G2; GPU takes CAUSAL_ATTN plus overflow G1/G2;
    // CPU receives the tail/remaining tasks.
    const float npu_r = std::max(0.0f, plan.prefill_npu_ratio);
    const float gpu_r = std::max(0.0f, plan.prefill_gpu_ratio);
    const float cpu_r = std::max(0.0f, plan.prefill_cpu_ratio);
    const float lin_r = npu_r + gpu_r + cpu_r; // G1/G2 share the linear budget.
    const std::uint32_t lin_tasks = 2 * n_layers * n_mb;
    std::uint32_t npu_quota = lin_r > 0.0f
                                  ? static_cast<std::uint32_t>(static_cast<float>(lin_tasks) *
                                                               (npu_r / lin_r))
                                  : 0;
    std::uint32_t gpu_quota = lin_r > 0.0f
                                  ? static_cast<std::uint32_t>(static_cast<float>(lin_tasks) *
                                                               (gpu_r / lin_r))
                                  : 0;
    std::uint32_t cpu_quota = lin_tasks - npu_quota - gpu_quota; // Tail goes to CPU.

    auto accel_for_linear = [&](std::uint32_t& npu_left, std::uint32_t& gpu_left,
                                std::uint32_t& cpu_left) {
        if (npu_left > 0) { --npu_left; return AcceleratorType::NPU; }
        if (gpu_left > 0) { --gpu_left; return AcceleratorType::GPU; } // Overflow G1/G2 -> GPU.
        --cpu_left; return AcceleratorType::CPU;                       // Tail/remaining -> CPU.
    };

    // Task-id table: id(layer, mb, stage) = (l * n_mb + b) * 3 + stage.
    const auto tid = [&](std::uint32_t l, std::uint32_t b, MicroBatchStage s) {
        return (l * n_mb + b) * 3u + static_cast<std::uint32_t>(s);
    };

    dag.tasks.reserve(static_cast<std::size_t>(n_layers) * n_mb * 3);
    for (std::uint32_t l = 0; l < n_layers; ++l) {
        for (std::uint32_t b = 0; b < n_mb; ++b) {
            const std::uint32_t tok_off = b * mb_size;
            const std::uint32_t tok_cnt = std::min(mb_size, total_tokens - tok_off);

            MicroBatchTask g1;
            g1.task_id = tid(l, b, MicroBatchStage::G1_PRE_ATTN);
            g1.layer_idx = l;
            g1.micro_batch_idx = b;
            g1.token_offset = tok_off;
            g1.token_count = tok_cnt;
            g1.stage = MicroBatchStage::G1_PRE_ATTN;
            g1.assigned_accel = accel_for_linear(npu_quota, gpu_quota, cpu_quota);
            if (l > 0)
                g1.depends_on.push_back(tid(l - 1, b, MicroBatchStage::G2_POST_ATTN));

            MicroBatchTask ca;
            ca.task_id = tid(l, b, MicroBatchStage::CAUSAL_ATTN);
            ca.layer_idx = l;
            ca.micro_batch_idx = b;
            ca.token_offset = tok_off;
            ca.token_count = tok_cnt;
            ca.stage = MicroBatchStage::CAUSAL_ATTN;
            ca.assigned_accel = AcceleratorType::GPU; // Attention runs on GPU.
            ca.depends_on.push_back(g1.task_id);
            if (b > 0)
                ca.depends_on.push_back(tid(l, b - 1, MicroBatchStage::CAUSAL_ATTN)); // KV causality.

            MicroBatchTask g2;
            g2.task_id = tid(l, b, MicroBatchStage::G2_POST_ATTN);
            g2.layer_idx = l;
            g2.micro_batch_idx = b;
            g2.token_offset = tok_off;
            g2.token_count = tok_cnt;
            g2.stage = MicroBatchStage::G2_POST_ATTN;
            g2.assigned_accel = accel_for_linear(npu_quota, gpu_quota, cpu_quota);
            g2.depends_on.push_back(ca.task_id);

            dag.tasks.push_back(std::move(g1));
            dag.tasks.push_back(std::move(ca));
            dag.tasks.push_back(std::move(g2));
        }
    }
    return dag;
}

// ---------------------------------------------------------------------------
// CausalMicroBatchScheduler::execute_dag
// ---------------------------------------------------------------------------
CausalMicroBatchScheduler::ExecutionStats
CausalMicroBatchScheduler::execute_dag(const ScheduleDag& dag,
                                       const TaskExecutor& executor) const {
    ExecutionStats stats;
    const std::size_t n = dag.tasks.size();
    if (n == 0 || !executor) return stats;

    // Per-task bookkeeping: indegree + successor lists.
    std::vector<std::uint32_t> indeg(n, 0);
    std::vector<std::vector<std::uint32_t>> succ(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto& t = dag.tasks[i];
        for (std::uint32_t dep : t.depends_on) {
            if (dep >= n) continue; // Defensive: ignore out-of-range deps.
            succ[dep].push_back(static_cast<std::uint32_t>(i));
            ++indeg[i];
        }
    }

    std::mutex m;
    std::condition_variable cv;
    std::vector<std::uint32_t> ready; // Indices of tasks with indeg == 0.
    for (std::size_t i = 0; i < n; ++i)
        if (indeg[i] == 0) ready.push_back(static_cast<std::uint32_t>(i));

    std::atomic<std::uint32_t> remaining{static_cast<std::uint32_t>(n)};
    std::atomic<std::uint32_t> active_accels{0};
    std::atomic<bool> done{false};
    std::atomic<std::uint32_t> max_parallel{0};
    std::array<std::atomic<std::uint64_t>, kNumAccels> busy_acc{{{{0}}, {{0}}, {{0}}}};

    const std::uint64_t start = now_us();

    auto worker = [&](AcceleratorType accel) {
        const std::size_t ai = static_cast<std::size_t>(accel);
        for (;;) {
            std::uint32_t idx;
            {
                std::unique_lock<std::mutex> lock(m);
                cv.wait(lock, [&] { return done.load(std::memory_order_relaxed) || !ready.empty(); });
                if (done.load(std::memory_order_relaxed)) return;
                if (ready.empty()) continue;
                idx = ready.back();
                ready.pop_back();
            }

            // Track parallelism: bump active count, CAS the maximum.
            const std::uint32_t act = ++active_accels;
            std::uint32_t prev_max = max_parallel.load(std::memory_order_relaxed);
            while (act > prev_max &&
                   !max_parallel.compare_exchange_weak(prev_max, act, std::memory_order_relaxed)) {
            }

            const std::uint64_t t0 = now_us();
            executor(dag.tasks[idx]);
            busy_acc[ai].fetch_add(now_us() - t0, std::memory_order_relaxed);
            --active_accels; // Decrement after execution so concurrency is measured live.

            // Release successors that became ready.
            std::vector<std::uint32_t> newly_ready;
            {
                std::lock_guard<std::mutex> lock(m);
                for (std::uint32_t s : succ[idx])
                    if (--indeg[s] == 0) newly_ready.push_back(s);
                for (std::uint32_t s : newly_ready) ready.push_back(s);
            }
            if (!newly_ready.empty()) cv.notify_all();

            if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                done.store(true, std::memory_order_relaxed);
                cv.notify_all(); // Wake stragglers so they can exit.
                return;
            }
        }
    };

    // One worker thread per accelerator queue: CPU, GPU, NPU.
    std::vector<std::thread> threads;
    threads.reserve(kNumAccels);
    for (std::size_t ai = 0; ai < kNumAccels; ++ai)
        threads.emplace_back(worker, static_cast<AcceleratorType>(ai));
    for (auto& th : threads) th.join();

    stats.total_us = now_us() - start;
    stats.max_parallel_accels = max_parallel.load(std::memory_order_relaxed);
    for (std::size_t ai = 0; ai < kNumAccels; ++ai)
        stats.busy_us[ai] = busy_acc[ai].load(std::memory_order_relaxed);
    return stats;
}

// ---------------------------------------------------------------------------
// CausalMicroBatchScheduler::verify_speculative_tokens
// ---------------------------------------------------------------------------
SpeculativeBatch CausalMicroBatchScheduler::verify_speculative_tokens(
    const std::vector<std::int32_t>& draft_tokens,
    const std::vector<std::int32_t>& target_tokens) const {
    SpeculativeBatch out;
    out.draft_tokens = draft_tokens;
    std::uint32_t prefix = 0;
    const std::size_t lim = std::min(draft_tokens.size(), target_tokens.size());
    while (prefix < lim && draft_tokens[prefix] == target_tokens[prefix]) ++prefix;
    out.verified_prefix_len = prefix;
    out.acceptance_rate = draft_tokens.empty()
                              ? 0.0
                              : static_cast<double>(prefix) / static_cast<double>(draft_tokens.size());
    return out;
}

} // namespace notedream