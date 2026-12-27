// tests/test_notedream.cpp - NoteDream core component host tests.
//
// C++20, standard library only. No external test framework: simple ASSERT-style
// macros with explicit test names; the process exits 0 on pass, 1 on failure.
//
// Covers:
//   1. GGUF v3 in-memory inspector (synthetic buffer + malformed magic)
//   2. Snapdragon 865+ roofline model (prefill vs decode, thermal, JSON, calib)
//   3. Causal micro-batch scheduler DAG (validate / execute / speculation)
//   4. Trace-guided co-optimizer (skewed trace rebalancing)
//   5. NoteDreamEngine end-to-end (host / smoke-test mode)
//   6. HeteroInfer partitioner + fast sync (NPU-2 rule, sync plan, UMA pool)
//
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "notedream/causal_microbatch_scheduler.hpp"
#include "notedream/gguf_inspector.hpp"
#include "notedream/notedream_engine.hpp"
#include "notedream/heteroinfer_partitioner.hpp"
#include "notedream/interp_lab.hpp"
#include "notedream/roofline_model.hpp"
#include "notedream/trace_optimizer.hpp"
#include "notedream/types.hpp"

// ---------------------------------------------------------------------------
// Minimal assertion harness
// ---------------------------------------------------------------------------
namespace {

int g_failures = 0;
int g_checks = 0;
std::string g_current_test;

void report_failure(const char* file, int line, const std::string& what) {
    ++g_failures;
    std::cout << "  [FAIL] " << g_current_test << " @ " << file << ":" << line << "\n"
              << "         " << what << "\n";
}

#define CHECK_TRUE(cond, msg)                                                       \
    do {                                                                            \
        ++g_checks;                                                                 \
        if (!(cond)) report_failure(__FILE__, __LINE__, (msg));                     \
    } while (false)

#define CHECK_EQ_D(a, b, tol, msg)                                                  \
    do {                                                                            \
        ++g_checks;                                                                 \
        const double _a = static_cast<double>(a);                                   \
        const double _b = static_cast<double>(b);                                   \
        if (!(std::fabs(_a - _b) <= (tol)))                                         \
            report_failure(__FILE__, __LINE__,                                      \
                           std::string(msg) + " (got " + std::to_string(_a) +       \
                           ", expected " + std::to_string(_b) + ")");               \
    } while (false)

#define CHECK_EQ_S(a, b, msg)                                                       \
    do {                                                                            \
        ++g_checks;                                                                 \
        const std::string _a(a);                                                     \
        const std::string _b(b);                                                     \
        if (!(_a == _b))                                                             \
            report_failure(__FILE__, __LINE__,                                      \
                           std::string(msg) + " (got \"" + _a +                      \
                           "\", expected \"" + _b + "\")");                          \
    } while (false)

#define CHECK_IN_RANGE(v, lo, hi, msg)                                              \
    do {                                                                            \
        ++g_checks;                                                                 \
        const double _v = static_cast<double>(v);                                   \
        if (!(_v >= (lo) && _v <= (hi)))                                            \
            report_failure(__FILE__, __LINE__,                                      \
                           std::string(msg) + " (got " + std::to_string(_v) +       \
                           ", expected in [" + std::to_string(lo) + ", " +          \
                           std::to_string(hi) + "])");                              \
    } while (false)

// ---------------------------------------------------------------------------
// Synthetic GGUF v3 buffer builder (little-endian, zero dependencies)
// ---------------------------------------------------------------------------
struct GgufBuilder {
    std::vector<std::uint8_t> buf;

    void put_u32(std::uint32_t v) {
        for (int i = 0; i < 4; ++i)
            buf.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
    }
    void put_u64(std::uint64_t v) {
        for (int i = 0; i < 8; ++i)
            buf.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
    }
    void put_str(const std::string& s) {
        put_u64(static_cast<std::uint64_t>(s.size()));
        for (char c : s) buf.push_back(static_cast<std::uint8_t>(c));
    }
    // GGUF metadata KV: key (u64 len + bytes), u32 value type, value payload.
    void put_kv_str(const std::string& key, const std::string& val) {
        put_str(key);
        put_u32(8); // GGUF_TYPE_STRING
        put_str(val);
    }
    void put_kv_u32(const std::string& key, std::uint32_t val) {
        put_str(key);
        put_u32(4); // GGUF_TYPE_UINT32
        put_u32(val);
    }
    void begin(std::uint32_t version, std::uint64_t tensor_count, std::uint64_t kv_count) {
        for (char c : std::string("GGUF")) buf.push_back(static_cast<std::uint8_t>(c));
        put_u32(version);
        put_u64(tensor_count);
        put_u64(kv_count);
    }
};

// Builds the shared synthetic "Note20-Test-3B" GGUF v3 buffer.
std::vector<std::uint8_t> build_synthetic_gguf() {
    GgufBuilder b;
    b.begin(/*version=*/3, /*tensor_count=*/0, /*kv_count=*/8);
    b.put_kv_str("general.architecture", "llama");
    b.put_kv_str("general.name", "Note20-Test-3B");
    b.put_kv_u32("general.file_type", 2);
    b.put_kv_u32("llama.block_count", 28);
    b.put_kv_u32("llama.attention.head_count", 24);
    b.put_kv_u32("llama.attention.head_count_kv", 8);
    b.put_kv_u32("llama.embedding_length", 3072);
    b.put_kv_u32("llama.context_length", 8192);
    return b.buf;
}

// 3B-class model metadata shared by the roofline / scheduler tests.
notedream::ModelMetadata make_3b_metadata() {
    notedream::ModelMetadata md;
    md.name = "Note20-Test-3B";
    md.arch = "llama";
    md.quant_type = "Q4_0"; // GGUF/llama.cpp spec: LLAMA_FTYPE_MOSTLY_Q4_0 == 2.
    md.n_layers = 28;
    md.n_heads = 24;
    md.n_kv_heads = 8;
    md.n_embd = 3072;
    md.context_length = 8192;
    md.file_size_bytes = 3ull * 1024ull * 1024ull * 1024ull;
    md.kv_cache_bytes_per_token = 2ull * 28ull * 8ull * (3072u / 24u) * 2ull;
    md.estimated_ram_bytes = md.file_size_bytes + md.kv_cache_bytes_per_token * 4096ull;
    md.param_count = 3000000000ull;
    return md;
}

// Single-device subset masks (bit0=CPU, bit1=GPU, bit2=NPU).
constexpr std::uint8_t kMaskCpu = 0x1;
constexpr std::uint8_t kMaskGpu = 0x2;
constexpr std::uint8_t kMaskNpu = 0x4;
constexpr std::uint8_t kMaskAll = 0x7;

} // namespace

// ---------------------------------------------------------------------------
// 1. GGUF v3 inspector
// ---------------------------------------------------------------------------
static void test_gguf_v3_inspector() {
    g_current_test = "test_gguf_v3_inspector";
    std::cout << "[RUN ] " << g_current_test << "\n";

    const std::vector<std::uint8_t> bytes = build_synthetic_gguf();
    std::string err;
    auto md = notedream::inspect_gguf_bytes(bytes.data(), bytes.size(), &err);

    CHECK_TRUE(md.has_value(), "inspect_gguf_bytes returned nullopt: " + err);
    if (!md) return;

    CHECK_EQ_S(md->arch, "llama", "general.architecture");
    CHECK_EQ_S(md->name, "Note20-Test-3B", "general.name");
    // GGUF/llama.cpp spec: general.file_type == 2 -> "Q4_0" (1 = F16, 3 = Q4_1).
    CHECK_EQ_S(md->quant_type, "Q4_0", "quant_type from file_type=2");
    CHECK_EQ_D(static_cast<double>(md->n_layers), 28.0, 0.0, "llama.block_count");
    CHECK_EQ_D(static_cast<double>(md->n_heads), 24.0, 0.0, "llama.attention.head_count");
    CHECK_EQ_D(static_cast<double>(md->n_kv_heads), 8.0, 0.0, "llama.attention.head_count_kv");
    CHECK_EQ_D(static_cast<double>(md->n_embd), 3072.0, 0.0, "llama.embedding_length");
    CHECK_EQ_D(static_cast<double>(md->context_length), 8192.0, 0.0, "llama.context_length");
    CHECK_EQ_D(static_cast<double>(md->file_size_bytes), static_cast<double>(bytes.size()), 0.0,
               "file_size_bytes == buffer size");

    // KV cache per token = 2 (K+V) * n_layers * n_kv_heads * head_dim * 2 bytes.
    const std::uint64_t head_dim = 3072u / 24u; // 128
    const std::uint64_t expected_kv = 2ull * 28ull * 8ull * head_dim * 2ull;
    CHECK_EQ_D(static_cast<double>(md->kv_cache_bytes_per_token),
               static_cast<double>(expected_kv), 0.0, "kv_cache_bytes_per_token");
    CHECK_TRUE(md->kv_cache_bytes_per_token > 0, "kv_cache_bytes_per_token must be non-zero");
    CHECK_TRUE(md->estimated_ram_bytes > 0, "estimated_ram_bytes must be non-zero");
    CHECK_TRUE(md->estimated_ram_bytes >= md->kv_cache_bytes_per_token * 4096ull,
               "estimated_ram_bytes must cover a 4096-token baseline KV cache");

    // Malformed magic must be rejected with a diagnostic.
    std::vector<std::uint8_t> bad = bytes;
    bad[0] = 'G'; bad[1] = 'U'; bad[2] = 'G'; bad[3] = 'X';
    std::string err2;
    auto md2 = notedream::inspect_gguf_bytes(bad.data(), bad.size(), &err2);
    CHECK_TRUE(!md2.has_value(), "bad magic must be rejected");
    CHECK_TRUE(err2.find("bad magic") != std::string::npos,
               "bad-magic diagnostic expected, got: " + err2);

    // Truncated buffer must be rejected too.
    std::string err3;
    auto md3 = notedream::inspect_gguf_bytes(bytes.data(), 8, &err3);
    CHECK_TRUE(!md3.has_value(), "truncated buffer must be rejected");

    // Verify Gemma-3 4B Q4_K_M long-context + attention.key_length/value_length RAM estimation:
    // file ~2.32 GiB (2,489,894,464 B), 34 layers, n_embd=2560, n_heads=8, n_kv_heads=4,
    // key_length=256, value_length=256, context_length=131072, file_type=15 (Q4_K_M).
    // Must NOT blow up to ~24 GB by multiplying 131072 * (2560/8)!
    {
        GgufBuilder gb;
        gb.begin(/*version=*/3, /*tensor_count=*/0, /*kv_count=*/10);
        gb.put_kv_str("general.architecture", "gemma3");
        gb.put_kv_str("general.name", "Gemma3 4b It Abliterated");
        gb.put_kv_u32("general.file_type", 15);
        gb.put_kv_u32("gemma3.block_count", 34);
        gb.put_kv_u32("gemma3.embedding_length", 2560);
        gb.put_kv_u32("gemma3.context_length", 131072);
        gb.put_kv_u32("gemma3.attention.head_count", 8);
        gb.put_kv_u32("gemma3.attention.head_count_kv", 4);
        gb.put_kv_u32("gemma3.attention.key_length", 256);
        gb.put_kv_u32("gemma3.attention.value_length", 256);

        std::string gerr;
        auto gmd = notedream::inspect_gguf_bytes(gb.buf.data(), gb.buf.size(), &gerr);
        CHECK_TRUE(gmd.has_value(), "gemma3 inspect_gguf_bytes failed: " + gerr);
        if (gmd) {
            CHECK_EQ_S(gmd->arch, "gemma3", "gemma3 arch");
            CHECK_EQ_S(gmd->quant_type, "Q4_K_M", "gemma3 quant_type");
            const std::uint64_t expected_gemma_kv = 34ull * 4ull * (256ull + 256ull) * 2ull; // 139,264 B/tok
            CHECK_EQ_D(static_cast<double>(gmd->kv_cache_bytes_per_token),
                       static_cast<double>(expected_gemma_kv), 0.0, "gemma3 kv_cache_bytes_per_token");

            gmd->file_size_bytes = 2489894464ull; // ~2.32 GiB actual file size on device
            const std::uint64_t baseline_ram =
                notedream::estimate_model_ram_bytes(*gmd, 4096u, notedream::KvCacheQuant::F16);
            const std::uint64_t q8_ram =
                notedream::estimate_model_ram_bytes(*gmd, 4096u, notedream::KvCacheQuant::Q8_0);
            constexpr std::uint64_t kFiveGiB = 5ull * 1024ull * 1024ull * 1024ull;
            constexpr std::uint64_t kFourGiB = 4ull * 1024ull * 1024ull * 1024ull;
            CHECK_TRUE(baseline_ram > gmd->file_size_bytes && baseline_ram < kFiveGiB,
                       "gemma3 4k F16 RAM estimate must be < 5 GiB");
            CHECK_TRUE(q8_ram > gmd->file_size_bytes && q8_ram < kFourGiB,
                       "gemma3 4k Q8_0 RAM estimate must be < 4 GiB");
        }
    }

    std::cout << "[ ok ] " << g_current_test << "\n";
}

// ---------------------------------------------------------------------------
// 2. Roofline model: prefill vs decode, thermal, JSON, calibration

// ---------------------------------------------------------------------------
// 2. Roofline model: prefill vs decode, thermal, JSON, calibration
// ---------------------------------------------------------------------------
static void test_roofline_model_prefill_vs_decode() {
    g_current_test = "test_roofline_model_prefill_vs_decode";
    std::cout << "[RUN ] " << g_current_test << "\n";

    const notedream::RooflineProfile base =
        notedream::RooflineProfile::snapdragon_865_plus_default();
    notedream::RooflineModel model(base);
    const notedream::ModelMetadata meta = make_3b_metadata();

    notedream::EngineConfig cfg;
    cfg.mode = notedream::ExecutionMode::AUTO_ROOFLINE;
    cfg.gpu_backend = notedream::GpuBackendType::VULKAN;
    cfg.npu_backend = notedream::NpuBackendType::QNN_V66;
    cfg.n_gpu_layers = 28;
    cfg.npu_prefill_ratio = 0.5f;
    cfg.speculative_decoding = true;
    cfg.context_size = meta.context_length;

    const notedream::ExecutionPlan plan =
        model.recommend_execution_plan(meta, /*prompt_len=*/512, meta.context_length,
                                       notedream::ThermalLevel::NONE, cfg);

    // --- Prefill: normalized ratios, multi-accelerator, micro-batch bounds ---
    const double sum = static_cast<double>(plan.prefill_cpu_ratio) +
                       static_cast<double>(plan.prefill_gpu_ratio) +
                       static_cast<double>(plan.prefill_npu_ratio);
    CHECK_EQ_D(sum, 1.0, 1e-3, "prefill ratios must sum to ~1.0");
    int active = 0;
    if (plan.prefill_cpu_ratio > 0.01f) ++active;
    if (plan.prefill_gpu_ratio > 0.01f) ++active;
    if (plan.prefill_npu_ratio > 0.01f) ++active;
    CHECK_TRUE(active >= 2,
               std::string("AUTO_ROOFLINE prefill must use >= 2 accelerators, got ") +
                   std::to_string(active));
    CHECK_IN_RANGE(static_cast<double>(plan.micro_batch_size), 32.0, 256.0,
                   "micro_batch_size must be within [32, 256]");

    // --- Decode: single highest effective-BW accelerator, no bus contention ---
    // CUSTOM_CPU_GPU_NPU with both backends available pins the active subset to
    // the full mask, so pick_decode's argmax is directly reproducible here.
    notedream::EngineConfig custom = cfg;
    custom.mode = notedream::ExecutionMode::CUSTOM_CPU_GPU_NPU;
    const notedream::ExecutionPlan cplan =
        model.recommend_execution_plan(meta, 512, meta.context_length,
                                       notedream::ThermalLevel::NONE, custom);

    notedream::AcceleratorType best_accel = notedream::AcceleratorType::CPU;
    double best_bw = -1.0;
    const std::uint8_t bits[3] = {kMaskCpu, kMaskGpu, kMaskNpu};
    for (int i = 0; i < 3; ++i) {
        const auto* caps = (i == 0) ? &base.cpu : (i == 1) ? &base.gpu : &base.npu;
        if (!caps->available) continue;
        const double bw = model.effective_bandwidth_gb_s(bits[i]);
        if (bw > best_bw) {
            best_bw = bw;
            best_accel = static_cast<notedream::AcceleratorType>(i);
        }
    }
    CHECK_TRUE(cplan.decode_accelerator == best_accel,
               std::string("decode_accelerator mismatch: expected ") +
                   std::to_string(static_cast<int>(best_accel)) + " got " +
                   std::to_string(static_cast<int>(cplan.decode_accelerator)));
    CHECK_TRUE(best_bw > 0.0, "decode effective bandwidth must be positive");
    // 1-token decode must not contend: a single-device subset beats the full mask.
    CHECK_TRUE(model.effective_bandwidth_gb_s(bits[static_cast<int>(cplan.decode_accelerator)]) >
                   model.effective_bandwidth_gb_s(kMaskAll),
               "decode accelerator must run on an uncontended single-device subset");

    // Deterministic mode policies.
    notedream::EngineConfig cpu_only = cfg;
    cpu_only.mode = notedream::ExecutionMode::CPU_ONLY;
    CHECK_TRUE(model.recommend_execution_plan(meta, 512, meta.context_length,
                                              notedream::ThermalLevel::NONE, cpu_only)
                   .decode_accelerator == notedream::AcceleratorType::CPU,
               "CPU_ONLY decode must stay on CPU");

    // --- Speculative verification flag --------------------------------------
    CHECK_TRUE(plan.use_speculative_verify, "speculative decoding must enable verify");
    notedream::EngineConfig nospec = cfg;
    nospec.speculative_decoding = false;
    CHECK_TRUE(!model.recommend_execution_plan(meta, 512, meta.context_length,
                                               notedream::ThermalLevel::NONE, nospec)
                    .use_speculative_verify,
               "speculative verify must be off when disabled in config");

    // --- Thermal derating (SEVERE strictly below NONE) ------------------------
    notedream::RooflineModel cold(base);
    cold.update_thermal(notedream::ThermalLevel::NONE);
    notedream::RooflineModel hot(base);
    hot.update_thermal(notedream::ThermalLevel::SEVERE);

    const double bw_cold = cold.effective_bandwidth_gb_s(kMaskAll);
    const double bw_hot = hot.effective_bandwidth_gb_s(kMaskAll);
    const double gops_cold =
        cold.effective_compute_gops(notedream::AcceleratorType::GPU, kMaskAll);
    const double gops_hot =
        hot.effective_compute_gops(notedream::AcceleratorType::GPU, kMaskAll);
    CHECK_TRUE(bw_cold > 0.0, "cold bandwidth must be positive");
    CHECK_TRUE(bw_hot < bw_cold, "SEVERE thermal must reduce effective bandwidth");
    CHECK_TRUE(gops_cold > 0.0, "cold GPU gops must be positive");
    CHECK_TRUE(gops_hot < gops_cold, "SEVERE thermal must reduce effective compute");

    // --- JSON round-trip ------------------------------------------------------
    const std::string json = model.to_json();
    CHECK_TRUE(!json.empty(), "to_json must produce output");
    auto restored = notedream::RooflineModel::from_json(json);
    CHECK_TRUE(restored.has_value(), "from_json must parse to_json output");
    if (restored) {
        CHECK_EQ_D(restored->cpu.peak_gops, base.cpu.peak_gops, 1e-9, "cpu.peak_gops round-trip");
        CHECK_EQ_D(restored->gpu.peak_gops, base.gpu.peak_gops, 1e-9, "gpu.peak_gops round-trip");
        CHECK_EQ_D(restored->npu.peak_gops, base.npu.peak_gops, 1e-9, "npu.peak_gops round-trip");
        CHECK_EQ_D(restored->cpu.mem_bw_gb_s, base.cpu.mem_bw_gb_s, 1e-9, "cpu.mem_bw_gb_s");
        CHECK_EQ_D(restored->gpu.dispatch_overhead_us, base.gpu.dispatch_overhead_us, 1e-9,
                   "gpu.dispatch_overhead_us");
        CHECK_EQ_D(restored->npu.dispatch_overhead_us, base.npu.dispatch_overhead_us, 1e-9,
                   "npu.dispatch_overhead_us");
        CHECK_TRUE(restored->cpu.available && restored->gpu.available && restored->npu.available,
                   "availability flags must round-trip");
        CHECK_EQ_D(restored->subset_contention[7].alpha_mem,
                   base.subset_contention[7].alpha_mem, 1e-9, "subset_contention[7].alpha_mem");
        CHECK_EQ_D(restored->subset_contention[3].alpha_compute,
                   base.subset_contention[3].alpha_compute, 1e-9,
                   "subset_contention[3].alpha_compute");
        CHECK_EQ_D(restored->thermal_scale, base.thermal_scale, 1e-9, "thermal_scale round-trip");
    }

    // --- Host calibration benchmark ------------------------------------------
    notedream::RooflineModel cal(base);
    const notedream::RooflineProfile calibrated = cal.run_host_calibration_benchmark();
    CHECK_TRUE(calibrated.cpu.peak_gops > 0.0, "calibration must yield positive CPU GOPS");
    CHECK_TRUE(calibrated.cpu.mem_bw_gb_s > 0.0, "calibration must yield positive bandwidth");
    CHECK_TRUE(calibrated.cpu.available, "CPU must stay available after calibration");

    std::cout << "[ ok ] " << g_current_test << "\n";
}

// ---------------------------------------------------------------------------
// 2. Roofline model: prefill vs decode, thermal, JSON, calibration

// ---------------------------------------------------------------------------
// 3. Causal micro-batch scheduler DAG
// ---------------------------------------------------------------------------
static void test_causal_microbatch_scheduler_dag() {
    g_current_test = "test_causal_microbatch_scheduler_dag";
    std::cout << "[RUN ] " << g_current_test << "\n";

    const notedream::RooflineProfile base =
        notedream::RooflineProfile::snapdragon_865_plus_default();
    notedream::RooflineModel model(base);
    const notedream::ModelMetadata meta = make_3b_metadata();

    notedream::EngineConfig cfg;
    cfg.mode = notedream::ExecutionMode::AUTO_ROOFLINE;
    cfg.gpu_backend = notedream::GpuBackendType::VULKAN;
    cfg.npu_backend = notedream::NpuBackendType::QNN_V66;
    notedream::ExecutionPlan plan =
        model.recommend_execution_plan(meta, 256, meta.context_length,
                                       notedream::ThermalLevel::NONE, cfg);
    // Force a deterministic micro-batch size inside the supported window.
    plan.micro_batch_size = 64;

    notedream::CausalMicroBatchScheduler sched;
    const notedream::ScheduleDag dag = sched.build_prefill_dag(256, 4, plan);

    CHECK_EQ_D(static_cast<double>(dag.num_layers), 4.0, 0.0, "dag.num_layers");
    CHECK_EQ_D(static_cast<double>(dag.num_micro_batches), 4.0, 0.0,
               "256 tokens / 64 => 4 micro-batches");
    CHECK_EQ_D(static_cast<double>(dag.tasks.size()), 4.0 * 4.0 * 3.0, 0.0,
               "dag task count == layers * micro_batches * 3 stages");

    std::string dag_err;
    const bool valid = dag.validate_causal_dependencies(&dag_err);
    CHECK_TRUE(valid, std::string("validate_causal_dependencies failed: ") + dag_err);

    // --- Execute with an ordering-recording callback --------------------------
    std::mutex mu;
    std::unordered_map<std::uint32_t, std::uint64_t> start_t;
    std::unordered_map<std::uint32_t, std::uint64_t> end_t;
    std::atomic<std::uint64_t> tick{0};
    std::atomic<std::uint32_t> executed{0};

    auto executor = [&](const notedream::MicroBatchTask& t) {
        const std::uint64_t s = tick.fetch_add(1, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu);
            start_t[t.task_id] = s;
        }
        // Long enough that the per-accelerator worker queues genuinely overlap.
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const std::uint64_t e = tick.fetch_add(1, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu);
            end_t[t.task_id] = e;
        }
        executed.fetch_add(1, std::memory_order_relaxed);
    };

    const auto stats = sched.execute_dag(dag, executor);

    CHECK_EQ_D(static_cast<double>(executed.load()), static_cast<double>(dag.tasks.size()), 0.0,
               "every task must execute exactly once");
    CHECK_EQ_D(static_cast<double>(start_t.size()), static_cast<double>(dag.tasks.size()), 0.0,
               "every task must record a start time");
    CHECK_EQ_D(static_cast<double>(end_t.size()), static_cast<double>(dag.tasks.size()), 0.0,
               "every task must record a finish time");

    // Dependency ordering: every dependency finishes before its dependent starts.
    bool order_ok = true;
    for (const auto& t : dag.tasks) {
        const auto sit = start_t.find(t.task_id);
        if (sit == start_t.end()) { order_ok = false; break; }
        for (std::uint32_t dep : t.depends_on) {
            const auto dit = end_t.find(dep);
            if (dit == end_t.end()) { order_ok = false; break; }
            if (!(dit->second < sit->second)) { order_ok = false; break; }
        }
        if (!order_ok) break;
    }
    CHECK_TRUE(order_ok, "every dependency must finish before its dependent starts");

    CHECK_TRUE(stats.max_parallel_accels >= 2,
               std::string("max_parallel_accels must be >= 2, got ") +
                   std::to_string(stats.max_parallel_accels));
    CHECK_TRUE(stats.total_us > 0, "dag execution must consume wall-clock time");

    // --- Speculative token verification ---------------------------------------
    const std::vector<std::int32_t> draft{10, 20, 30, 40};
    const std::vector<std::int32_t> target{10, 20, 55, 66};
    const auto sb = sched.verify_speculative_tokens(draft, target);
    CHECK_EQ_D(static_cast<double>(sb.verified_prefix_len), 2.0, 0.0, "exact prefix length");
    CHECK_EQ_D(sb.acceptance_rate, 0.5, 1e-9, "acceptance rate");

    const auto sb_full = sched.verify_speculative_tokens(draft, draft);
    CHECK_EQ_D(sb_full.verified_prefix_len, 4.0, 0.0, "full acceptance");
    CHECK_EQ_D(sb_full.acceptance_rate, 1.0, 1e-9, "full acceptance rate");

    const auto sb_none = sched.verify_speculative_tokens({7, 8}, {1, 2});
    CHECK_EQ_D(sb_none.verified_prefix_len, 0.0, 0.0, "zero acceptance");

    const auto sb_empty = sched.verify_speculative_tokens({}, {1, 2});
    CHECK_EQ_D(sb_empty.verified_prefix_len, 0.0, 0.0, "empty draft");
    CHECK_EQ_D(sb_empty.acceptance_rate, 0.0, 1e-9, "empty draft acceptance rate");

    std::cout << "[ ok ] " << g_current_test << "\n";
}

// ---------------------------------------------------------------------------
// 2. Roofline model: prefill vs decode, thermal, JSON, calibration

// ---------------------------------------------------------------------------
// 4. Trace-guided co-optimizer
// ---------------------------------------------------------------------------
static void test_trace_guided_co_optimizer() {
    g_current_test = "test_trace_guided_co_optimizer";
    std::cout << "[RUN ] " << g_current_test << "\n";

    notedream::TraceGuidedCoOptimizer opt;

    // Skewed trace: GPU heavily overloaded, CPU/NPU nearly idle.
    std::uint64_t t = 1000;
    for (int i = 0; i < 40; ++i) {
        notedream::TraceEvent gpu;
        gpu.task_id = static_cast<std::uint32_t>(i);
        gpu.accel = notedream::AcceleratorType::GPU;
        gpu.stage = notedream::MicroBatchStage::CAUSAL_ATTN;
        gpu.enqueue_us = t;
        gpu.start_us = t + 500;
        gpu.end_us = t + 500 + 9000; // long GPU execution
        opt.record_event(gpu);
        t += 10000;

        notedream::TraceEvent cpu;
        cpu.task_id = static_cast<std::uint32_t>(100 + i);
        cpu.accel = notedream::AcceleratorType::CPU;
        cpu.stage = notedream::MicroBatchStage::G1_PRE_ATTN;
        cpu.enqueue_us = t;
        cpu.start_us = t;
        cpu.end_us = t + 200; // short CPU execution
        opt.record_event(cpu);
        t += 1000;

        notedream::TraceEvent npu;
        npu.task_id = static_cast<std::uint32_t>(200 + i);
        npu.accel = notedream::AcceleratorType::NPU;
        npu.stage = notedream::MicroBatchStage::G2_POST_ATTN;
        npu.enqueue_us = t;
        npu.start_us = t;
        npu.end_us = t + 150; // short NPU execution
        opt.record_event(npu);
        t += 1000;
    }

    const notedream::TraceSummary summary = opt.analyze_and_drain();
    CHECK_EQ_D(static_cast<double>(summary.event_count), 120.0, 0.0, "all events drained");
    CHECK_TRUE(summary.total_exec_us[1] > summary.total_exec_us[0],
               "GPU must be the dominant executor over CPU");
    CHECK_TRUE(summary.total_exec_us[1] > summary.total_exec_us[2],
               "GPU must outrun the NPU");
    CHECK_TRUE(summary.critical_path_skew > notedream::TraceGuidedCoOptimizer::kSkewThreshold,
               "skewed trace must exceed the skew threshold");

    // Ring buffer must be empty after a drain.
    const notedream::TraceSummary again = opt.analyze_and_drain();
    CHECK_EQ_D(static_cast<double>(again.event_count), 0.0, 0.0, "ring buffer drained");

    notedream::ExecutionPlan plan;
    plan.prefill_cpu_ratio = 0.20f;
    plan.prefill_gpu_ratio = 0.60f;
    plan.prefill_npu_ratio = 0.20f;
    plan.micro_batch_size = 64;
    plan.contention_factor = 1.0f;

    const notedream::ExecutionPlan out =
        opt.co_optimize_plan(plan, summary, /*npu_available=*/true, /*gpu_available=*/true);

    CHECK_TRUE(static_cast<double>(out.prefill_gpu_ratio) <
                   static_cast<double>(plan.prefill_gpu_ratio),
               "GPU prefill ratio must decrease under a GPU bottleneck");
    const double sum = static_cast<double>(out.prefill_cpu_ratio) +
                       static_cast<double>(out.prefill_gpu_ratio) +
                       static_cast<double>(out.prefill_npu_ratio);
    CHECK_EQ_D(sum, 1.0, 1e-3, "co-optimized ratios must stay normalized to ~1.0");
    CHECK_IN_RANGE(static_cast<double>(out.micro_batch_size), 32.0, 256.0,
                   "micro_batch_size must stay within [32, 256]");
    CHECK_TRUE(out.contention_factor >= 1.0f, "contention factor must be >= 1.0");

    std::cout << "[ ok ] " << g_current_test << "\n";
}

// ---------------------------------------------------------------------------
// 2. Roofline model: prefill vs decode, thermal, JSON, calibration

// ---------------------------------------------------------------------------
// 5. Engine end-to-end (host / smoke-test mode)
// ---------------------------------------------------------------------------
static void test_engine_end_to_end_host_mode() {
    g_current_test = "test_engine_end_to_end_host_mode";
    std::cout << "[RUN ] " << g_current_test << "\n";

    const std::filesystem::path dir = std::filesystem::temp_directory_path();
    const std::filesystem::path model_path = dir / "notedream_test_note20_3b.gguf";

    const std::vector<std::uint8_t> bytes = build_synthetic_gguf();
    {
        std::ofstream out(model_path, std::ios::binary);
        out << std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        out.close();
    }
    CHECK_TRUE(std::filesystem::exists(model_path), "synthetic GGUF written to temp dir");

    notedream::NoteDreamEngine engine;

    notedream::EngineConfig cfg;
    cfg.mode = notedream::ExecutionMode::AUTO_ROOFLINE;
    cfg.gpu_backend = notedream::GpuBackendType::VULKAN;
    cfg.npu_backend = notedream::NpuBackendType::QNN_V66;
    cfg.context_size = 8192;
    cfg.ram_ceiling_bytes = 0; // unlimited
    cfg.speculative_decoding = true;

    std::string err;
    const bool loaded = engine.load_model(model_path.string(), cfg, &err);
    CHECK_TRUE(loaded, std::string("load_model failed: ") + err);
    CHECK_TRUE(engine.is_model_loaded(), "engine must report model loaded");
    CHECK_EQ_D(static_cast<double>(engine.active_model().n_layers), 28.0, 0.0,
               "loaded model n_layers");
    CHECK_EQ_S(engine.active_model().name, "Note20-Test-3B", "loaded model name");

    // --- Generation with streamed token callback ------------------------------
    notedream::GenerationParams gp;
    gp.prompt = "The Snapdragon 865+ Note 20 Ultra runs ";
    gp.max_tokens = 8;
    gp.seed = 1234;

    std::vector<std::string> tokens;
    std::atomic<int> final_calls{0};
    const bool gen_ok = engine.generate(
        gp,
        [&](const std::string& piece, bool is_final) {
            if (is_final) {
                final_calls.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
            tokens.push_back(piece);
            return true;
        },
        &err);
    CHECK_TRUE(gen_ok, std::string("generate failed: ") + err);
    CHECK_TRUE(!tokens.empty(), "generate must stream at least one token");
    CHECK_TRUE(tokens.size() <= static_cast<std::size_t>(gp.max_tokens),
               "generated tokens must respect max_tokens");
    CHECK_TRUE(final_calls.load() == 1, "exactly one is_final callback expected");

    // --- Mid-generation abort via cancel_active_generation() -------------------
    notedream::GenerationParams abort_gp;
    abort_gp.prompt = "Abort this generation immediately on token 2 ";
    abort_gp.max_tokens = 32;
    abort_gp.seed = 4321;
    std::vector<std::string> abort_tokens;
    std::atomic<int> abort_final_calls{0};
    const bool abort_ok = engine.generate(
        abort_gp,
        [&](const std::string& piece, bool is_final) {
            if (is_final) {
                abort_final_calls.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
            abort_tokens.push_back(piece);
            if (abort_tokens.size() >= 2) {
                engine.cancel_active_generation();
            }
            return true;
        },
        &err);
    CHECK_TRUE(abort_ok, std::string("aborted generate failed: ") + err);
    CHECK_EQ_D(static_cast<double>(abort_tokens.size()), 2.0, 0.0,
               "cancel_active_generation must halt decode on the next token");
    CHECK_EQ_D(static_cast<double>(abort_final_calls.load()), 0.0, 0.0,
               "aborted generation must not emit is_final=true marker");

    // --- Telemetry snapshot ----------------------------------------------------
    const notedream::TelemetrySnapshot tel = engine.get_telemetry();
    CHECK_TRUE(tel.prefill_tok_s > 0.0f, "telemetry prefill_tok_s must be positive");
    CHECK_TRUE(tel.decode_tok_s > 0.0f, "telemetry decode_tok_s must be positive");
    CHECK_TRUE(tel.ram_used_bytes > 0, "telemetry ram_used_bytes must be positive");
    CHECK_TRUE(tel.thermal_level == notedream::ThermalLevel::NONE,
               "telemetry thermal level must be NONE by default");
    CHECK_IN_RANGE(static_cast<double>(tel.active_micro_batch_size), 1.0, 256.0,
                   "telemetry active_micro_batch_size in range");

    // --- Embeddings ------------------------------------------------------------
    std::string eerr;
    const std::vector<float> emb = engine.compute_embeddings("notedream embeddings", &eerr);
    CHECK_TRUE(!emb.empty(), std::string("compute_embeddings returned empty: ") + eerr);
    double sq = 0.0;
    for (float f : emb) sq += static_cast<double>(f) * static_cast<double>(f);
    CHECK_EQ_D(std::sqrt(sq), 1.0, 1e-3, "embedding must be L2-normalized");

    // --- Steering vector isolation across same-model reload, model switch, and unload ---
    const std::filesystem::path model_path_b = dir / "notedream_test_note20_3b_b.gguf";
    const std::filesystem::path vec_path = dir / "notedream_test_vec.json";
    {
        std::ofstream out_b(model_path_b, std::ios::binary);
        out_b << std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }
    {
        std::ofstream vout(vec_path);
        vout << R"({"name":"test_vec","n_layers":2,"n_embd":4,"directions":{"0":[1,0,0,0],"1":[0,1,0,0]}})";
    }
    std::string vec_id, verr;
    CHECK_TRUE(engine.load_steering_vector(vec_path.string(), 1.0f, 0, 1, false, true, &vec_id, &verr),
               std::string("load_steering_vector failed: ") + verr);
    CHECK_EQ_D(static_cast<double>(engine.list_steering_vectors().size()), 1.0, 0.0,
               "one steering vector loaded on Model A");
    // Same-model reload preserves steering vectors.
    CHECK_TRUE(engine.load_model(model_path.string(), cfg, &err), "same-model reload succeeded");
    CHECK_EQ_D(static_cast<double>(engine.list_steering_vectors().size()), 1.0, 0.0,
               "same-model reload preserves steering vectors");
    // Switching to a different model path clears steering vectors.
    CHECK_TRUE(engine.load_model(model_path_b.string(), cfg, &err), "different-model switch succeeded");
    CHECK_EQ_D(static_cast<double>(engine.list_steering_vectors().size()), 0.0, 0.0,
               "model switch clears steering vectors");
    // Loading a steering vector then unloading clears steering vectors.
    CHECK_TRUE(engine.load_steering_vector(vec_path.string(), 1.0f, 0, 1, false, true, &vec_id, &verr),
               "load_steering_vector on Model B succeeded");
    CHECK_EQ_D(static_cast<double>(engine.list_steering_vectors().size()), 1.0, 0.0,
               "steering vector loaded on Model B");

    // --- RAM ceiling rejection ---------------------------------------------------
    notedream::EngineConfig tight = cfg;
    tight.ram_ceiling_bytes = 1024; // absurdly small
    std::string cerr;
    const bool tight_loaded = engine.load_model(model_path.string(), tight, &cerr);
    CHECK_TRUE(!tight_loaded, "tiny ram_ceiling_bytes must reject the load");
    CHECK_TRUE(cerr.find("ram_ceiling_bytes") != std::string::npos,
               "rejection diagnostic must mention ram_ceiling_bytes, got: " + cerr);

    // --- Clean unload -------------------------------------------------------------
    engine.unload_model();
    CHECK_TRUE(!engine.is_model_loaded(), "engine must report model unloaded");
    CHECK_EQ_D(static_cast<double>(engine.list_steering_vectors().size()), 0.0, 0.0,
               "unload_model must clear steering vectors");

    std::error_code ec;
    std::filesystem::remove(model_path, ec);
    std::filesystem::remove(model_path_b, ec);
    std::filesystem::remove(vec_path, ec);

    std::cout << "[ ok ] " << g_current_test << "\n";
}

// ---------------------------------------------------------------------------
// 2. Roofline model: prefill vs decode, thermal, JSON, calibration

// ---------------------------------------------------------------------------
// 6. HeteroInfer partitioner + fast sync
// ---------------------------------------------------------------------------
static void test_heteroinfer_partitioner_and_fast_sync() {
    g_current_test = "test_heteroinfer_partitioner_and_fast_sync";
    std::cout << "[RUN ] " << g_current_test << "\n";

    // --- NPU-2 order-sensitive matmul rule -------------------------------------
    CHECK_TRUE(notedream::should_transpose_matmul_for_npu(
                   notedream::MatmulShape{4096u, 4096u, 14336u}),
               "k > m must transpose the matmul for the NPU");
    CHECK_TRUE(!notedream::should_transpose_matmul_for_npu(
                   notedream::MatmulShape{14336u, 4096u, 4096u}),
               "k <= m must leave the matmul untransposed");

    // --- Fast-sync plan ---------------------------------------------------------
    const notedream::SolverConfig cfg;
    const notedream::FastSyncPlan prefill_plan =
        notedream::HeteroInferSolver::plan_fast_sync(notedream::InferencePhase::PREFILL,
                                                        1000.0, cfg);
    CHECK_TRUE(prefill_plan.npu_dominant, "prefill must be flagged NPU-dominant");
    CHECK_EQ_D(prefill_plan.sleep_us, 875.0, 1e-9, "sleep_us = 1000 - 100 - 25");
    CHECK_EQ_D(prefill_plan.poll_budget_us, 125.0, 1e-9, "poll_budget_us = 1000 - 875");
    CHECK_TRUE(prefill_plan.control_core_mask == 0x0Fu,
               "control_core_mask must be the SM8250-AB Silver-core mask 0x0F");

    const notedream::FastSyncPlan decode_plan =
        notedream::HeteroInferSolver::plan_fast_sync(notedream::InferencePhase::DECODE,
                                                        80.0, cfg);
    CHECK_TRUE(!decode_plan.npu_dominant, "decode must not be flagged NPU-dominant");
    CHECK_EQ_D(decode_plan.sleep_us, 0.0, 1e-9, "sub-granularity kernel must not sleep");
    CHECK_EQ_D(decode_plan.poll_budget_us, 80.0, 1e-9, "poll budget must cover the kernel");

    // --- UMA buffer pool layout ---------------------------------------------------
    const notedream::UmaBufferPoolPlan pool =
        notedream::HeteroInferSolver::plan_uma_buffer_pool(1000, 4);
    CHECK_EQ_D(static_cast<double>(pool.flag_offset_bytes), 1024.0, 0.0,
               "flag_offset_bytes = align_up(1000, 64)");
    CHECK_EQ_D(static_cast<double>(pool.bytes_per_slot), 4096.0, 0.0,
               "bytes_per_slot = align_up(1088, 4096)");
    CHECK_EQ_D(static_cast<double>(pool.total_bytes), 16384.0, 0.0,
               "total_bytes = 4096 * 4 slots");

    // --- Solver on a dynamic (non-standard) prefill length ------------------------
    const notedream::RooflineProfile profile =
        notedream::RooflineProfile::snapdragon_865_plus_default();
    notedream::OperatorShape op;
    op.weight_rows = 4096;
    op.weight_cols = 4096;
    op.seq_len = 300;
    op.phase = notedream::InferencePhase::PREFILL;

    const notedream::PartitionDecision d =
        notedream::HeteroInferSolver::solve(op, cfg, profile);
    CHECK_TRUE(std::isfinite(d.estimated_total_us), "estimated_total_us must be finite");
    const double best_single = std::min(d.estimated_gpu_only_us, d.estimated_npu_only_us);
    CHECK_TRUE(d.estimated_total_us <= best_single + 1e-6,
               "partitioned latency must not exceed the best single-accelerator latency");
    CHECK_EQ_D(static_cast<double>(d.gpu_ratio) + static_cast<double>(d.npu_ratio), 1.0, 1e-3,
               "gpu_ratio + npu_ratio must sum to ~1.0");

    // --- Fast sync beats the 400 us fence baseline on decode ----------------------
    notedream::OperatorShape dec_op;
    dec_op.weight_rows = 4096;
    dec_op.weight_cols = 4096;
    dec_op.seq_len = 1;
    dec_op.phase = notedream::InferencePhase::DECODE;

    notedream::SolverConfig fast = cfg;
    fast.fast_sync_enabled = true;
    notedream::SolverConfig fence = cfg;
    fence.fast_sync_enabled = false;

    const notedream::PartitionDecision fast_d =
        notedream::HeteroInferSolver::solve(dec_op, fast, profile);
    const notedream::PartitionDecision fence_d =
        notedream::HeteroInferSolver::solve(dec_op, fence, profile);
    CHECK_TRUE(profile.gpu.available && profile.npu.available,
               "test requires both GPU and NPU available");
    CHECK_TRUE(fast_d.estimated_total_us <= fence_d.estimated_total_us,
               "fast sync must not be slower than the fence baseline");

    // --- No NPU forces GPU_ONLY -----------------------------------------------------
    notedream::RooflineProfile no_npu = profile;
    no_npu.npu.available = false;
    const notedream::PartitionDecision g =
        notedream::HeteroInferSolver::solve(op, cfg, no_npu);
    CHECK_TRUE(g.strategy == notedream::PartitionStrategy::GPU_ONLY,
               "with the NPU unavailable the solver must fall back to GPU_ONLY");
    CHECK_EQ_D(static_cast<double>(g.gpu_ratio), 1.0, 1e-9, "gpu_ratio must be 1.0");
    CHECK_EQ_D(static_cast<double>(g.npu_ratio), 0.0, 1e-9, "npu_ratio must be 0.0");

    std::cout << "[ ok ] " << g_current_test << "\n";
}

// ---------------------------------------------------------------------------
// 2. Roofline model: prefill vs decode, thermal, JSON, calibration

// ---------------------------------------------------------------------------
// 7. InterpLab math, statistics, PCA, random controls, and geometry
// ---------------------------------------------------------------------------
static void test_interp_lab_math_and_stats() {
    g_current_test = "test_interp_lab_math_and_stats";
    std::cout << "[RUN ] " << g_current_test << "\n";

    // --- Jacobi symmetric eigensolver -----------------------------------------
    {
        // Symmetric 3x3 matrix:
        // [ 4  1  0 ]
        // [ 1  3  1 ]
        // [ 0  1  2 ]
        const std::vector<double> A = {
            4.0, 1.0, 0.0,
            1.0, 3.0, 1.0,
            0.0, 1.0, 2.0,
        };
        std::vector<double> evals, evecs;
        CHECK_TRUE(notedream::jacobi_symmetric_eigen(A, 3, evals, evecs),
                   "jacobi_symmetric_eigen must succeed");
        CHECK_TRUE(evals[0] >= evals[1] && evals[1] >= evals[2],
                   "eigenvalues must be sorted descending");
        // Trace = 4 + 3 + 2 = 9.0
        CHECK_EQ_D(evals[0] + evals[1] + evals[2], 9.0, 1e-9, "eigenvalue trace");
        // Verify A * v_i == eval_i * v_i and orthonormality
        for (int i = 0; i < 3; ++i) {
            for (int r = 0; r < 3; ++r) {
                double av = 0.0;
                for (int c = 0; c < 3; ++c) av += A[r * 3 + c] * evecs[i * 3 + c];
                CHECK_EQ_D(av, evals[i] * evecs[i * 3 + r], 1e-9, "A*v == lambda*v");
            }
            for (int j = 0; j < 3; ++j) {
                double dot = 0.0;
                for (int c = 0; c < 3; ++c) dot += evecs[i * 3 + c] * evecs[j * 3 + c];
                CHECK_EQ_D(dot, (i == j) ? 1.0 : 0.0, 1e-9, "eigenvector orthonormality");
            }
        }
    }

    // --- Neutral PCA basis + project_out_basis --------------------------------
    {
        // Neutral vectors span primarily e0 and e1 (with mean offset along e2).
        std::vector<std::vector<float>> neutral = {
            { 2.0f,  0.0f, 5.0f, 0.0f},
            {-2.0f,  0.0f, 5.0f, 0.0f},
            { 0.0f,  1.0f, 5.0f, 0.0f},
            { 0.0f, -1.0f, 5.0f, 0.0f},
        };
        std::vector<std::vector<float>> basis;
        float evr = 0.0f;
        CHECK_TRUE(notedream::compute_neutral_pca_basis(neutral, 2, basis, evr),
                   "compute_neutral_pca_basis must succeed");
        CHECK_EQ_D(static_cast<double>(basis.size()), 2.0, 0.0, "basis rank == 2");
        CHECK_EQ_D(static_cast<double>(evr), 1.0, 1e-5, "top-2 PCs explain 100% variance");

        // Orthonormality of basis
        for (std::size_t i = 0; i < basis.size(); ++i) {
            for (std::size_t j = 0; j < basis.size(); ++j) {
                double dot = 0.0;
                for (int d = 0; d < 4; ++d) dot += basis[i][d] * basis[j][d];
                CHECK_EQ_D(dot, (i == j) ? 1.0 : 0.0, 1e-5, "PCA basis orthonormal");
            }
        }

        // Vector with components in e0, e1, and e3 -> projection keeps only e3
        const std::vector<float> v = {3.0f, -4.0f, 0.0f, 2.5f};
        const std::vector<float> clean = notedream::project_out_basis(v, basis);
        CHECK_EQ_D(clean[0], 0.0, 1e-5, "e0 projected out");
        CHECK_EQ_D(clean[1], 0.0, 1e-5, "e1 projected out");
        CHECK_EQ_D(clean[2], 0.0, 1e-5, "e2 remains zero");
        CHECK_EQ_D(clean[3], 2.5, 1e-5, "orthogonal component preserved");
    }

    // --- QR-orthonormalized random controls -----------------------------------
    {
        const std::vector<float> avoid = {1.0f, 2.0f, -1.0f, 0.5f, 0.0f, 3.0f, -2.0f, 1.0f};
        const auto ctrls = notedream::generate_ortho_random_controls(4, 8, avoid, 42);
        CHECK_EQ_D(static_cast<double>(ctrls.size()), 4.0, 0.0, "4 random controls generated");
        double avoid_norm = 0.0;
        for (float x : avoid) avoid_norm += x * x;
        avoid_norm = std::sqrt(avoid_norm);
        for (std::size_t i = 0; i < ctrls.size(); ++i) {
            double dot_av = 0.0;
            for (int d = 0; d < 8; ++d) dot_av += ctrls[i][d] * (avoid[d] / avoid_norm);
            CHECK_EQ_D(dot_av, 0.0, 1e-5, "control orthogonal to avoid_dir");
            for (std::size_t j = 0; j < ctrls.size(); ++j) {
                double dot = 0.0;
                for (int d = 0; d < 8; ++d) dot += ctrls[i][d] * ctrls[j][d];
                CHECK_EQ_D(dot, (i == j) ? 1.0 : 0.0, 1e-5, "controls mutually orthonormal");
            }
        }
    }

    // --- AUROC (including ties) & Cohen's d -----------------------------------
    {
        CHECK_EQ_D(notedream::compute_auroc({3.0f, 4.0f}, {1.0f, 2.0f}), 1.0, 1e-6, "perfect separation AUROC");
        CHECK_EQ_D(notedream::compute_auroc({1.0f, 2.0f}, {3.0f, 4.0f}), 0.0, 1e-6, "inverted AUROC");
        // Tie case: pos=[1, 2], neg=[2, 3] -> (1<2:0, 1<3:0, 2==2:0.5, 2<3:0) => 0.5/4 = 0.125
        CHECK_EQ_D(notedream::compute_auroc({1.0f, 2.0f}, {2.0f, 3.0f}), 0.125, 1e-6, "tie-aware AUROC");

        const float cd = notedream::compute_cohens_d({4.0f, 6.0f}, {0.0f, 2.0f});
        // means 5 and 1, variances 2 and 2 => sp = sqrt(2), d = 4 / sqrt(2) = 2*sqrt(2)
        CHECK_EQ_D(cd, 4.0 / std::sqrt(2.0), 1e-5, "Cohen's d pooled SD");
    }

    // --- OLS regression -------------------------------------------------------
    {
        const std::vector<float> xs = {-1.0f, -0.5f, 0.0f, 0.5f, 1.0f};
        const std::vector<float> ys = {-1.5f, -0.25f, 1.0f, 2.25f, 3.5f}; // y = 2.5 * x + 1.0
        const auto ols = notedream::compute_ols_slope(xs, ys);
        CHECK_EQ_D(ols.slope, 2.5, 1e-5, "OLS slope");
        CHECK_EQ_D(ols.intercept, 1.0, 1e-5, "OLS intercept");
        CHECK_EQ_D(ols.r2, 1.0, 1e-5, "OLS R^2");
    }

    // --- Quadratic fit & linear asymmetry vs symmetric disruption -------------
    {
        // Exact quadratic: y = 0.2 + 1.5*d - 2.0*d^2 (inverted-U perturbation + linear valence)
        const std::vector<float> doses = {-1.0f, -0.5f, 0.0f, 0.5f, 1.0f};
        std::vector<float> deltas;
        for (float d : doses) deltas.push_back(0.2f + 1.5f * d - 2.0f * d * d);

        const auto q = notedream::compute_quadratic_fit(doses, deltas);
        CHECK_TRUE(q.valid, "quadratic_fit must succeed for 5 distinct doses");
        CHECK_EQ_D(q.c0, 0.2, 1e-5, "quadratic c0");
        CHECK_EQ_D(q.c1, 1.5, 1e-5, "quadratic c1");
        CHECK_EQ_D(q.c2, -2.0, 1e-5, "quadratic c2");
        CHECK_EQ_D(q.r2, 1.0, 1e-5, "quadratic R^2");

        // Degenerate < 3 distinct doses must return valid == false
        const auto q_bad = notedream::compute_quadratic_fit({0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f});
        CHECK_TRUE(!q_bad.valid, "quadratic_fit with <3 distinct doses must be invalid");

        // Decomposition:
        // asym(+d,-d) = 0.5*((0.2 + 1.5d - 2d^2) - (0.2 - 1.5d - 2d^2)) = 1.5*d
        // disrupt(+d,-d) = 0.5*((0.2 + 1.5d - 2d^2) + (0.2 - 1.5d - 2d^2)) = 0.2 - 2.0*d^2
        const auto decomp = notedream::compute_dose_decomposition(doses, deltas);
        CHECK_TRUE(decomp.has_max, "has_max must be true");
        CHECK_EQ_D(decomp.max_dose, 1.0, 1e-6, "max_dose == 1.0");
        CHECK_EQ_D(decomp.asymmetry_max_dose, 1.5, 1e-5, "asymmetry_max_dose");
        CHECK_EQ_D(decomp.symmetric_disruption_max_dose, -1.8, 1e-5, "symmetric_disruption_max_dose");

        CHECK_TRUE(decomp.has_mid, "has_mid must be true for 2 symmetric pairs");
        CHECK_EQ_D(decomp.mid_dose, 0.5, 1e-6, "mid_dose == 0.5");
        CHECK_EQ_D(decomp.asymmetry_mid_dose, 0.75, 1e-5, "asymmetry_mid_dose");
        CHECK_EQ_D(decomp.symmetric_disruption_mid_dose, -0.3, 1e-5, "symmetric_disruption_mid_dose");
    }

    // --- Signed vs unsigned random-control p-values & negative-slope guard ----
    {
        // Regression test for Phase 2 Exp 3B bug: negative slope (-5.60) against
        // random controls [-5.52, -1.0, 0.5, 2.0, 4.29] must set
        // exceeds_all_random_signed == false while exceeds_all_random_abs == true.
        const std::vector<float> rand_slopes = {-5.5199f, -1.0f, 0.5f, 2.0f, 4.2890f};
        const std::vector<float> rand_asym = {-2.0f, -0.5f, 0.2f, 0.8f, 1.5f};

        const auto neg_stats = notedream::compute_random_control_stats(
            -5.6018f, rand_slopes, true, 0.4f, rand_asym);
        CHECK_EQ_D(static_cast<double>(neg_stats.n_controls), 5.0, 0.0, "n_controls == 5");
        CHECK_TRUE(!neg_stats.exceeds_all_random_signed,
                   "negative slope must NOT set exceeds_all_random_signed");
        CHECK_TRUE(neg_stats.exceeds_all_random_abs,
                   "negative slope larger in |.| than all randoms sets exceeds_all_random_abs");
        // All 5 random slopes >= -5.6018 => (5 + 1) / (5 + 1) = 1.0
        CHECK_EQ_D(neg_stats.p_val_signed_greater, 1.0, 1e-9, "negative slope signed p_val == 1.0");
        // 0 random |slopes| >= 5.6018 => (0 + 1) / (5 + 1) = 1/6
        CHECK_EQ_D(neg_stats.p_val_two_sided, 1.0 / 6.0, 1e-9, "negative slope two-sided p_val == 1/6");
        // 2 random asyms (0.8, 1.5) >= 0.4 => (2 + 1) / (5 + 1) = 0.5
        CHECK_TRUE(neg_stats.has_asym_p_val, "has_asym_p_val");
        CHECK_EQ_D(neg_stats.p_val_asym_signed_greater, 0.5, 1e-9, "asym signed p_val == 0.5");

        // Positive slope exceeding all random controls:
        const auto pos_stats = notedream::compute_random_control_stats(
            4.50f, rand_slopes, true, 2.1f, rand_asym);
        CHECK_TRUE(pos_stats.exceeds_all_random_signed, "positive slope > max sets exceeds_all_random_signed");
        CHECK_TRUE(!pos_stats.exceeds_all_random_abs, "4.50 < |-5.5199| so exceeds_all_random_abs is false");
        CHECK_EQ_D(pos_stats.p_val_signed_greater, 1.0 / 6.0, 1e-9, "positive slope signed p_val == 1/6");
        CHECK_EQ_D(pos_stats.p_val_two_sided, 2.0 / 6.0, 1e-9, "positive slope two-sided p_val == 2/6");
        CHECK_EQ_D(pos_stats.p_val_asym_signed_greater, 1.0 / 6.0, 1e-9, "asym signed p_val == 1/6");
    }

    // --- Coherence metrics ----------------------------------------------------
    {
        const auto good = notedream::compute_coherence_metrics(
            "The quiet garden morning felt warm and peaceful under the bright summer sky.");
        CHECK_TRUE(good.passed, "diverse natural sentence must pass coherence");
        CHECK_TRUE(good.word_count >= 10, "word_count >= 10");
        CHECK_TRUE(good.unique_trigram_ratio >= 0.99f, "unique trigram ratio ~ 1.0");
        CHECK_TRUE(good.type_token_ratio >= 0.85f, "high TTR");

        const auto rep = notedream::compute_coherence_metrics(
            "happy happy happy happy happy happy happy happy happy happy");
        CHECK_TRUE(!rep.passed, "degenerate repetition must fail coherence");
    }

    std::cout << "[ ok ] " << g_current_test << "\n";
}

// ---------------------------------------------------------------------------
// 2. Roofline model: prefill vs decode, thermal, JSON, calibration

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main() {
    std::cout << "=== NoteDream core component tests ===\n";
    test_gguf_v3_inspector();
    test_roofline_model_prefill_vs_decode();
    test_causal_microbatch_scheduler_dag();
    test_trace_guided_co_optimizer();
    test_engine_end_to_end_host_mode();
    test_heteroinfer_partitioner_and_fast_sync();
    test_interp_lab_math_and_stats();

    std::cout << "=== checks: " << g_checks << ", failures: " << g_failures << " ===\n";
    if (g_failures == 0) {
        std::cout << "ALL TESTS PASSED\n";
        return 0;
    }
    std::cout << "TESTS FAILED\n";
    return 1;
}