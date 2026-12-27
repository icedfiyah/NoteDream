// notedream_engine.cpp - Implementation of the NoteDream engine facade.
//
// Two build modes:
//  * NOTEDREAM_ENABLE_LLAMA_CPP defined: full llama.cpp integration
//    (model load, causal micro-batched prefill, autoregressive / speculative
//    decode, embeddings, telemetry).
//  * otherwise: host/smoke-test mode using inspect_gguf_file() plus the
//    roofline / scheduler / co-optimizer pipeline with deterministic
//    simulated tokens, so the full engine is testable without llama.cpp.
//
// C++20, MSVC 2022/2026 + Android NDK Clang 17+ compatible.

#include "notedream/notedream_engine.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <fstream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "notedream/causal_microbatch_scheduler.hpp"
#include "notedream/gguf_inspector.hpp"
#include "notedream/hardware_probe.hpp"
#include "notedream/heteroinfer_partitioner.hpp"
#include "notedream/interp_lab.hpp"
#include "notedream/npu_backend.hpp"
#include "notedream/roofline_model.hpp"
#include "notedream/trace_optimizer.hpp"
#include "notedream/types.hpp"

#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#endif

#ifdef __ANDROID__
#include <android/log.h>
#include <cstdlib>
#include <sched.h>
#include <sys/system_properties.h>
#define ND_ENG_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "NoteDreamEngine", __VA_ARGS__)
#define ND_ENG_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "NoteDreamEngine", __VA_ARGS__)
#else
#define ND_ENG_LOGI(...) ((void)0)
#define ND_ENG_LOGE(...) ((void)0)
#endif

#if defined(NOTEDREAM_ENABLE_LLAMA_CPP) && defined(__ANDROID__)
namespace {
void ggml_android_log_cb(ggml_log_level level, const char* text, void* /*user_data*/) {
    if (!text || text[0] == '\0' || level == GGML_LOG_LEVEL_DEBUG) return;
    int prio = ANDROID_LOG_INFO;
    if (level == GGML_LOG_LEVEL_ERROR) prio = ANDROID_LOG_ERROR;
    else if (level == GGML_LOG_LEVEL_WARN) prio = ANDROID_LOG_WARN;
    const std::size_t len = std::strlen(text);
    constexpr std::size_t kChunk = 3500;
    for (std::size_t off = 0; off < len; off += kChunk) {
        const int n = static_cast<int>(std::min(kChunk, len - off));
        __android_log_print(prio, "NoteDreamLlama", "%.*s", n, text + off);
    }
}
} // namespace
#endif

namespace notedream {
namespace {

// Clock helper: microseconds since epoch.
inline std::int64_t now_us() {
    using namespace std::chrono;
    return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

// Wall-clock helper: nanoseconds since epoch (for deterministic simulation).
inline std::int64_t wall_ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count();
}

// Convert a big-core bitmask into a thread mask for std::thread-native handles
// (Android pthread affinity is handled by pin_current_thread_big_cores).
inline std::uint32_t popcount32(std::uint32_t mask) {
    std::uint32_t c = 0;
    while (mask) {
        c += (mask & 1u);
        mask >>= 1;
    }
    return c;
}

bool pin_current_thread_single_cpu(int cpu_id) {
#ifdef __ANDROID__
    if (cpu_id < 0 || cpu_id >= CPU_SETSIZE) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    return sched_setaffinity(0, sizeof(set), &set) == 0;
#else
    (void)cpu_id;
    return true;
#endif
}

class ThreadAffinityGuard {
public:
    ThreadAffinityGuard() {
#ifdef __ANDROID__
        CPU_ZERO(&prev_);
        saved_ = (sched_getaffinity(0, sizeof(prev_), &prev_) == 0);
#endif
    }
    ~ThreadAffinityGuard() {
#ifdef __ANDROID__
        if (saved_) {
            sched_setaffinity(0, sizeof(prev_), &prev_);
        }
#endif
    }
    ThreadAffinityGuard(const ThreadAffinityGuard&) = delete;
    ThreadAffinityGuard& operator=(const ThreadAffinityGuard&) = delete;

private:
#ifdef __ANDROID__
    cpu_set_t prev_{};
    bool saved_ = false;
#endif
};

// Live resident memory from /proc/self/status on Android (0 on host/failure).
std::uint64_t read_process_rss_bytes() {
#ifdef __ANDROID__
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
        if (line.compare(0, 6, "VmRSS:") == 0) {
            return std::strtoull(line.c_str() + 6, nullptr, 10) * 1024ull;
        }
    }
#endif
    return 0ull;
}

} // namespace

// ---------------------------------------------------------------------------
// Impl
// ---------------------------------------------------------------------------
struct NoteDreamEngine::Impl {
    HardwareCapabilities caps;
    bool caps_valid = false;

    RooflineModel roofline;
    CausalMicroBatchScheduler scheduler;
    TraceGuidedCoOptimizer co_optimizer;
    std::unique_ptr<NpuOffloadBackend> npu;
    SidecarManager sidecars; // Own mutex; runs concurrently with primary LLM.
    SteeringEngine steering; // Guarded by engine_mutex (modifies primary ctx).

    ModelMetadata active_meta;
    EngineConfig active_cfg;
    std::string loaded_model_path;

    std::atomic<bool> model_loaded{false};
    std::atomic<bool> cancel_flag{false};
    std::atomic<ThermalLevel> thermal_level{ThermalLevel::NONE};

    mutable std::mutex engine_mutex;
    TelemetrySnapshot latest_telemetry;

    // Active execution plan (mutated by co-optimizer feedback).
    ExecutionPlan active_plan;

    // HeteroInfer (SOSP '25) solver configuration & latest decisions.
    SolverConfig solver_cfg;
    PartitionDecision last_prefill_partition;
    PartitionDecision last_decode_partition;
    FastSyncPlan last_fast_sync;
    UmaBufferPoolPlan last_uma_pool;

    void refresh_heteroinfer_plans(std::uint32_t prompt_len) {
        const std::uint32_t rows = active_meta.n_embd > 0 ? active_meta.n_embd : 4096u;
        const std::uint32_t cols = rows;
        const RooflineProfile prof = roofline.profile();
        last_prefill_partition = HeteroInferSolver::solve(
            OperatorShape{rows, cols, std::max<std::uint32_t>(1u, prompt_len), InferencePhase::PREFILL},
            solver_cfg,
            prof);
        last_decode_partition = HeteroInferSolver::solve(
            OperatorShape{rows, cols, 1u, InferencePhase::DECODE},
            solver_cfg,
            prof);
        last_fast_sync = HeteroInferSolver::plan_fast_sync(
            prompt_len > 1u ? InferencePhase::PREFILL : InferencePhase::DECODE,
            last_prefill_partition.estimated_total_us,
            solver_cfg);
        const std::size_t max_tensor_bytes =
            static_cast<std::size_t>(std::max<std::uint32_t>(1u, prompt_len)) *
            static_cast<std::size_t>(rows) * sizeof(std::uint16_t);
        last_uma_pool = HeteroInferSolver::plan_uma_buffer_pool(max_tensor_bytes, /*slot_count=*/4);
    }

    // Reusable on-demand interpretability context + projector (Stage 4a).
    LmHeadProjector lm_head_projector;
    InterpEvalDispatch interp_dispatch;

#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    llama_context* interp_ctx = nullptr;
    ggml_threadpool_t threadpool = nullptr;
    int main_worker_cpu = -1;
    llama_model* draft_model = nullptr;
    llama_context* draft_ctx = nullptr;
    GpuBackendType active_gpu_backend = GpuBackendType::NONE;
    std::int32_t active_gpu_layers = 0;
    bool op_offload_active = false;
    std::string active_backend_name;
    std::string token_buffer;      // rolling text buffer for stop sequences.
    std::uint32_t prompt_seq_id = 0;

    llama_context* ensure_interp_context(std::string* err) {
        if (interp_ctx) return interp_ctx;
        if (!model) {
            if (err) *err = "no model loaded";
            return nullptr;
        }
        std::uint32_t n_threads = active_cfg.n_threads;
        if (n_threads == 0) {
            const std::uint32_t big_mask = caps.cpu.big_core_mask();
            n_threads = (big_mask != 0) ? popcount32(big_mask) : 4;
            if (n_threads == 0) n_threads = 4;
        }
        llama_context_params icp = llama_context_default_params();
        icp.n_ctx = 2048;
        icp.n_batch = 512;
        icp.n_ubatch = 256;
        icp.n_seq_max = 4;
        icp.kv_unified = true;
        icp.type_k = GGML_TYPE_Q8_0;
        icp.type_v = GGML_TYPE_Q8_0;
        icp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        icp.n_threads = static_cast<int32_t>(std::max<std::uint32_t>(1u, n_threads));
        icp.n_threads_batch = icp.n_threads;
        icp.op_offload = true;
        icp.cb_eval = InterpEvalDispatch::trampoline;
        icp.cb_eval_user_data = &interp_dispatch;
        try {
            interp_ctx = llama_init_from_model(model, icp);
        } catch (const std::exception& ex) {
            if (err) *err = std::string("interp_ctx init exception: ") + ex.what();
            return nullptr;
        } catch (...) {
            if (err) *err = "interp_ctx init unknown exception";
            return nullptr;
        }
        if (!interp_ctx) {
            if (err) *err = "llama_init_from_model failed for interp_ctx";
            return nullptr;
        }
        if (threadpool) {
            llama_attach_threadpool(interp_ctx, threadpool, threadpool);
        }
        return interp_ctx;
    }

    void free_llama() {
        lm_head_projector.reset();
        if (interp_ctx) {
            llama_detach_threadpool(interp_ctx);
            llama_free(interp_ctx);
            interp_ctx = nullptr;
        }
        interp_dispatch.fn = nullptr;
        interp_dispatch.user_data = nullptr;
        if (ctx) {
            llama_detach_threadpool(ctx);
            llama_free(ctx);
            ctx = nullptr;
        }
        if (threadpool) {
            ggml_threadpool_free(threadpool);
            threadpool = nullptr;
        }
        main_worker_cpu = -1;
        if (model) {
            llama_model_free(model);
            model = nullptr;
        }
        if (draft_ctx) {
            llama_free(draft_ctx);
            draft_ctx = nullptr;
        }
        if (draft_model) {
            llama_model_free(draft_model);
            draft_model = nullptr;
        }
        active_gpu_backend = GpuBackendType::NONE;
        active_gpu_layers = 0;
        op_offload_active = false;
        active_backend_name.clear();
        token_buffer.clear();
        prompt_seq_id = 0;
    }
#endif
};

// ---------------------------------------------------------------------------
// Construction / move
// ---------------------------------------------------------------------------
NoteDreamEngine::NoteDreamEngine()
    : impl_(std::make_unique<Impl>()) {}

NoteDreamEngine::~NoteDreamEngine() {
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (impl_ && impl_->model_loaded.load()) {
        std::lock_guard<std::mutex> lk(impl_->engine_mutex);
        impl_->free_llama();
    }
    if (impl_ && impl_->npu && impl_->npu->is_available()) {
        impl_->npu->shutdown();
    }
#endif
}

NoteDreamEngine::NoteDreamEngine(NoteDreamEngine&&) noexcept = default;
NoteDreamEngine& NoteDreamEngine::operator=(NoteDreamEngine&&) noexcept = default;

// ---------------------------------------------------------------------------
// Device capability + calibration
// ---------------------------------------------------------------------------
HardwareCapabilities NoteDreamEngine::probe_device() const {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    impl_->caps = probe_hardware();
    impl_->caps_valid = true;
    return impl_->caps;
}

RooflineProfile NoteDreamEngine::run_roofline_calibration() {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    impl_->caps = probe_hardware();
    impl_->caps_valid = true;
    RooflineProfile profile = impl_->roofline.run_host_calibration_benchmark();

    // Probe and benchmark real Hexagon 698 (qti-dsp / qti-hta) via NNAPI when available.
    auto npu_probe = create_nnapi_hexagon_backend();
    if (npu_probe && npu_probe->initialize() && npu_probe->is_available()) {
        constexpr std::uint32_t kT = 64, kIn = 512, kOut = 512;
        std::vector<std::int8_t> weights(static_cast<std::size_t>(kOut) * kIn, 1);
        std::vector<float> scales(kOut, 1.0f / 127.0f);
        std::vector<float> input(static_cast<std::size_t>(kT) * kIn, 0.5f);
        std::vector<float> output(static_cast<std::size_t>(kT) * kOut, 0.0f);
        QuantizedLinearOp op{};
        op.weights = weights.data();
        op.weight_scales = scales.data();
        op.in_features = kIn;
        op.out_features = kOut;
        op.batch_tokens = kT;

        NpuDispatchResult warm = npu_probe->run_linear_microbatch(op, input.data(), output.data());
        std::uint64_t total_us = 0;
        std::uint32_t ok_runs = 0;
        std::string last_err = warm.error;
        for (int i = 0; i < 3; ++i) {
            NpuDispatchResult r = npu_probe->run_linear_microbatch(op, input.data(), output.data());
            if (r.error.empty() && r.ok) {
                total_us += r.exec_us;
                ++ok_runs;
            } else {
                last_err = r.error;
            }
        }
        if (ok_runs > 0) {
            const double avg_ms = (static_cast<double>(total_us) / ok_runs) / 1000.0;
            const double gflops = (2.0 * kT * kIn * kOut) / (avg_ms * 1e6);
            ND_ENG_LOGI("NNAPI bench %s: 64x512x512 FC avg=%.2f ms (%.2f GFLOP/s, runs=%u)",
                        npu_probe->device_name().c_str(), avg_ms, gflops, ok_runs);
        } else {
            ND_ENG_LOGI("NNAPI bench %s: fallback (%s)",
                        npu_probe->device_name().c_str(), last_err.c_str());
        }
        npu_probe->shutdown();
    } else {
        ND_ENG_LOGI("NNAPI bench: no Hexagon/accelerator NNAPI device available");
    }

#if defined(NOTEDREAM_ENABLE_LLAMA_CPP) && defined(__ANDROID__)
    try {
        setenv("GGML_VK_DISABLE_FUSION", "1", 0);
        static bool s_log_ok = false;
        if (!s_log_ok) {
            llama_log_set(ggml_android_log_cb, nullptr);
            ggml_log_set(ggml_android_log_cb, nullptr);
            s_log_ok = true;
        }
        llama_backend_init();
        ggml_backend_reg_t vk_reg = ggml_backend_reg_by_name("Vulkan");
        ggml_backend_reg_t cpu_reg = ggml_backend_reg_by_name("CPU");
        if (vk_reg && ggml_backend_reg_dev_count(vk_reg) > 0 &&
            cpu_reg && ggml_backend_reg_dev_count(cpu_reg) > 0) {
            ggml_backend_t vk = ggml_backend_dev_init(ggml_backend_reg_dev_get(vk_reg, 0), nullptr);
            ggml_backend_t cpu = ggml_backend_dev_init(ggml_backend_reg_dev_get(cpu_reg, 0), nullptr);
            auto test_op = [&](const char* label, ggml_op op, ggml_type wtype, int64_t K, int64_t M, int64_t N) {
                auto run_one = [&](ggml_backend_t be, std::vector<float>& out_vec) -> bool {
                    ggml_context* ctx = nullptr;
                    ggml_backend_buffer_t buf = nullptr;
                    try {
                        ggml_init_params ip{};
                        ip.mem_size = 512 * 1024;
                        ip.mem_buffer = nullptr;
                        ip.no_alloc = true;
                        ctx = ggml_init(ip);
                        if (!ctx) return false;
                        ggml_tensor* a = nullptr;
                        ggml_tensor* b = nullptr;
                        ggml_tensor* c = nullptr;
                        if (op == GGML_OP_ADD) {
                            a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
                            b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
                            c = ggml_add(ctx, a, b);
                        } else if (op == GGML_OP_RMS_NORM) {
                            a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
                            c = ggml_rms_norm(ctx, a, 1e-5f);
                        } else {
                            a = ggml_new_tensor_2d(ctx, wtype, K, M);
                            b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
                            c = ggml_mul_mat(ctx, a, b);
                        }
                        buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                        if (!buf) { ggml_free(ctx); return false; }

                        std::vector<float> fa(static_cast<std::size_t>(K * M));
                        for (std::size_t i = 0; i < fa.size(); ++i) fa[i] = std::sin(0.13f * static_cast<float>(i + 1)) * 0.5f;
                        if (a->type == GGML_TYPE_F32) {
                            ggml_backend_tensor_set(a, fa.data(), 0, fa.size() * sizeof(float));
                        } else if (a->type == GGML_TYPE_F16) {
                            std::vector<ggml_fp16_t> ha(fa.size());
                            ggml_fp32_to_fp16_row(fa.data(), ha.data(), static_cast<int64_t>(fa.size()));
                            ggml_backend_tensor_set(a, ha.data(), 0, ha.size() * sizeof(ggml_fp16_t));
                        } else {
                            std::vector<std::uint8_t> qa(ggml_nbytes(a), 0);
                            ggml_quantize_chunk(a->type, fa.data(), qa.data(), 0, M, K, nullptr);
                            ggml_backend_tensor_set(a, qa.data(), 0, qa.size());
                        }
                        if (b) {
                            std::vector<float> fb(static_cast<std::size_t>(K * (op == GGML_OP_ADD ? M : N)));
                            for (std::size_t i = 0; i < fb.size(); ++i) fb[i] = std::cos(0.17f * static_cast<float>(i + 1)) * 0.5f;
                            ggml_backend_tensor_set(b, fb.data(), 0, fb.size() * sizeof(float));
                        }
                        ggml_cgraph* gf = ggml_new_graph(ctx);
                        ggml_build_forward_expand(gf, c);
                        ggml_status st = ggml_backend_graph_compute(be, gf);
                        ggml_backend_synchronize(be);
                        out_vec.resize(static_cast<std::size_t>(ggml_nelements(c)));
                        ggml_backend_tensor_get(c, out_vec.data(), 0, out_vec.size() * sizeof(float));
                        ggml_backend_buffer_free(buf);
                        ggml_free(ctx);
                        return st == GGML_STATUS_SUCCESS;
                    } catch (const std::exception& ex) {
                        ND_ENG_LOGE("VKSELFTEST %s exception: %s", label, ex.what());
                        if (buf) ggml_backend_buffer_free(buf);
                        if (ctx) ggml_free(ctx);
                        return false;
                    } catch (...) {
                        ND_ENG_LOGE("VKSELFTEST %s unknown exception", label);
                        if (buf) ggml_backend_buffer_free(buf);
                        if (ctx) ggml_free(ctx);
                        return false;
                    }
                };
                std::vector<float> ov, oc;
                const bool ok_vk = run_one(vk, ov);
                const bool ok_cpu = run_one(cpu, oc);
                float max_err = 0.0f;
                int zeros = 0, nans = 0;
                for (std::size_t i = 0; i < ov.size() && i < oc.size(); ++i) {
                    if (ov[i] == 0.0f) ++zeros;
                    if (std::isnan(ov[i])) ++nans;
                    max_err = std::max(max_err, std::fabs(ov[i] - oc[i]));
                }
                ND_ENG_LOGI("VKSELFTEST %-16s ok=%d/%d n=%zu zero=%d nan=%d maxerr=%.5f vk[0..2]=[%.4f,%.4f,%.4f] cpu[0..2]=[%.4f,%.4f,%.4f]",
                            label, ok_vk ? 1 : 0, ok_cpu ? 1 : 0, ov.size(), zeros, nans, max_err,
                            ov.size() > 0 ? ov[0] : 0.f, ov.size() > 1 ? ov[1] : 0.f, ov.size() > 2 ? ov[2] : 0.f,
                            oc.size() > 0 ? oc[0] : 0.f, oc.size() > 1 ? oc[1] : 0.f, oc.size() > 2 ? oc[2] : 0.f);
            };
            if (vk && cpu) {
                // 1) Pure write -> read roundtrip (no compute shader)
                {
                    ggml_init_params ip{ 128 * 1024, nullptr, true };
                    ggml_context* ctx = ggml_init(ip);
                    ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 16);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, vk);
                    if (buf) {
                        std::vector<float> in(1024, 42.5f), out(1024, -1.0f);
                        ggml_backend_tensor_set(a, in.data(), 0, in.size() * sizeof(float));
                        ggml_backend_tensor_get(a, out.data(), 0, out.size() * sizeof(float));
                        int match = 0;
                        for (float v : out) if (v == 42.5f) ++match;
                        ND_ENG_LOGI("VKSELFTEST MEM_ROUNDTRIP    match=%d/1024 out[0..2]=[%.2f,%.2f,%.2f]", match, out[0], out[1], out[2]);
                        ggml_backend_buffer_free(buf);
                    }
                    ggml_free(ctx);
                }
                // 2) Pre-fill output c with 123.45 before ADD_F32 to see if shader writes 0 or leaves c untouched
                {
                    ggml_init_params ip{ 512 * 1024, nullptr, true };
                    ggml_context* ctx = ggml_init(ip);
                    ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 16);
                    ggml_tensor* b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 16);
                    ggml_tensor* c = ggml_add(ctx, a, b);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, vk);
                    if (buf) {
                        std::vector<float> fa(1024, 1.5f), fb(1024, 2.25f), fc(1024, 123.45f), out(1024, -9.0f);
                        ggml_backend_tensor_set(a, fa.data(), 0, fa.size() * sizeof(float));
                        ggml_backend_tensor_set(b, fb.data(), 0, fb.size() * sizeof(float));
                        ggml_backend_tensor_set(c, fc.data(), 0, fc.size() * sizeof(float));
                        ggml_cgraph* gf = ggml_new_graph(ctx);
                        ggml_build_forward_expand(gf, c);
                        ggml_status st = ggml_backend_graph_compute(vk, gf);
                        ggml_backend_synchronize(vk);
                        ggml_backend_tensor_get(c, out.data(), 0, out.size() * sizeof(float));
                        ND_ENG_LOGI("VKSELFTEST ADD_PREFILL      st=%d out[0]=%.2f out[16]=%.2f out[48]=%.2f (expect 3.75, kS2b=1024)", (int)st, out[0], out[16], out[48]);
                        ggml_backend_buffer_free(buf);
                    }
                    ggml_free(ctx);
                }
                test_op("ADD_F32",      GGML_OP_ADD,      GGML_TYPE_F32,  64, 16, 1);
                test_op("RMS_F32",      GGML_OP_RMS_NORM, GGML_TYPE_F32,  64, 16, 1);
                test_op("MM_F32_N1",    GGML_OP_MUL_MAT,  GGML_TYPE_F32,  64, 16, 1);
                test_op("MM_F32_N8",    GGML_OP_MUL_MAT,  GGML_TYPE_F32,  64, 16, 8);
                test_op("MM_F16_N1",    GGML_OP_MUL_MAT,  GGML_TYPE_F16,  64, 16, 1);
                test_op("MM_F16_N8",    GGML_OP_MUL_MAT,  GGML_TYPE_F16,  64, 16, 8);
                test_op("MM_Q4_0_N1",   GGML_OP_MUL_MAT,  GGML_TYPE_Q4_0, 64, 16, 1);
                test_op("MM_Q4_0_N8",   GGML_OP_MUL_MAT,  GGML_TYPE_Q4_0, 64, 16, 8);
                test_op("MM_Q6_K_N1",   GGML_OP_MUL_MAT,  GGML_TYPE_Q6_K, 256, 16, 1);
                test_op("MM_Q6_K_N8",   GGML_OP_MUL_MAT,  GGML_TYPE_Q6_K, 256, 16, 8);
                test_op("MM_Q6_K_N16",  GGML_OP_MUL_MAT,  GGML_TYPE_Q6_K, 256, 64, 16);
                test_op("MM_Q8_0_N1",   GGML_OP_MUL_MAT,  GGML_TYPE_Q8_0, 64, 16, 1);
                auto test_fa = [&](const char* label, ggml_type kv_type, int64_t N, int64_t KV, int64_t nh, int64_t nkv, int mask_mode) {
                    const bool use_mask = mask_mode > 0;
                    const int64_t D = 128;
                    const size_t q_n = D * N * nh;
                    const size_t kv_n = D * KV * nkv;
                    const size_t m_n = KV * N;
                    std::vector<float> q_data(q_n), k_f32(kv_n), v_f32(kv_n), m_f32(m_n, 0.0f);
                    for (size_t i = 0; i < q_n; ++i) q_data[i] = 0.05f * std::sin(0.13f * i + 0.1f);
                    for (size_t i = 0; i < kv_n; ++i) {
                        k_f32[i] = 0.05f * std::cos(0.17f * i + 0.2f);
                        v_f32[i] = 0.05f * std::sin(0.19f * i + 0.3f);
                    }
                    if (mask_mode == 1) {
                        for (int64_t r = 0; r < N; ++r)
                            for (int64_t c = 0; c < KV; ++c)
                                m_f32[r * KV + c] = (c > r) ? -INFINITY : 0.0f;
                    } else if (mask_mode == 3) {
                        for (int64_t r = 0; r < N; ++r)
                            for (int64_t c = 0; c < KV; ++c)
                                m_f32[r * KV + c] = (c > r) ? -20.0f : 0.0f;
                    } else if (mask_mode == 4) {
                        for (int64_t r = 0; r < N; ++r)
                            for (int64_t c = 0; c < KV; ++c)
                                m_f32[r * KV + c] = -INFINITY;
                    }
                    std::vector<uint8_t> k_raw(ggml_row_size(kv_type, D) * KV * nkv);
                    std::vector<uint8_t> v_raw(ggml_row_size(kv_type, D) * KV * nkv);
                    if (kv_type == GGML_TYPE_F16) {
                        ggml_fp32_to_fp16_row(k_f32.data(), reinterpret_cast<ggml_fp16_t*>(k_raw.data()), kv_n);
                        ggml_fp32_to_fp16_row(v_f32.data(), reinterpret_cast<ggml_fp16_t*>(v_raw.data()), kv_n);
                    } else {
                        ggml_quantize_chunk(kv_type, k_f32.data(), k_raw.data(), 0, KV * nkv, D, nullptr);
                        ggml_quantize_chunk(kv_type, v_f32.data(), v_raw.data(), 0, KV * nkv, D, nullptr);
                    }
                    std::vector<ggml_fp16_t> m_f16(m_n);
                    ggml_fp32_to_fp16_row(m_f32.data(), m_f16.data(), m_n);
                    auto run_fa = [&](ggml_backend_t b, std::vector<float>& out) -> bool {
                        ggml_context* ctx = nullptr;
                        ggml_backend_buffer_t buf = nullptr;
                        try {
                            ggml_init_params ip{ 1024 * 1024, nullptr, true };
                            ctx = ggml_init(ip);
                            if (!ctx) return false;
                            ggml_tensor* q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, N, nh);
                            ggml_tensor* k = ggml_new_tensor_3d(ctx, kv_type, D, KV, nkv);
                            ggml_tensor* v = ggml_new_tensor_3d(ctx, kv_type, D, KV, nkv);
                            ggml_tensor* m = use_mask ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, KV, N) : nullptr;
                            ggml_tensor* dst = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / std::sqrt(float(D)), 0.0f, 0.0f);
                            buf = ggml_backend_alloc_ctx_tensors(ctx, b);
                            if (!buf) { ggml_free(ctx); return false; }
                            ggml_backend_tensor_set(q, q_data.data(), 0, q_data.size() * sizeof(float));
                            ggml_backend_tensor_set(k, k_raw.data(), 0, k_raw.size());
                            ggml_backend_tensor_set(v, v_raw.data(), 0, v_raw.size());
                            if (m) ggml_backend_tensor_set(m, m_f16.data(), 0, m_f16.size() * sizeof(ggml_fp16_t));
                            ggml_cgraph* gf = ggml_new_graph(ctx);
                            ggml_build_forward_expand(gf, dst);
                            const bool ok = ggml_backend_graph_compute(b, gf) == GGML_STATUS_SUCCESS;
                            ggml_backend_synchronize(b);
                            out.resize(ggml_nelements(dst));
                            ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));
                            ggml_backend_buffer_free(buf);
                            ggml_free(ctx);
                            return ok;
                        } catch (const std::exception& ex) {
                            ND_ENG_LOGE("VKSELFTEST %s exception: %s", label, ex.what());
                            if (buf) ggml_backend_buffer_free(buf);
                            if (ctx) ggml_free(ctx);
                            return false;
                        } catch (...) {
                            ND_ENG_LOGE("VKSELFTEST %s unknown exception", label);
                            if (buf) ggml_backend_buffer_free(buf);
                            if (ctx) ggml_free(ctx);
                            return false;
                        }
                    };
                    std::vector<float> ov, oc;
                    const bool ok_vk = run_fa(vk, ov);
                    const bool ok_cpu = run_fa(cpu, oc);
                    float max_err = 0.0f; int zeros = 0, nans = 0, huge = 0, okcnt = 0, max_i = 0;
                    for (size_t i = 0; i < ov.size() && i < oc.size(); ++i) {
                        if (ov[i] == 0.0f) ++zeros;
                        if (std::isnan(ov[i])) ++nans;
                        if (std::fabs(ov[i]) >= 65500.0f) ++huge;
                        float e = std::fabs(ov[i] - oc[i]);
                        if (e < 0.01f) ++okcnt;
                        if (e > max_err) { max_err = e; max_i = (int)i; }
                    }
                    ND_ENG_LOGI("VKSELFTEST %-16s ok=%d/%d n=%zu match=%d zero=%d huge=%d maxerr=%.5f@%d vk=[%.4f,%.4f,%.4f] cpu=[%.4f,%.4f,%.4f]",
                                label, ok_vk ? 1 : 0, ok_cpu ? 1 : 0, ov.size(), okcnt, zeros, huge, max_err, max_i,
                                ov.size() > max_i ? ov[max_i] : 0.f, ov.size() > 0 ? ov[0] : 0.f, ov.size() > 1 ? ov[1] : 0.f,
                                oc.size() > max_i ? oc[max_i] : 0.f, oc.size() > 0 ? oc[0] : 0.f, oc.size() > 1 ? oc[1] : 0.f);
                };
                test_fa("FA_F16_N1_NM",  GGML_TYPE_F16,  1,  64, 16, 2, 0);
                test_fa("FA_F16_N1_ZM",  GGML_TYPE_F16,  1,  64, 16, 2, 2);
                test_fa("FA_F16_N1_M20", GGML_TYPE_F16,  1,  64, 16, 2, 3);
                test_fa("FA_F16_N1_M",   GGML_TYPE_F16,  1,  64, 16, 2, 1);
                test_fa("FA_F16_N8_64",  GGML_TYPE_F16,  8,  64, 16, 2, 3);
                test_fa("FA_F16_N8_256", GGML_TYPE_F16,  8, 256, 16, 2, 3);
                test_fa("FA_F16_N23_64", GGML_TYPE_F16, 23,  64, 16, 2, 3);
                test_fa("FA_F16_N23_ZM", GGML_TYPE_F16, 23, 256, 16, 2, 2);
                test_fa("FA_F16_N23_M20",GGML_TYPE_F16, 23, 256, 16, 2, 3);
                test_fa("FA_F16_N23_M",  GGML_TYPE_F16, 23, 256, 16, 2, 1);
                test_fa("FA_Q8_N1_ZM",   GGML_TYPE_Q8_0, 1,  64, 16, 2, 2);
                test_fa("FA_Q8_N1_M",    GGML_TYPE_Q8_0, 1,  64, 16, 2, 1);
                test_fa("FA_Q8_N23_ZM",  GGML_TYPE_Q8_0, 23, 256, 16, 2, 2);
                test_fa("FA_Q8_N23_M",   GGML_TYPE_Q8_0, 23, 256, 16, 2, 1);
            }
            if (vk) ggml_backend_free(vk);
            if (cpu) ggml_backend_free(cpu);
        }
    } catch (const std::exception& ex) {
        ND_ENG_LOGE("Vulkan roofline calibration exception: %s", ex.what());
    } catch (...) {
        ND_ENG_LOGE("Vulkan roofline calibration unknown exception");
    }
#endif
    return profile;
}

// ---------------------------------------------------------------------------
// Model lifecycle
// ---------------------------------------------------------------------------
std::optional<ModelMetadata> NoteDreamEngine::inspect_model(const std::string& gguf_path,
                                                               std::string* err) const {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    auto meta = inspect_gguf_file(gguf_path, err);
    return meta;
}

bool NoteDreamEngine::load_model(const std::string& gguf_path,
                                    const EngineConfig& config,
                                    std::string* err) {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);

    // Inspect first (works in both build modes).
    std::optional<ModelMetadata> meta = inspect_gguf_file(gguf_path, err);
    if (!meta) {
        impl_->model_loaded.store(false);
        return false;
    }
    if (meta->context_length == 0) {
        meta->context_length = config.context_size;
    }

    // RAM ceiling enforcement (scaled to configured context_size and kv_quant).
    const std::uint64_t needed_ram =
        estimate_model_ram_bytes(*meta, config.context_size, config.kv_quant);
    if (config.ram_ceiling_bytes > 0 &&
        needed_ram > config.ram_ceiling_bytes) {
        if (err) {
            *err = "model estimated RAM " + std::to_string(needed_ram) +
                   " bytes exceeds ram_ceiling_bytes " +
                   std::to_string(config.ram_ceiling_bytes);
        }
        impl_->model_loaded.store(false);
        return false;
    }

    // Probe hardware if not yet done.
    if (!impl_->caps_valid) {
        impl_->caps = probe_hardware();
        impl_->caps_valid = true;
    }

    // NPU backend selection.
    impl_->npu.reset();
    if (config.npu_backend == NpuBackendType::NNAPI_HEXAGON) {
        impl_->npu = create_nnapi_hexagon_backend();
    } else if (config.npu_backend == NpuBackendType::QNN_V66) {
        impl_->npu = create_qnn_v66_backend();
    }
    if (impl_->npu && impl_->npu->is_available()) {
        impl_->npu->initialize();
    }

    const bool switching_model =
        !impl_->loaded_model_path.empty() && impl_->loaded_model_path != gguf_path;
    if (switching_model) {
        impl_->steering.clear_vectors();
    }

    impl_->active_cfg = config;
    impl_->active_meta = *meta;
    impl_->cancel_flag.store(false);
    impl_->roofline.update_thermal(impl_->thermal_level.load());

    // Initial roofline plan + HeteroInfer (SOSP '25) partition/sync plans.
    const std::uint32_t effective_ctx =
        config.context_size > 0
            ? std::min(config.context_size, impl_->active_meta.context_length)
            : impl_->active_meta.context_length;
    impl_->active_plan = impl_->roofline.recommend_execution_plan(
        impl_->active_meta,
        /*prompt_len=*/1024,
        /*kv_len=*/effective_ctx,
        impl_->thermal_level.load(),
        config);
    impl_->solver_cfg.control_core_mask =
        impl_->caps.cpu.little_core_mask() != 0 ? impl_->caps.cpu.little_core_mask() : 0x0Fu;
    impl_->refresh_heteroinfer_plans(/*prompt_len=*/1024);

#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    // Always release any previously loaded model/context first so reloads never
    // leak weights/buffers or double-allocate peak RAM.
    impl_->model_loaded.store(false);
    impl_->free_llama();

    // --- llama.cpp backend -------------------------------------------------
#ifdef __ANDROID__
    static bool s_log_installed = false;
    if (!s_log_installed) {
        llama_log_set(ggml_android_log_cb, nullptr);
        ggml_log_set(ggml_android_log_cb, nullptr);
        char vk_env[PROP_VALUE_MAX] = {};
        if (__system_property_get("debug.nd.vk_env", vk_env) > 0 && vk_env[0] != '\0') {
            ND_ENG_LOGI("applying debug.nd.vk_env: %s", vk_env);
            std::stringstream ss(vk_env);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                const std::size_t eq = tok.find('=');
                if (eq != std::string::npos && eq > 0) {
                    setenv(tok.substr(0, eq).c_str(), tok.substr(eq + 1).c_str(), 1);
                }
            }
        }
        s_log_installed = true;
    }
#endif
    // Adreno 650 Vulkan 1.1.128 rejects dynamically codegen'd epilogue-fused SPIR-V shaders.
    setenv("GGML_VK_DISABLE_FUSION", "1", 0);
    const std::int64_t load_t0 = now_us();
    llama_backend_init();
    const std::size_t n_regs = ggml_backend_reg_count();
    ND_ENG_LOGI("ggml backends registered: %zu", n_regs);
    for (std::size_t i = 0; i < n_regs; ++i) {
        ggml_backend_reg_t reg = ggml_backend_reg_get(i);
        ND_ENG_LOGI("  backend[%zu] = %s", i, reg ? ggml_backend_reg_name(reg) : "(null)");
    }

    auto find_backend_dev = [](const char* reg_name) -> ggml_backend_dev_t {
        ggml_backend_reg_t reg = ggml_backend_reg_by_name(reg_name);
        if (!reg || ggml_backend_reg_dev_count(reg) == 0) return nullptr;
        return ggml_backend_reg_dev_get(reg, 0);
    };

    const bool want_cpu_only =
        (config.mode == ExecutionMode::CPU_ONLY) ||
        (config.gpu_backend == GpuBackendType::NONE);

    ggml_backend_dev_t selected_dev = nullptr;
    GpuBackendType selected_gpu = GpuBackendType::NONE;
    if (!want_cpu_only) {
        if (config.gpu_backend == GpuBackendType::VULKAN) {
            selected_dev = find_backend_dev("Vulkan");
            if (selected_dev) {
                selected_gpu = GpuBackendType::VULKAN;
            } else {
                ND_ENG_LOGI("Vulkan backend unavailable; trying OpenCL fallback");
                selected_dev = find_backend_dev("OpenCL");
                if (selected_dev) selected_gpu = GpuBackendType::OPENCL;
            }
        } else if (config.gpu_backend == GpuBackendType::OPENCL) {
            selected_dev = find_backend_dev("OpenCL");
            if (selected_dev) {
                selected_gpu = GpuBackendType::OPENCL;
            } else {
                ND_ENG_LOGI("OpenCL backend unavailable; trying Vulkan fallback");
                selected_dev = find_backend_dev("Vulkan");
                if (selected_dev) selected_gpu = GpuBackendType::VULKAN;
            }
        }
    }
    if (selected_gpu == GpuBackendType::NONE) {
        selected_dev = nullptr;
    }

    ggml_backend_dev_t devs[2] = {
        (selected_gpu != GpuBackendType::NONE) ? selected_dev : nullptr,
        nullptr
    };

    auto to_llama_load_mode = [](bool use_mmap, bool use_mlock) -> llama_load_mode {
        if (use_mmap && use_mlock) return LLAMA_LOAD_MODE_MMAP_MLOCK;
        if (use_mmap) return LLAMA_LOAD_MODE_MMAP;
        if (use_mlock) return LLAMA_LOAD_MODE_MLOCK;
        return LLAMA_LOAD_MODE_NONE;
    };

    llama_model_params mparams = llama_model_default_params();
    mparams.devices = devs;
    mparams.main_gpu = 0;
    mparams.n_gpu_layers = (selected_gpu == GpuBackendType::NONE)
                               ? 0
                               : std::max<int32_t>(0, config.n_gpu_layers);
    mparams.load_mode = to_llama_load_mode(config.use_mmap, config.use_mlock);
    const bool op_offload_active = (selected_gpu != GpuBackendType::NONE && mparams.n_gpu_layers == 0);
    const char* dev_name =
        (selected_gpu != GpuBackendType::NONE && selected_dev)
            ? ggml_backend_dev_name(selected_dev)
            : "CPU";
    ND_ENG_LOGI("loading model dev=%s n_gpu_layers=%d op_offload=%d n_ctx=%u kv_quant=%d flash_attn=%d mode=%d npu_ratio=%.2f",
                dev_name, mparams.n_gpu_layers, op_offload_active ? 1 : 0, effective_ctx,
                static_cast<int>(config.kv_quant), config.flash_attention ? 1 : 0,
                static_cast<int>(config.mode), config.npu_prefill_ratio);

    try {
        impl_->model = llama_model_load_from_file(gguf_path.c_str(), mparams);
    } catch (const std::exception& ex) {
        if (err) *err = std::string("llama_model_load_from_file exception: ") + ex.what();
        impl_->free_llama();
        impl_->loaded_model_path.clear();
        impl_->model_loaded.store(false);
        return false;
    } catch (...) {
        if (err) *err = "llama_model_load_from_file unknown exception";
        impl_->free_llama();
        impl_->loaded_model_path.clear();
        impl_->model_loaded.store(false);
        return false;
    }
    if (!impl_->model) {
        if (err) *err = "llama_model_load_from_file failed for " + gguf_path;
        impl_->loaded_model_path.clear();
        impl_->model_loaded.store(false);
        return false;
    }
    impl_->active_meta.param_count = llama_model_n_params(impl_->model);
    impl_->active_gpu_backend = selected_gpu;
    impl_->active_gpu_layers = mparams.n_gpu_layers;
    impl_->op_offload_active = op_offload_active;
    impl_->active_backend_name = dev_name;

    // Big-core thread count for the context.
    std::uint32_t n_threads = config.n_threads;
    if (n_threads == 0) {
        const std::uint32_t big_mask = impl_->caps.cpu.big_core_mask();
        n_threads = (big_mask != 0) ? popcount32(big_mask) : 4;
        if (n_threads == 0) n_threads = 4;
    }

    // KV cache quant mapping.
    ggml_type type_k = GGML_TYPE_F16;
    ggml_type type_v = GGML_TYPE_F16;
    switch (config.kv_quant) {
        case KvCacheQuant::F16:  type_k = GGML_TYPE_F16;  type_v = GGML_TYPE_F16;  break;
        case KvCacheQuant::Q8_0: type_k = GGML_TYPE_Q8_0; type_v = GGML_TYPE_Q8_0; break;
        case KvCacheQuant::Q4_0: type_k = GGML_TYPE_Q4_0; type_v = GGML_TYPE_Q4_0; break;
    }

    const std::uint32_t max_batch = std::max<std::uint32_t>(512u, config.micro_batch_size);
    const std::uint32_t ubatch = std::clamp<std::uint32_t>(
        config.micro_batch_size > 0 ? config.micro_batch_size : 256u, 32u, max_batch);
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = effective_ctx;
    cparams.n_batch = max_batch;
    cparams.n_ubatch = ubatch;
    cparams.n_threads = static_cast<int32_t>(n_threads);
    cparams.n_threads_batch = static_cast<int32_t>(n_threads);
    cparams.flash_attn_type =
        config.flash_attention ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.type_k = type_k;
    cparams.type_v = type_v;
    cparams.op_offload = true;
    cparams.embeddings = false;

    try {
        impl_->ctx = llama_init_from_model(impl_->model, cparams);
    } catch (const std::exception& ex) {
        if (err) *err = std::string("llama_init_from_model exception: ") + ex.what();
        impl_->free_llama();
        impl_->loaded_model_path.clear();
        impl_->model_loaded.store(false);
        return false;
    } catch (...) {
        if (err) *err = "llama_init_from_model unknown exception";
        impl_->free_llama();
        impl_->loaded_model_path.clear();
        impl_->model_loaded.store(false);
        return false;
    }
    if (!impl_->ctx) {
        if (err) *err = "llama_init_from_model failed (ctx alloc)";
        impl_->free_llama();
        impl_->loaded_model_path.clear();
        impl_->model_loaded.store(false);
        return false;
    }
    {
        ggml_threadpool_params tpp = ggml_threadpool_params_default(static_cast<int>(n_threads));
        tpp.prio = GGML_SCHED_PRIO_NORMAL;
        tpp.poll = 50;
        impl_->main_worker_cpu = -1;
        if (config.big_core_affinity != 0) {
            std::uint32_t mask = config.big_core_affinity;
            if (mask == 0) mask = impl_->caps.cpu.big_core_mask();
            if (mask == 0) mask = 0xF0u;
            const std::uint32_t mask_bits = popcount32(mask);
            if (mask_bits > 0 && n_threads <= mask_bits) {
                int seen = 0;
                for (int cpu = 0; cpu < 32 && cpu < GGML_MAX_N_THREADS; ++cpu) {
                    const bool enabled = ((mask >> cpu) & 1u) != 0u;
                    tpp.cpumask[cpu] = enabled;
                    if (enabled) {
                        ++seen;
                        if (seen == static_cast<int>(n_threads)) {
                            impl_->main_worker_cpu = cpu;
                        }
                    }
                }
                tpp.strict_cpu = true;
            }
        }
        {
            ThreadAffinityGuard load_affinity_guard;
            impl_->threadpool = ggml_threadpool_new(&tpp);
        }
        if (impl_->threadpool) {
            llama_attach_threadpool(impl_->ctx, impl_->threadpool, impl_->threadpool);
        }
        ND_ENG_LOGI("attached ggml_threadpool n_threads=%u mask=0x%x strict=%d poll=%u main_cpu=%d",
                    n_threads, config.big_core_affinity, tpp.strict_cpu ? 1 : 0, tpp.poll,
                    impl_->main_worker_cpu);
    }
    if (impl_->npu && impl_->npu->is_available()) {
        ND_ENG_LOGI("NPU ready: %s (npu_prefill_ratio=%.2f)",
                    impl_->npu->device_name().c_str(), config.npu_prefill_ratio);
    }
    const double load_ms = static_cast<double>(now_us() - load_t0) / 1000.0;
    ND_ENG_LOGI("model ready in %.1f ms dev=%s rss=%.1f MiB",
                load_ms, dev_name, static_cast<double>(read_process_rss_bytes()) / (1024.0 * 1024.0));

    // Optional draft model for speculative decoding.
    if (config.speculative_decoding && !config.draft_model_path.empty()) {
        llama_model_params dparams = llama_model_default_params();
        ggml_backend_dev_t draft_devs[2] = {nullptr, nullptr};
        if (selected_gpu == GpuBackendType::NONE) {
            dparams.devices = draft_devs;
        }
        dparams.n_gpu_layers = 0;
        dparams.load_mode = to_llama_load_mode(config.use_mmap, config.use_mlock);
        impl_->draft_model = llama_model_load_from_file(config.draft_model_path.c_str(), dparams);
        if (impl_->draft_model) {
            llama_context_params dctx = llama_context_default_params();
            dctx.n_ctx = cparams.n_ctx;
            dctx.n_batch = static_cast<int32_t>(cparams.n_batch);
            dctx.n_ubatch = static_cast<int32_t>(cparams.n_batch);
            dctx.n_threads = static_cast<int32_t>(n_threads);
            dctx.n_threads_batch = static_cast<int32_t>(n_threads);
            dctx.flash_attn_type =
                config.flash_attention ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
            impl_->draft_ctx = llama_init_from_model(impl_->draft_model, dctx);
            if (!impl_->draft_ctx) {
                llama_model_free(impl_->draft_model);
                impl_->draft_model = nullptr;
            }
        }
        // Draft failure is non-fatal: generation falls back to plain decode.
    }

    // Pin worker thread to big cores when affinity requested.
    if (config.big_core_affinity != 0) {
        pin_current_thread_big_cores(impl_->caps.cpu);
    }
#else
    // Host/smoke-test mode: nothing to load beyond metadata + RAM ceiling check.
    if (config.big_core_affinity != 0) {
        pin_current_thread_big_cores(impl_->caps.cpu);
    }
#endif

    impl_->latest_telemetry = TelemetrySnapshot{};
    impl_->latest_telemetry.thermal_level = impl_->thermal_level.load();
    const std::uint64_t rss = read_process_rss_bytes();
    impl_->latest_telemetry.ram_used_bytes = rss > 0 ? rss : impl_->active_meta.estimated_ram_bytes;
    impl_->latest_telemetry.active_micro_batch_size = impl_->active_plan.micro_batch_size;
    impl_->loaded_model_path = gguf_path;
    impl_->model_loaded.store(true);
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (!impl_->steering.list_vectors().empty()) {
        std::string steer_err;
        impl_->steering.apply_to_context(
            impl_->ctx, impl_->active_meta.n_embd, impl_->active_meta.n_layers,
            {}, false, &steer_err);
    }
#endif
    return true;
}

void NoteDreamEngine::unload_model() {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    impl_->model_loaded.store(false);
    impl_->cancel_flag.store(false);
    impl_->steering.clear_vectors();
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    impl_->free_llama();
#endif
    if (impl_->npu && impl_->npu->is_available()) {
        impl_->npu->shutdown();
    }
    impl_->npu.reset();
    impl_->loaded_model_path.clear();
    impl_->active_meta = ModelMetadata{};
    impl_->active_plan = ExecutionPlan{};
    impl_->latest_telemetry = TelemetrySnapshot{};
}

bool NoteDreamEngine::is_model_loaded() const {
    return impl_->model_loaded.load();
}

ModelMetadata NoteDreamEngine::active_model() const {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    return impl_->active_meta;
}

EngineConfig NoteDreamEngine::active_config() const {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    return impl_->active_cfg;
}

bool NoteDreamEngine::update_config(const EngineConfig& config) {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    if (!impl_->model_loaded.load()) {
        return false;
    }
    // RAM ceiling must still hold for the loaded model.
    const std::uint64_t needed_ram =
        estimate_model_ram_bytes(impl_->active_meta, config.context_size, config.kv_quant);
    if (config.ram_ceiling_bytes > 0 &&
        needed_ram > config.ram_ceiling_bytes) {
        return false;
    }
    impl_->active_cfg = config;
    impl_->active_plan = impl_->roofline.recommend_execution_plan(
        impl_->active_meta,
        /*prompt_len=*/1024,
        /*kv_len=*/impl_->active_meta.context_length,
        impl_->thermal_level.load(),
        config);
    impl_->refresh_heteroinfer_plans(/*prompt_len=*/1024);
    impl_->latest_telemetry.active_micro_batch_size = impl_->active_plan.micro_batch_size;
    return true;
}

void NoteDreamEngine::on_thermal_status_changed(ThermalLevel level) {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    impl_->thermal_level.store(level);
    impl_->roofline.update_thermal(level);
    impl_->latest_telemetry.thermal_level = level;
}

// ---------------------------------------------------------------------------
// Generation
// ---------------------------------------------------------------------------
bool NoteDreamEngine::generate(const GenerationParams& params,
                                  const TokenCallback& cb,
                                  std::string* err) {
    if (!cb) {
        if (err) *err = "null TokenCallback";
        return false;
    }
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    if (!impl_->model_loaded.load()) {
        if (err) *err = "no model loaded";
        return false;
    }

    impl_->cancel_flag.store(false);
    const EngineConfig& cfg = impl_->active_cfg;
    const ModelMetadata& meta = impl_->active_meta;
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    struct SteeringOverrideGuard {
        SteeringEngine& steering;
        llama_context* ctx = nullptr;
        std::uint32_t n_embd = 0;
        std::uint32_t n_layers = 0;
        bool active = false;
        ~SteeringOverrideGuard() {
            if (active && ctx) {
                steering.apply_to_context(ctx, n_embd, n_layers);
            }
        }
    } steer_guard{impl_->steering, impl_->ctx, meta.n_embd, meta.n_layers, false};

    if (!params.steering_overrides.empty() || params.disable_default_steering) {
        std::string steer_err;
        impl_->steering.apply_to_context(
            impl_->ctx, meta.n_embd, meta.n_layers,
            params.steering_overrides, params.disable_default_steering, &steer_err);
        steer_guard.active = true;
    }
#endif
    ThreadAffinityGuard gen_affinity_guard;
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (impl_->threadpool != nullptr && impl_->main_worker_cpu >= 0) {
        pin_current_thread_single_cpu(impl_->main_worker_cpu);
    } else if (cfg.big_core_affinity != 0) {
        pin_current_thread_big_cores(impl_->caps.cpu);
    }
#else
    if (cfg.big_core_affinity != 0) {
        pin_current_thread_big_cores(impl_->caps.cpu);
    }
#endif

    // --- Roofline + HeteroInfer plans for this prompt -----------------------
    std::uint32_t prompt_len = std::max<std::uint32_t>(1, params.prompt.size() / 4);
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    // Tokenize prompt once ahead of prefill so DAG sizing and micro-batches match exact token count.
    std::vector<llama_token> prompt_tokens(params.prompt.size() + 8);
    const int32_t n_prompt_tok = llama_tokenize(
        llama_model_get_vocab(impl_->model), params.prompt.c_str(),
        static_cast<int32_t>(params.prompt.size()),
        prompt_tokens.data(), static_cast<int32_t>(prompt_tokens.size()),
        /*add_bos=*/true, /*parse_special=*/true);
    if (n_prompt_tok < 0) {
        if (err) *err = "llama_tokenize failed";
        return false;
    }
    prompt_tokens.resize(static_cast<std::size_t>(n_prompt_tok));
    prompt_len = std::max<std::uint32_t>(1, static_cast<std::uint32_t>(prompt_tokens.size()));
    llama_memory_clear(llama_get_memory(impl_->ctx), /*data=*/false);
    if (impl_->draft_ctx) {
        llama_memory_clear(llama_get_memory(impl_->draft_ctx), /*data=*/false);
    }
#endif
    const std::uint32_t effective_ctx =
        cfg.context_size > 0 ? std::min(cfg.context_size, meta.context_length) : meta.context_length;
    ExecutionPlan plan = impl_->roofline.recommend_execution_plan(
        meta, prompt_len, effective_ctx,
        impl_->thermal_level.load(), cfg);
    impl_->refresh_heteroinfer_plans(prompt_len);

    // --- Prefill ------------------------------------------------------------
    const std::int64_t prefill_start = now_us();
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    try {
        const std::int32_t max_chunk = static_cast<std::int32_t>(
            std::max<std::uint32_t>(512u, cfg.micro_batch_size));
        std::size_t done = 0;
        std::uint32_t chunk_id = 0;
        while (done < prompt_tokens.size() && !impl_->cancel_flag.load()) {
            const std::int32_t chunk = static_cast<std::int32_t>(
                std::min<std::size_t>(prompt_tokens.size() - done, static_cast<std::size_t>(max_chunk)));
            const std::int64_t t0 = now_us();
            llama_batch batch = llama_batch_get_one(prompt_tokens.data() + done, chunk);
            if (llama_decode(impl_->ctx, batch) != 0) {
                if (err) *err = "llama_decode failed during prefill";
                return false;
            }
            const std::int64_t t1 = now_us();

            TraceEvent ev;
            ev.task_id = chunk_id++;
            ev.accel = (impl_->active_gpu_layers > 0 ||
                        (impl_->op_offload_active && chunk >= 32))
                           ? AcceleratorType::GPU
                           : AcceleratorType::CPU;
            ev.stage = MicroBatchStage::CAUSAL_ATTN;
            ev.enqueue_us = static_cast<std::uint64_t>(std::max<std::int64_t>(0, t0 - prefill_start));
            ev.start_us = static_cast<std::uint64_t>(std::max<std::int64_t>(0, t0 - prefill_start));
            ev.end_us = static_cast<std::uint64_t>(std::max<std::int64_t>(0, t1 - prefill_start));
            impl_->co_optimizer.record_event(ev);

            done += static_cast<std::size_t>(chunk);
        }
    } catch (const std::exception& ex) {
        if (err) *err = std::string("prefill exception: ") + ex.what();
        return false;
    } catch (...) {
        if (err) *err = "unknown prefill exception";
        return false;
    }
#else
    // --- Causal micro-batch prefill DAG (host simulation mode) --------------
    const std::uint32_t n_layers = std::max<std::uint32_t>(1, meta.n_layers);
    ScheduleDag dag = impl_->scheduler.build_prefill_dag(prompt_len, n_layers, plan);
    std::string dag_err;
    if (!dag.validate_causal_dependencies(&dag_err)) {
        if (err) *err = "invalid causal DAG: " + dag_err;
        return false;
    }

    std::atomic<bool> prefill_failed{false};
    std::array<std::atomic<bool>, 3> accel_busy{
        std::atomic<bool>{false}, std::atomic<bool>{false}, std::atomic<bool>{false}};

    auto executor = [&](const MicroBatchTask& task) {
        const std::size_t a = static_cast<std::size_t>(task.assigned_accel);
        accel_busy[a].store(true, std::memory_order_relaxed);
        const std::int64_t t0 = now_us();

        // Host mode: simulate per-task work proportional to token count.
        const std::int64_t work_ns =
            static_cast<std::int64_t>(task.token_count) * 200; // ~0.2 us/token stand-in
        std::this_thread::sleep_for(std::chrono::nanoseconds(std::min<std::int64_t>(work_ns, 5000)));

        const std::int64_t t1 = now_us();
        accel_busy[a].store(false, std::memory_order_relaxed);

        TraceEvent ev;
        ev.task_id = task.task_id;
        ev.accel = task.assigned_accel;
        ev.stage = task.stage;
        ev.enqueue_us = static_cast<std::uint64_t>(std::max<std::int64_t>(0, t0 - prefill_start));
        ev.start_us = static_cast<std::uint64_t>(std::max<std::int64_t>(0, t0 - prefill_start));
        ev.end_us = static_cast<std::uint64_t>(std::max<std::int64_t>(0, t1 - prefill_start));
        impl_->co_optimizer.record_event(ev);
    };

    impl_->scheduler.execute_dag(dag, executor);
    if (prefill_failed.load(std::memory_order_relaxed)) {
        if (err) *err = "llama_decode failed during prefill";
        return false;
    }
#endif
    const std::int64_t prefill_end = now_us();

    // --- Trace-guided co-optimization feedback -----------------------------
    TraceSummary summary = impl_->co_optimizer.analyze_and_drain();
    const bool npu_ok = impl_->npu && impl_->npu->is_available();
    const bool gpu_ok = impl_->caps.vulkan_available || impl_->caps.opencl_available;
    plan = impl_->co_optimizer.co_optimize_plan(plan, summary, npu_ok, gpu_ok);
    impl_->active_plan = plan;

    const double prefill_ms =
        std::max<double>(1e-6, static_cast<double>(prefill_end - prefill_start) / 1000.0);
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (impl_->active_gpu_backend != GpuBackendType::NONE) {
        const float* logits = llama_get_logits_ith(impl_->ctx, -1);
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(impl_->model));
        if (logits && n_vocab > 0) {
            int32_t nan_cnt = 0, inf_cnt = 0, zero_cnt = 0, argmax = 0;
            float max_v = -1e30f;
            for (int32_t i = 0; i < n_vocab; ++i) {
                const float v = logits[i];
                if (std::isnan(v)) ++nan_cnt;
                else if (std::isinf(v)) ++inf_cnt;
                else {
                    if (v == 0.0f) ++zero_cnt;
                    if (v > max_v) { max_v = v; argmax = i; }
                }
            }
            ND_ENG_LOGI("logits[%s]: n=%d nan=%d inf=%d zero=%d max=%.4f argmax=%d first4=[%.3f,%.3f,%.3f,%.3f]",
                        impl_->active_backend_name.c_str(), n_vocab, nan_cnt, inf_cnt, zero_cnt, max_v, argmax,
                        n_vocab > 0 ? logits[0] : 0.0f, n_vocab > 1 ? logits[1] : 0.0f,
                        n_vocab > 2 ? logits[2] : 0.0f, n_vocab > 3 ? logits[3] : 0.0f);
        }
    }
#endif
    impl_->latest_telemetry.prefill_tok_s =
        static_cast<float>(static_cast<double>(prompt_len) / (prefill_ms / 1000.0));
    impl_->latest_telemetry.contention_factor = plan.contention_factor;
    // TraceSummary::util_pct is already expressed in percent (0..100).
    impl_->latest_telemetry.cpu_util_pct = static_cast<float>(summary.util_pct[0]);
    impl_->latest_telemetry.gpu_util_pct = static_cast<float>(summary.util_pct[1]);
    impl_->latest_telemetry.npu_util_pct = static_cast<float>(summary.util_pct[2]);
    impl_->latest_telemetry.active_micro_batch_size = plan.micro_batch_size;

    // --- Decode loop --------------------------------------------------------
    std::string emitted;
    std::uint32_t generated = 0;
    const std::int64_t decode_start = now_us();

    auto stop_hit = [&]() -> bool {
        for (const std::string& s : params.stop_sequences) {
            if (!s.empty() && emitted.size() >= s.size() &&
                emitted.compare(emitted.size() - s.size(), s.size(), s) == 0) {
                return true;
            }
        }
        return false;
    };

#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    // Autoregressive decode with optional speculative drafting.
    std::vector<int32_t> pending_draft;
    const llama_vocab* vocab = llama_model_get_vocab(impl_->model);
    llama_token last = prompt_tokens.empty()
                           ? llama_vocab_bos(vocab)
                           : prompt_tokens.back();
    bool need_decode_last = prompt_tokens.empty();
    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    llama_sampler* sampler = llama_sampler_chain_init(sparams);
    if (params.temperature <= 0.0f) {
        llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
    } else {
        if (params.repeat_penalty != 1.0f ||
            params.frequency_penalty != 0.0f ||
            params.presence_penalty != 0.0f) {
            llama_sampler_chain_add(
                sampler,
                llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), 64,
                                             params.repeat_penalty,
                                             params.frequency_penalty,
                                             params.presence_penalty));
        }
        if (params.top_k > 0) {
            llama_sampler_chain_add(sampler, llama_sampler_init_top_k(params.top_k));
        }
        if (params.top_p > 0.0f && params.top_p < 1.0f) {
            llama_sampler_chain_add(sampler, llama_sampler_init_top_p(params.top_p, 1));
        }
        if (params.min_p > 0.0f && params.min_p < 1.0f) {
            llama_sampler_chain_add(sampler, llama_sampler_init_min_p(params.min_p, 1));
        }
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(params.temperature));
        const std::uint32_t seed = (params.seed >= 0)
                                       ? static_cast<std::uint32_t>(params.seed)
                                       : static_cast<std::uint32_t>(LLAMA_DEFAULT_SEED);
        llama_sampler_chain_add(sampler, llama_sampler_init_dist(seed));
    }

    try {
        while (generated < params.max_tokens &&
               !impl_->cancel_flag.load() && !stop_hit()) {
            std::vector<llama_token> step;
            step.push_back(last);

            // Speculative: draft K tokens with draft model, verify exact prefix.
            if (plan.use_speculative_verify && impl_->draft_ctx && impl_->draft_model &&
                cfg.speculative_decoding && !pending_draft.empty()) {
                std::vector<int32_t> target;
                target.reserve(pending_draft.size());
                for (llama_token d : pending_draft) {
                    if (impl_->cancel_flag.load()) break;
                    if (llama_decode(impl_->ctx, llama_batch_get_one(&d, 1)) != 0) {
                        llama_sampler_free(sampler);
                        if (err) *err = "llama_decode failed during speculative verify";
                        return false;
                    }
                    target.push_back(static_cast<int32_t>(llama_sampler_sample(sampler, impl_->ctx, -1)));
                }
                if (impl_->cancel_flag.load()) {
                    pending_draft.clear();
                    break;
                }
                SpeculativeBatch sb =
                    impl_->scheduler.verify_speculative_tokens(pending_draft, target);
                bool hit_eog = false;
                for (std::size_t i = 0;
                     i < sb.verified_prefix_len && generated < params.max_tokens &&
                     !impl_->cancel_flag.load();
                     ++i) {
                    llama_token t = static_cast<llama_token>(target[i]);
                    if (llama_vocab_is_eog(vocab, t)) {
                        hit_eog = true;
                        break;
                    }
                    char buf[128] = {};
                    const int32_t n = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, /*special=*/false);
                    if (n > 0) {
                        std::string piece(buf, static_cast<std::size_t>(n));
                        emitted += piece;
                        ++generated;
                        if (!cb(piece, false)) {
                            impl_->cancel_flag.store(true);
                            break;
                        }
                    }
                    last = t;
                }
                pending_draft.clear();
                need_decode_last = true;
                if (hit_eog) break;
            } else {
                if (need_decode_last) {
                    llama_batch batch =
                        llama_batch_get_one(step.data(), static_cast<int32_t>(step.size()));
                    if (llama_decode(impl_->ctx, batch) != 0) {
                        llama_sampler_free(sampler);
                        if (err) *err = "llama_decode failed during decode";
                        return false;
                    }
                }
                need_decode_last = true;
                llama_token sampled = llama_sampler_sample(sampler, impl_->ctx, -1);
                if (llama_vocab_is_eog(vocab, sampled)) {
                    break;
                }
                pending_draft.clear();
                if (plan.use_speculative_verify && impl_->draft_ctx) {
                    llama_token d = sampled;
                    for (int k = 0; k < 4; ++k) {
                        if (llama_decode(impl_->draft_ctx, llama_batch_get_one(&d, 1)) != 0) break;
                        d = llama_sampler_sample(sampler, impl_->draft_ctx, -1);
                        pending_draft.push_back(static_cast<int32_t>(d));
                    }
                }

                char buf[128] = {};
                const int32_t n = llama_token_to_piece(vocab, sampled, buf, sizeof(buf), 0, /*special=*/false);
                if (n > 0) {
                    std::string piece(buf, static_cast<std::size_t>(n));
                    emitted += piece;
                    ++generated;
                    if (!cb(piece, false)) {
                        impl_->cancel_flag.store(true);
                        break;
                    }
                }
                last = sampled;
            }
        }
    } catch (const std::exception& ex) {
        llama_sampler_free(sampler);
        if (err) *err = std::string("decode exception: ") + ex.what();
        return false;
    } catch (...) {
        llama_sampler_free(sampler);
        if (err) *err = "unknown decode exception";
        return false;
    }
    llama_sampler_free(sampler);
#else
    // --- Host/smoke-test mode: deterministic simulated tokens --------------
    // Seed derived from model metadata + prompt so runs are reproducible.
    std::uint64_t seed = 0x9E3779B97F4A7C15ull;
    seed ^= static_cast<std::uint64_t>(meta.param_count);
    seed ^= static_cast<std::uint64_t>(meta.n_layers) << 32;
    for (char c : params.prompt) {
        seed = seed * 1099511628211ull ^ static_cast<std::uint64_t>(c);
    }
    if (params.seed >= 0) {
        seed = static_cast<std::uint64_t>(params.seed);
    }
    std::mt19937_64 rng(seed);

    const std::uint32_t vocab = std::max<std::uint32_t>(256, meta.n_embd ? meta.n_embd : 32000);
    while (generated < params.max_tokens &&
           !impl_->cancel_flag.load() && !stop_hit()) {
        // Simulated decode latency: roofline estimate for a 1-token decode step.
        const std::array<float, 3> ratios = {
            1.0f - plan.prefill_gpu_ratio - plan.prefill_npu_ratio,
            plan.prefill_gpu_ratio,
            plan.prefill_npu_ratio};
        const double lat_ms = impl_->roofline.estimate_step_latency_ms(
            meta, 1, prompt_len + generated, 0x1, ratios);
        const std::int64_t sleep_ns =
            static_cast<std::int64_t>(std::min<double>(lat_ms * 1e3, 2.0) * 1e5);
        std::this_thread::sleep_for(std::chrono::nanoseconds(std::max<std::int64_t>(0, sleep_ns)));

        std::ostringstream oss;
        oss << "<tok" << (rng() % vocab) << ">";
        const std::string piece = oss.str();
        emitted += piece;
        ++generated;
        if (!cb(piece, false)) {
            impl_->cancel_flag.store(true);
            break;
        }
    }
#endif

    // Final piece marker (is_final = true), unless cancelled mid-stream.
    const bool cancelled = impl_->cancel_flag.load();
    if (!cancelled) {
        cb("", true);
    }

    // --- Telemetry finalization ---------------------------------------------
    const std::int64_t decode_end = now_us();
    const double decode_ms =
        std::max<double>(1e-6, static_cast<double>(decode_end - decode_start) / 1000.0);
    const std::uint32_t decode_count = std::max<std::uint32_t>(1, generated);
    impl_->latest_telemetry.decode_tok_s =
        static_cast<float>(static_cast<double>(decode_count) / (decode_ms / 1000.0));
    const std::uint64_t live_rss = read_process_rss_bytes();
    impl_->latest_telemetry.ram_used_bytes =
        live_rss > 0
            ? live_rss
            : (meta.estimated_ram_bytes +
               static_cast<std::uint64_t>(meta.kv_cache_bytes_per_token) *
                   static_cast<std::uint64_t>(prompt_len + generated));
    impl_->latest_telemetry.thermal_level = impl_->thermal_level.load();
    (void)wall_ns(); // reserved for future wall-clock telemetry.
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    ND_ENG_LOGI("gen_perf[%s ngl=%d off=%d]: prompt=%u pf=%.2f tok/s gen=%u dc=%.2f tok/s rss=%.1f MiB",
                impl_->active_backend_name.c_str(), impl_->active_gpu_layers,
                impl_->op_offload_active ? 1 : 0, prompt_len,
                impl_->latest_telemetry.prefill_tok_s, generated,
                impl_->latest_telemetry.decode_tok_s,
                static_cast<double>(impl_->latest_telemetry.ram_used_bytes) / (1024.0 * 1024.0));
#endif

    return true;
}

void NoteDreamEngine::cancel_active_generation() {
    impl_->cancel_flag.store(true);
}

// ---------------------------------------------------------------------------
// Embeddings
// ---------------------------------------------------------------------------
std::vector<float> NoteDreamEngine::compute_embeddings(const std::string& text,
                                                          std::string* err) {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    if (!impl_->model_loaded.load()) {
        if (err) *err = "no model loaded";
        return {};
    }

#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (!impl_->ctx || !impl_->model) {
        if (err) *err = "llama context not initialized";
        return {};
    }
    ThreadAffinityGuard emb_affinity_guard;
    if (impl_->threadpool != nullptr && impl_->main_worker_cpu >= 0) {
        pin_current_thread_single_cpu(impl_->main_worker_cpu);
    } else if (impl_->active_cfg.big_core_affinity != 0) {
        pin_current_thread_big_cores(impl_->caps.cpu);
    }

    std::vector<llama_token> tokens;
    tokens.resize(text.size() + 8);
    const int32_t n = llama_tokenize(llama_model_get_vocab(impl_->model), text.c_str(),
                                     static_cast<int32_t>(text.size()),
                                     tokens.data(), static_cast<int32_t>(tokens.size()),
                                     /*add_bos=*/true, /*parse_special=*/true);
    if (n <= 0) {
        if (err) *err = "llama_tokenize failed for embeddings";
        return {};
    }
    tokens.resize(static_cast<std::size_t>(n));

    llama_memory_clear(llama_get_memory(impl_->ctx), /*data=*/false);
    struct EmbeddingsGuard {
        llama_context* ctx;
        explicit EmbeddingsGuard(llama_context* c) : ctx(c) { llama_set_embeddings(ctx, true); }
        ~EmbeddingsGuard() { llama_set_embeddings(ctx, false); }
    } emb_guard(impl_->ctx);

    llama_batch batch =
        llama_batch_get_one(tokens.data(), static_cast<int32_t>(tokens.size()));
    try {
        if (llama_decode(impl_->ctx, batch) != 0) {
            if (err) *err = "llama_decode failed for embeddings";
            return {};
        }
    } catch (const std::exception& ex) {
        if (err) *err = std::string("llama_decode exception for embeddings: ") + ex.what();
        return {};
    } catch (...) {
        if (err) *err = "unknown exception for embeddings";
        return {};
    }

    const int32_t n_embd = llama_model_n_embd(impl_->model);
    const float* emb = nullptr;
    if (impl_->prompt_seq_id != 0) {
        emb = llama_get_embeddings_seq(impl_->ctx, impl_->prompt_seq_id);
    }
    if (!emb) {
        emb = llama_get_embeddings(impl_->ctx);
    }
    if (!emb || n_embd <= 0) {
        if (err) *err = "llama_get_embeddings returned null";
        return {};
    }

    std::vector<float> out(emb, emb + n_embd);
#else
    // Host mode: deterministic pseudo-embedding derived from text hash.
    const std::uint32_t dim = std::max<std::uint32_t>(64, impl_->active_meta.n_embd ?
                                                           impl_->active_meta.n_embd : 384);
    std::uint64_t h = 1469598103934665603ull; // FNV-1a offset basis.
    for (char c : text) {
        h ^= static_cast<std::uint64_t>(c);
        h *= 1099511628211ull;
    }
    std::mt19937_64 rng(h);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> out(dim);
    for (float& f : out) f = dist(rng);
#endif

    // L2 normalization.
    double sq = 0.0;
    for (float f : out) sq += static_cast<double>(f) * static_cast<double>(f);
    const double norm = std::sqrt(sq);
    if (norm > 0.0) {
        const float inv = static_cast<float>(1.0 / norm);
        for (float& f : out) f *= inv;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Telemetry + roofline JSON
// ---------------------------------------------------------------------------
TelemetrySnapshot NoteDreamEngine::get_telemetry() const {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    TelemetrySnapshot snap = impl_->latest_telemetry;
    const std::uint64_t live_rss = read_process_rss_bytes();
    if (live_rss > 0) snap.ram_used_bytes = live_rss;
    return snap;
}

std::string NoteDreamEngine::get_roofline_profile_json() const {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    return impl_->roofline.to_json();
}

// ---------------------------------------------------------------------------
// Concurrent Sidecars (uses SidecarManager's own sidecar_mutex)
// ---------------------------------------------------------------------------
bool NoteDreamEngine::load_sidecar(const SidecarConfig& cfg, std::string* err) {
    return impl_->sidecars.load_slot(cfg, err);
}

void NoteDreamEngine::unload_sidecar(SidecarRole role) {
    impl_->sidecars.unload_slot(role);
}

std::vector<SidecarSlotStatus> NoteDreamEngine::get_sidecar_statuses() const {
    return impl_->sidecars.all_statuses();
}

std::vector<std::vector<float>> NoteDreamEngine::sidecar_embed_batch(
    const std::vector<std::string>& texts, std::string* err) {
    return impl_->sidecars.embed_batch(texts, err);
}

std::vector<RerankScore> NoteDreamEngine::sidecar_rerank(
    const std::string& query, const std::vector<std::string>& documents,
    std::uint32_t top_n, std::string* err) {
    return impl_->sidecars.rerank(query, documents, top_n, err);
}

AudioEncodeResult NoteDreamEngine::sidecar_encode_audio(
    const std::uint8_t* bytes, std::size_t byte_len,
    std::uint32_t sample_rate, bool is_wav, std::string* err) {
    return impl_->sidecars.encode_audio(bytes, byte_len, sample_rate, is_wav, err);
}

// ---------------------------------------------------------------------------
// Interpretability & Steering Vectors
// ---------------------------------------------------------------------------
bool NoteDreamEngine::load_steering_vector(const std::string& path,
                                              float alpha,
                                              std::int32_t layer_start,
                                              std::int32_t layer_end,
                                              bool normalize,
                                              bool enabled,
                                              std::string* out_id,
                                              std::string* err) {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    if (!impl_->steering.load_vector(path, alpha, layer_start, layer_end, normalize, enabled, out_id, err)) {
        return false;
    }
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (impl_->model_loaded.load() && impl_->ctx) {
        return impl_->steering.apply_to_context(
            impl_->ctx, impl_->active_meta.n_embd, impl_->active_meta.n_layers, {}, false, err);
    }
#endif
    return true;
}

bool NoteDreamEngine::update_steering_vector(const std::string& id,
                                                float alpha,
                                                std::int32_t layer_start,
                                                std::int32_t layer_end,
                                                bool normalize,
                                                bool enabled) {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    if (!impl_->steering.update_vector(id, alpha, layer_start, layer_end, normalize, enabled)) {
        return false;
    }
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (impl_->model_loaded.load() && impl_->ctx) {
        return impl_->steering.apply_to_context(
            impl_->ctx, impl_->active_meta.n_embd, impl_->active_meta.n_layers);
    }
#endif
    return true;
}

bool NoteDreamEngine::update_steering_vector_extended(const std::string& id,
                                                         float alpha,
                                                         std::int32_t layer_start,
                                                         std::int32_t layer_end,
                                                         bool normalize,
                                                         bool enabled,
                                                         bool use_rms_scaling,
                                                         float rho) {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    if (!impl_->steering.update_vector_extended(
            id, alpha, layer_start, layer_end, normalize, enabled, use_rms_scaling, rho)) {
        return false;
    }
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (impl_->model_loaded.load() && impl_->ctx) {
        return impl_->steering.apply_to_context(
            impl_->ctx, impl_->active_meta.n_embd, impl_->active_meta.n_layers);
    }
#endif
    return true;
}

bool NoteDreamEngine::remove_steering_vector(const std::string& id) {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    if (!impl_->steering.remove_vector(id)) return false;
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (impl_->model_loaded.load() && impl_->ctx) {
        impl_->steering.apply_to_context(
            impl_->ctx, impl_->active_meta.n_embd, impl_->active_meta.n_layers);
    }
#endif
    return true;
}

void NoteDreamEngine::clear_steering_vectors() {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    impl_->steering.clear_vectors();
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (impl_->model_loaded.load() && impl_->ctx) {
        SteeringEngine::clear_from_context(impl_->ctx);
    }
#endif
}

std::vector<SteeringVectorData> NoteDreamEngine::list_steering_vectors() const {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    return impl_->steering.list_vectors();
}

CaaExtractResult NoteDreamEngine::extract_caa_vector(const CaaExtractRequest& req) {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    if (!impl_->model_loaded.load()) {
        CaaExtractResult r;
        r.error = "no primary model loaded";
        return r;
    }
    ThreadAffinityGuard guard;
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (impl_->threadpool && impl_->main_worker_cpu >= 0) {
        pin_current_thread_single_cpu(impl_->main_worker_cpu);
    }
    CaaExtractResult res = impl_->steering.extract_caa(
        impl_->model, impl_->active_meta.arch, impl_->threadpool,
        impl_->active_cfg.n_threads > 0 ? impl_->active_cfg.n_threads : 4u, req);
    if (res.ok && req.auto_load && impl_->ctx) {
        impl_->steering.apply_to_context(
            impl_->ctx, impl_->active_meta.n_embd, impl_->active_meta.n_layers);
    }
    return res;
#else
    return impl_->steering.extract_caa(nullptr, impl_->active_meta.arch, nullptr, 4u, req);
#endif
}

ActivationProbeResult NoteDreamEngine::probe_activations(const ActivationProbeRequest& req) {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    if (!impl_->model_loaded.load()) {
        ActivationProbeResult r;
        r.error = "no primary model loaded";
        return r;
    }
    ThreadAffinityGuard guard;
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (impl_->threadpool && impl_->main_worker_cpu >= 0) {
        pin_current_thread_single_cpu(impl_->main_worker_cpu);
    }
    return impl_->steering.probe_activations(
        impl_->model, impl_->threadpool,
        impl_->active_cfg.n_threads > 0 ? impl_->active_cfg.n_threads : 4u, req);
#else
    return impl_->steering.probe_activations(nullptr, nullptr, 4u, req);
#endif
}

std::string NoteDreamEngine::extract_contrastive_valence_json(const std::string& req_json) {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    if (!impl_->model_loaded.load()) {
        return "{\"ok\":false,\"error\":\"no primary model loaded\"}";
    }
    ThreadAffinityGuard guard;
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (impl_->threadpool && impl_->main_worker_cpu >= 0) {
        pin_current_thread_single_cpu(impl_->main_worker_cpu);
    }
    std::string err;
    llama_context* ictx = impl_->ensure_interp_context(&err);
    if (!ictx) {
        return std::string("{\"ok\":false,\"error\":\"") + err + "\"}";
    }
    std::string out = InterpLab::extract_contrastive_valence(
        ictx, &impl_->interp_dispatch, impl_->model, impl_->steering, req_json);
    if (impl_->ctx) {
        impl_->steering.apply_to_context(
            impl_->ctx, impl_->active_meta.n_embd, impl_->active_meta.n_layers);
    }
    return out;
#else
    return InterpLab::extract_contrastive_valence(
        nullptr, &impl_->interp_dispatch, nullptr, impl_->steering, req_json);
#endif
}

std::string NoteDreamEngine::run_kv_persistence_json(const std::string& req_json) {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    if (!impl_->model_loaded.load()) {
        return "{\"ok\":false,\"error\":\"no primary model loaded\"}";
    }
    ThreadAffinityGuard guard;
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (impl_->threadpool && impl_->main_worker_cpu >= 0) {
        pin_current_thread_single_cpu(impl_->main_worker_cpu);
    }
    std::string err;
    llama_context* ictx = impl_->ensure_interp_context(&err);
    if (!ictx) {
        return std::string("{\"ok\":false,\"error\":\"") + err + "\"}";
    }
    const std::uint32_t nt = impl_->active_cfg.n_threads > 0 ? impl_->active_cfg.n_threads : 4u;
    return InterpLab::run_kv_persistence_experiment(
        ictx, &impl_->interp_dispatch, impl_->model, impl_->steering,
        impl_->lm_head_projector, nt, req_json);
#else
    return InterpLab::run_kv_persistence_experiment(
        nullptr, &impl_->interp_dispatch, nullptr, impl_->steering,
        impl_->lm_head_projector, 4u, req_json);
#endif
}

std::string NoteDreamEngine::probe_logit_lens_json(const std::string& req_json) {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    if (!impl_->model_loaded.load()) {
        return "{\"ok\":false,\"error\":\"no primary model loaded\"}";
    }
    ThreadAffinityGuard guard;
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (impl_->threadpool && impl_->main_worker_cpu >= 0) {
        pin_current_thread_single_cpu(impl_->main_worker_cpu);
    }
    std::string err;
    llama_context* ictx = impl_->ensure_interp_context(&err);
    if (!ictx) {
        return std::string("{\"ok\":false,\"error\":\"") + err + "\"}";
    }
    const std::uint32_t nt = impl_->active_cfg.n_threads > 0 ? impl_->active_cfg.n_threads : 4u;
    return InterpLab::probe_logit_lens(
        ictx, &impl_->interp_dispatch, impl_->model, impl_->steering,
        impl_->lm_head_projector, nt, req_json);
#else
    return InterpLab::probe_logit_lens(
        nullptr, &impl_->interp_dispatch, nullptr, impl_->steering,
        impl_->lm_head_projector, 4u, req_json);
#endif
}

std::string NoteDreamEngine::analyze_vector_geometry_json(const std::string& req_json) {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    ThreadAffinityGuard guard;
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (impl_->threadpool && impl_->main_worker_cpu >= 0) {
        pin_current_thread_single_cpu(impl_->main_worker_cpu);
    }
    const std::uint32_t nt = impl_->active_cfg.n_threads > 0 ? impl_->active_cfg.n_threads : 4u;
    std::string out = InterpLab::analyze_vector_geometry(
        impl_->model, impl_->steering, impl_->lm_head_projector, nt, req_json);
    if (impl_->model_loaded.load() && impl_->ctx) {
        impl_->steering.apply_to_context(
            impl_->ctx, impl_->active_meta.n_embd, impl_->active_meta.n_layers);
    }
    return out;
#else
    return InterpLab::analyze_vector_geometry(
        nullptr, impl_->steering, impl_->lm_head_projector, 4u, req_json);
#endif
}

std::string NoteDreamEngine::calibrate_dose_json(const std::string& req_json) {
    std::lock_guard<std::mutex> lk(impl_->engine_mutex);
    if (!impl_->model_loaded.load()) {
        return "{\"ok\":false,\"error\":\"no primary model loaded\"}";
    }
    ThreadAffinityGuard guard;
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (impl_->threadpool && impl_->main_worker_cpu >= 0) {
        pin_current_thread_single_cpu(impl_->main_worker_cpu);
    }
    std::string err;
    llama_context* ictx = impl_->ensure_interp_context(&err);
    if (!ictx) {
        return std::string("{\"ok\":false,\"error\":\"") + err + "\"}";
    }
    return InterpLab::calibrate_dose(
        ictx, &impl_->interp_dispatch, impl_->model, impl_->steering, req_json);
#else
    return InterpLab::calibrate_dose(
        nullptr, &impl_->interp_dispatch, nullptr, impl_->steering, req_json);
#endif
}

} // namespace notedream