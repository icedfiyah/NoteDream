// notedream/roofline_model.cpp - Heterogeneous Roofline Model implementation.
// C++20, standard library only. MSVC 2022/2026 + Android NDK Clang 17+ compatible.
#include "notedream/roofline_model.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

namespace notedream {
namespace {

// ---------------------------------------------------------------------------
// Mask helpers: bit0=CPU, bit1=GPU, bit2=NPU.
// ---------------------------------------------------------------------------
constexpr std::uint8_t kMaskCpu = 0x1;
constexpr std::uint8_t kMaskGpu = 0x2;
constexpr std::uint8_t kMaskNpu = 0x4;
constexpr std::uint8_t kMaskAll = 0x7;

inline std::uint8_t mask_of(AcceleratorType a) {
    switch (a) {
        case AcceleratorType::CPU: return kMaskCpu;
        case AcceleratorType::GPU: return kMaskGpu;
        case AcceleratorType::NPU: return kMaskNpu;
    }
    return 0;
}

inline bool mask_has(std::uint8_t m, AcceleratorType a) {
    return (m & mask_of(a)) != 0;
}

inline double clamp01(double v) { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); }

// ---------------------------------------------------------------------------
// Minimal zero-dependency JSON value model + parser.
// ---------------------------------------------------------------------------
struct JValue {
    enum class Kind { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JValue> arr;
    std::vector<std::pair<std::string, JValue>> obj;

    const JValue* find(const char* key) const {
        if (kind != Kind::Object) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
    double as_num(double dflt) const { return kind == Kind::Number ? num : dflt; }
    bool as_bool(bool dflt) const { return kind == Kind::Bool ? b : dflt; }
};

class JParser {
public:
    explicit JParser(const std::string& s) : s_(s), i_(0) {}

    std::optional<JValue> parse() {
        skip_ws();
        JValue v;
        if (!parse_value(v)) return std::nullopt;
        skip_ws();
        if (i_ != s_.size()) return std::nullopt; // Trailing garbage.
        return v;
    }

private:
    const std::string& s_;
    std::size_t i_;
    bool ok_ = true;

    void skip_ws() {
        while (i_ < s_.size()) {
            const char c = s_[i_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++i_;
            else break;
        }
    }

    bool consume(char c) {
        skip_ws();
        if (i_ < s_.size() && s_[i_] == c) { ++i_; return true; }
        ok_ = false;
        return false;
    }

    bool parse_value(JValue& out) {
        skip_ws();
        if (i_ >= s_.size()) { ok_ = false; return false; }
        const char c = s_[i_];
        if (c == '{') return parse_object(out);
        if (c == '[') return parse_array(out);
        if (c == '"') { out.kind = JValue::Kind::String; return parse_string(out.str); }
        if (c == 't' && s_.compare(i_, 4, "true") == 0) {
            i_ += 4; out.kind = JValue::Kind::Bool; out.b = true; return true;
        }
        if (c == 'f' && s_.compare(i_, 5, "false") == 0) {
            i_ += 5; out.kind = JValue::Kind::Bool; out.b = false; return true;
        }
        if (c == 'n' && s_.compare(i_, 4, "null") == 0) {
            i_ += 4; out.kind = JValue::Kind::Null; return true;
        }
        return parse_number(out);
    }

    bool parse_number(JValue& out) {
        const std::size_t start = i_;
        if (i_ < s_.size() && (s_[i_] == '-' || s_[i_] == '+')) ++i_;
        while (i_ < s_.size()) {
            const char c = s_[i_];
            if ((c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E') {
                ++i_;
            } else if ((c == '-' || c == '+') && i_ > start &&
                       (s_[i_ - 1] == 'e' || s_[i_ - 1] == 'E')) {
                ++i_;
            } else {
                break;
            }
        }
        if (i_ == start) { ok_ = false; return false; }
        const std::string tok = s_.substr(start, i_ - start);
        char* end = nullptr;
        const double v = std::strtod(tok.c_str(), &end);
        if (end == tok.c_str()) { ok_ = false; return false; }
        out.kind = JValue::Kind::Number;
        out.num = v;
        return true;
    }

    bool parse_string(std::string& out) {
        if (!consume('"')) return false;
        out.clear();
        while (i_ < s_.size()) {
            const char c = s_[i_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i_ >= s_.size()) break;
                const char e = s_[i_++];
                switch (e) {
                    case 'n': out.push_back('\n'); break;
                    case 't': out.push_back('\t'); break;
                    case 'r': out.push_back('\r'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case '/': out.push_back('/'); break;
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case 'u': {
                        if (i_ + 4 > s_.size()) { ok_ = false; return false; }
                        const std::string hex = s_.substr(i_, 4);
                        i_ += 4;
                        const unsigned long cp = std::strtoul(hex.c_str(), nullptr, 16);
                        if (cp < 0x80) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: ok_ = false; return false;
                }
            } else {
                out.push_back(c);
            }
        }
        ok_ = false;
        return false;
    }

    bool parse_array(JValue& out) {
        if (!consume('[')) return false;
        out.kind = JValue::Kind::Array;
        out.arr.clear();
        skip_ws();
        if (i_ < s_.size() && s_[i_] == ']') { ++i_; return true; }
        while (true) {
            JValue v;
            if (!parse_value(v)) return false;
            out.arr.push_back(std::move(v));
            skip_ws();
            if (i_ < s_.size() && s_[i_] == ',') { ++i_; continue; }
            if (i_ < s_.size() && s_[i_] == ']') { ++i_; return true; }
            ok_ = false;
            return false;
        }
    }

    bool parse_object(JValue& out) {
        if (!consume('{')) return false;
        out.kind = JValue::Kind::Object;
        out.obj.clear();
        skip_ws();
        if (i_ < s_.size() && s_[i_] == '}') { ++i_; return true; }
        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(key)) return false;
            if (!consume(':')) return false;
            JValue v;
            if (!parse_value(v)) return false;
            out.obj.emplace_back(std::move(key), std::move(v));
            skip_ws();
            if (i_ < s_.size() && s_[i_] == ',') { ++i_; continue; }
            if (i_ < s_.size() && s_[i_] == '}') { ++i_; return true; }
            ok_ = false;
            return false;
        }
    }
};

// JSON number formatting: full precision, trimmed for readability.
std::string jnum(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    std::string s(buf);
    if (s.find('.') != std::string::npos &&
        s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
        while (!s.empty() && s.back() == '0') s.pop_back();
        if (!s.empty() && s.back() == '.') s.pop_back();
    }
    return s;
}

std::string caps_json(const char* key, const AcceleratorCaps& c) {
    return std::string("\"") + key + "\":{"
        + "\"peak_gops\":" + jnum(c.peak_gops)
        + ",\"mem_bw_gb_s\":" + jnum(c.mem_bw_gb_s)
        + ",\"dispatch_overhead_us\":" + jnum(c.dispatch_overhead_us)
        + ",\"available\":" + (c.available ? "true" : "false")
        + "}";
}

} // namespace

// ---------------------------------------------------------------------------
// RooflineProfile defaults - Snapdragon 865+ (Note 20 Ultra).
// ---------------------------------------------------------------------------
RooflineProfile RooflineProfile::snapdragon_865_plus_default() {
    RooflineProfile p;

    // 4x Cortex-A77 big cores @ ~2.84 GHz, 2x128-bit FMA => ~45.4 GFLOPS FP32.
    p.cpu.peak_gops = 45.4;
    p.cpu.mem_bw_gb_s = 44.0;
    p.cpu.dispatch_overhead_us = 18.0;
    p.cpu.available = true;

    // Adreno 650 @ ~0.812 GHz, ~2560 GFLOPS FP16 vector throughput.
    p.gpu.peak_gops = 2560.0;
    p.gpu.mem_bw_gb_s = 44.0;
    p.gpu.dispatch_overhead_us = 140.0; // Vulkan command-buffer submit latency.
    p.gpu.available = true;

    // Hexagon 698 DSP (v66 HTA/HVX), ~15 TOPS INT8, heavy HTA graph setup.
    p.npu.peak_gops = 15000.0;
    p.npu.mem_bw_gb_s = 44.0;
    p.npu.dispatch_overhead_us = 420.0; // HTA graph prepare + HVX VTCM fill.
    p.npu.available = true;

    // LPDDR5 contention table, indexed by 3-bit active mask (bit0=CPU,bit1=GPU,bit2=NPU).
    // Single-device subsets keep near-full bus; multi-device subsets share the
    // unified LPDDR5 port and lose bandwidth + retain less compute.
    auto set = [&](std::uint8_t m, double am, double ac) {
        p.subset_contention[m].alpha_mem = am;
        p.subset_contention[m].alpha_compute = ac;
    };
    set(0, 1.00, 1.00); // idle
    set(1, 1.00, 1.00); // CPU only
    set(2, 0.96, 1.00); // GPU only
    set(3, 0.72, 0.88); // CPU + GPU
    set(4, 0.98, 1.00); // NPU only
    set(5, 0.78, 0.90); // CPU + NPU
    set(6, 0.74, 0.90); // GPU + NPU
    set(7, 0.58, 0.80); // CPU + GPU + NPU

    p.thermal_scale = 1.0;
    return p;
}

// ---------------------------------------------------------------------------
// RooflineModel
// ---------------------------------------------------------------------------
RooflineModel::RooflineModel(const RooflineProfile& profile) : profile_(profile) {
    thermal_scale_ = profile.thermal_scale > 0.0 ? profile.thermal_scale : 1.0;
}

double RooflineModel::thermal_derate(ThermalLevel level) {
    switch (level) {
        case ThermalLevel::NONE:      return 1.00;
        case ThermalLevel::LIGHT:     return 0.92;
        case ThermalLevel::MODERATE:  return 0.78;
        case ThermalLevel::SEVERE:    return 0.60;
        case ThermalLevel::CRITICAL:  return 0.42;
        case ThermalLevel::EMERGENCY: return 0.25;
        case ThermalLevel::SHUTDOWN:  return 0.25;
    }
    return 1.0;
}

void RooflineModel::update_thermal(ThermalLevel level) {
    thermal_scale_ = thermal_derate(level);
    profile_.thermal_scale = thermal_scale_;
}

void RooflineModel::update_measured_contention(std::uint8_t active_mask, double observed_alpha_mem) {
    const std::size_t idx = active_mask & kMaskAll;
    if (idx == 0) return;
    const double obs = clamp01(observed_alpha_mem);
    ContentionEntry& e = profile_.subset_contention[idx];
    // EWMA: alpha <- (1-a)*alpha + a*observed, a = 0.25.
    e.alpha_mem = clamp01((1.0 - kEwmaAlpha) * e.alpha_mem + kEwmaAlpha * obs);
    // Compute contention tracks memory contention loosely (shared NoC/LLC).
    e.alpha_compute = clamp01((1.0 - kEwmaAlpha) * e.alpha_compute +
                              kEwmaAlpha * clamp01(0.5 + 0.5 * obs));
}

double RooflineModel::effective_bandwidth_gb_s(std::uint8_t active_mask) const {
    const std::uint8_t m = active_mask & kMaskAll;
    if (m == 0) return 0.0;
    const ContentionEntry& e = profile_.subset_contention[m];
    // Aggregate LPDDR5 bandwidth is 44 GB/s regardless of subset; the subset's
    // alpha_mem is the fraction of that port it actually achieves.
    constexpr double kPortBw = 44.0;
    return kPortBw * e.alpha_mem * thermal_scale_;
}

double RooflineModel::effective_compute_gops(AcceleratorType accel, std::uint8_t active_mask) const {
    const AcceleratorCaps* c = nullptr;
    switch (accel) {
        case AcceleratorType::CPU: c = &profile_.cpu; break;
        case AcceleratorType::GPU: c = &profile_.gpu; break;
        case AcceleratorType::NPU: c = &profile_.npu; break;
    }
    if (!c || !c->available) return 0.0;
    const std::uint8_t m = active_mask & kMaskAll;
    const double ac = (m == 0) ? 1.0 : profile_.subset_contention[m].alpha_compute;
    return c->peak_gops * ac * thermal_scale_;
}

// Total FLOPs for one forward step over `batch_tokens` tokens with `kv_len`
// context: dense matmuls (2 * params * tokens) + causal attention scoring.
double RooflineModel::estimate_flops(const ModelMetadata& meta,
                                     std::uint32_t batch_tokens,
                                     std::uint32_t kv_len) {
    const double tokens = static_cast<double>(batch_tokens);
    const double kv = static_cast<double>(kv_len);
    double flops = 2.0 * static_cast<double>(meta.param_count) * tokens;
    if (meta.n_layers > 0 && meta.n_embd > 0) {
        // QK^T and PV over the full KV window for every token.
        flops += 4.0 * static_cast<double>(meta.n_layers) *
                 static_cast<double>(meta.n_embd) * kv * tokens;
    }
    return flops;
}

double RooflineModel::estimate_kv_bytes(const ModelMetadata& meta, std::uint32_t kv_len) {
    const double kv = static_cast<double>(kv_len);
    if (meta.kv_cache_bytes_per_token > 0) {
        return static_cast<double>(meta.kv_cache_bytes_per_token) * kv;
    }
    if (meta.n_layers > 0 && meta.n_kv_heads > 0 && meta.n_heads > 0 && meta.n_embd > 0) {
        const double head_dim = static_cast<double>(meta.n_embd) /
                                static_cast<double>(meta.n_heads);
        // K and V, F16 (2 bytes) each.
        return 2.0 * 2.0 * static_cast<double>(meta.n_layers) *
               static_cast<double>(meta.n_kv_heads) * head_dim * kv;
    }
    return 0.0;
}

// Latency of one step for a specific subset mask and per-device split ratios.
double RooflineModel::subset_latency_ms(std::uint8_t mask,
                                        const std::array<float, 3>& ratios,
                                        double total_flops,
                                        double total_bytes,
                                        std::uint32_t batch_tokens) const {
    if (mask == 0) return 1e9;

    const double bw = effective_bandwidth_gb_s(mask);
    if (bw <= 0.0) return 1e9;

    const std::array<const AcceleratorCaps*, 3> caps = {&profile_.cpu, &profile_.gpu, &profile_.npu};
    const std::array<AcceleratorType, 3> acc = {
        AcceleratorType::CPU, AcceleratorType::GPU, AcceleratorType::NPU};

    double max_compute_ms = 0.0;
    double max_mem_ms = 0.0;
    double dispatch_us = 0.0;
    double work = 0.0;

    for (std::size_t i = 0; i < 3; ++i) {
        const std::uint8_t bit = static_cast<std::uint8_t>(1u << i);
        if ((mask & bit) == 0) continue;
        const AcceleratorCaps* c = caps[i];
        if (!c || !c->available) continue;

        const double r = clamp01(static_cast<double>(ratios[i]));
        if (r <= 0.0) continue;
        work += r;

        const double gops = effective_compute_gops(acc[i], mask);
        const double f = total_flops * r;
        const double b = total_bytes * r;

        const double compute_ms = (gops > 0.0) ? (f / (gops * 1e9)) * 1e3 : 0.0;
        const double mem_ms = (b / (bw * 1e9)) * 1e3;

        max_compute_ms = std::max(max_compute_ms, compute_ms);
        max_mem_ms = std::max(max_mem_ms, mem_ms);
        dispatch_us = std::max(dispatch_us, c->dispatch_overhead_us);
    }

    if (work <= 0.0) return 1e9;

    // Devices run concurrently on the shared LPDDR5 port: the step time is the
    // slowest device, plus a serialization tax for dispatch + inter-device
    // barrier/sync traffic proportional to the number of active devices.
    const std::size_t n_active = static_cast<std::size_t>(
        (mask & kMaskCpu ? 1 : 0) + (mask & kMaskGpu ? 1 : 0) + (mask & kMaskNpu ? 1 : 0));
    const double sync_ms = (static_cast<double>(n_active) - 1.0) * 0.05;

    const double roof_ms = std::max(max_compute_ms, max_mem_ms);
    const double total = roof_ms + (dispatch_us / 1000.0) + sync_ms;
    (void)batch_tokens;
    return total;
}

double RooflineModel::estimate_step_latency_ms(const ModelMetadata& meta,
                                               std::uint32_t batch_tokens,
                                               std::uint32_t kv_len,
                                               std::uint8_t active_mask,
                                               const std::array<float, 3>& split_ratios) const {
    const std::uint32_t bt = batch_tokens == 0 ? 1 : batch_tokens;
    const double flops = estimate_flops(meta, bt, kv_len);
    const double bytes =
        static_cast<double>(meta.file_size_bytes) + estimate_kv_bytes(meta, kv_len);
    return subset_latency_ms(active_mask, split_ratios, flops, bytes, bt);
}

// ---------------------------------------------------------------------------
// Plan recommendation.
// ---------------------------------------------------------------------------
ExecutionPlan RooflineModel::recommend_execution_plan(const ModelMetadata& meta,
                                                      std::uint32_t prompt_len,
                                                      std::uint32_t kv_len,
                                                      ThermalLevel thermal,
                                                      const EngineConfig& config) const {
    // Work on a thermally derated copy so the caller's profile is untouched.
    RooflineModel m(*this);
    m.update_thermal(thermal);

    ExecutionPlan plan;
    const bool gpu_ok = profile_.gpu.available && config.gpu_backend != GpuBackendType::NONE;
    const bool npu_ok = profile_.npu.available && config.npu_backend != NpuBackendType::NONE;

    auto ratios_for = [&](std::uint8_t mask) {
        std::array<float, 3> r{0.0f, 0.0f, 0.0f};
        double gpu_share = 0.0;
        if (config.n_gpu_layers > 0 && meta.n_layers > 0) {
            gpu_share = clamp01(static_cast<double>(config.n_gpu_layers) /
                                static_cast<double>(meta.n_layers));
        }
        if (mask_has(mask, AcceleratorType::GPU)) gpu_share = std::max(gpu_share, 0.70);
        if (mask_has(mask, AcceleratorType::NPU)) {
            gpu_share = clamp01(gpu_share * (1.0 - clamp01(config.npu_prefill_ratio)));
            r[2] = static_cast<float>(clamp01(config.npu_prefill_ratio));
        }
        r[1] = static_cast<float>(gpu_share);
        r[0] = static_cast<float>(clamp01(1.0 - double(r[1]) - double(r[2])));
        return r;
    };

    // ---- Decode policy (1-token autoregressive, memory-bandwidth bound). ----
    // Multi-device subsets fight over the single LPDDR5 port, so decode sticks
    // to the single available accelerator with the highest effective bandwidth.
    auto pick_decode = [&](std::uint8_t allowed) -> AcceleratorType {
        AcceleratorType best = AcceleratorType::CPU;
        double best_bw = -1.0;
        const std::array<AcceleratorType, 3> order = {
            AcceleratorType::NPU, AcceleratorType::GPU, AcceleratorType::CPU};
        for (AcceleratorType a : order) {
            const std::uint8_t bit = mask_of(a);
            if ((allowed & bit) == 0) continue;
            const AcceleratorCaps* c = (a == AcceleratorType::CPU) ? &profile_.cpu
                                             : (a == AcceleratorType::GPU) ? &profile_.gpu
                                                                           : &profile_.npu;
            if (!c || !c->available) continue;
            const double bw = m.effective_bandwidth_gb_s(bit);
            if (bw > best_bw) { best_bw = bw; best = a; }
        }
        return best;
    };

    // K>=4 speculative verification batches use the parallel NoteDream split.
    plan.use_speculative_verify = config.speculative_decoding;

    switch (config.mode) {
        case ExecutionMode::CPU_ONLY: {
            const std::uint8_t mask = kMaskCpu;
            plan.prefill_cpu_ratio = 1.0f;
            plan.prefill_gpu_ratio = 0.0f;
            plan.prefill_npu_ratio = 0.0f;
            plan.decode_accelerator = AcceleratorType::CPU;
            plan.micro_batch_size = config.micro_batch_size > 0 ? config.micro_batch_size : 32;
            plan.contention_factor =
                1.0f / std::max(1e-6, profile_.subset_contention[mask].alpha_mem);
            return plan;
        }
        case ExecutionMode::GPU_CPU: {
            std::uint8_t mask = kMaskCpu;
            if (gpu_ok) mask |= kMaskGpu;
            const auto r = ratios_for(mask);
            plan.prefill_cpu_ratio = r[0];
            plan.prefill_gpu_ratio = r[1];
            plan.prefill_npu_ratio = 0.0f;
            plan.decode_accelerator = gpu_ok ? AcceleratorType::GPU : AcceleratorType::CPU;
            plan.micro_batch_size = config.micro_batch_size > 0 ? config.micro_batch_size : 64;
            plan.contention_factor =
                1.0f / std::max(1e-6, profile_.subset_contention[mask].alpha_mem);
            return plan;
        }
        case ExecutionMode::CUSTOM_CPU_GPU_NPU: {
            std::uint8_t mask = kMaskCpu;
            if (gpu_ok) mask |= kMaskGpu;
            if (npu_ok) mask |= kMaskNpu;
            const auto r = ratios_for(mask);
            plan.prefill_cpu_ratio = r[0];
            plan.prefill_gpu_ratio = r[1];
            plan.prefill_npu_ratio = r[2];
            plan.decode_accelerator = pick_decode(mask);
            plan.micro_batch_size = config.micro_batch_size > 0 ? config.micro_batch_size : 64;
            plan.contention_factor =
                1.0f / std::max(1e-6, profile_.subset_contention[mask].alpha_mem);
            return plan;
        }
        case ExecutionMode::AUTO_ROOFLINE:
        default:
            break;
    }

    // ---- AUTO_ROOFLINE: search candidate subsets for the lowest-latency
    //      prefill split, then pick a decode accelerator. ----
    const std::uint8_t full_mask =
        static_cast<std::uint8_t>(kMaskCpu | (gpu_ok ? kMaskGpu : 0) | (npu_ok ? kMaskNpu : 0));

    struct Candidate {
        std::uint8_t mask = 0;
        std::array<float, 3> ratios{0.0f, 0.0f, 0.0f};
        std::uint32_t micro_batch = 32;
        double latency_ms = 1e18;
    };

    std::vector<Candidate> cands;
    const std::array<std::uint8_t, 7> masks = {
        kMaskCpu, kMaskGpu, kMaskNpu,
        static_cast<std::uint8_t>(kMaskCpu | kMaskGpu),
        static_cast<std::uint8_t>(kMaskCpu | kMaskNpu),
        static_cast<std::uint8_t>(kMaskGpu | kMaskNpu),
        full_mask};

    const double base_bytes =
        static_cast<double>(meta.file_size_bytes) + estimate_kv_bytes(meta, kv_len);

    for (std::uint8_t mask : masks) {
        if (mask == 0) continue;
        if ((mask & full_mask) != mask) continue; // subset not available
        const auto r = ratios_for(mask);
        const double sum = double(r[0]) + double(r[1]) + double(r[2]);
        if (sum <= 0.0) continue;
        std::array<float, 3> nr{
            static_cast<float>(double(r[0]) / sum),
            static_cast<float>(double(r[1]) / sum),
            static_cast<float>(double(r[2]) / sum)};

        // Search the optimal causal micro-batch size in [32..256].
        double best_per_tok = 1e18;
        std::uint32_t best_mb = 32;
        for (std::uint32_t mb = 32; mb <= 256; mb += 32) {
            const std::uint32_t bt = std::min<std::uint32_t>(mb, prompt_len == 0 ? mb : prompt_len);
            const double lat = m.subset_latency_ms(mask, nr,
                                                   estimate_flops(meta, bt, kv_len),
                                                   base_bytes, bt);
            const double per_tok = lat / static_cast<double>(bt);
            if (per_tok < best_per_tok) { best_per_tok = per_tok; best_mb = mb; }
        }

        Candidate c;
        c.mask = mask;
        c.ratios = nr;
        c.micro_batch = best_mb;
        const std::uint32_t bt = std::min<std::uint32_t>(best_mb, prompt_len == 0 ? best_mb : prompt_len);
        c.latency_ms = m.subset_latency_ms(mask, nr,
                                           estimate_flops(meta, bt, kv_len),
                                           base_bytes, bt) *
                       (static_cast<double>(prompt_len == 0 ? best_mb : prompt_len) /
                        static_cast<double>(bt));
        cands.push_back(c);
    }

    Candidate best;
    best.latency_ms = 1e18;
    for (const auto& c : cands) {
        if (c.latency_ms < best.latency_ms) best = c;
    }
    if (best.latency_ms >= 1e17) {
        // Fallback: CPU-only plan.
        best.mask = kMaskCpu;
        best.ratios = {1.0f, 0.0f, 0.0f};
        best.micro_batch = 32;
    }

    plan.prefill_cpu_ratio = best.ratios[0];
    plan.prefill_gpu_ratio = best.ratios[1];
    plan.prefill_npu_ratio = best.ratios[2];
    plan.micro_batch_size = best.micro_batch;
    plan.decode_accelerator = pick_decode(best.mask);
    plan.contention_factor =
        1.0f / std::max(1e-6, profile_.subset_contention[best.mask].alpha_mem);
    return plan;
}

// ---------------------------------------------------------------------------
// Host calibration: ~20 ms synthetic compute + memory micro-benchmark.
// ---------------------------------------------------------------------------
RooflineProfile RooflineModel::run_host_calibration_benchmark() {
    using clock = std::chrono::steady_clock;

    // --- Compute micro-benchmark: dependent FMA chain over 4 accumulators. ---
    double gops = 0.0;
    {
        std::uint64_t iters = 0;
        double acc0 = 1.0, acc1 = 2.0, acc2 = 3.0, acc3 = 4.0;
        const auto cstart = clock::now();
        while (true) {
            const auto el = std::chrono::duration<double, std::milli>(clock::now() - cstart).count();
            if (el > 10.0) break; // half the budget on compute.
            for (std::uint32_t k = 0; k < 4096; ++k) {
                acc0 = acc0 * 1.000001 + 0.5;
                acc1 = acc1 * 1.000001 + 0.5;
                acc2 = acc2 * 1.000001 + 0.5;
                acc3 = acc3 * 1.000001 + 0.5;
            }
            iters += 4096;
        }
        const auto el = std::chrono::duration<double, std::milli>(clock::now() - cstart).count();
        // 4 FMAs per iteration = 8 flops per iteration.
        if (el > 0.0) gops = (static_cast<double>(iters) * 8.0) / (el / 1e3) / 1e9;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        // Keep the compiler from folding the chain away.
        if (acc0 + acc1 + acc2 + acc3 == -12345.0) profile_.cpu.available = false;
    }

    // --- Memory micro-benchmark: streaming sum over a 4 MB buffer. ---
    double bw = 0.0;
    {
        constexpr std::size_t kBuf = 4u * 1024u * 1024u;
        std::vector<double> buf(kBuf / sizeof(double), 1.0);
        double sink = 0.0;
        std::uint64_t passes = 0;
        const auto mstart = clock::now();
        while (true) {
            const auto el = std::chrono::duration<double, std::milli>(clock::now() - mstart).count();
            if (el > 8.0) break;
            double s = 0.0;
            for (std::size_t i = 0; i + 7 < buf.size(); i += 8) {
                s += buf[i] + buf[i + 1] + buf[i + 2] + buf[i + 3] +
                     buf[i + 4] + buf[i + 5] + buf[i + 6] + buf[i + 7];
            }
            sink += s;
            ++passes;
        }
        const auto el = std::chrono::duration<double, std::milli>(clock::now() - mstart).count();
        if (el > 0.0) bw = (static_cast<double>(passes) * static_cast<double>(kBuf)) /
                           (el / 1e3) / 1e9;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (sink == -98765.0) profile_.cpu.available = false;
    }

    // Blend measured values with the default so a noisy first run does not
    // collapse the profile: 60% measured / 40% default.
    if (gops > 0.0) {
        profile_.cpu.peak_gops = 0.6 * gops + 0.4 * profile_.cpu.peak_gops;
    }
    if (bw > 0.0) {
        // Measured CPU-observable bandwidth is a lower bound on the LPDDR5 port.
        profile_.cpu.mem_bw_gb_s = std::max(bw, 1.0);
    }
    profile_.cpu.available = true;
    // GPU/NPU caps are left as-is (calibrated elsewhere or at defaults).

    return profile_;
}

// ---------------------------------------------------------------------------
// JSON serialization (zero external dependencies).
// ---------------------------------------------------------------------------
std::string RooflineModel::to_json() const {
    std::string out;
    out += "{";
    out += caps_json("cpu", profile_.cpu);
    out += ",";
    out += caps_json("gpu", profile_.gpu);
    out += ",";
    out += caps_json("npu", profile_.npu);
    out += ",\"subset_contention\":[";
    for (std::size_t i = 0; i < profile_.subset_contention.size(); ++i) {
        if (i) out += ",";
        out += "{\"alpha_mem\":" + jnum(profile_.subset_contention[i].alpha_mem) +
               ",\"alpha_compute\":" + jnum(profile_.subset_contention[i].alpha_compute) + "}";
    }
    out += "],";
    out += "\"thermal_scale\":" + jnum(thermal_scale_);
    out += "}";
    return out;
}

std::optional<RooflineProfile> RooflineModel::from_json(const std::string& json) {
    JParser p(json);
    auto root = p.parse();
    if (!root || root->kind != JValue::Kind::Object) return std::nullopt;

    RooflineProfile prof;
    auto read_caps = [&](const char* key, AcceleratorCaps& c) -> bool {
        const JValue* v = root->find(key);
        if (!v || v->kind != JValue::Kind::Object) return false;
        const JValue* pg = v->find("peak_gops");
        const JValue* bwv = v->find("mem_bw_gb_s");
        const JValue* dp = v->find("dispatch_overhead_us");
        const JValue* av = v->find("available");
        if (!pg || !bwv || !dp || !av) return false;
        c.peak_gops = pg->as_num(c.peak_gops);
        c.mem_bw_gb_s = bwv->as_num(c.mem_bw_gb_s);
        c.dispatch_overhead_us = dp->as_num(c.dispatch_overhead_us);
        c.available = av->as_bool(c.available);
        return true;
    };

    if (!read_caps("cpu", prof.cpu)) return std::nullopt;
    if (!read_caps("gpu", prof.gpu)) return std::nullopt;
    if (!read_caps("npu", prof.npu)) return std::nullopt;

    const JValue* sc = root->find("subset_contention");
    if (sc && sc->kind == JValue::Kind::Array) {
        const std::size_t n = std::min<std::size_t>(sc->arr.size(), prof.subset_contention.size());
        for (std::size_t i = 0; i < n; ++i) {
            const JValue& e = sc->arr[i];
            if (e.kind != JValue::Kind::Object) return std::nullopt;
            const JValue* am = e.find("alpha_mem");
            const JValue* ac = e.find("alpha_compute");
            if (!am || !ac) return std::nullopt;
            prof.subset_contention[i].alpha_mem = clamp01(am->as_num(1.0));
            prof.subset_contention[i].alpha_compute = clamp01(ac->as_num(1.0));
        }
    } else {
        prof.subset_contention = RooflineProfile::snapdragon_865_plus_default().subset_contention;
    }

    const JValue* ts = root->find("thermal_scale");
    prof.thermal_scale = ts ? ts->as_num(1.0) : 1.0;
    if (prof.thermal_scale <= 0.0) prof.thermal_scale = 1.0;

    return prof;
}

} // namespace notedream