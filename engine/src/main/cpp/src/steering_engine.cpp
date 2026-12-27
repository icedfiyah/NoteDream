// notedream/steering_engine.cpp - Multi-vector control vector mixer,
// on-device CAA extractor (cb_eval l_out-%d), and residual activation probe.

#include "notedream/steering_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <sstream>

#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#endif

#include <nlohmann/json.hpp>

namespace notedream {
namespace {

inline std::int64_t now_us() {
    using namespace std::chrono;
    return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

std::string basename_of(const std::string& p) {
    const std::size_t pos = p.find_last_of("/\\");
    return pos == std::string::npos ? p : p.substr(pos + 1);
}

void l2_normalize_vec(std::vector<float>& v) {
    double sq = 0.0;
    for (float x : v) sq += static_cast<double>(x) * static_cast<double>(x);
    const double n = std::sqrt(sq);
    if (n > 1e-12) {
        const float inv = static_cast<float>(1.0 / n);
        for (float& x : v) x *= inv;
    }
}

float l2_norm_of(const std::vector<float>& v) {
    double sq = 0.0;
    for (float x : v) sq += static_cast<double>(x) * static_cast<double>(x);
    return static_cast<float>(std::sqrt(sq));
}

float cosine_of(const std::vector<float>& a, const std::vector<float>& b) {
    const std::size_t n = std::min(a.size(), b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    return denom > 1e-12 ? static_cast<float>(dot / denom) : 0.0f;
}

bool load_json_cvec(const std::string& path, SteeringVectorData& out, std::string* err) {
    std::ifstream in(path);
    if (!in) {
        if (err) *err = "failed to open JSON steering vector: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const nlohmann::json j = nlohmann::json::parse(ss.str(), nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
        if (err) *err = "invalid JSON in steering vector: " + path;
        return false;
    }

    out.name = j.value("name", std::string());
    if (out.name.empty()) out.name = basename_of(path);
    out.model_hint = j.value("model_hint", std::string());
    out.method = j.value("method", std::string());
    out.pooling = j.value("pooling", std::string());
    out.neutral_pca_k = j.value("neutral_pca_k", 0);

    if (!j.contains("directions") || !j["directions"].is_object()) {
        if (err) *err = "JSON missing \"directions\" object";
        return false;
    }

    for (auto it = j["directions"].begin(); it != j["directions"].end(); ++it) {
        if (!it.value().is_array()) continue;
        char* endp = nullptr;
        const long layer_l = std::strtol(it.key().c_str(), &endp, 10);
        if (endp == it.key().c_str() || *endp != '\0' || layer_l < 0) continue;
        const std::int32_t layer_idx = static_cast<std::int32_t>(layer_l);

        std::vector<float> vals;
        vals.reserve(it.value().size());
        for (const auto& elem : it.value()) {
            if (!elem.is_number()) continue;
            const float v = elem.get<float>();
            vals.push_back(std::isfinite(v) ? v : 0.0f);
        }
        if (!vals.empty()) {
            if (out.n_embd == 0) out.n_embd = static_cast<std::uint32_t>(vals.size());
            if (vals.size() == out.n_embd) {
                out.directions[layer_idx] = std::move(vals);
                out.n_layers = std::max<std::uint32_t>(out.n_layers, static_cast<std::uint32_t>(layer_idx + 1));
            }
        }
    }

    if (j.contains("neutral_rms") && j["neutral_rms"].is_object()) {
        for (auto it = j["neutral_rms"].begin(); it != j["neutral_rms"].end(); ++it) {
            if (!it.value().is_number()) continue;
            char* endp = nullptr;
            const long layer_l = std::strtol(it.key().c_str(), &endp, 10);
            if (endp == it.key().c_str() || *endp != '\0' || layer_l < 0) continue;
            const float r = it.value().get<float>();
            if (std::isfinite(r) && r > 0.0f) {
                out.neutral_rms[static_cast<std::int32_t>(layer_l)] = r;
            }
        }
    }

    if (out.directions.empty()) {
        if (err) *err = "no valid layer directions parsed from JSON";
        return false;
    }
    return true;
}

#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
bool load_gguf_cvec(const std::string& path, SteeringVectorData& out, std::string* err) {
    ggml_context* gctx = nullptr;
    gguf_init_params gp{false, &gctx};
    gguf_context* ctx = gguf_init_from_file(path.c_str(), gp);
    if (!ctx || !gctx) {
        if (ctx) gguf_free(ctx);
        if (gctx) ggml_free(gctx);
        if (err) *err = "gguf_init_from_file failed for " + path;
        return false;
    }

    const int64_t hint_id = gguf_find_key(ctx, "controlvector.model_hint");
    if (hint_id >= 0 && gguf_get_kv_type(ctx, hint_id) == GGUF_TYPE_STRING) {
        out.model_hint = gguf_get_val_str(ctx, hint_id);
    }
    const int64_t method_id = gguf_find_key(ctx, "controlvector.method");
    if (method_id >= 0 && gguf_get_kv_type(ctx, method_id) == GGUF_TYPE_STRING) {
        out.method = gguf_get_val_str(ctx, method_id);
    }
    const int64_t pooling_id = gguf_find_key(ctx, "controlvector.pooling");
    if (pooling_id >= 0 && gguf_get_kv_type(ctx, pooling_id) == GGUF_TYPE_STRING) {
        out.pooling = gguf_get_val_str(ctx, pooling_id);
    }
    const int64_t pcak_id = gguf_find_key(ctx, "controlvector.neutral_pca_k");
    if (pcak_id >= 0) {
        const gguf_type kt = gguf_get_kv_type(ctx, pcak_id);
        if (kt == GGUF_TYPE_INT32) out.neutral_pca_k = gguf_get_val_i32(ctx, pcak_id);
        else if (kt == GGUF_TYPE_UINT32) out.neutral_pca_k = static_cast<std::int32_t>(gguf_get_val_u32(ctx, pcak_id));
    }
    const int64_t rms_id = gguf_find_key(ctx, "controlvector.neutral_rms");
    if (rms_id >= 0 && gguf_get_kv_type(ctx, rms_id) == GGUF_TYPE_ARRAY &&
        gguf_get_arr_type(ctx, rms_id) == GGUF_TYPE_FLOAT32) {
        const std::size_t n_rms = gguf_get_arr_n(ctx, rms_id);
        const float* arr = static_cast<const float*>(gguf_get_arr_data(ctx, rms_id));
        if (arr) {
            for (std::size_t i = 0; i < n_rms; ++i) {
                if (std::isfinite(arr[i]) && arr[i] > 0.0f) {
                    out.neutral_rms[static_cast<std::int32_t>(i)] = arr[i];
                }
            }
        }
    }

    const int64_t n_tensors = gguf_get_n_tensors(ctx);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char* tname = gguf_get_tensor_name(ctx, i);
        if (!tname) continue;
        std::string name_s(tname);
        if (name_s.compare(0, 10, "direction.") != 0) continue;
        const char* num_ptr = name_s.c_str() + 10;
        if (!std::isdigit(static_cast<unsigned char>(*num_ptr))) continue;
        char* endp = nullptr;
        const long il_l = std::strtol(num_ptr, &endp, 10);
        if (endp == num_ptr || *endp != '\0' || il_l < 0) continue;
        const std::int32_t il = static_cast<std::int32_t>(il_l);
        ggml_tensor* t = ggml_get_tensor(gctx, tname);
        if (!t || t->type != GGML_TYPE_F32 || !t->data) continue;
        const std::size_t n_elem = static_cast<std::size_t>(t->ne[0]);
        if (n_elem == 0) continue;
        if (out.n_embd == 0) out.n_embd = static_cast<std::uint32_t>(n_elem);
        if (n_elem != out.n_embd) continue;
        std::vector<float> vec(n_elem);
        std::memcpy(vec.data(), t->data, n_elem * sizeof(float));
        for (float& x : vec) {
            if (!std::isfinite(x)) x = 0.0f;
        }
        out.directions[il] = std::move(vec);
        out.n_layers = std::max<std::uint32_t>(out.n_layers, static_cast<std::uint32_t>(il + 1));
    }

    gguf_free(ctx);
    ggml_free(gctx);

    if (out.directions.empty()) {
        if (err) *err = "no direction.<il> F32 tensors found in GGUF";
        return false;
    }
    out.name = basename_of(path);
    return true;
}

struct ResidualCapture {
    std::int32_t n_embd = 0;
    std::int32_t n_layers = 0;
    std::map<std::int32_t, std::vector<float>> layer_out;
    std::vector<float> result_norm;
};

bool probe_eval_cb(struct ggml_tensor* t, bool ask, void* user_data) {
    auto* cap = static_cast<ResidualCapture*>(user_data);
    if (!t || !cap) return !ask;
    const char* name = ggml_get_name(t);
    if (!name || name[0] == '\0') return !ask;

    const bool is_l_out = (std::strncmp(name, "l_out-", 6) == 0);
    const bool is_res_norm = (std::strcmp(name, "result_norm") == 0);
    if (ask) {
        return is_l_out || is_res_norm;
    }

    if ((is_l_out || is_res_norm) && t->type == GGML_TYPE_F32 &&
        cap->n_embd > 0 && t->ne[0] == cap->n_embd && t->ne[1] >= 1) {
        const std::size_t row_bytes = static_cast<std::size_t>(cap->n_embd) * sizeof(float);
        const std::size_t last_tok_off = static_cast<std::size_t>(t->ne[1] - 1) * row_bytes;
        std::vector<float> vec(static_cast<std::size_t>(cap->n_embd));
        ggml_backend_tensor_get(t, vec.data(), last_tok_off, row_bytes);
        if (is_l_out) {
            const std::int32_t il = std::atoi(name + 6);
            cap->layer_out[il] = std::move(vec);
        } else {
            cap->result_norm = std::move(vec);
        }
    }
    return true;
}
#endif

} // namespace

bool SteeringEngine::load_vector(const std::string& path,
                                 float alpha,
                                 std::int32_t layer_start,
                                 std::int32_t layer_end,
                                 bool normalize,
                                 bool enabled,
                                 std::string* out_id,
                                 std::string* err) {
    SteeringVectorData data;
    data.path = path;
    data.alpha = alpha;
    data.layer_start = std::max<std::int32_t>(0, layer_start);
    data.layer_end = layer_end;
    data.normalize = normalize;
    data.enabled = enabled;

    const bool is_json = path.size() >= 5 && path.compare(path.size() - 5, 5, ".json") == 0;
    bool ok = false;
    if (is_json) {
        ok = load_json_cvec(path, data, err);
    } else {
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
        ok = load_gguf_cvec(path, data, err);
#else
        if (err) *err = "GGUF control vectors require llama.cpp build";
        return false;
#endif
    }
    if (!ok) return false;

    if (data.layer_end < 0 && data.n_layers > 1) {
        data.layer_end = static_cast<std::int32_t>(data.n_layers - 1);
    }
    data.id = "sv_" + std::to_string(next_id_++);
    if (out_id) *out_id = data.id;

    // Replace existing entry with same path if reloaded
    for (auto& existing : vectors_) {
        if (existing.path == path) {
            data.id = existing.id;
            if (out_id) *out_id = data.id;
            existing = std::move(data);
            return true;
        }
    }
    vectors_.push_back(std::move(data));
    return true;
}

bool SteeringEngine::update_vector(const std::string& id,
                                   float alpha,
                                   std::int32_t layer_start,
                                   std::int32_t layer_end,
                                   bool normalize,
                                   bool enabled) {
    for (auto& v : vectors_) {
        if (v.id == id || v.name == id) {
            v.alpha = alpha;
            v.layer_start = std::max<std::int32_t>(0, layer_start);
            v.layer_end = layer_end;
            v.normalize = normalize;
            v.enabled = enabled;
            return true;
        }
    }
    return false;
}

bool SteeringEngine::update_vector_extended(const std::string& id,
                                            float alpha,
                                            std::int32_t layer_start,
                                            std::int32_t layer_end,
                                            bool normalize,
                                            bool enabled,
                                            bool use_rms_scaling,
                                            float rho) {
    for (auto& v : vectors_) {
        if (v.id == id || v.name == id) {
            v.alpha = alpha;
            v.layer_start = std::max<std::int32_t>(0, layer_start);
            v.layer_end = layer_end;
            v.normalize = normalize;
            v.enabled = enabled;
            v.use_rms_scaling = use_rms_scaling;
            v.rho = std::isfinite(rho) ? rho : 0.30f;
            return true;
        }
    }
    return false;
}

bool SteeringEngine::remove_vector(const std::string& id) {
    const auto old_sz = vectors_.size();
    vectors_.erase(
        std::remove_if(vectors_.begin(), vectors_.end(), [&](const SteeringVectorData& v) {
            return v.id == id || v.name == id;
        }),
        vectors_.end());
    return vectors_.size() != old_sz;
}

void SteeringEngine::clear_vectors() {
    vectors_.clear();
}

std::vector<SteeringVectorData> SteeringEngine::list_vectors() const {
    return vectors_;
}

const SteeringVectorData* SteeringEngine::find_vector(const std::string& id) const {
    for (const auto& v : vectors_) {
        if (v.id == id || v.name == id) return &v;
    }
    return nullptr;
}

std::string SteeringEngine::register_vector(SteeringVectorData vec) {
    if (vec.id.empty()) {
        vec.id = "sv_" + std::to_string(next_id_++);
    }
    if (!vec.path.empty()) {
        for (auto& existing : vectors_) {
            if (existing.path == vec.path) {
                vec.id = existing.id;
                existing = std::move(vec);
                return existing.id;
            }
        }
    }
    const std::string assigned = vec.id;
    vectors_.push_back(std::move(vec));
    return assigned;
}

bool SteeringEngine::save_gguf_cvec(const SteeringVectorData& vec,
                                    const std::string& path,
                                    std::string* err) {
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (vec.directions.empty() || vec.n_embd == 0) {
        if (err) *err = "cannot save empty control vector";
        return false;
    }
    gguf_context* gctx = gguf_init_empty();
    ggml_init_params mp{ggml_tensor_overhead() * (vec.directions.size() + 8), nullptr, true};
    ggml_context* mctx = ggml_init(mp);
    if (!gctx || !mctx) {
        if (gctx) gguf_free(gctx);
        if (mctx) ggml_free(mctx);
        if (err) *err = "failed to allocate GGUF writer context";
        return false;
    }

    const std::int32_t layer_count = static_cast<std::int32_t>(
        vec.n_layers > 0 ? vec.n_layers : vec.directions.rbegin()->first + 1);
    gguf_set_val_str(gctx, "general.architecture", "controlvector");
    gguf_set_val_str(gctx, "controlvector.model_hint",
                     vec.model_hint.empty() ? "unknown" : vec.model_hint.c_str());
    gguf_set_val_i32(gctx, "controlvector.layer_count", layer_count);
    if (!vec.method.empty()) {
        gguf_set_val_str(gctx, "controlvector.method", vec.method.c_str());
    }
    if (!vec.pooling.empty()) {
        gguf_set_val_str(gctx, "controlvector.pooling", vec.pooling.c_str());
    }
    if (vec.neutral_pca_k > 0) {
        gguf_set_val_i32(gctx, "controlvector.neutral_pca_k", vec.neutral_pca_k);
    }
    if (!vec.neutral_rms.empty() && layer_count > 0) {
        std::vector<float> rms_arr(static_cast<std::size_t>(layer_count), 0.0f);
        for (const auto& rkv : vec.neutral_rms) {
            if (rkv.first >= 0 && rkv.first < layer_count && std::isfinite(rkv.second)) {
                rms_arr[static_cast<std::size_t>(rkv.first)] = rkv.second;
            }
        }
        gguf_set_arr_data(gctx, "controlvector.neutral_rms", GGUF_TYPE_FLOAT32,
                          rms_arr.data(), rms_arr.size());
    }

    for (const auto& kv : vec.directions) {
        if (kv.first < 0 || kv.second.size() != vec.n_embd) continue;
        ggml_tensor* t = ggml_new_tensor_1d(mctx, GGML_TYPE_F32, static_cast<int64_t>(vec.n_embd));
        ggml_format_name(t, "direction.%d", kv.first);
        t->data = const_cast<float*>(kv.second.data());
        gguf_add_tensor(gctx, t);
    }

    const bool ok = gguf_write_to_file(gctx, path.c_str(), false);
    gguf_free(gctx);
    ggml_free(mctx);
    if (!ok && err) *err = "gguf_write_to_file failed for " + path;
    return ok;
#else
    (void)vec; (void)path;
    if (err) *err = "GGUF control vector saving requires llama.cpp build";
    return false;
#endif
}

bool SteeringEngine::apply_to_context(llama_context* ctx,
                                      std::uint32_t model_n_embd,
                                      std::uint32_t model_n_layers,
                                      const std::vector<SteeringOverride>& overrides,
                                      bool disable_defaults,
                                      std::string* err) const {
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (!ctx || model_n_embd == 0 || model_n_layers <= 1) return false;

    const std::int32_t max_il = static_cast<std::int32_t>(model_n_layers - 1);
    std::vector<float> flat(static_cast<std::size_t>(model_n_embd) * max_il, 0.0f);
    std::int32_t il_start = max_il + 1;
    std::int32_t il_end = 0;
    bool any_active = false;

    for (const auto& v : vectors_) {
        if (v.n_embd != model_n_embd) continue;

        float eff_alpha = v.alpha;
        std::int32_t eff_start = std::max<std::int32_t>(1, v.layer_start);
        std::int32_t eff_end = (v.layer_end >= 0) ? std::min(max_il, v.layer_end) : max_il;
        bool use_vec = !disable_defaults && v.enabled;

        for (const auto& ov : overrides) {
            if (ov.id == v.id || ov.id == v.name) {
                use_vec = true;
                eff_alpha = ov.alpha;
                if (ov.layer_start >= 1) eff_start = ov.layer_start;
                if (ov.layer_end >= 1) eff_end = std::min(max_il, ov.layer_end);
                break;
            }
        }
        if (!use_vec || !std::isfinite(eff_alpha) || std::fabs(eff_alpha) < 1e-6f || eff_start > eff_end) continue;

        for (std::int32_t il = eff_start; il <= eff_end; ++il) {
            auto it = v.directions.find(il);
            if (it == v.directions.end() || it->second.size() != model_n_embd) continue;
            float scale = eff_alpha;
            if (v.use_rms_scaling) {
                auto rit = v.neutral_rms.find(il);
                if (rit != v.neutral_rms.end() && std::isfinite(rit->second) && rit->second > 0.0f) {
                    const float norm = l2_norm_of(it->second);
                    if (!std::isfinite(norm) || norm <= 1e-8f) continue;
                    scale = (eff_alpha * v.rho * rit->second) / norm;
                } else if (v.normalize) {
                    const float norm = l2_norm_of(it->second);
                    if (!std::isfinite(norm) || norm <= 1e-8f) continue;
                    scale /= norm;
                }
            } else if (v.normalize) {
                const float norm = l2_norm_of(it->second);
                if (!std::isfinite(norm) || norm <= 1e-8f) continue;
                scale /= norm;
            }
            if (!std::isfinite(scale)) continue;
            float* dst = flat.data() + static_cast<std::size_t>(il - 1) * model_n_embd;
            for (std::uint32_t d = 0; d < model_n_embd; ++d) {
                const float val = it->second[d];
                if (std::isfinite(val)) {
                    const float contrib = val * scale;
                    if (std::isfinite(contrib)) {
                        dst[d] += contrib;
                    }
                }
            }
            il_start = std::min(il_start, il);
            il_end = std::max(il_end, il);
            any_active = true;
        }
    }

    if (!any_active) {
        clear_from_context(ctx);
        return true;
    }
    bool any_nonzero = false;
    for (float& v : flat) {
        if (!std::isfinite(v)) {
            v = 0.0f;
        } else if (v != 0.0f) {
            any_nonzero = true;
        }
    }
    if (!any_nonzero) {
        clear_from_context(ctx);
        return true;
    }
    const int32_t rc = llama_set_adapter_cvec(
        ctx, flat.data(), flat.size(), static_cast<int32_t>(model_n_embd), il_start, il_end);
    if (rc != 0) {
        if (err) *err = "llama_set_adapter_cvec failed rc=" + std::to_string(rc);
        return false;
    }
    return true;
#else
    (void)ctx; (void)model_n_embd; (void)model_n_layers; (void)overrides; (void)disable_defaults; (void)err;
    return true;
#endif
}

void SteeringEngine::clear_from_context(llama_context* ctx) {
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (ctx) {
        llama_set_adapter_cvec(ctx, nullptr, 0, 0, -1, -1);
    }
#else
    (void)ctx;
#endif
}

CaaExtractResult SteeringEngine::extract_caa(llama_model* model,
                                             const std::string& model_arch,
                                             ggml_threadpool* threadpool,
                                             std::uint32_t n_threads,
                                             const CaaExtractRequest& req) {
    CaaExtractResult res;
    const std::int64_t t0 = now_us();
    if (req.pairs.empty()) {
        res.error = "CAA requires at least one positive/negative prompt pair";
        return res;
    }

#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (!model) {
        res.error = "no primary model loaded";
        return res;
    }
    const std::uint32_t n_embd = static_cast<std::uint32_t>(llama_model_n_embd(model));
    const std::uint32_t n_layers = static_cast<std::uint32_t>(llama_model_n_layer(model));
    if (n_embd == 0 || n_layers <= 1) {
        res.error = "invalid model dimensions for CAA";
        return res;
    }

    ResidualCapture cap;
    cap.n_embd = static_cast<std::int32_t>(n_embd);
    cap.n_layers = static_cast<std::int32_t>(n_layers);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 512;
    cp.n_ubatch = 256;
    cp.n_threads = static_cast<int32_t>(std::max<std::uint32_t>(1u, n_threads));
    cp.n_threads_batch = cp.n_threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval = probe_eval_cb;
    cp.cb_eval_user_data = &cap;

    llama_context* pctx = nullptr;
    try {
        pctx = llama_init_from_model(model, cp);
    } catch (const std::exception& ex) {
        res.error = std::string("CAA probe context init failed: ") + ex.what();
        return res;
    } catch (...) {
        res.error = "CAA probe context init failed";
        return res;
    }
    if (!pctx) {
        res.error = "failed to allocate temporary CAA probe context";
        return res;
    }
    if (threadpool) {
        llama_attach_threadpool(pctx, threadpool, threadpool);
    }

    const llama_vocab* vocab = llama_model_get_vocab(model);
    auto run_prompt = [&](const std::string& prompt, std::map<std::int32_t, std::vector<float>>& out_layers) -> bool {
        try {
            std::vector<llama_token> toks(prompt.size() + 16);
            int32_t n = llama_tokenize(vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
                                       toks.data(), static_cast<int32_t>(toks.size()), true, true);
            if (n <= 0) return false;
            if (n > 480) n = 480;
            toks.resize(static_cast<std::size_t>(n));
            cap.layer_out.clear();
            cap.result_norm.clear();
            llama_memory_clear(llama_get_memory(pctx), false);
            if (llama_decode(pctx, llama_batch_get_one(toks.data(), n)) != 0) return false;
            out_layers = cap.layer_out;
            return !out_layers.empty();
        } catch (...) {
            return false;
        }
    };

    const std::int32_t il_s = std::max<std::int32_t>(1, req.layer_start);
    const std::int32_t il_e = (req.layer_end >= 1)
        ? std::min<std::int32_t>(static_cast<std::int32_t>(n_layers - 1), req.layer_end)
        : static_cast<std::int32_t>(n_layers - 1);

    SteeringVectorData cvec;
    cvec.name = req.name.empty() ? "caa_vector" : req.name;
    cvec.path = req.output_path;
    cvec.model_hint = model_arch;
    cvec.n_embd = n_embd;
    cvec.n_layers = n_layers;
    cvec.alpha = req.initial_alpha;
    cvec.layer_start = il_s;
    cvec.layer_end = il_e;
    cvec.normalize = req.normalize;
    cvec.enabled = true;

    for (std::int32_t il = 1; il < static_cast<std::int32_t>(n_layers); ++il) {
        cvec.directions[il].assign(n_embd, 0.0f);
    }

    std::uint32_t valid_pairs = 0;
    for (const auto& pair : req.pairs) {
        std::map<std::int32_t, std::vector<float>> pos_map, neg_map;
        if (!run_prompt(pair.positive, pos_map) || !run_prompt(pair.negative, neg_map)) {
            continue;
        }
        for (std::int32_t il = 1; il < static_cast<std::int32_t>(n_layers); ++il) {
            auto ip = pos_map.find(il);
            auto in = neg_map.find(il);
            if (ip == pos_map.end() || in == neg_map.end()) continue;
            auto& dst = cvec.directions[il];
            for (std::uint32_t d = 0; d < n_embd; ++d) {
                dst[d] += (ip->second[d] - in->second[d]);
            }
        }
        ++valid_pairs;
    }

    llama_detach_threadpool(pctx);
    llama_free(pctx);

    if (valid_pairs == 0) {
        res.error = "failed to capture residual activations for prompt pairs";
        return res;
    }

    const float inv_pairs = 1.0f / static_cast<float>(valid_pairs);
    for (auto& kv : cvec.directions) {
        for (float& x : kv.second) x *= inv_pairs;
        if (req.normalize) l2_normalize_vec(kv.second);
    }

    if (!req.output_path.empty()) {
        if (!save_gguf_cvec(cvec, req.output_path, &res.error)) {
            return res;
        }
    }

    cvec.id = "sv_" + std::to_string(next_id_++);
    res.id = cvec.id;
    if (req.auto_load) {
        vectors_.push_back(std::move(cvec));
    }

    res.ok = true;
    res.output_path = req.output_path;
    res.n_embd = n_embd;
    res.n_layers = n_layers;
    res.pair_count = valid_pairs;
    res.latency_ms = static_cast<double>(now_us() - t0) / 1000.0;
    return res;
#else
    (void)model; (void)model_arch; (void)threadpool; (void)n_threads;
    res.ok = true;
    res.n_embd = 2048;
    res.n_layers = 36;
    res.pair_count = static_cast<std::uint32_t>(req.pairs.size());
    res.latency_ms = static_cast<double>(now_us() - t0) / 1000.0;
    return res;
#endif
}

ActivationProbeResult SteeringEngine::probe_activations(llama_model* model,
                                                      ggml_threadpool* threadpool,
                                                      std::uint32_t n_threads,
                                                      const ActivationProbeRequest& req) const {
    ActivationProbeResult res;
    const std::int64_t t0 = now_us();

#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (!model) {
        res.error = "no primary model loaded";
        return res;
    }
    const std::uint32_t n_embd = static_cast<std::uint32_t>(llama_model_n_embd(model));
    const std::uint32_t n_layers = static_cast<std::uint32_t>(llama_model_n_layer(model));

    ResidualCapture cap;
    cap.n_embd = static_cast<std::int32_t>(n_embd);
    cap.n_layers = static_cast<std::int32_t>(n_layers);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 512;
    cp.n_ubatch = 256;
    cp.n_threads = static_cast<int32_t>(std::max<std::uint32_t>(1u, n_threads));
    cp.n_threads_batch = cp.n_threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval = probe_eval_cb;
    cp.cb_eval_user_data = &cap;

    llama_context* pctx = nullptr;
    try {
        pctx = llama_init_from_model(model, cp);
    } catch (const std::exception& ex) {
        res.error = std::string("probe context init failed: ") + ex.what();
        return res;
    } catch (...) {
        res.error = "probe context init failed";
        return res;
    }
    if (!pctx) {
        res.error = "failed to allocate temporary probe context";
        return res;
    }
    if (threadpool) {
        llama_attach_threadpool(pctx, threadpool, threadpool);
    }

    if (req.apply_steering && !vectors_.empty()) {
        std::string steer_err;
        if (apply_to_context(pctx, n_embd, n_layers, {}, false, &steer_err)) {
            res.steering_applied = true;
        }
    }

    const llama_vocab* vocab = llama_model_get_vocab(model);
    std::vector<llama_token> toks(req.prompt.size() + 16);
    int32_t n = llama_tokenize(vocab, req.prompt.c_str(), static_cast<int32_t>(req.prompt.size()),
                               toks.data(), static_cast<int32_t>(toks.size()), true, true);
    if (n <= 0) {
        toks.resize(1);
        toks[0] = llama_vocab_bos(vocab);
        n = 1;
    }
    if (n > 480) n = 480;
    toks.resize(static_cast<std::size_t>(n));

    int32_t decode_rc = -1;
    try {
        decode_rc = llama_decode(pctx, llama_batch_get_one(toks.data(), n));
    } catch (const std::exception& ex) {
        llama_detach_threadpool(pctx);
        llama_free(pctx);
        res.error = std::string("llama_decode exception during probe: ") + ex.what();
        return res;
    } catch (...) {
        llama_detach_threadpool(pctx);
        llama_free(pctx);
        res.error = "unknown exception during activation probe";
        return res;
    }
    if (decode_rc != 0) {
        llama_detach_threadpool(pctx);
        llama_free(pctx);
        res.error = "llama_decode failed during activation probe";
        return res;
    }

    const std::vector<float>* final_ref = !cap.result_norm.empty()
        ? &cap.result_norm
        : (cap.layer_out.empty() ? nullptr : &cap.layer_out.rbegin()->second);

    const std::vector<float>* prev_vec = nullptr;
    for (const auto& kv : cap.layer_out) {
        LayerActivationStat st;
        st.layer = kv.first;
        st.l2_norm = l2_norm_of(kv.second);
        if (prev_vec && prev_vec->size() == kv.second.size()) {
            double dsq = 0.0;
            for (std::size_t d = 0; d < kv.second.size(); ++d) {
                const double diff = static_cast<double>(kv.second[d]) - static_cast<double>((*prev_vec)[d]);
                dsq += diff * diff;
            }
            st.delta_norm = static_cast<float>(std::sqrt(dsq));
        }
        if (final_ref) {
            st.cos_to_final = cosine_of(kv.second, *final_ref);
        }
        for (const auto& sv : vectors_) {
            auto it = sv.directions.find(kv.first);
            if (it != sv.directions.end()) {
                st.vector_cosines[sv.name] = cosine_of(kv.second, it->second);
            }
        }
        res.layers.push_back(std::move(st));
        prev_vec = &kv.second;
    }

    const float* logits = llama_get_logits_ith(pctx, -1);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    if (logits && n_vocab > 0) {
        const std::uint32_t k = std::clamp<std::uint32_t>(req.top_k, 1u, 32u);
        std::vector<std::pair<float, int32_t>> top;
        top.reserve(static_cast<std::size_t>(n_vocab));
        float max_l = -1e30f;
        for (int32_t i = 0; i < n_vocab; ++i) {
            max_l = std::max(max_l, logits[i]);
            top.emplace_back(logits[i], i);
        }
        double sum_exp = 0.0;
        for (int32_t i = 0; i < n_vocab; ++i) {
            sum_exp += std::exp(static_cast<double>(logits[i] - max_l));
        }
        std::partial_sort(top.begin(), top.begin() + std::min<std::size_t>(k, top.size()), top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        for (std::size_t i = 0; i < k && i < top.size(); ++i) {
            TopLogitEntry e;
            e.token_id = top[i].second;
            e.logit = top[i].first;
            e.prob = static_cast<float>(std::exp(static_cast<double>(e.logit - max_l)) / std::max(1e-12, sum_exp));
            char buf[128] = {};
            const int32_t len = llama_token_to_piece(vocab, e.token_id, buf, sizeof(buf), 0, true);
            if (len > 0) e.token.assign(buf, static_cast<std::size_t>(len));
            res.top_logits.push_back(std::move(e));
        }
    }

    llama_detach_threadpool(pctx);
    llama_free(pctx);

    res.ok = true;
    res.prompt_tokens = static_cast<std::uint32_t>(n);
    res.n_layers = n_layers;
    res.n_embd = n_embd;
    res.latency_ms = static_cast<double>(now_us() - t0) / 1000.0;
    return res;
#else
    (void)model; (void)threadpool; (void)n_threads; (void)req;
    res.ok = true;
    res.prompt_tokens = 4;
    res.n_layers = 36;
    res.n_embd = 2048;
    res.latency_ms = static_cast<double>(now_us() - t0) / 1000.0;
    return res;
#endif
}

} // namespace notedream
