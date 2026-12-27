// notedream/steering_engine.hpp - Multi-vector control vector mixer,
// on-device CAA extractor (cb_eval l_out-%d), and residual activation probe.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct llama_model;
struct llama_context;
struct ggml_threadpool;

namespace notedream {

struct SteeringVectorData {
    std::string id;
    std::string name;
    std::string path;
    std::string model_hint;
    std::uint32_t n_embd = 0;
    std::uint32_t n_layers = 0;
    float alpha = 1.0f;
    std::int32_t layer_start = 1;
    std::int32_t layer_end = -1; // -1 = n_layers - 1
    bool normalize = false;
    bool enabled = true;
    // Keyed by layer index (0 .. n_layers - 1), each of size n_embd.
    std::map<std::int32_t, std::vector<float>> directions;
    // Token-level neutral RMS norm R^(L) = sqrt(mean(||r||_2^2)), keyed by layer index.
    std::map<std::int32_t, float> neutral_rms;
    std::string method;          // "berg_kaiser_pca", "caa", "gram_schmidt", etc.
    std::int32_t neutral_pca_k = 0;
    std::string pooling;         // "mean", "last"
    bool use_rms_scaling = false;
    float rho = 0.30f;
    bool ablate_mode = false;
};

struct SteeringOverride {
    std::string id; // Matches SteeringVectorData::id or name.
    float alpha = 1.0f;
    std::int32_t layer_start = -1; // -1 = keep vector's layer_start
    std::int32_t layer_end = -1;   // -1 = keep vector's layer_end
};

struct CaaPromptPair {
    std::string positive;
    std::string negative;
};

struct CaaExtractRequest {
    std::string name;
    std::string output_path;
    std::vector<CaaPromptPair> pairs;
    std::int32_t layer_start = 1;
    std::int32_t layer_end = -1;
    bool normalize = true;
    bool auto_load = true;
    float initial_alpha = 1.0f;
};

struct CaaExtractResult {
    bool ok = false;
    std::string id;
    std::string output_path;
    std::uint32_t n_embd = 0;
    std::uint32_t n_layers = 0;
    std::uint32_t pair_count = 0;
    double latency_ms = 0.0;
    std::string error;
};

struct LayerActivationStat {
    std::int32_t layer = 0;
    float l2_norm = 0.0f;
    float delta_norm = 0.0f;
    float cos_to_final = 0.0f;
    std::map<std::string, float> vector_cosines;
};

struct TopLogitEntry {
    std::int32_t token_id = 0;
    std::string token;
    float logit = 0.0f;
    float prob = 0.0f;
};

struct ActivationProbeRequest {
    std::string prompt;
    std::uint32_t top_k = 10;
    bool apply_steering = true;
};

struct ActivationProbeResult {
    bool ok = false;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t n_layers = 0;
    std::uint32_t n_embd = 0;
    bool steering_applied = false;
    double latency_ms = 0.0;
    std::vector<LayerActivationStat> layers;
    std::vector<TopLogitEntry> top_logits;
    std::string error;
};

class SteeringEngine {
public:
    SteeringEngine() = default;

    bool load_vector(const std::string& path,
                     float alpha,
                     std::int32_t layer_start,
                     std::int32_t layer_end,
                     bool normalize,
                     bool enabled,
                     std::string* out_id = nullptr,
                     std::string* err = nullptr);

    bool update_vector(const std::string& id,
                       float alpha,
                       std::int32_t layer_start,
                       std::int32_t layer_end,
                       bool normalize,
                       bool enabled);

    bool update_vector_extended(const std::string& id,
                                float alpha,
                                std::int32_t layer_start,
                                std::int32_t layer_end,
                                bool normalize,
                                bool enabled,
                                bool use_rms_scaling,
                                float rho);

    bool remove_vector(const std::string& id);
    void clear_vectors();

    std::vector<SteeringVectorData> list_vectors() const;
    const SteeringVectorData* find_vector(const std::string& id) const;
    std::string register_vector(SteeringVectorData vec);

    static bool save_gguf_cvec(const SteeringVectorData& vec,
                               const std::string& path,
                               std::string* err = nullptr);

    // Applies active vectors (plus optional per-request overrides) to a llama_context.
    bool apply_to_context(llama_context* ctx,
                          std::uint32_t model_n_embd,
                          std::uint32_t model_n_layers,
                          const std::vector<SteeringOverride>& overrides = {},
                          bool disable_defaults = false,
                          std::string* err = nullptr) const;

    // Clears any control vector on ctx.
    static void clear_from_context(llama_context* ctx);

    // Extracts Contrastive Activation Addition (CAA) vector from +/- prompt pairs
    // using a temporary cb_eval context sharing `model` weights, saves .gguf, and
    // optionally loads it into the mixer.
    CaaExtractResult extract_caa(llama_model* model,
                                 const std::string& model_arch,
                                 ggml_threadpool* threadpool,
                                 std::uint32_t n_threads,
                                 const CaaExtractRequest& req);

    // Runs a single forward pass with cb_eval to capture per-layer residual norms,
    // cosines against loaded vectors, and top-k final logits.
    ActivationProbeResult probe_activations(llama_model* model,
                                            ggml_threadpool* threadpool,
                                            std::uint32_t n_threads,
                                            const ActivationProbeRequest& req) const;

private:
    std::vector<SteeringVectorData> vectors_;
    std::uint64_t next_id_ = 1;
};

} // namespace notedream
