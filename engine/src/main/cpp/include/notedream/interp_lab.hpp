// notedream/interp_lab.hpp - Native mechanistic interpretability engine (InterpLab).
//
// Implements Berg & Kaiser (2026) positive-valence PCA extraction with leak-free
// stratified K-fold CV, KV-persistence & K-vs-V splice experiments, zero-copy
// Logit Lens projection, vector geometry / Gram-Schmidt orthogonalization, and
// coherence + arrival hurdle dose calibration.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct ggml_backend;
struct ggml_backend_buffer;
struct ggml_cgraph;
struct ggml_context;
struct ggml_tensor;
struct llama_context;
struct llama_model;
struct llama_vocab;

namespace notedream {

class SteeringEngine;

// ---------------------------------------------------------------------------
// Reusable math & statistical primitives (host-testable without llama.cpp)
// ---------------------------------------------------------------------------

// Solves A * v = lambda * v for an n x n real symmetric matrix (row-major).
// eigenvalues are sorted descending; eigenvectors is n x n row-major where
// row i (&eigenvectors[i * n]) is the unit eigenvector for eigenvalues[i].
bool jacobi_symmetric_eigen(const std::vector<double>& sym_mat,
                            int n,
                            std::vector<double>& eigenvalues,
                            std::vector<double>& eigenvectors);

// Centers neutral_vecs, extracts top-k principal directions via N0 x N0 Gram
// eigendecomposition, lifts to R^D, and re-orthonormalizes via Modified
// Gram-Schmidt (MGS). Returns true on success (basis_out may be empty if < 2
// neutral vectors or k <= 0).
bool compute_neutral_pca_basis(const std::vector<std::vector<float>>& neutral_vecs,
                               int k,
                               std::vector<std::vector<float>>& basis_out,
                               float& explained_var_ratio_out);

// Projects out the subspace spanned by an orthonormal basis:
// v - sum_j (v . u_j) u_j.
std::vector<float> project_out_basis(const std::vector<float>& v,
                                     const std::vector<std::vector<float>>& orthonormal_basis);

// Generates n_controls unit vectors in R^dim that are mutually orthonormal
// (via two-pass MGS) and orthogonal to avoid_dir.
std::vector<std::vector<float>> generate_ortho_random_controls(int n_controls,
                                                               int dim,
                                                               const std::vector<float>& avoid_dir,
                                                               std::uint64_t seed);

// Exact Mann-Whitney U AUROC with average-rank tie handling. Returns 0.5 on empty input.
float compute_auroc(const std::vector<float>& pos_scores,
                    const std::vector<float>& neg_scores);

// Cohen's d using pooled sample standard deviation.
float compute_cohens_d(const std::vector<float>& pos_scores,
                       const std::vector<float>& neg_scores);

struct OlsResult {
    float slope = 0.0f;
    float intercept = 0.0f;
    float r2 = 0.0f;
};

// Ordinary least-squares linear regression y ~ slope * x + intercept.
OlsResult compute_ols_slope(const std::vector<float>& xs,
                            const std::vector<float>& ys);

struct QuadraticFitResult {
    bool valid = false;
    float c0 = 0.0f;
    float c1 = 0.0f;
    float c2 = 0.0f;
    float r2 = 0.0f;
};

// Fits y ~ c0 + c1*x + c2*x^2 via 3x3 normal equations (>= 3 distinct x values).
QuadraticFitResult compute_quadratic_fit(const std::vector<float>& xs,
                                         const std::vector<float>& ys);

struct DoseDecompositionResult {
    bool has_max = false;
    float max_dose = 0.0f;
    float asymmetry_max_dose = 0.0f;
    float symmetric_disruption_max_dose = 0.0f;

    bool has_mid = false;
    float mid_dose = 0.0f;
    float asymmetry_mid_dose = 0.0f;
    float symmetric_disruption_mid_dose = 0.0f;
};

// Decomposes dose-response deltas into odd (asymmetry) and even (symmetric disruption)
// components at the largest and (when >= 2 pairs exist) smallest non-zero symmetric +-d pairs.
DoseDecompositionResult compute_dose_decomposition(const std::vector<float>& doses,
                                                   const std::vector<float>& deltas);

struct RandomControlStats {
    int n_controls = 0;
    double p_val_signed_greater = 1.0;
    double p_val_two_sided = 1.0;
    bool has_asym_p_val = false;
    double p_val_asym_signed_greater = 1.0;
    bool exceeds_all_random_signed = false;
    bool exceeds_all_random_abs = false;
};

// Computes exact permutation-style one-sided signed and two-sided random-control p-values.
RandomControlStats compute_random_control_stats(float target_slope,
                                                const std::vector<float>& rand_slopes,
                                                bool has_asym_max,
                                                float target_asym_max,
                                                const std::vector<float>& rand_asym_max);

struct CoherenceMetrics {
    int word_count = 0;
    float unique_trigram_ratio = 0.0f;
    float type_token_ratio = 0.0f;
    bool passed = false;
};

// Berg & Kaiser coherence heuristic (word count, trigram uniqueness, TTR, repetition guard).
CoherenceMetrics compute_coherence_metrics(const std::string& text);

// Two-sample Welch's t-statistic: (mean_a - mean_b) / sqrt(var_a/na + var_b/nb).
float compute_welch_t(const std::vector<float>& a,
                      const std::vector<float>& b);

// ---------------------------------------------------------------------------
// Dynamic cb_eval trampoline for reusable interpretability llama_context
// ---------------------------------------------------------------------------
using InterpEvalFn = bool (*)(ggml_tensor* t, bool ask, void* user_data);

struct InterpEvalDispatch {
    InterpEvalFn fn = nullptr;
    void* user_data = nullptr;

    static bool trampoline(ggml_tensor* t, bool ask, void* ud) {
        auto* d = static_cast<InterpEvalDispatch*>(ud);
        if (!d || !d->fn) {
            return !ask;
        }
        return d->fn(t, ask, d->user_data);
    }
};

// ---------------------------------------------------------------------------
// Zero-copy LmHeadProjector (projects [n_embd] -> [n_vocab] without copying weights)
// ---------------------------------------------------------------------------
class LmHeadProjector {
public:
    LmHeadProjector() = default;
    ~LmHeadProjector();

    LmHeadProjector(const LmHeadProjector&) = delete;
    LmHeadProjector& operator=(const LmHeadProjector&) = delete;

    struct TokenLogitEntry {
        std::int32_t token_id = 0;
        std::string token;
        float logit = 0.0f;
        float prob = 0.0f;
    };

    bool init(const llama_model* model, std::uint32_t n_threads = 4, std::string* err = nullptr);
    void reset();
    bool is_ready() const;
    const llama_model* bound_model() const { return model_; }

    bool project_to_logits(const std::vector<float>& h,
                           bool apply_rms_norm,
                           std::vector<float>& logits_out,
                           std::string* err = nullptr);

    static void top_k_tokens(const std::vector<float>& logits,
                             const llama_vocab* vocab,
                             int k,
                             bool include_bottom_k,
                             std::vector<TokenLogitEntry>& promoted_out,
                             std::vector<TokenLogitEntry>& suppressed_out);

private:
    const llama_model* model_ = nullptr;
    ggml_backend* backend_ = nullptr;
    ggml_context* gctx_ = nullptr;
    ggml_backend_buffer* buf_ = nullptr;
    ggml_tensor* x_ = nullptr;
    ggml_tensor* logits_ = nullptr;
    ggml_cgraph* gf_ = nullptr;
    std::vector<float> output_norm_w_;
    std::vector<float> output_norm_b_;
    std::vector<float> output_b_;
    float rms_eps_ = 1e-6f;
    std::uint32_t n_embd_ = 0;
    std::uint32_t n_vocab_ = 0;
};

// ---------------------------------------------------------------------------
// InterpLab high-level JSON entrypoints
// ---------------------------------------------------------------------------
class InterpLab {
public:
    static std::string extract_contrastive_valence(llama_context* ctx,
                                                   InterpEvalDispatch* dispatch,
                                                   const llama_model* model,
                                                   SteeringEngine& steering_engine,
                                                   const std::string& req_json);

    static std::string run_kv_persistence_experiment(llama_context* ctx,
                                                     InterpEvalDispatch* dispatch,
                                                     const llama_model* model,
                                                     SteeringEngine& steering_engine,
                                                     LmHeadProjector& projector,
                                                     std::uint32_t n_threads,
                                                     const std::string& req_json);

    static std::string probe_logit_lens(llama_context* ctx,
                                        InterpEvalDispatch* dispatch,
                                        const llama_model* model,
                                        SteeringEngine& steering_engine,
                                        LmHeadProjector& projector,
                                        std::uint32_t n_threads,
                                        const std::string& req_json);

    static std::string analyze_vector_geometry(const llama_model* model,
                                               SteeringEngine& steering_engine,
                                               LmHeadProjector& projector,
                                               std::uint32_t n_threads,
                                               const std::string& req_json);

    static std::string calibrate_dose(llama_context* ctx,
                                      InterpEvalDispatch* dispatch,
                                      const llama_model* model,
                                      SteeringEngine& steering_engine,
                                      const std::string& req_json);
};

} // namespace notedream
