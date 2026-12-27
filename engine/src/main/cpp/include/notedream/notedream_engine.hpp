// notedream/notedream_engine.hpp - Top-level NoteDream engine facade.
//
// Public API surface for the heterogeneous inference engine: device probing,
// roofline calibration, GGUF model inspection/loading, configuration, token
// generation with cancellation, embeddings, telemetry, and roofline JSON dump.
//
// Implementation details are hidden behind a PIMPL so that the public header
// stays free of internal dependencies and ABI churn.
//
// C++20, standard library only. MSVC 2022/2026 + Android NDK Clang 17+ compatible.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "notedream/hardware_probe.hpp"
#include "notedream/roofline_model.hpp"
#include "notedream/sidecar_manager.hpp"
#include "notedream/steering_engine.hpp"
#include "notedream/types.hpp"

namespace notedream {

// ---------------------------------------------------------------------------
// GenerationParams - sampling / control parameters for one generate() call.
// ---------------------------------------------------------------------------
struct GenerationParams {
    std::string prompt;
    std::uint32_t max_tokens = 256;
    float temperature = 0.7f;
    float top_p = 0.9f;
    std::int32_t top_k = 40;
    float min_p = 0.05f;
    float repeat_penalty = 1.1f;
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
    std::vector<std::string> stop_sequences;
    std::int32_t seed = -1; // -1 = non-deterministic.
    std::vector<SteeringOverride> steering_overrides;
    bool disable_default_steering = false;
};

// ---------------------------------------------------------------------------
// TokenCallback - invoked per generated token piece.
// Returns false to cancel the active generation; true to continue.
// is_final is true on the last emitted piece for the call.
// ---------------------------------------------------------------------------
using TokenCallback = std::function<bool(const std::string& token_piece, bool is_final)>;

// ---------------------------------------------------------------------------
// NoteDreamEngine
// ---------------------------------------------------------------------------
class NoteDreamEngine {
public:
    NoteDreamEngine();
    ~NoteDreamEngine();

    // Non-copyable, movable.
    NoteDreamEngine(const NoteDreamEngine&) = delete;
    NoteDreamEngine& operator=(const NoteDreamEngine&) = delete;
    NoteDreamEngine(NoteDreamEngine&&) noexcept;
    NoteDreamEngine& operator=(NoteDreamEngine&&) noexcept;

    // --- Device capability + calibration -----------------------------------
    // Probes CPU/GPU/NPU topology and accelerator runtimes for this device.
    HardwareCapabilities probe_device() const;

    // Runs the roofline micro-benchmark and returns the calibrated profile.
    RooflineProfile run_roofline_calibration();

    // --- Model lifecycle ----------------------------------------------------
    // Inspects a GGUF file on disk without loading it. Returns std::nullopt on
    // failure; if err is non-null it receives a human-readable diagnostic.
    std::optional<ModelMetadata> inspect_model(const std::string& gguf_path,
                                               std::string* err = nullptr) const;

    // Loads (or reloads) a GGUF model under the given configuration.
    // Returns false on failure; if err is non-null it receives a diagnostic.
    bool load_model(const std::string& gguf_path,
                    const EngineConfig& config,
                    std::string* err = nullptr);

    // Releases the loaded model and its KV cache.
    void unload_model();

    bool is_model_loaded() const;
    ModelMetadata active_model() const;
    EngineConfig active_config() const;

    // Applies a new configuration to the currently loaded model. Returns false
    // if the config is incompatible with the loaded model or no model is loaded.
    bool update_config(const EngineConfig& config);

    // Notifies the engine of a thermal state change (DVFS / thermal guard).
    void on_thermal_status_changed(ThermalLevel level);

    // --- Generation ---------------------------------------------------------
    // Runs generation, invoking cb per token piece. Returns false on error;
    // if err is non-null it receives a diagnostic. A cb returning false cancels
    // the generation (treated as success, not an error).
    bool generate(const GenerationParams& params,
                  const TokenCallback& cb,
                  std::string* err = nullptr);

    // Requests cancellation of an in-flight generate() from another thread.
    void cancel_active_generation();

    // --- Embeddings ---------------------------------------------------------
    // Computes an embedding vector for the given text. Returns an empty vector
    // on error; if err is non-null it receives a diagnostic.
    std::vector<float> compute_embeddings(const std::string& text,
                                         std::string* err = nullptr);

    // --- Telemetry ----------------------------------------------------------
    TelemetrySnapshot get_telemetry() const;

    // Serializes the active roofline profile to a single-line JSON object.
    std::string get_roofline_profile_json() const;

    // --- Concurrent Vulkan / Hexagon 698 Sidecar Workers --------------------
    bool load_sidecar(const SidecarConfig& cfg, std::string* err = nullptr);
    void unload_sidecar(SidecarRole role);
    std::vector<SidecarSlotStatus> get_sidecar_statuses() const;
    std::vector<std::vector<float>> sidecar_embed_batch(const std::vector<std::string>& texts,
                                                        std::string* err = nullptr);
    std::vector<RerankScore> sidecar_rerank(const std::string& query,
                                            const std::vector<std::string>& documents,
                                            std::uint32_t top_n = 0,
                                            std::string* err = nullptr);
    AudioEncodeResult sidecar_encode_audio(const std::uint8_t* bytes,
                                           std::size_t byte_len,
                                           std::uint32_t sample_rate,
                                           bool is_wav,
                                           std::string* err = nullptr);

    // --- Interpretability & Steering Vectors --------------------------------
    bool load_steering_vector(const std::string& path,
                              float alpha,
                              std::int32_t layer_start,
                              std::int32_t layer_end,
                              bool normalize,
                              bool enabled,
                              std::string* out_id = nullptr,
                              std::string* err = nullptr);
    bool update_steering_vector(const std::string& id,
                                float alpha,
                                std::int32_t layer_start,
                                std::int32_t layer_end,
                                bool normalize,
                                bool enabled);
    bool update_steering_vector_extended(const std::string& id,
                                         float alpha,
                                         std::int32_t layer_start,
                                         std::int32_t layer_end,
                                         bool normalize,
                                         bool enabled,
                                         bool use_rms_scaling,
                                         float rho);
    bool remove_steering_vector(const std::string& id);
    void clear_steering_vectors();
    std::vector<SteeringVectorData> list_steering_vectors() const;
    CaaExtractResult extract_caa_vector(const CaaExtractRequest& req);
    ActivationProbeResult probe_activations(const ActivationProbeRequest& req);

    // --- Stage 4a InterpLab (JSON API) --------------------------------------
    std::string extract_contrastive_valence_json(const std::string& req_json);
    std::string run_kv_persistence_json(const std::string& req_json);
    std::string probe_logit_lens_json(const std::string& req_json);
    std::string analyze_vector_geometry_json(const std::string& req_json);
    std::string calibrate_dose_json(const std::string& req_json);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace notedream