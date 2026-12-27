// notedream/sidecar_manager.hpp - Concurrent Vulkan + Hexagon 698 sidecar runtime
// for Embeddings, Rerankers, and Audio Encoders alongside the primary CPU LLM.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace notedream {

enum class SidecarRole : std::uint8_t {
    EMBEDDING = 0,
    RERANKER = 1,
    AUDIO_ENCODER = 2,
    CUSTOM = 3,
};

enum class SidecarBackend : std::uint8_t {
    VULKAN = 0,
    NNAPI_HEXAGON = 1,
    CPU = 2,
};

struct SidecarConfig {
    SidecarRole role = SidecarRole::EMBEDDING;
    SidecarBackend backend = SidecarBackend::VULKAN;
    std::string model_path;
    std::uint32_t context_size = 512;
    std::uint32_t n_threads = 4;
    std::int32_t n_gpu_layers = 99;
    std::uint64_t ram_ceiling_bytes = 0;
};

struct SidecarSlotStatus {
    SidecarRole role = SidecarRole::EMBEDDING;
    SidecarBackend backend = SidecarBackend::VULKAN;
    bool loaded = false;
    std::string model_path;
    std::string model_name;
    std::string active_device;
    std::uint32_t output_dim = 0;
    std::uint64_t estimated_ram_bytes = 0;
    double last_latency_ms = 0.0;
    std::uint64_t total_calls = 0;
    bool last_fallback_to_cpu = false;
    std::string last_error;
};

struct RerankScore {
    std::uint32_t index = 0;
    float score = 0.0f;
};

struct AudioEncodeResult {
    bool ok = false;
    std::vector<float> embedding;
    std::uint32_t n_frames = 0;
    std::uint32_t mel_bins = 80;
    std::uint32_t sample_rate = 16000;
    std::string active_device;
    double latency_ms = 0.0;
    bool fallback_to_cpu = false;
    std::string error;
};

class SidecarManager {
public:
    SidecarManager();
    ~SidecarManager();

    SidecarManager(const SidecarManager&) = delete;
    SidecarManager& operator=(const SidecarManager&) = delete;

    bool load_slot(const SidecarConfig& cfg, std::string* err = nullptr);
    void unload_slot(SidecarRole role);
    void unload_all();

    bool is_slot_loaded(SidecarRole role) const;
    SidecarSlotStatus slot_status(SidecarRole role) const;
    std::vector<SidecarSlotStatus> all_statuses() const;

    std::vector<std::vector<float>> embed_batch(const std::vector<std::string>& texts,
                                                std::string* err = nullptr);

    std::vector<RerankScore> rerank(const std::string& query,
                                    const std::vector<std::string>& documents,
                                    std::uint32_t top_n = 0,
                                    std::string* err = nullptr);

    AudioEncodeResult encode_audio(const std::uint8_t* bytes,
                                   std::size_t byte_len,
                                   std::uint32_t sample_rate,
                                   bool is_wav,
                                   std::string* err = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

const char* sidecar_role_name(SidecarRole role);
const char* sidecar_backend_name(SidecarBackend backend);

} // namespace notedream
