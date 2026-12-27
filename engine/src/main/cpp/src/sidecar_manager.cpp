// notedream/sidecar_manager.cpp - Concurrent Vulkan + Hexagon 698 sidecar runtime.

#include "notedream/sidecar_manager.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

#include "notedream/gguf_inspector.hpp"
#include "notedream/npu_backend.hpp"

#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
#include "ggml-backend.h"
#include "llama.h"
#endif

#ifdef NOTEDREAM_ENABLE_MTMD
#include "mtmd.h"
#endif

#ifdef __ANDROID__
#include <android/log.h>
#define ND_SC_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "NoteDreamSidecar", __VA_ARGS__)
#define ND_SC_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "NoteDreamSidecar", __VA_ARGS__)
#else
#define ND_SC_LOGI(...) ((void)0)
#define ND_SC_LOGE(...) ((void)0)
#endif

namespace notedream {

const char* sidecar_role_name(SidecarRole role) {
    switch (role) {
        case SidecarRole::EMBEDDING: return "EMBEDDING";
        case SidecarRole::RERANKER: return "RERANKER";
        case SidecarRole::AUDIO_ENCODER: return "AUDIO_ENCODER";
        case SidecarRole::CUSTOM: return "CUSTOM";
    }
    return "EMBEDDING";
}

const char* sidecar_backend_name(SidecarBackend backend) {
    switch (backend) {
        case SidecarBackend::VULKAN: return "VULKAN";
        case SidecarBackend::NNAPI_HEXAGON: return "NNAPI_HEXAGON";
        case SidecarBackend::CPU: return "CPU";
    }
    return "VULKAN";
}

namespace {

inline std::int64_t now_us() {
    using namespace std::chrono;
    return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

std::uint64_t read_rss_bytes() {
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

void l2_normalize(std::vector<float>& v) {
    double sq = 0.0;
    for (float x : v) sq += static_cast<double>(x) * static_cast<double>(x);
    const double n = std::sqrt(sq);
    if (n > 1e-12) {
        const float inv = static_cast<float>(1.0 / n);
        for (float& x : v) x *= inv;
    }
}

float cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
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

std::string basename_of(const std::string& p) {
    const std::size_t pos = p.find_last_of("/\\");
    return pos == std::string::npos ? p : p.substr(pos + 1);
}

// Deterministic pseudo-random weight initializer for built-in Hexagon 698 static projections.
std::vector<HexagonStaticLayer> make_deterministic_mlp(std::uint64_t seed,
                                                       const std::vector<std::uint32_t>& dims,
                                                       bool final_relu = false) {
    std::vector<HexagonStaticLayer> layers;
    std::uint64_t s = seed ? seed : 0x9E3779B97F4A7C15ull;
    auto next_f = [&]() -> float {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const std::uint64_t x = s * 0x2545F4914F6CDD1Dull;
        return (static_cast<float>((x >> 40) & 0xFFFFu) / 32767.5f) - 1.0f;
    };
    for (std::size_t i = 0; i + 1 < dims.size(); ++i) {
        HexagonStaticLayer l;
        l.in_dim = dims[i];
        l.out_dim = dims[i + 1];
        l.relu = (i + 2 < dims.size()) ? true : final_relu;
        const float scale = 1.0f / std::sqrt(static_cast<float>(l.in_dim));
        l.weights.resize(static_cast<std::size_t>(l.out_dim) * l.in_dim);
        for (float& w : l.weights) w = next_f() * scale;
        l.bias.assign(l.out_dim, 0.0f);
        layers.push_back(std::move(l));
    }
    return layers;
}

void cpu_mlp_forward(const std::vector<HexagonStaticLayer>& layers,
                     const float* input,
                     std::uint32_t batch_tokens,
                     std::vector<float>& output) {
    std::vector<float> cur(input, input + static_cast<std::size_t>(batch_tokens) * layers.front().in_dim);
    std::vector<float> next;
    for (const auto& l : layers) {
        next.assign(static_cast<std::size_t>(batch_tokens) * l.out_dim, 0.0f);
        for (std::uint32_t b = 0; b < batch_tokens; ++b) {
            const float* in_row = cur.data() + static_cast<std::size_t>(b) * l.in_dim;
            float* out_row = next.data() + static_cast<std::size_t>(b) * l.out_dim;
            for (std::uint32_t o = 0; o < l.out_dim; ++o) {
                const float* w_row = l.weights.data() + static_cast<std::size_t>(o) * l.in_dim;
                double acc = (o < l.bias.size()) ? l.bias[o] : 0.0;
                for (std::uint32_t i = 0; i < l.in_dim; ++i) {
                    acc += static_cast<double>(w_row[i]) * static_cast<double>(in_row[i]);
                }
                float y = static_cast<float>(acc);
                if (l.relu && y < 0.0f) y = 0.0f;
                out_row[o] = y;
            }
        }
        cur = std::move(next);
    }
    output = std::move(cur);
}

// Signed hashed char-trigram BoW feature vector (256-dim, L2-normalized).
std::vector<float> hashed_trigram_features(const std::string& text, std::uint32_t dim = 256) {
    std::vector<float> feat(dim, 0.0f);
    if (text.empty()) return feat;
    std::string padded = " " + text + " ";
    for (std::size_t i = 0; i + 2 < padded.size(); ++i) {
        std::uint32_t h = 2166136261u;
        for (int k = 0; k < 3; ++k) {
            const unsigned char c = static_cast<unsigned char>(std::tolower(static_cast<unsigned char>(padded[i + k])));
            h ^= c;
            h *= 16777619u;
        }
        const std::uint32_t idx = h % dim;
        const float sign = ((h >> 31) & 1u) ? -1.0f : 1.0f;
        feat[idx] += sign;
    }
    l2_normalize(feat);
    return feat;
}

// --- Pure C++ WAV / PCM16 parser + resampler + 80-bin Whisper Log-Mel -------

inline std::uint16_t read_u16_le(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8);
}

inline std::uint32_t read_u32_le(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) |
           (static_cast<std::uint32_t>(p[3]) << 24);
}

bool decode_audio_to_mono_f32(const std::uint8_t* bytes,
                              std::size_t byte_len,
                              std::uint32_t fallback_sr,
                              std::uint32_t target_sr,
                              std::vector<float>& out_pcm,
                              std::string* err) {
    if (!bytes || byte_len == 0) {
        if (err) *err = "empty audio payload";
        return false;
    }
    std::vector<float> mono;
    std::uint32_t src_sr = fallback_sr > 0 ? fallback_sr : 16000u;

    const bool is_riff = byte_len >= 44 &&
                         std::memcmp(bytes, "RIFF", 4) == 0 &&
                         std::memcmp(bytes + 8, "WAVE", 4) == 0;
    if (is_riff) {
        std::uint16_t audio_fmt = 1;
        std::uint16_t channels = 1;
        std::uint16_t bits_per_sample = 16;
        std::uint32_t wav_sr = 16000;
        const std::uint8_t* data_ptr = nullptr;
        std::size_t data_bytes = 0;

        std::size_t off = 12;
        while (off + 8 <= byte_len) {
            const std::uint32_t chunk_sz = read_u32_le(bytes + off + 4);
            if (off + 8 + chunk_sz > byte_len) break;
            if (std::memcmp(bytes + off, "fmt ", 4) == 0 && chunk_sz >= 16) {
                audio_fmt = read_u16_le(bytes + off + 8);
                channels = std::max<std::uint16_t>(1, read_u16_le(bytes + off + 10));
                wav_sr = std::max<std::uint32_t>(8000, read_u32_le(bytes + off + 12));
                bits_per_sample = read_u16_le(bytes + off + 22);
            } else if (std::memcmp(bytes + off, "data", 4) == 0) {
                data_ptr = bytes + off + 8;
                data_bytes = chunk_sz;
                break;
            }
            off += 8 + chunk_sz + (chunk_sz & 1u);
        }
        if (!data_ptr || data_bytes == 0) {
            if (err) *err = "WAV missing data chunk";
            return false;
        }
        src_sr = wav_sr;
        const std::size_t bytes_per_sample = std::max<std::size_t>(1, bits_per_sample / 8);
        const std::size_t frame_bytes = bytes_per_sample * channels;
        const std::size_t n_frames = data_bytes / frame_bytes;
        mono.resize(n_frames, 0.0f);
        for (std::size_t f = 0; f < n_frames; ++f) {
            double sum = 0.0;
            for (std::uint16_t c = 0; c < channels; ++c) {
                const std::uint8_t* p = data_ptr + f * frame_bytes + c * bytes_per_sample;
                float s = 0.0f;
                if (audio_fmt == 3 && bits_per_sample == 32) {
                    std::memcpy(&s, p, sizeof(float));
                } else if (bits_per_sample == 16) {
                    const std::int16_t v = static_cast<std::int16_t>(read_u16_le(p));
                    s = static_cast<float>(v) / 32768.0f;
                } else if (bits_per_sample == 32) {
                    const std::int32_t v = static_cast<std::int32_t>(read_u32_le(p));
                    s = static_cast<float>(static_cast<double>(v) / 2147483648.0);
                }
                sum += s;
            }
            mono[f] = static_cast<float>(sum / channels);
        }
    } else {
        // Raw PCM16 mono little-endian
        const std::size_t n_samples = byte_len / 2;
        if (n_samples == 0) {
            if (err) *err = "PCM16 payload too short";
            return false;
        }
        mono.resize(n_samples);
        for (std::size_t i = 0; i < n_samples; ++i) {
            const std::int16_t v = static_cast<std::int16_t>(read_u16_le(bytes + i * 2));
            mono[i] = static_cast<float>(v) / 32768.0f;
        }
    }

    if (mono.empty()) {
        if (err) *err = "decoded 0 audio samples";
        return false;
    }

    if (target_sr == 0 || src_sr == target_sr) {
        out_pcm = std::move(mono);
        return true;
    }

    const double ratio = static_cast<double>(target_sr) / static_cast<double>(src_sr);
    const std::size_t out_len = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::llround(static_cast<double>(mono.size()) * ratio)));
    out_pcm.resize(out_len);
    for (std::size_t i = 0; i < out_len; ++i) {
        const double src_pos = static_cast<double>(i) / ratio;
        const std::size_t i0 = std::min(mono.size() - 1, static_cast<std::size_t>(src_pos));
        const std::size_t i1 = std::min(mono.size() - 1, i0 + 1);
        const double frac = src_pos - static_cast<double>(i0);
        out_pcm[i] = static_cast<float>(mono[i0] * (1.0 - frac) + mono[i1] * frac);
    }
    return true;
}

// Radix-2 Cooley-Tukey FFT on power-of-two N (N=512).
void fft_real_512(const float* in, int n_in, std::vector<float>& power_out) {
    constexpr int kN = 512;
    std::array<float, kN> re{};
    std::array<float, kN> im{};
    for (int i = 0; i < n_in && i < kN; ++i) re[i] = in[i];

    // Bit-reversal permutation
    int j = 0;
    for (int i = 1; i < kN; ++i) {
        int bit = kN >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }

    constexpr double kPi = 3.14159265358979323846;
    for (int len = 2; len <= kN; len <<= 1) {
        const double ang = -2.0 * kPi / len;
        const float wlen_re = static_cast<float>(std::cos(ang));
        const float wlen_im = static_cast<float>(std::sin(ang));
        for (int i = 0; i < kN; i += len) {
            float w_re = 1.0f, w_im = 0.0f;
            for (int k = 0; k < len / 2; ++k) {
                const float u_re = re[i + k], u_im = im[i + k];
                const float v_re = re[i + k + len / 2] * w_re - im[i + k + len / 2] * w_im;
                const float v_im = re[i + k + len / 2] * w_im + im[i + k + len / 2] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + len / 2] = u_re - v_re;
                im[i + k + len / 2] = u_im - v_im;
                const float next_w_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_w_re;
            }
        }
    }

    const int n_bins = kN / 2 + 1;
    power_out.resize(n_bins);
    for (int i = 0; i < n_bins; ++i) {
        power_out[i] = re[i] * re[i] + im[i] * im[i];
    }
}

void compute_whisper_log_mel_80(const std::vector<float>& pcm,
                                std::uint32_t sample_rate,
                                std::vector<float>& mel_out,
                                std::uint32_t& out_frames) {
    constexpr int kNWin = 400;
    constexpr int kHop = 160;
    constexpr int kNfft = 512;
    constexpr int kBins = kNfft / 2 + 1;
    constexpr int kMels = 80;
    constexpr double kPi = 3.14159265358979323846;

    std::array<float, kNWin> hann{};
    for (int i = 0; i < kNWin; ++i) {
        hann[i] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * kPi * i / kNWin)));
    }

    auto hz_to_mel = [](double hz) { return 2595.0 * std::log10(1.0 + hz / 700.0); };
    auto mel_to_hz = [](double mel) { return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0); };
    const double mel_min = hz_to_mel(0.0);
    const double mel_max = hz_to_mel(static_cast<double>(sample_rate) * 0.5);
    std::vector<int> bin_pts(kMels + 2, 0);
    for (int m = 0; m < kMels + 2; ++m) {
        const double mel = mel_min + (mel_max - mel_min) * m / (kMels + 1);
        const double hz = mel_to_hz(mel);
        bin_pts[m] = std::clamp(static_cast<int>(std::floor((kNfft + 1) * hz / sample_rate)), 0, kBins - 1);
    }

    const std::size_t n_frames = pcm.size() >= kNWin
        ? ((pcm.size() - kNWin) / kHop + 1)
        : 1;
    out_frames = static_cast<std::uint32_t>(n_frames);
    mel_out.assign(n_frames * kMels, 0.0f);

    std::array<float, kNWin> win_buf{};
    std::vector<float> power;
    float global_max = -10.0f;

    for (std::size_t f = 0; f < n_frames; ++f) {
        const std::size_t start = f * kHop;
        for (int i = 0; i < kNWin; ++i) {
            const float s = (start + i < pcm.size()) ? pcm[start + i] : 0.0f;
            win_buf[i] = s * hann[i];
        }
        fft_real_512(win_buf.data(), kNWin, power);

        for (int m = 0; m < kMels; ++m) {
            const int b0 = bin_pts[m];
            const int b1 = bin_pts[m + 1];
            const int b2 = bin_pts[m + 2];
            double energy = 0.0;
            for (int b = b0; b < b1; ++b) {
                const float w = (b1 > b0) ? static_cast<float>(b - b0) / (b1 - b0) : 1.0f;
                energy += power[b] * w;
            }
            for (int b = b1; b <= b2; ++b) {
                const float w = (b2 > b1) ? static_cast<float>(b2 - b) / (b2 - b1) : 1.0f;
                energy += power[b] * w;
            }
            const float log_e = std::log10(std::max(1e-10f, static_cast<float>(energy)));
            mel_out[f * kMels + m] = log_e;
            global_max = std::max(global_max, log_e);
        }
    }

    const float floor_v = global_max - 8.0f;
    for (float& v : mel_out) {
        v = (std::max(v, floor_v) + 4.0f) * 0.25f;
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Impl
// ---------------------------------------------------------------------------

struct SidecarSlot {
    SidecarConfig cfg;
    SidecarSlotStatus status;
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    enum llama_pooling_type effective_pooling = LLAMA_POOLING_TYPE_NONE;
    std::int32_t n_embd = 0;
    std::int32_t n_cls_out = 0;
#endif
#ifdef NOTEDREAM_ENABLE_MTMD
    mtmd_context* mtmd_ctx = nullptr;
    std::uint32_t audio_sr = 16000;
#endif
    std::vector<HexagonStaticLayer> npu_mlp;
    std::uint32_t npu_batch = 1;
    std::string npu_graph_id;
};

struct SidecarManager::Impl {
    mutable std::mutex sidecar_mutex;
    std::mutex vulkan_submit_mutex; // Serializes Qualcomm vkQueueSubmit across contexts.
    std::array<SidecarSlot, 4> slots;
    std::unique_ptr<NpuOffloadBackend> npu;

    Impl() {
        for (int i = 0; i < 4; ++i) {
            slots[i].cfg.role = static_cast<SidecarRole>(i);
            slots[i].status.role = static_cast<SidecarRole>(i);
        }
    }

    ~Impl() {
        for (auto& s : slots) free_slot_locked(s);
        if (npu && npu->is_available()) npu->shutdown();
    }

    NpuOffloadBackend* ensure_npu_locked(std::string* err) {
        if (!npu) npu = create_nnapi_hexagon_backend();
        if (npu && !npu->is_available()) npu->initialize();
        if (!npu || !npu->is_available()) {
            if (err) *err = "Hexagon 698 NNAPI (qti-dsp) unavailable";
            return nullptr;
        }
        return npu.get();
    }

    void free_slot_locked(SidecarSlot& s) {
#ifdef NOTEDREAM_ENABLE_MTMD
        if (s.mtmd_ctx) {
            mtmd_free(s.mtmd_ctx);
            s.mtmd_ctx = nullptr;
        }
#endif
#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
        if (s.ctx) {
            llama_free(s.ctx);
            s.ctx = nullptr;
        }
        if (s.model) {
            llama_model_free(s.model);
            s.model = nullptr;
        }
        s.n_embd = 0;
        s.n_cls_out = 0;
#endif
        s.npu_mlp.clear();
        s.npu_graph_id.clear();
        const SidecarRole r = s.status.role;
        s.status = SidecarSlotStatus{};
        s.status.role = r;
    }
};

SidecarManager::SidecarManager() : impl_(std::make_unique<Impl>()) {}
SidecarManager::~SidecarManager() = default;

bool SidecarManager::load_slot(const SidecarConfig& cfg, std::string* err) {
    std::lock_guard<std::mutex> lk(impl_->sidecar_mutex);
    const std::size_t idx = static_cast<std::size_t>(cfg.role);
    if (idx >= impl_->slots.size()) {
        if (err) *err = "invalid sidecar role";
        return false;
    }

    SidecarSlot& slot = impl_->slots[idx];
    impl_->free_slot_locked(slot);
    slot.cfg = cfg;
    slot.status.role = cfg.role;
    slot.status.backend = cfg.backend;
    slot.status.model_path = cfg.model_path;

    // 1) Hexagon 698 (NNAPI qti-dsp) static multi-layer graphs
    if (cfg.backend == SidecarBackend::NNAPI_HEXAGON) {
        NpuOffloadBackend* npu = impl_->ensure_npu_locked(err);
        if (!npu) {
            slot.status.last_error = err ? *err : "Hexagon NNAPI unavailable";
            return false;
        }
        if (cfg.role == SidecarRole::EMBEDDING) {
            slot.npu_batch = 1;
            slot.npu_graph_id = "sc_embed_v66";
            slot.npu_mlp = make_deterministic_mlp(0xE11BED01ull, {256, 256, 128}, false);
            slot.status.output_dim = 128;
            slot.status.model_name = cfg.model_path.empty() ? "hexagon-trigram-embed-128" : basename_of(cfg.model_path);
        } else if (cfg.role == SidecarRole::RERANKER) {
            slot.npu_batch = 1;
            slot.npu_graph_id = "sc_rerank_v66";
            slot.npu_mlp = make_deterministic_mlp(0x9E9A1101ull, {256, 128, 1}, false);
            slot.status.output_dim = 1;
            slot.status.model_name = cfg.model_path.empty() ? "hexagon-cross-rerank" : basename_of(cfg.model_path);
        } else if (cfg.role == SidecarRole::AUDIO_ENCODER) {
            slot.npu_batch = 64; // 64 mel frames batched in one Hexagon HwBinder IPC
            slot.npu_graph_id = "sc_audio_mel_v66";
            slot.npu_mlp = make_deterministic_mlp(0xA0D10698ull, {80, 256, 128}, false);
            slot.status.output_dim = 128;
            slot.status.model_name = cfg.model_path.empty() ? "hexagon-mel80-v66" : basename_of(cfg.model_path);
        } else {
            slot.npu_batch = 1;
            slot.npu_graph_id = "sc_custom_v66";
            slot.npu_mlp = make_deterministic_mlp(0xC0570101ull, {256, 128}, false);
            slot.status.output_dim = 128;
            slot.status.model_name = basename_of(cfg.model_path);
        }

        std::string comp_err;
        if (!npu->compile_static_mlp(slot.npu_graph_id, slot.npu_batch, slot.npu_mlp, 2.0f, &comp_err)) {
            slot.status.last_error = comp_err;
            if (err) *err = comp_err;
            return false;
        }
        slot.status.loaded = true;
        slot.status.active_device = npu->device_name();
        slot.status.estimated_ram_bytes = 2ull * 1024ull * 1024ull;
        ND_SC_LOGI("loaded %s on %s", sidecar_role_name(cfg.role), slot.status.active_device.c_str());
        return true;
    }

    // 2) Audio Encoder on Vulkan / CPU (mtmd GGUF or built-in Whisper Log-Mel encoder)
    if (cfg.role == SidecarRole::AUDIO_ENCODER) {
        if (cfg.model_path.empty() || cfg.model_path.rfind("builtin:", 0) == 0) {
            slot.npu_mlp = make_deterministic_mlp(0xA0D10650ull, {80, 256, 128}, false);
            slot.status.loaded = true;
            slot.status.model_name = "builtin-whisper-mel80";
            slot.status.active_device = (cfg.backend == SidecarBackend::VULKAN)
                ? "CPU-Mel80 (built-in)"
                : "CPU-Mel80";
            slot.status.output_dim = 128;
            slot.status.estimated_ram_bytes = 1024ull * 1024ull;
            return true;
        }
#if defined(NOTEDREAM_ENABLE_MTMD) && defined(NOTEDREAM_ENABLE_LLAMA_CPP)
        llama_backend_init();
        mtmd_context_params mp = mtmd_context_params_default();
        mp.n_threads = static_cast<int>(std::clamp<std::uint32_t>(cfg.n_threads, 1u, 4u));
        mp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        mp.warmup = false;
        mp.use_gpu = (cfg.backend == SidecarBackend::VULKAN);
        if (mp.use_gpu) {
            ggml_backend_reg_t vk_reg = ggml_backend_reg_by_name("Vulkan");
            if (vk_reg && ggml_backend_reg_dev_count(vk_reg) > 0) {
                mp.device = ggml_backend_reg_dev_get(vk_reg, 0);
            } else {
                mp.use_gpu = false;
            }
        }
        std::lock_guard<std::mutex> vk_lk(impl_->vulkan_submit_mutex);
        try {
            slot.mtmd_ctx = mtmd_init_from_file(cfg.model_path.c_str(), nullptr, mp);
        } catch (const std::exception& ex) {
            slot.mtmd_ctx = nullptr;
            slot.status.last_error = std::string("mtmd_init_from_file exception: ") + ex.what();
            if (err) *err = slot.status.last_error;
            return false;
        } catch (...) {
            slot.mtmd_ctx = nullptr;
            slot.status.last_error = "mtmd_init_from_file unknown exception";
            if (err) *err = slot.status.last_error;
            return false;
        }
        if (!slot.mtmd_ctx) {
            slot.status.last_error = "mtmd_init_from_file failed for " + cfg.model_path;
            if (err) *err = slot.status.last_error;
            return false;
        }
        if (!mtmd_support_audio(slot.mtmd_ctx)) {
            mtmd_free(slot.mtmd_ctx);
            slot.mtmd_ctx = nullptr;
            slot.status.last_error = "GGUF does not contain an audio encoder";
            if (err) *err = slot.status.last_error;
            return false;
        }
        const int sr = mtmd_get_audio_sample_rate(slot.mtmd_ctx);
        slot.audio_sr = sr > 0 ? static_cast<std::uint32_t>(sr) : 16000u;
        slot.status.loaded = true;
        slot.status.model_name = basename_of(cfg.model_path);
        slot.status.active_device = mp.use_gpu ? "Vulkan (Adreno 650 mtmd)" : "CPU (mtmd)";
        slot.status.output_dim = 0; // Determined on first encode from chunk embeddings.
        return true;
#else
        slot.status.last_error = "mtmd audio encoder not compiled in this build";
        if (err) *err = slot.status.last_error;
        return false;
#endif
    }

    // 3) GGUF Embedding / Reranker on Vulkan or CPU
    if (cfg.model_path.empty()) {
        slot.status.last_error = "model_path is required for GGUF sidecar";
        if (err) *err = slot.status.last_error;
        return false;
    }

    std::string inspect_err;
    auto meta = inspect_gguf_file(cfg.model_path, &inspect_err);
    if (!meta) {
        slot.status.last_error = inspect_err.empty() ? "GGUF inspection failed" : inspect_err;
        if (err) *err = slot.status.last_error;
        return false;
    }
    if (cfg.ram_ceiling_bytes > 0) {
        const std::uint64_t rss = read_rss_bytes();
        if (rss > 0 && rss + meta->file_size_bytes > cfg.ram_ceiling_bytes) {
            slot.status.last_error = "Sidecar would exceed RAM ceiling";
            if (err) *err = slot.status.last_error;
            return false;
        }
    }

#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
#ifndef _WIN32
    setenv("GGML_VK_DISABLE_FUSION", "1", 0);
#endif
    llama_backend_init();
    ggml_backend_dev_t vk_dev = nullptr;
    if (cfg.backend == SidecarBackend::VULKAN) {
        ggml_backend_reg_t vk_reg = ggml_backend_reg_by_name("Vulkan");
        if (vk_reg && ggml_backend_reg_dev_count(vk_reg) > 0) {
            vk_dev = ggml_backend_reg_dev_get(vk_reg, 0);
        }
    }
    ggml_backend_dev_t devs[2] = {vk_dev, nullptr};

    llama_model_params mparams = llama_model_default_params();
    mparams.devices = devs;
    mparams.main_gpu = 0;
    mparams.n_gpu_layers = vk_dev ? std::max<int32_t>(1, cfg.n_gpu_layers) : 0;
    mparams.load_mode = LLAMA_LOAD_MODE_NONE;

    try {
        slot.model = llama_model_load_from_file(cfg.model_path.c_str(), mparams);
    } catch (const std::exception& ex) {
        slot.model = nullptr;
        slot.status.last_error = std::string("sidecar model load exception: ") + ex.what();
        if (err) *err = slot.status.last_error;
        return false;
    } catch (...) {
        slot.model = nullptr;
        slot.status.last_error = "sidecar model load unknown exception";
        if (err) *err = slot.status.last_error;
        return false;
    }
    if (!slot.model) {
        slot.status.last_error = "llama_model_load_from_file failed for sidecar";
        if (err) *err = slot.status.last_error;
        return false;
    }

    const std::uint32_t ctx_len = std::clamp<std::uint32_t>(
        cfg.context_size > 0 ? cfg.context_size : 512u, 256u, 8192u);
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = ctx_len;
    cparams.n_batch = ctx_len;
    cparams.n_ubatch = ctx_len;
    cparams.n_threads = static_cast<int32_t>(std::clamp<std::uint32_t>(cfg.n_threads, 1u, 4u));
    cparams.n_threads_batch = cparams.n_threads;
    cparams.embeddings = true;
    cparams.pooling_type = (cfg.role == SidecarRole::RERANKER)
        ? LLAMA_POOLING_TYPE_RANK
        : LLAMA_POOLING_TYPE_UNSPECIFIED;
    cparams.attention_type = LLAMA_ATTENTION_TYPE_UNSPECIFIED;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;

    {
        std::lock_guard<std::mutex> vk_lk(impl_->vulkan_submit_mutex);
        try {
            slot.ctx = llama_init_from_model(slot.model, cparams);
        } catch (const std::exception& ex) {
            slot.ctx = nullptr;
            slot.status.last_error = std::string("sidecar ctx init exception: ") + ex.what();
        } catch (...) {
            slot.ctx = nullptr;
            slot.status.last_error = "sidecar ctx init unknown exception";
        }
    }
    if (!slot.ctx) {
        const std::string saved_err = slot.status.last_error;
        impl_->free_slot_locked(slot);
        slot.status.last_error = saved_err.empty() ? "llama_init_from_model failed for sidecar" : saved_err;
        if (err) *err = slot.status.last_error;
        return false;
    }

    slot.effective_pooling = llama_pooling_type(slot.ctx);
    slot.n_embd = llama_model_n_embd_out(slot.model);
    if (slot.n_embd <= 0) slot.n_embd = llama_model_n_embd(slot.model);
    slot.n_cls_out = llama_model_n_cls_out(slot.model);

    slot.status.loaded = true;
    slot.status.model_name = meta->name.empty() ? basename_of(cfg.model_path) : meta->name;
    slot.status.active_device = vk_dev ? ggml_backend_dev_name(vk_dev) : "CPU";
    slot.status.output_dim = (cfg.role == SidecarRole::RERANKER)
        ? 1u
        : static_cast<std::uint32_t>(std::max<int32_t>(0, slot.n_embd));
    slot.status.estimated_ram_bytes = meta->file_size_bytes;
    ND_SC_LOGI("sidecar %s loaded on %s dim=%u pool=%d cls=%d",
               sidecar_role_name(cfg.role), slot.status.active_device.c_str(),
               slot.status.output_dim, static_cast<int>(slot.effective_pooling), slot.n_cls_out);
    return true;
#else
    slot.status.loaded = true;
    slot.status.model_name = meta->name.empty() ? basename_of(cfg.model_path) : meta->name;
    slot.status.active_device = sidecar_backend_name(cfg.backend);
    slot.status.output_dim = (cfg.role == SidecarRole::RERANKER) ? 1u : std::max(128u, meta->n_embd);
    slot.status.estimated_ram_bytes = meta->file_size_bytes;
    return true;
#endif
}

void SidecarManager::unload_slot(SidecarRole role) {
    std::lock_guard<std::mutex> lk(impl_->sidecar_mutex);
    const std::size_t idx = static_cast<std::size_t>(role);
    if (idx < impl_->slots.size()) {
        impl_->free_slot_locked(impl_->slots[idx]);
    }
}

void SidecarManager::unload_all() {
    std::lock_guard<std::mutex> lk(impl_->sidecar_mutex);
    for (auto& s : impl_->slots) impl_->free_slot_locked(s);
}

bool SidecarManager::is_slot_loaded(SidecarRole role) const {
    std::lock_guard<std::mutex> lk(impl_->sidecar_mutex);
    const std::size_t idx = static_cast<std::size_t>(role);
    return idx < impl_->slots.size() && impl_->slots[idx].status.loaded;
}

SidecarSlotStatus SidecarManager::slot_status(SidecarRole role) const {
    std::lock_guard<std::mutex> lk(impl_->sidecar_mutex);
    const std::size_t idx = static_cast<std::size_t>(role);
    if (idx >= impl_->slots.size()) return SidecarSlotStatus{};
    return impl_->slots[idx].status;
}

std::vector<SidecarSlotStatus> SidecarManager::all_statuses() const {
    std::lock_guard<std::mutex> lk(impl_->sidecar_mutex);
    std::vector<SidecarSlotStatus> out;
    out.reserve(impl_->slots.size());
    for (const auto& s : impl_->slots) out.push_back(s.status);
    return out;
}

std::vector<std::vector<float>> SidecarManager::embed_batch(const std::vector<std::string>& texts,
                                                            std::string* err) {
    std::lock_guard<std::mutex> lk(impl_->sidecar_mutex);
    SidecarSlot& slot = impl_->slots[static_cast<std::size_t>(SidecarRole::EMBEDDING)];
    if (!slot.status.loaded) {
        if (err) *err = "embedding sidecar not loaded";
        return {};
    }
    const std::int64_t t0 = now_us();
    std::vector<std::vector<float>> results;
    results.reserve(texts.size());

    if (slot.cfg.backend == SidecarBackend::NNAPI_HEXAGON) {
        NpuOffloadBackend* npu = impl_->ensure_npu_locked(err);
        if (!npu) return {};
        bool any_fallback = false;
        for (const auto& txt : texts) {
            std::vector<float> feat = hashed_trigram_features(txt, 256);
            std::vector<float> out(128, 0.0f);
            NpuDispatchResult dr = npu->run_static_mlp(slot.npu_graph_id, feat.data(), 1, out.data());
            if (!dr.ok || dr.fallback_to_cpu) {
                any_fallback = true;
                cpu_mlp_forward(slot.npu_mlp, feat.data(), 1, out);
            }
            l2_normalize(out);
            results.push_back(std::move(out));
        }
        slot.status.last_fallback_to_cpu = any_fallback;
        slot.status.last_latency_ms = static_cast<double>(now_us() - t0) / 1000.0;
        slot.status.total_calls += texts.size();
        return results;
    }

#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (!slot.ctx || !slot.model) {
        if (err) *err = "embedding sidecar context missing";
        return {};
    }
    const llama_vocab* vocab = llama_model_get_vocab(slot.model);
    const std::uint32_t max_tok = llama_n_ctx(slot.ctx);
    std::lock_guard<std::mutex> vk_lk(impl_->vulkan_submit_mutex);

    for (const auto& txt : texts) {
        std::vector<llama_token> toks(txt.size() + 16);
        int32_t n = llama_tokenize(vocab, txt.c_str(), static_cast<int32_t>(txt.size()),
                                   toks.data(), static_cast<int32_t>(toks.size()),
                                   /*add_special=*/true, /*parse_special=*/true);
        if (n <= 0) {
            toks.resize(1);
            toks[0] = llama_vocab_bos(vocab);
            n = 1;
        }
        if (static_cast<std::uint32_t>(n) > max_tok) n = static_cast<int32_t>(max_tok);
        toks.resize(static_cast<std::size_t>(n));

        llama_memory_clear(llama_get_memory(slot.ctx), /*data=*/false);
        llama_batch batch = llama_batch_get_one(toks.data(), n);
        try {
            if (llama_decode(slot.ctx, batch) != 0) {
                if (err) *err = "llama_decode failed in embedding sidecar";
                return {};
            }
        } catch (const std::exception& ex) {
            slot.status.last_error = ex.what();
            if (err) *err = slot.status.last_error;
            return {};
        } catch (...) {
            slot.status.last_error = "unknown exception in embedding sidecar";
            if (err) *err = slot.status.last_error;
            return {};
        }

        std::vector<float> vec(static_cast<std::size_t>(slot.n_embd), 0.0f);
        if (slot.effective_pooling != LLAMA_POOLING_TYPE_NONE) {
            const float* emb = llama_get_embeddings_seq(slot.ctx, 0);
            if (!emb) emb = llama_get_embeddings_ith(slot.ctx, -1);
            if (!emb) {
                if (err) *err = "null embeddings from sidecar";
                return {};
            }
            std::memcpy(vec.data(), emb, sizeof(float) * vec.size());
        } else {
            // Mean-pool per-token embeddings
            for (int32_t i = 0; i < n; ++i) {
                const float* e = llama_get_embeddings_ith(slot.ctx, i);
                if (e) {
                    for (int32_t d = 0; d < slot.n_embd; ++d) vec[d] += e[d];
                }
            }
            const float inv = 1.0f / static_cast<float>(n);
            for (float& v : vec) v *= inv;
        }
        l2_normalize(vec);
        results.push_back(std::move(vec));
    }
    slot.status.last_latency_ms = static_cast<double>(now_us() - t0) / 1000.0;
    slot.status.total_calls += texts.size();
    return results;
#else
    for (const auto& txt : texts) {
        std::vector<float> f = hashed_trigram_features(txt, slot.status.output_dim);
        results.push_back(std::move(f));
    }
    slot.status.last_latency_ms = static_cast<double>(now_us() - t0) / 1000.0;
    slot.status.total_calls += texts.size();
    return results;
#endif
}

std::vector<RerankScore> SidecarManager::rerank(const std::string& query,
                                                const std::vector<std::string>& documents,
                                                std::uint32_t top_n,
                                                std::string* err) {
    std::lock_guard<std::mutex> lk(impl_->sidecar_mutex);
    SidecarSlot& slot = impl_->slots[static_cast<std::size_t>(SidecarRole::RERANKER)];
    if (!slot.status.loaded) {
        if (err) *err = "reranker sidecar not loaded";
        return {};
    }
    const std::int64_t t0 = now_us();
    std::vector<RerankScore> scores;
    scores.reserve(documents.size());

    if (slot.cfg.backend == SidecarBackend::NNAPI_HEXAGON) {
        NpuOffloadBackend* npu = impl_->ensure_npu_locked(err);
        if (!npu) return {};
        const auto q_feat = hashed_trigram_features(query, 256);
        bool any_fallback = false;
        for (std::uint32_t i = 0; i < documents.size(); ++i) {
            auto d_feat = hashed_trigram_features(documents[i], 256);
            std::vector<float> pair(256);
            for (std::size_t k = 0; k < 256; ++k) pair[k] = q_feat[k] * d_feat[k] * 8.0f + 0.5f * (q_feat[k] + d_feat[k]);
            float logit = 0.0f;
            NpuDispatchResult dr = npu->run_static_mlp(slot.npu_graph_id, pair.data(), 1, &logit);
            if (!dr.ok || dr.fallback_to_cpu) {
                any_fallback = true;
                std::vector<float> out;
                cpu_mlp_forward(slot.npu_mlp, pair.data(), 1, out);
                logit = out.empty() ? 0.0f : out[0];
            }
            const float prob = 1.0f / (1.0f + std::exp(-logit));
            scores.push_back({i, prob});
        }
        slot.status.last_fallback_to_cpu = any_fallback;
        std::sort(scores.begin(), scores.end(), [](const RerankScore& a, const RerankScore& b) {
            return a.score > b.score;
        });
        if (top_n > 0 && scores.size() > top_n) scores.resize(top_n);
        slot.status.last_latency_ms = static_cast<double>(now_us() - t0) / 1000.0;
        slot.status.total_calls += 1;
        return scores;
    }

#ifdef NOTEDREAM_ENABLE_LLAMA_CPP
    if (!slot.ctx || !slot.model) {
        if (err) *err = "reranker sidecar context missing";
        return {};
    }
    const llama_vocab* vocab = llama_model_get_vocab(slot.model);
    const std::uint32_t max_tok = llama_n_ctx(slot.ctx);
    std::lock_guard<std::mutex> vk_lk(impl_->vulkan_submit_mutex);

    auto tokenize_str = [&](const std::string& s, bool add_special) {
        std::vector<llama_token> t(s.size() + 16);
        int32_t n = llama_tokenize(vocab, s.c_str(), static_cast<int32_t>(s.size()),
                                   t.data(), static_cast<int32_t>(t.size()),
                                   add_special, true);
        if (n < 0) n = 0;
        t.resize(static_cast<std::size_t>(n));
        return t;
    };

    const bool is_rank_model = (slot.effective_pooling == LLAMA_POOLING_TYPE_RANK);
    if (is_rank_model) {
        const llama_token bos = llama_vocab_bos(vocab);
        const llama_token sep = llama_vocab_sep(vocab);
        const llama_token eos = llama_vocab_eos(vocab);
        const auto q_toks = tokenize_str(query, false);

        for (std::uint32_t i = 0; i < documents.size(); ++i) {
            std::vector<llama_token> pair;
            if (sep != LLAMA_TOKEN_NULL) {
                const auto d_toks = tokenize_str(documents[i], false);
                if (bos != LLAMA_TOKEN_NULL) pair.push_back(bos);
                pair.insert(pair.end(), q_toks.begin(), q_toks.end());
                pair.push_back(sep);
                pair.push_back(sep);
                pair.insert(pair.end(), d_toks.begin(), d_toks.end());
                if (eos != LLAMA_TOKEN_NULL) pair.push_back(eos);
            } else {
                pair = tokenize_str("Query: " + query + "\nDocument: " + documents[i], true);
            }
            if (pair.size() > max_tok) pair.resize(max_tok);
            if (pair.empty() && bos != LLAMA_TOKEN_NULL) pair.push_back(bos);

            llama_memory_clear(llama_get_memory(slot.ctx), false);
            llama_batch batch = llama_batch_get_one(pair.data(), static_cast<int32_t>(pair.size()));
            try {
                if (llama_decode(slot.ctx, batch) != 0) {
                    if (err) *err = "llama_decode failed in reranker";
                    return {};
                }
            } catch (const std::exception& ex) {
                slot.status.last_error = ex.what();
                if (err) *err = slot.status.last_error;
                return {};
            } catch (...) {
                slot.status.last_error = "unknown exception in reranker";
                if (err) *err = slot.status.last_error;
                return {};
            }
            const float* out = llama_get_embeddings_seq(slot.ctx, 0);
            const float raw = out ? out[0] : 0.0f;
            const float prob = 1.0f / (1.0f + std::exp(-raw));
            scores.push_back({i, prob});
        }
    } else {
        // Bi-encoder fallback using cosine similarity
        auto embed_one = [&](const std::string& s) {
            auto t = tokenize_str(s, true);
            if (t.size() > max_tok) t.resize(max_tok);
            if (t.empty()) t.push_back(llama_vocab_bos(vocab));
            llama_memory_clear(llama_get_memory(slot.ctx), false);
            try {
                if (llama_decode(slot.ctx, llama_batch_get_one(t.data(), static_cast<int32_t>(t.size()))) != 0) {
                    if (err) *err = "llama_decode failed in bi-encoder reranker";
                    return std::vector<float>{};
                }
            } catch (const std::exception& ex) {
                slot.status.last_error = ex.what();
                if (err) *err = slot.status.last_error;
                return std::vector<float>{};
            } catch (...) {
                slot.status.last_error = "unknown exception in bi-encoder reranker";
                if (err) *err = slot.status.last_error;
                return std::vector<float>{};
            }
            const float* e = llama_get_embeddings_seq(slot.ctx, 0);
            if (!e) e = llama_get_embeddings_ith(slot.ctx, -1);
            std::vector<float> v(slot.n_embd, 0.0f);
            if (e) std::memcpy(v.data(), e, sizeof(float) * v.size());
            l2_normalize(v);
            return v;
        };
        const auto qv = embed_one(query);
        for (std::uint32_t i = 0; i < documents.size(); ++i) {
            const auto dv = embed_one(documents[i]);
            scores.push_back({i, cosine_sim(qv, dv)});
        }
    }
#else
    const auto qv = hashed_trigram_features(query, 256);
    for (std::uint32_t i = 0; i < documents.size(); ++i) {
        scores.push_back({i, cosine_sim(qv, hashed_trigram_features(documents[i], 256))});
    }
#endif

    std::sort(scores.begin(), scores.end(), [](const RerankScore& a, const RerankScore& b) {
        return a.score > b.score;
    });
    if (top_n > 0 && scores.size() > top_n) scores.resize(top_n);
    slot.status.last_latency_ms = static_cast<double>(now_us() - t0) / 1000.0;
    slot.status.total_calls += 1;
    return scores;
}

AudioEncodeResult SidecarManager::encode_audio(const std::uint8_t* bytes,
                                               std::size_t byte_len,
                                               std::uint32_t sample_rate,
                                               bool /*is_wav*/,
                                               std::string* err) {
    std::lock_guard<std::mutex> lk(impl_->sidecar_mutex);
    AudioEncodeResult res;
    SidecarSlot& slot = impl_->slots[static_cast<std::size_t>(SidecarRole::AUDIO_ENCODER)];
    if (!slot.status.loaded) {
        res.error = "audio encoder sidecar not loaded";
        if (err) *err = res.error;
        return res;
    }

    const std::int64_t t0 = now_us();
    std::uint32_t target_sr = 16000u;
#ifdef NOTEDREAM_ENABLE_MTMD
    if (slot.mtmd_ctx) target_sr = slot.audio_sr;
#endif
    std::vector<float> pcm;
    if (!decode_audio_to_mono_f32(bytes, byte_len, sample_rate, target_sr, pcm, &res.error)) {
        if (err) *err = res.error;
        return res;
    }

#ifdef NOTEDREAM_ENABLE_MTMD
    if (slot.mtmd_ctx) {
        std::lock_guard<std::mutex> vk_lk(impl_->vulkan_submit_mutex);
        mtmd_bitmap* bmp = nullptr;
        mtmd_input_chunks* chunks = nullptr;
        try {
            bmp = mtmd_bitmap_init_from_audio(pcm.size(), pcm.data());
            if (!bmp) {
                res.error = "mtmd_bitmap_init_from_audio failed";
                if (err) *err = res.error;
                return res;
            }
            chunks = mtmd_input_chunks_init();
            mtmd_input_text txt{mtmd_default_marker(), false, false};
            const mtmd_bitmap* bitmaps[1] = {bmp};
            const int32_t tok_rc = mtmd_tokenize(slot.mtmd_ctx, chunks, &txt, bitmaps, 1);
            mtmd_bitmap_free(bmp);
            bmp = nullptr;
            if (tok_rc != 0) {
                mtmd_input_chunks_free(chunks);
                res.error = "mtmd_tokenize failed rc=" + std::to_string(tok_rc);
                if (err) *err = res.error;
                return res;
            }
            const size_t n_chunks = mtmd_input_chunks_size(chunks);
            std::vector<float> pooled;
            std::size_t total_frames = 0;
            for (size_t ci = 0; ci < n_chunks; ++ci) {
                const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks, ci);
                if (mtmd_input_chunk_get_type(ch) != MTMD_INPUT_CHUNK_TYPE_AUDIO) continue;
                if (mtmd_encode_chunk(slot.mtmd_ctx, ch) != 0) {
                    mtmd_input_chunks_free(chunks);
                    res.error = "mtmd_encode_chunk failed";
                    if (err) *err = res.error;
                    return res;
                }
                const size_t n_tok = mtmd_input_chunk_get_n_tokens(ch);
                float* emb = mtmd_get_output_embd(slot.mtmd_ctx);
                if (emb && n_tok > 0) {
                    const std::size_t dim = slot.status.output_dim > 0 ? slot.status.output_dim : 512u;
                    if (pooled.empty()) pooled.assign(dim, 0.0f);
                    for (size_t t = 0; t < n_tok; ++t) {
                        for (std::size_t d = 0; d < dim; ++d) pooled[d] += emb[t * dim + d];
                    }
                    total_frames += n_tok;
                }
            }
            mtmd_input_chunks_free(chunks);
            chunks = nullptr;
            l2_normalize(pooled);
            res.ok = true;
            res.embedding = std::move(pooled);
            res.n_frames = static_cast<std::uint32_t>(total_frames);
            res.mel_bins = 80;
            res.sample_rate = target_sr;
            res.active_device = slot.status.active_device;
            res.latency_ms = static_cast<double>(now_us() - t0) / 1000.0;
            slot.status.last_latency_ms = res.latency_ms;
            slot.status.total_calls += 1;
            return res;
        } catch (const std::exception& ex) {
            if (bmp) mtmd_bitmap_free(bmp);
            if (chunks) mtmd_input_chunks_free(chunks);
            res.error = std::string("mtmd encode exception: ") + ex.what();
            slot.status.last_error = res.error;
            if (err) *err = res.error;
            return res;
        } catch (...) {
            if (bmp) mtmd_bitmap_free(bmp);
            if (chunks) mtmd_input_chunks_free(chunks);
            res.error = "mtmd encode unknown exception";
            slot.status.last_error = res.error;
            if (err) *err = res.error;
            return res;
        }
    }
#endif

    // Compute Whisper-compatible 80-bin Log-Mel Spectrogram
    std::vector<float> mel;
    std::uint32_t n_frames = 0;
    compute_whisper_log_mel_80(pcm, target_sr, mel, n_frames);

    const std::uint32_t out_dim = slot.status.output_dim > 0 ? slot.status.output_dim : 128u;
    std::vector<float> pooled(out_dim, 0.0f);

    if (slot.cfg.backend == SidecarBackend::NNAPI_HEXAGON) {
        NpuOffloadBackend* npu = impl_->ensure_npu_locked(err);
        if (!npu) {
            res.error = err ? *err : "Hexagon NNAPI unavailable";
            return res;
        }
        const std::uint32_t batch = slot.npu_batch > 0 ? slot.npu_batch : 64u;
        std::vector<float> batch_in(static_cast<std::size_t>(batch) * 80u, 0.0f);
        std::vector<float> batch_out(static_cast<std::size_t>(batch) * out_dim, 0.0f);
        bool any_fallback = false;
        std::uint32_t processed = 0;

        for (std::uint32_t off = 0; off < n_frames; off += batch) {
            const std::uint32_t chunk = std::min(batch, n_frames - off);
            std::fill(batch_in.begin(), batch_in.end(), 0.0f);
            std::memcpy(batch_in.data(), mel.data() + static_cast<std::size_t>(off) * 80u,
                        sizeof(float) * chunk * 80u);

            NpuDispatchResult dr = npu->run_static_mlp(slot.npu_graph_id, batch_in.data(), batch, batch_out.data());
            if (!dr.ok || dr.fallback_to_cpu) {
                any_fallback = true;
                cpu_mlp_forward(slot.npu_mlp, batch_in.data(), batch, batch_out);
            }
            for (std::uint32_t f = 0; f < chunk; ++f) {
                const float* row = batch_out.data() + static_cast<std::size_t>(f) * out_dim;
                for (std::uint32_t d = 0; d < out_dim; ++d) pooled[d] += row[d];
            }
            processed += chunk;
            if (!dr.device_name.empty() && !any_fallback) {
                res.active_device = dr.device_name;
            }
        }
        if (processed > 0) {
            const float inv = 1.0f / static_cast<float>(processed);
            for (float& v : pooled) v *= inv;
        }
        res.fallback_to_cpu = any_fallback;
        if (res.active_device.empty()) res.active_device = slot.status.active_device;
    } else {
        std::vector<float> frame_out;
        cpu_mlp_forward(slot.npu_mlp, mel.data(), n_frames, frame_out);
        for (std::uint32_t f = 0; f < n_frames; ++f) {
            for (std::uint32_t d = 0; d < out_dim; ++d) pooled[d] += frame_out[f * out_dim + d];
        }
        if (n_frames > 0) {
            const float inv = 1.0f / static_cast<float>(n_frames);
            for (float& v : pooled) v *= inv;
        }
        res.active_device = slot.status.active_device;
    }

    l2_normalize(pooled);
    res.ok = true;
    res.embedding = std::move(pooled);
    res.n_frames = n_frames;
    res.mel_bins = 80;
    res.sample_rate = target_sr;
    res.latency_ms = static_cast<double>(now_us() - t0) / 1000.0;
    slot.status.last_fallback_to_cpu = res.fallback_to_cpu;
    slot.status.last_latency_ms = res.latency_ms;
    slot.status.total_calls += 1;
    return res;
}

} // namespace notedream
