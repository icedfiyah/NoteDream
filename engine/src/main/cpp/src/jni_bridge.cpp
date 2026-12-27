// jni_bridge.cpp — JNI bindings for com.notedream.engine.NativeEngine.
//
// Matches notedream/notedream_engine.hpp and NativeEngine.kt verbatim.
// Guarded by NOTEDREAM_BUILD_JNI / __ANDROID__ so host unit tests without
// JDK JNI headers still compile cleanly; also compile-testable on Windows MSVC
// when -DNOTEDREAM_BUILD_JNI=ON and JDK include paths are passed.
//
// Target SoC: Snapdragon 865+ (Cortex-A77, ARMv8.2-A + fp16 + dotprod only).

#if defined(__ANDROID__) || defined(NOTEDREAM_BUILD_JNI)

#include <jni.h>
#ifdef __ANDROID__
#include <android/log.h>
#define ND_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "NoteDreamJNI", __VA_ARGS__)
#else
#define ND_LOGE(...) ((void)0)
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#include "notedream/hardware_probe.hpp"
#include "notedream/notedream_engine.hpp"
#include "notedream/types.hpp"

namespace {

using notedream::ActivationProbeRequest;
using notedream::ActivationProbeResult;
using notedream::AudioEncodeResult;
using notedream::CaaExtractRequest;
using notedream::CaaExtractResult;
using notedream::EngineConfig;
using notedream::ExecutionMode;
using notedream::GenerationParams;
using notedream::GpuBackendType;
using notedream::SidecarBackend;
using notedream::SidecarConfig;
using notedream::SidecarRole;
using notedream::SidecarSlotStatus;
using notedream::SteeringOverride;
using notedream::SteeringVectorData;
using notedream::sidecar_backend_name;
using notedream::sidecar_role_name;
using notedream::HardwareCapabilities;
using notedream::NoteDreamEngine;
using notedream::KvCacheQuant;
using notedream::ModelMetadata;
using notedream::NpuBackendType;
using notedream::RooflineProfile;
using notedream::TelemetrySnapshot;
using notedream::ThermalLevel;

// RAII helper for JNI jstring -> std::string conversion.
class JniString {
public:
    JniString(JNIEnv* env, jstring s) : env_(env), src_(s) {
        if (src_ != nullptr) {
            chars_ = env->GetStringUTFChars(src_, nullptr);
        }
    }
    ~JniString() {
        if (chars_ != nullptr && src_ != nullptr) {
            env_->ReleaseStringUTFChars(src_, chars_);
        }
    }
    JniString(const JniString&) = delete;
    JniString& operator=(const JniString&) = delete;

    std::string str() const {
        return (chars_ != nullptr) ? std::string(chars_) : std::string();
    }

private:
    JNIEnv* env_;
    jstring src_;
    const char* chars_ = nullptr;
};

// CheckJNI-safe UTF-8 -> UTF-16 conversion (handles 4-byte emoji and split BPE byte fragments).
inline jstring makeJString(JNIEnv* env, const std::string& s) {
    std::vector<jchar> out;
    out.reserve(s.size());
    const auto* p = reinterpret_cast<const unsigned char*>(s.data());
    const std::size_t n = s.size();
    std::size_t i = 0;
    while (i < n) {
        std::uint32_t cp = 0xFFFD;
        const unsigned char b0 = p[i];
        if (b0 < 0x80) {
            cp = b0;
            ++i;
        } else if ((b0 & 0xE0) == 0xC0 && i + 1 < n && (p[i + 1] & 0xC0) == 0x80) {
            cp = ((b0 & 0x1Fu) << 6) | (p[i + 1] & 0x3Fu);
            if (cp < 0x80) cp = 0xFFFD;
            i += 2;
        } else if ((b0 & 0xF0) == 0xE0 && i + 2 < n &&
                   (p[i + 1] & 0xC0) == 0x80 && (p[i + 2] & 0xC0) == 0x80) {
            cp = ((b0 & 0x0Fu) << 12) | ((p[i + 1] & 0x3Fu) << 6) | (p[i + 2] & 0x3Fu);
            if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) cp = 0xFFFD;
            i += 3;
        } else if ((b0 & 0xF8) == 0xF0 && i + 3 < n &&
                   (p[i + 1] & 0xC0) == 0x80 && (p[i + 2] & 0xC0) == 0x80 && (p[i + 3] & 0xC0) == 0x80) {
            cp = ((b0 & 0x07u) << 18) | ((p[i + 1] & 0x3Fu) << 12) |
                 ((p[i + 2] & 0x3Fu) << 6) | (p[i + 3] & 0x3Fu);
            if (cp < 0x10000 || cp > 0x10FFFF) cp = 0xFFFD;
            i += 4;
        } else {
            ++i;
        }
        if (cp <= 0xFFFF) {
            out.push_back(static_cast<jchar>(cp));
        } else {
            cp -= 0x10000;
            out.push_back(static_cast<jchar>(0xD800 + (cp >> 10)));
            out.push_back(static_cast<jchar>(0xDC00 + (cp & 0x3FF)));
        }
    }
    return env->NewString(out.data(), static_cast<jsize>(out.size()));
}

std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

const char* thermalName(ThermalLevel level) {
    switch (level) {
        case ThermalLevel::NONE:      return "NONE";
        case ThermalLevel::LIGHT:     return "LIGHT";
        case ThermalLevel::MODERATE:  return "MODERATE";
        case ThermalLevel::SEVERE:    return "SEVERE";
        case ThermalLevel::CRITICAL:  return "CRITICAL";
        case ThermalLevel::EMERGENCY: return "EMERGENCY";
        case ThermalLevel::SHUTDOWN:  return "SHUTDOWN";
    }
    return "NONE";
}

// Keys match ModelMetadataDto @SerialName annotations in NativeEngine.kt.
std::string modelMetadataToJson(const ModelMetadata& m) {
    std::ostringstream j;
    j << '{'
      << "\"path\":\"" << jsonEscape(m.path) << "\","
      << "\"name\":\"" << jsonEscape(m.name) << "\","
      << "\"arch\":\"" << jsonEscape(m.arch) << "\","
      << "\"quant_type\":\"" << jsonEscape(m.quant_type) << "\","
      << "\"param_count\":" << m.param_count << ','
      << "\"n_layers\":" << m.n_layers << ','
      << "\"n_heads\":" << m.n_heads << ','
      << "\"n_kv_heads\":" << m.n_kv_heads << ','
      << "\"n_embd\":" << m.n_embd << ','
      << "\"context_length\":" << m.context_length << ','
      << "\"file_size_bytes\":" << m.file_size_bytes << ','
      << "\"estimated_ram_bytes\":" << m.estimated_ram_bytes << ','
      << "\"kv_cache_bytes_per_token\":" << m.kv_cache_bytes_per_token
      << '}';
    return j.str();
}

// Keys match TelemetrySnapshotDto @SerialName annotations in NativeEngine.kt.
std::string telemetryToJson(const TelemetrySnapshot& t) {
    std::ostringstream j;
    j << '{'
      << "\"prefill_tok_s\":" << t.prefill_tok_s << ','
      << "\"decode_tok_s\":" << t.decode_tok_s << ','
      << "\"cpu_util_pct\":" << t.cpu_util_pct << ','
      << "\"gpu_util_pct\":" << t.gpu_util_pct << ','
      << "\"npu_util_pct\":" << t.npu_util_pct << ','
      << "\"ram_used_bytes\":" << t.ram_used_bytes << ','
      << "\"thermal_level\":\"" << thermalName(t.thermal_level) << "\","
      << "\"active_micro_batch_size\":" << t.active_micro_batch_size << ','
      << "\"contention_factor\":" << t.contention_factor
      << '}';
    return j.str();
}

NoteDreamEngine* engineFromHandle(JNIEnv* env, jlong handle) {
    if (handle == 0) {
        jclass cls = env->FindClass("java/lang/IllegalArgumentException");
        if (cls != nullptr) {
            env->ThrowNew(cls, "Null NoteDreamEngine handle");
        }
        return nullptr;
    }
    return reinterpret_cast<NoteDreamEngine*>(static_cast<std::uintptr_t>(handle));
}

std::vector<std::string> toStringVector(JNIEnv* env, jobjectArray arr) {
    std::vector<std::string> out;
    if (arr == nullptr) return out;
    const jsize n = env->GetArrayLength(arr);
    out.reserve(static_cast<std::size_t>(n));
    for (jsize i = 0; i < n; ++i) {
        auto item = static_cast<jstring>(env->GetObjectArrayElement(arr, i));
        if (item != nullptr) {
            {
                JniString js(env, item);
                out.push_back(js.str());
            }
            env->DeleteLocalRef(item);
        }
    }
    return out;
}

template <typename EnumT>
EnumT clampEnum(jint value, jint maxValue, EnumT fallback) {
    if (value < 0 || value > maxValue) return fallback;
    return static_cast<EnumT>(value);
}

std::string sidecarStatusToJson(const SidecarSlotStatus& s) {
    std::ostringstream oss;
    oss << '{'
        << "\"role\":\"" << sidecar_role_name(s.role) << "\","
        << "\"backend\":\"" << sidecar_backend_name(s.backend) << "\","
        << "\"loaded\":" << (s.loaded ? "true" : "false") << ','
        << "\"model_path\":\"" << jsonEscape(s.model_path) << "\","
        << "\"model_name\":\"" << jsonEscape(s.model_name) << "\","
        << "\"active_device\":\"" << jsonEscape(s.active_device) << "\","
        << "\"output_dim\":" << s.output_dim << ','
        << "\"estimated_ram_bytes\":" << s.estimated_ram_bytes << ','
        << "\"last_latency_ms\":" << s.last_latency_ms << ','
        << "\"total_calls\":" << s.total_calls << ','
        << "\"last_fallback_to_cpu\":" << (s.last_fallback_to_cpu ? "true" : "false") << ','
        << "\"last_error\":\"" << jsonEscape(s.last_error) << "\""
        << '}';
    return oss.str();
}

std::string sidecarsArrayToJson(const std::vector<SidecarSlotStatus>& list) {
    std::ostringstream oss;
    oss << '[';
    for (std::size_t i = 0; i < list.size(); ++i) {
        if (i > 0) oss << ',';
        oss << sidecarStatusToJson(list[i]);
    }
    oss << ']';
    return oss.str();
}

std::string steeringVectorsArrayToJson(const std::vector<SteeringVectorData>& list) {
    std::ostringstream oss;
    oss << '[';
    for (std::size_t i = 0; i < list.size(); ++i) {
        if (i > 0) oss << ',';
        const auto& v = list[i];
        oss << '{'
            << "\"id\":\"" << jsonEscape(v.id) << "\","
            << "\"name\":\"" << jsonEscape(v.name) << "\","
            << "\"path\":\"" << jsonEscape(v.path) << "\","
            << "\"model_hint\":\"" << jsonEscape(v.model_hint) << "\","
            << "\"n_embd\":" << v.n_embd << ','
            << "\"n_layers\":" << v.n_layers << ','
            << "\"alpha\":" << v.alpha << ','
            << "\"layer_start\":" << v.layer_start << ','
            << "\"layer_end\":" << v.layer_end << ','
            << "\"normalize\":" << (v.normalize ? "true" : "false") << ','
            << "\"enabled\":" << (v.enabled ? "true" : "false") << ','
            << "\"use_rms_scaling\":" << (v.use_rms_scaling ? "true" : "false") << ','
            << "\"rho\":" << v.rho << ','
            << "\"method\":\"" << jsonEscape(v.method) << "\","
            << "\"pooling\":\"" << jsonEscape(v.pooling) << "\","
            << "\"neutral_pca_k\":" << v.neutral_pca_k << ','
            << "\"has_neutral_rms\":" << (!v.neutral_rms.empty() ? "true" : "false")
            << '}';
    }
    oss << ']';
    return oss.str();
}

} // namespace

extern "C" {

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* /*vm*/, void* /*reserved*/) {
#ifndef _WIN32
    // Adreno 650 Vulkan 1.1.128 rejects dynamically codegen'd epilogue-fused SPIR-V shaders.
    // Set globally before any ggml_vk_get_device() call can cache disable_fusion = false.
    setenv("GGML_VK_DISABLE_FUSION", "1", 0);
#endif
    return JNI_VERSION_1_6;
}

JNIEXPORT jlong JNICALL
Java_com_notedream_engine_NativeEngine_nativeCreate(JNIEnv* /*env*/, jobject /*thiz*/) {
    auto* engine = new NoteDreamEngine();
    return static_cast<jlong>(reinterpret_cast<std::uintptr_t>(engine));
}

JNIEXPORT void JNICALL
Java_com_notedream_engine_NativeEngine_nativeDestroy(JNIEnv* /*env*/, jobject /*thiz*/,
                                                        jlong handle) {
    if (handle == 0) return;
    delete reinterpret_cast<NoteDreamEngine*>(static_cast<std::uintptr_t>(handle));
}

JNIEXPORT jstring JNICALL
Java_com_notedream_engine_NativeEngine_nativeProbeHardwareJson(JNIEnv* env, jobject /*thiz*/,
                                                                  jlong handle) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return nullptr;
    const HardwareCapabilities caps = e->probe_device();
    return makeJString(env, notedream::capabilities_to_json(caps));
}

JNIEXPORT jstring JNICALL
Java_com_notedream_engine_NativeEngine_nativeRunRooflineCalibrationJson(JNIEnv* env,
                                                                           jobject /*thiz*/,
                                                                           jlong handle) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return nullptr;
    (void)e->run_roofline_calibration();
    return makeJString(env, e->get_roofline_profile_json());
}

JNIEXPORT jstring JNICALL
Java_com_notedream_engine_NativeEngine_nativeGetRooflineProfileJson(JNIEnv* env,
                                                                       jobject /*thiz*/,
                                                                       jlong handle) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return nullptr;
    return makeJString(env, e->get_roofline_profile_json());
}

JNIEXPORT jstring JNICALL
Java_com_notedream_engine_NativeEngine_nativeInspectModelJson(JNIEnv* env, jobject /*thiz*/,
                                                                 jlong handle,
                                                                 jstring ggufPath) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return nullptr;
    JniString path(env, ggufPath);
    std::string err;
    const auto meta = e->inspect_model(path.str(), &err);
    if (!meta) return nullptr;
    return makeJString(env, modelMetadataToJson(*meta));
}

JNIEXPORT jboolean JNICALL
Java_com_notedream_engine_NativeEngine_nativeLoadModel(JNIEnv* env, jobject /*thiz*/,
                                                          jlong handle, jstring ggufPath,
                                                          jint mode, jint gpuBackend,
                                                          jint npuBackend, jint nGpuLayers,
                                                          jfloat npuPrefillRatio,
                                                          jint microBatchSize,
                                                          jint bigCoreAffinity, jint nThreads,
                                                          jint contextSize, jint kvQuant,
                                                          jboolean flashAttention,
                                                          jboolean useMmap, jboolean useMlock,
                                                          jboolean speculativeDecoding,
                                                          jstring draftModelPath,
                                                          jlong ramCeilingBytes,
                                                          jboolean thermalGuard) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return JNI_FALSE;

    JniString path(env, ggufPath);
    JniString draft(env, draftModelPath);

    EngineConfig cfg;
    cfg.mode = clampEnum<ExecutionMode>(mode, 3, ExecutionMode::AUTO_ROOFLINE);
    cfg.gpu_backend = clampEnum<GpuBackendType>(gpuBackend, 2, GpuBackendType::VULKAN);
    cfg.npu_backend = clampEnum<NpuBackendType>(npuBackend, 2, NpuBackendType::NONE);
    cfg.n_gpu_layers = nGpuLayers;
    cfg.npu_prefill_ratio = npuPrefillRatio;
    cfg.micro_batch_size = microBatchSize > 0 ? static_cast<std::uint32_t>(microBatchSize) : 1u;
    // Preserve full core bitmask (e.g., 0xF0 for SM8250-AB Cortex-A77 big cores).
    cfg.big_core_affinity = bigCoreAffinity > 0 ? static_cast<std::uint32_t>(bigCoreAffinity) : 0u;
    cfg.n_threads = nThreads > 0 ? static_cast<std::uint32_t>(nThreads) : 0u;
    cfg.context_size = contextSize > 0 ? static_cast<std::uint32_t>(contextSize) : 2048u;
    cfg.kv_quant = clampEnum<KvCacheQuant>(kvQuant, 2, KvCacheQuant::F16);
    cfg.flash_attention = (flashAttention != JNI_FALSE);
    cfg.use_mmap = (useMmap != JNI_FALSE);
    cfg.use_mlock = (useMlock != JNI_FALSE);
    cfg.speculative_decoding = (speculativeDecoding != JNI_FALSE);
    cfg.draft_model_path = draft.str();
    cfg.ram_ceiling_bytes = ramCeilingBytes > 0 ? static_cast<std::uint64_t>(ramCeilingBytes) : 0u;
    cfg.thermal_guard = (thermalGuard != JNI_FALSE);

    std::string err;
    const bool ok = e->load_model(path.str(), cfg, &err);
    if (!ok) {
        ND_LOGE("load_model failed for %s: %s", path.str().c_str(), err.c_str());
    }
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_notedream_engine_NativeEngine_nativeUnloadModel(JNIEnv* env, jobject /*thiz*/,
                                                            jlong handle) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return;
    e->unload_model();
}

JNIEXPORT jboolean JNICALL
Java_com_notedream_engine_NativeEngine_nativeIsModelLoaded(JNIEnv* env, jobject /*thiz*/,
                                                              jlong handle) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return JNI_FALSE;
    return e->is_model_loaded() ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_notedream_engine_NativeEngine_nativeOnThermalStatusChanged(JNIEnv* env,
                                                                       jobject /*thiz*/,
                                                                       jlong handle,
                                                                       jint level) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return;
    e->on_thermal_status_changed(clampEnum<ThermalLevel>(level, 6, ThermalLevel::NONE));
}

JNIEXPORT jboolean JNICALL
Java_com_notedream_engine_NativeEngine_nativeGenerate(JNIEnv* env, jobject /*thiz*/,
                                                         jlong handle,
                                                         jstring prompt, jint maxTokens,
                                                         jfloat temperature, jfloat topP,
                                                         jint topK, jfloat minP,
                                                         jfloat repeatPenalty,
                                                         jfloat frequencyPenalty,
                                                         jfloat presencePenalty,
                                                         jobjectArray stopSequences, jint seed,
                                                         jobject callbackObj) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return JNI_FALSE;

    JniString promptStr(env, prompt);
    GenerationParams gp;
    gp.prompt = promptStr.str();
    gp.max_tokens = maxTokens > 0 ? static_cast<std::uint32_t>(maxTokens) : 1u;
    gp.temperature = temperature;
    gp.top_p = topP;
    gp.top_k = topK;
    gp.min_p = minP;
    gp.repeat_penalty = repeatPenalty;
    gp.frequency_penalty = frequencyPenalty;
    gp.presence_penalty = presencePenalty;
    gp.stop_sequences = toStringVector(env, stopSequences);
    gp.seed = seed;

    jclass callbackCls = (callbackObj != nullptr) ? env->GetObjectClass(callbackObj) : nullptr;
    jmethodID onTokenId = (callbackCls != nullptr)
                              ? env->GetMethodID(callbackCls, "onToken", "(Ljava/lang/String;Z)Z")
                              : nullptr;
    if (onTokenId == nullptr && env->ExceptionCheck()) {
        env->ExceptionClear();
    }

    auto cb = [&](const std::string& piece, bool isFinal) -> bool {
        if (callbackObj == nullptr || onTokenId == nullptr) return false;
        jstring pieceStr = makeJString(env, piece);
        if (pieceStr == nullptr) {
            if (env->ExceptionCheck()) env->ExceptionClear();
            return false;
        }
        const jboolean keepGoing = env->CallBooleanMethod(
            callbackObj, onTokenId, pieceStr, isFinal ? JNI_TRUE : JNI_FALSE);
        env->DeleteLocalRef(pieceStr);
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            return false;
        }
        return keepGoing != JNI_FALSE;
    };

    std::string err;
    const bool ok = e->generate(gp, cb, &err);
    if (!ok) {
        ND_LOGE("generate failed: %s", err.c_str());
    }

    if (callbackCls != nullptr) {
        env->DeleteLocalRef(callbackCls);
    }
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_notedream_engine_NativeEngine_nativeCancelGeneration(JNIEnv* env, jobject /*thiz*/,
                                                                 jlong handle) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return;
    e->cancel_active_generation();
}

JNIEXPORT jfloatArray JNICALL
Java_com_notedream_engine_NativeEngine_nativeComputeEmbeddings(JNIEnv* env, jobject /*thiz*/,
                                                                  jlong handle,
                                                                  jstring text) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return nullptr;

    JniString textStr(env, text);
    std::string err;
    const std::vector<float> emb = e->compute_embeddings(textStr.str(), &err);

    const jsize n = static_cast<jsize>(emb.size());
    jfloatArray out = env->NewFloatArray(n);
    if (out == nullptr) return nullptr;
    if (n > 0) {
        env->SetFloatArrayRegion(out, 0, n, emb.data());
    }
    return out;
}

JNIEXPORT jstring JNICALL
Java_com_notedream_engine_NativeEngine_nativeGetTelemetryJson(JNIEnv* env, jobject /*thiz*/,
                                                                 jlong handle) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return nullptr;
    const TelemetrySnapshot t = e->get_telemetry();
    return makeJString(env, telemetryToJson(t));
}

JNIEXPORT jboolean JNICALL
Java_com_notedream_engine_NativeEngine_nativeGenerateSteered(
    JNIEnv* env, jobject /*thiz*/, jlong handle,
    jstring prompt, jint maxTokens, jfloat temperature, jfloat topP,
    jint topK, jfloat minP, jfloat repeatPenalty,
    jfloat frequencyPenalty, jfloat presencePenalty,
    jobjectArray stopSequences, jint seed,
    jobjectArray steeringIds, jfloatArray steeringAlphas,
    jintArray steeringLayerStarts, jintArray steeringLayerEnds,
    jboolean disableDefaultSteering, jobject callbackObj) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return JNI_FALSE;

    JniString promptStr(env, prompt);
    GenerationParams gp;
    gp.prompt = promptStr.str();
    gp.max_tokens = maxTokens > 0 ? static_cast<std::uint32_t>(maxTokens) : 1u;
    gp.temperature = temperature;
    gp.top_p = topP;
    gp.top_k = topK;
    gp.min_p = minP;
    gp.repeat_penalty = repeatPenalty;
    gp.frequency_penalty = frequencyPenalty;
    gp.presence_penalty = presencePenalty;
    gp.stop_sequences = toStringVector(env, stopSequences);
    gp.seed = seed;
    gp.disable_default_steering = (disableDefaultSteering != JNI_FALSE);

    const auto ids = toStringVector(env, steeringIds);
    if (!ids.empty() && steeringAlphas != nullptr) {
        const jsize n = static_cast<jsize>(ids.size());
        std::vector<jfloat> alphas(n, 1.0f);
        std::vector<jint> starts(n, -1);
        std::vector<jint> ends(n, -1);
        env->GetFloatArrayRegion(steeringAlphas, 0, std::min(n, env->GetArrayLength(steeringAlphas)), alphas.data());
        if (steeringLayerStarts) {
            env->GetIntArrayRegion(steeringLayerStarts, 0, std::min(n, env->GetArrayLength(steeringLayerStarts)), starts.data());
        }
        if (steeringLayerEnds) {
            env->GetIntArrayRegion(steeringLayerEnds, 0, std::min(n, env->GetArrayLength(steeringLayerEnds)), ends.data());
        }
        for (jsize i = 0; i < n; ++i) {
            SteeringOverride ov;
            ov.id = ids[static_cast<std::size_t>(i)];
            ov.alpha = alphas[static_cast<std::size_t>(i)];
            ov.layer_start = starts[static_cast<std::size_t>(i)];
            ov.layer_end = ends[static_cast<std::size_t>(i)];
            gp.steering_overrides.push_back(std::move(ov));
        }
    }

    jclass callbackCls = (callbackObj != nullptr) ? env->GetObjectClass(callbackObj) : nullptr;
    jmethodID onTokenId = (callbackCls != nullptr)
                              ? env->GetMethodID(callbackCls, "onToken", "(Ljava/lang/String;Z)Z")
                              : nullptr;
    if (onTokenId == nullptr && env->ExceptionCheck()) env->ExceptionClear();

    auto cb = [&](const std::string& piece, bool isFinal) -> bool {
        if (callbackObj == nullptr || onTokenId == nullptr) return false;
        jstring pieceStr = makeJString(env, piece);
        if (pieceStr == nullptr) {
            if (env->ExceptionCheck()) env->ExceptionClear();
            return false;
        }
        const jboolean keepGoing = env->CallBooleanMethod(
            callbackObj, onTokenId, pieceStr, isFinal ? JNI_TRUE : JNI_FALSE);
        env->DeleteLocalRef(pieceStr);
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            return false;
        }
        return keepGoing != JNI_FALSE;
    };

    std::string err;
    const bool ok = e->generate(gp, cb, &err);
    if (!ok) ND_LOGE("generate_steered failed: %s", err.c_str());
    if (callbackCls != nullptr) env->DeleteLocalRef(callbackCls);
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jstring JNICALL
Java_com_notedream_engine_NativeEngine_nativeLoadSidecarJson(
    JNIEnv* env, jobject /*thiz*/, jlong handle,
    jint role, jint backend, jstring modelPath,
    jint contextSize, jint nThreads, jint nGpuLayers, jlong ramCeilingBytes) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return nullptr;
    JniString path(env, modelPath);
    SidecarConfig cfg;
    cfg.role = clampEnum<SidecarRole>(role, 3, SidecarRole::EMBEDDING);
    cfg.backend = clampEnum<SidecarBackend>(backend, 2, SidecarBackend::VULKAN);
    cfg.model_path = path.str();
    cfg.context_size = contextSize > 0 ? static_cast<std::uint32_t>(contextSize) : 512u;
    cfg.n_threads = nThreads > 0 ? static_cast<std::uint32_t>(nThreads) : 4u;
    cfg.n_gpu_layers = nGpuLayers;
    cfg.ram_ceiling_bytes = ramCeilingBytes > 0 ? static_cast<std::uint64_t>(ramCeilingBytes) : 0ull;

    std::string err;
    const bool ok = e->load_sidecar(cfg, &err);
    const auto statuses = e->get_sidecar_statuses();
    const SidecarSlotStatus st = statuses[static_cast<std::size_t>(cfg.role)];
    std::ostringstream oss;
    oss << "{\"ok\":" << (ok ? "true" : "false")
        << ",\"error\":\"" << jsonEscape(err) << "\""
        << ",\"status\":" << sidecarStatusToJson(st) << '}';
    return makeJString(env, oss.str());
}

JNIEXPORT void JNICALL
Java_com_notedream_engine_NativeEngine_nativeUnloadSidecar(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jint role) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return;
    e->unload_sidecar(clampEnum<SidecarRole>(role, 3, SidecarRole::EMBEDDING));
}

JNIEXPORT jstring JNICALL
Java_com_notedream_engine_NativeEngine_nativeGetSidecarsJson(JNIEnv* env, jobject /*thiz*/, jlong handle) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return nullptr;
    return makeJString(env, sidecarsArrayToJson(e->get_sidecar_statuses()));
}

JNIEXPORT jstring JNICALL
Java_com_notedream_engine_NativeEngine_nativeSidecarEmbedBatchJson(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jobjectArray texts) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return nullptr;
    const auto vecTexts = toStringVector(env, texts);
    std::string err;
    const auto embs = e->sidecar_embed_batch(vecTexts, &err);
    const bool ok = !embs.empty() && err.empty();
    std::ostringstream oss;
    oss << "{\"ok\":" << (ok ? "true" : "false")
        << ",\"error\":\"" << jsonEscape(err) << "\",\"embeddings\":[";
    for (std::size_t i = 0; i < embs.size(); ++i) {
        if (i > 0) oss << ',';
        oss << '[';
        for (std::size_t d = 0; d < embs[i].size(); ++d) {
            if (d > 0) oss << ',';
            oss << embs[i][d];
        }
        oss << ']';
    }
    oss << "]}";
    return makeJString(env, oss.str());
}

JNIEXPORT jstring JNICALL
Java_com_notedream_engine_NativeEngine_nativeSidecarRerankJson(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring query, jobjectArray documents, jint topN) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return nullptr;
    JniString qStr(env, query);
    const auto docs = toStringVector(env, documents);
    std::string err;
    const auto res = e->sidecar_rerank(qStr.str(), docs, topN > 0 ? static_cast<std::uint32_t>(topN) : 0u, &err);
    const bool ok = err.empty() && (!docs.empty() ? !res.empty() : true);
    std::ostringstream oss;
    oss << "{\"ok\":" << (ok ? "true" : "false")
        << ",\"error\":\"" << jsonEscape(err) << "\",\"results\":[";
    for (std::size_t i = 0; i < res.size(); ++i) {
        if (i > 0) oss << ',';
        oss << "{\"index\":" << res[i].index << ",\"score\":" << res[i].score << '}';
    }
    oss << "]}";
    return makeJString(env, oss.str());
}

JNIEXPORT jstring JNICALL
Java_com_notedream_engine_NativeEngine_nativeSidecarEncodeAudioJson(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jbyteArray audioBytes, jint sampleRate, jboolean isWav) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return nullptr;
    AudioEncodeResult res;
    if (audioBytes != nullptr) {
        const jsize len = env->GetArrayLength(audioBytes);
        std::vector<std::uint8_t> buf(static_cast<std::size_t>(len));
        if (len > 0) {
            env->GetByteArrayRegion(audioBytes, 0, len, reinterpret_cast<jbyte*>(buf.data()));
        }
        std::string err;
        res = e->sidecar_encode_audio(
            buf.data(), buf.size(), sampleRate > 0 ? static_cast<std::uint32_t>(sampleRate) : 16000u,
            isWav != JNI_FALSE, &err);
    } else {
        res.error = "null audioBytes";
    }
    std::ostringstream oss;
    oss << "{\"ok\":" << (res.ok ? "true" : "false")
        << ",\"n_frames\":" << res.n_frames
        << ",\"mel_bins\":" << res.mel_bins
        << ",\"sample_rate\":" << res.sample_rate
        << ",\"active_device\":\"" << jsonEscape(res.active_device) << "\""
        << ",\"latency_ms\":" << res.latency_ms
        << ",\"fallback_to_cpu\":" << (res.fallback_to_cpu ? "true" : "false")
        << ",\"error\":\"" << jsonEscape(res.error) << "\",\"embedding\":[";
    for (std::size_t i = 0; i < res.embedding.size(); ++i) {
        if (i > 0) oss << ',';
        oss << res.embedding[i];
    }
    oss << "]}";
    return makeJString(env, oss.str());
}

JNIEXPORT jstring JNICALL
Java_com_notedream_engine_NativeEngine_nativeLoadSteeringVectorJson(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring path,
    jfloat alpha, jint layerStart, jint layerEnd, jboolean normalize, jboolean enabled) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return nullptr;
    JniString pStr(env, path);
    std::string outId, err;
    const bool ok = e->load_steering_vector(
        pStr.str(), alpha, layerStart, layerEnd, normalize != JNI_FALSE, enabled != JNI_FALSE, &outId, &err);
    std::ostringstream oss;
    oss << "{\"ok\":" << (ok ? "true" : "false")
        << ",\"id\":\"" << jsonEscape(outId) << "\""
        << ",\"error\":\"" << jsonEscape(err) << "\""
        << ",\"vectors\":" << steeringVectorsArrayToJson(e->list_steering_vectors()) << '}';
    return makeJString(env, oss.str());
}

JNIEXPORT jboolean JNICALL
Java_com_notedream_engine_NativeEngine_nativeUpdateSteeringVector(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring id,
    jfloat alpha, jint layerStart, jint layerEnd, jboolean normalize, jboolean enabled) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return JNI_FALSE;
    JniString idStr(env, id);
    return e->update_steering_vector(
        idStr.str(), alpha, layerStart, layerEnd, normalize != JNI_FALSE, enabled != JNI_FALSE)
        ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_com_notedream_engine_NativeEngine_nativeUpdateSteeringVectorExtended(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring id,
    jfloat alpha, jint layerStart, jint layerEnd, jboolean normalize, jboolean enabled,
    jboolean useRmsScaling, jfloat rho) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return JNI_FALSE;
    JniString idStr(env, id);
    return e->update_steering_vector_extended(
        idStr.str(), alpha, layerStart, layerEnd, normalize != JNI_FALSE, enabled != JNI_FALSE,
        useRmsScaling != JNI_FALSE, rho)
        ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_com_notedream_engine_NativeEngine_nativeRemoveSteeringVector(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring id) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return JNI_FALSE;
    JniString idStr(env, id);
    return e->remove_steering_vector(idStr.str()) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_notedream_engine_NativeEngine_nativeClearSteeringVectors(
    JNIEnv* env, jobject /*thiz*/, jlong handle) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return;
    e->clear_steering_vectors();
}

JNIEXPORT jstring JNICALL
Java_com_notedream_engine_NativeEngine_nativeListSteeringVectorsJson(
    JNIEnv* env, jobject /*thiz*/, jlong handle) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return nullptr;
    return makeJString(env, std::string("{\"vectors\":") + steeringVectorsArrayToJson(e->list_steering_vectors()) + "}");
}

JNIEXPORT jstring JNICALL
Java_com_notedream_engine_NativeEngine_nativeExtractCaaVectorJson(
    JNIEnv* env, jobject /*thiz*/, jlong handle,
    jstring name, jstring outputPath, jobjectArray positives, jobjectArray negatives,
    jint layerStart, jint layerEnd, jboolean normalize, jboolean autoLoad, jfloat initialAlpha) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return nullptr;
    JniString nStr(env, name), outStr(env, outputPath);
    const auto pos = toStringVector(env, positives);
    const auto neg = toStringVector(env, negatives);
    CaaExtractRequest req;
    req.name = nStr.str();
    req.output_path = outStr.str();
    req.layer_start = layerStart;
    req.layer_end = layerEnd;
    req.normalize = (normalize != JNI_FALSE);
    req.auto_load = (autoLoad != JNI_FALSE);
    req.initial_alpha = initialAlpha;
    for (std::size_t i = 0; i < pos.size() && i < neg.size(); ++i) {
        req.pairs.push_back({pos[i], neg[i]});
    }
    const CaaExtractResult res = e->extract_caa_vector(req);
    std::ostringstream oss;
    oss << "{\"ok\":" << (res.ok ? "true" : "false")
        << ",\"id\":\"" << jsonEscape(res.id) << "\""
        << ",\"output_path\":\"" << jsonEscape(res.output_path) << "\""
        << ",\"n_embd\":" << res.n_embd
        << ",\"n_layers\":" << res.n_layers
        << ",\"pair_count\":" << res.pair_count
        << ",\"latency_ms\":" << res.latency_ms
        << ",\"error\":\"" << jsonEscape(res.error) << "\"}";
    return makeJString(env, oss.str());
}

JNIEXPORT jstring JNICALL
Java_com_notedream_engine_NativeEngine_nativeProbeActivationsJson(
    JNIEnv* env, jobject /*thiz*/, jlong handle,
    jstring prompt, jint topK, jboolean applySteering) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return nullptr;
    JniString pStr(env, prompt);
    ActivationProbeRequest req;
    req.prompt = pStr.str();
    req.top_k = topK > 0 ? static_cast<std::uint32_t>(topK) : 10u;
    req.apply_steering = (applySteering != JNI_FALSE);
    const ActivationProbeResult res = e->probe_activations(req);

    std::ostringstream oss;
    oss << "{\"ok\":" << (res.ok ? "true" : "false")
        << ",\"prompt_tokens\":" << res.prompt_tokens
        << ",\"n_layers\":" << res.n_layers
        << ",\"n_embd\":" << res.n_embd
        << ",\"steering_applied\":" << (res.steering_applied ? "true" : "false")
        << ",\"latency_ms\":" << res.latency_ms
        << ",\"error\":\"" << jsonEscape(res.error) << "\",\"layers\":[";
    for (std::size_t i = 0; i < res.layers.size(); ++i) {
        if (i > 0) oss << ',';
        const auto& l = res.layers[i];
        oss << "{\"layer\":" << l.layer
            << ",\"l2_norm\":" << l.l2_norm
            << ",\"delta_norm\":" << l.delta_norm
            << ",\"cos_to_final\":" << l.cos_to_final
            << ",\"vector_cosines\":{";
        bool first = true;
        for (const auto& kv : l.vector_cosines) {
            if (!first) oss << ',';
            first = false;
            oss << '\"' << jsonEscape(kv.first) << "\":" << kv.second;
        }
        oss << "}}";
    }
    oss << "],\"top_logits\":[";
    for (std::size_t i = 0; i < res.top_logits.size(); ++i) {
        if (i > 0) oss << ',';
        const auto& tl = res.top_logits[i];
        oss << "{\"token_id\":" << tl.token_id
            << ",\"token\":\"" << jsonEscape(tl.token) << "\""
            << ",\"logit\":" << tl.logit
            << ",\"prob\":" << tl.prob << '}';
    }
    oss << "]}";
    return makeJString(env, oss.str());
}

JNIEXPORT jstring JNICALL
Java_com_notedream_engine_NativeEngine_nativeExtractContrastiveValenceJson(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring requestJson) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return nullptr;
    JniString reqStr(env, requestJson);
    return makeJString(env, e->extract_contrastive_valence_json(reqStr.str()));
}

JNIEXPORT jstring JNICALL
Java_com_notedream_engine_NativeEngine_nativeRunKvPersistenceJson(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring requestJson) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return nullptr;
    JniString reqStr(env, requestJson);
    return makeJString(env, e->run_kv_persistence_json(reqStr.str()));
}

JNIEXPORT jstring JNICALL
Java_com_notedream_engine_NativeEngine_nativeProbeLogitLensJson(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring requestJson) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return nullptr;
    JniString reqStr(env, requestJson);
    return makeJString(env, e->probe_logit_lens_json(reqStr.str()));
}

JNIEXPORT jstring JNICALL
Java_com_notedream_engine_NativeEngine_nativeAnalyzeVectorGeometryJson(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring requestJson) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return nullptr;
    JniString reqStr(env, requestJson);
    return makeJString(env, e->analyze_vector_geometry_json(reqStr.str()));
}

JNIEXPORT jstring JNICALL
Java_com_notedream_engine_NativeEngine_nativeCalibrateDoseJson(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jstring requestJson) {
    NoteDreamEngine* e = engineFromHandle(env, handle);
    if (e == nullptr) return nullptr;
    JniString reqStr(env, requestJson);
    return makeJString(env, e->calibrate_dose_json(reqStr.str()));
}

} // extern "C"

#endif // defined(__ANDROID__) || defined(NOTEDREAM_BUILD_JNI)
