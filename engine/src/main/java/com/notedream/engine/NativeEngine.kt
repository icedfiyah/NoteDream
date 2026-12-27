// NativeEngine.kt — Kotlin/JNI facade for the NoteDream native inference engine.
//
// Mirrors notedream/types.hpp and the Java_com_notedream_engine_NativeEngine_*
// exports in engine/src/main/cpp/src/jni_bridge.cpp.
//
// JSON payloads produced by the native side:
//  * capabilities_to_json()   -> HardwareCapabilitiesDto (hardware_probe.cpp)
//  * RooflineModel::to_json() -> RooflineProfileDto      (roofline_model.cpp)
//  * telemetry snapshot       -> TelemetrySnapshotDto

package com.notedream.engine

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

// ---------------------------------------------------------------------------
// Enums — nativeValue matches the C++ enum class underlying value exactly.
// ---------------------------------------------------------------------------

/** notedream::ExecutionMode (types.hpp). */
@Serializable
enum class ExecutionMode(val nativeValue: Int) {
    @SerialName("AUTO_ROOFLINE") AUTO_ROOFLINE(0),
    @SerialName("CUSTOM_CPU_GPU_NPU") CUSTOM_CPU_GPU_NPU(1),
    @SerialName("GPU_CPU") GPU_CPU(2),
    @SerialName("CPU_ONLY") CPU_ONLY(3),
}

/** notedream::GpuBackendType (types.hpp). */
@Serializable
enum class GpuBackendType(val nativeValue: Int) {
    @SerialName("VULKAN") VULKAN(0),
    @SerialName("OPENCL") OPENCL(1),
    @SerialName("NONE") NONE(2),
}

/** notedream::NpuBackendType (types.hpp). */
@Serializable
enum class NpuBackendType(val nativeValue: Int) {
    @SerialName("NNAPI_HEXAGON") NNAPI_HEXAGON(0),
    @SerialName("QNN_V66") QNN_V66(1),
    @SerialName("NONE") NONE(2),
}

/** notedream::KvCacheQuant (types.hpp). */
@Serializable
enum class KvCacheQuant(val nativeValue: Int) {
    @SerialName("F16") F16(0),
    @SerialName("Q8_0") Q8_0(1),
    @SerialName("Q4_0") Q4_0(2),
}

/** notedream::ThermalLevel (types.hpp). */
@Serializable
enum class ThermalLevel(val nativeValue: Int) {
    @SerialName("NONE") NONE(0),
    @SerialName("LIGHT") LIGHT(1),
    @SerialName("MODERATE") MODERATE(2),
    @SerialName("SEVERE") SEVERE(3),
    @SerialName("CRITICAL") CRITICAL(4),
    @SerialName("EMERGENCY") EMERGENCY(5),
    @SerialName("SHUTDOWN") SHUTDOWN(6),
}

// ---------------------------------------------------------------------------
// DTOs — SerialName values match the native JSON keys verbatim.
// ---------------------------------------------------------------------------

/** notedream::ModelMetadata (types.hpp). */
@Serializable
data class ModelMetadataDto(
    @SerialName("path") val path: String = "",
    @SerialName("name") val name: String = "",
    @SerialName("arch") val arch: String = "",
    @SerialName("quant_type") val quantType: String = "",
    @SerialName("param_count") val paramCount: Long = 0L,
    @SerialName("n_layers") val nLayers: Int = 0,
    @SerialName("n_heads") val nHeads: Int = 0,
    @SerialName("n_kv_heads") val nKvHeads: Int = 0,
    @SerialName("n_embd") val nEmbd: Int = 0,
    @SerialName("context_length") val contextLength: Int = 0,
    @SerialName("file_size_bytes") val fileSizeBytes: Long = 0L,
    @SerialName("estimated_ram_bytes") val estimatedRamBytes: Long = 0L,
    @SerialName("kv_cache_bytes_per_token") val kvCacheBytesPerToken: Long = 0L,
)

/** notedream::EngineConfig (types.hpp). */
@Serializable
data class EngineConfigDto(
    @SerialName("mode") val mode: ExecutionMode = ExecutionMode.CPU_ONLY,
    @SerialName("gpu_backend") val gpuBackend: GpuBackendType = GpuBackendType.NONE,
    @SerialName("npu_backend") val npuBackend: NpuBackendType = NpuBackendType.NONE,
    @SerialName("n_gpu_layers") val nGpuLayers: Int = 0,
    @SerialName("npu_prefill_ratio") val npuPrefillRatio: Float = 0.0f,
    @SerialName("micro_batch_size") val microBatchSize: Int = 256,
    @SerialName("big_core_affinity") val bigCoreAffinity: Int = 0xF0,
    @SerialName("n_threads") val nThreads: Int = 4,
    @SerialName("context_size") val contextSize: Int = 4096,
    @SerialName("kv_quant") val kvQuant: KvCacheQuant = KvCacheQuant.Q8_0,
    @SerialName("flash_attention") val flashAttention: Boolean = true,
    @SerialName("use_mmap") val useMmap: Boolean = false,
    @SerialName("use_mlock") val useMlock: Boolean = false,
    @SerialName("speculative_decoding") val speculativeDecoding: Boolean = false,
    @SerialName("draft_model_path") val draftModelPath: String = "",
    @SerialName("ram_ceiling_bytes") val ramCeilingBytes: Long = 0L,
    @SerialName("thermal_guard") val thermalGuard: Boolean = true,
)

@Serializable
data class SteeringOverrideDto(
    @SerialName("id") val id: String,
    @SerialName("alpha") val alpha: Float = 1.0f,
    @SerialName("layer_start") val layerStart: Int = -1,
    @SerialName("layer_end") val layerEnd: Int = -1,
)

@Serializable
enum class SidecarRole(val nativeValue: Int) {
    @SerialName("EMBEDDING") EMBEDDING(0),
    @SerialName("RERANKER") RERANKER(1),
    @SerialName("AUDIO_ENCODER") AUDIO_ENCODER(2),
    @SerialName("CUSTOM") CUSTOM(3),
}

@Serializable
enum class SidecarBackend(val nativeValue: Int) {
    @SerialName("VULKAN") VULKAN(0),
    @SerialName("NNAPI_HEXAGON") NNAPI_HEXAGON(1),
    @SerialName("CPU") CPU(2),
}

@Serializable
data class SidecarStatusDto(
    @SerialName("role") val role: SidecarRole = SidecarRole.EMBEDDING,
    @SerialName("backend") val backend: SidecarBackend = SidecarBackend.VULKAN,
    @SerialName("loaded") val loaded: Boolean = false,
    @SerialName("model_path") val modelPath: String = "",
    @SerialName("model_name") val modelName: String = "",
    @SerialName("active_device") val activeDevice: String = "",
    @SerialName("output_dim") val outputDim: Int = 0,
    @SerialName("estimated_ram_bytes") val estimatedRamBytes: Long = 0L,
    @SerialName("last_latency_ms") val lastLatencyMs: Double = 0.0,
    @SerialName("total_calls") val totalCalls: Long = 0L,
    @SerialName("last_fallback_to_cpu") val lastFallbackToCpu: Boolean = false,
    @SerialName("last_error") val lastError: String = "",
)

@Serializable
data class SidecarLoadResultDto(
    @SerialName("ok") val ok: Boolean = false,
    @SerialName("error") val error: String = "",
    @SerialName("status") val status: SidecarStatusDto = SidecarStatusDto(),
)

@Serializable
data class SidecarEmbedResponseDto(
    @SerialName("ok") val ok: Boolean = false,
    @SerialName("error") val error: String = "",
    @SerialName("embeddings") val embeddings: List<List<Float>> = emptyList(),
)

@Serializable
data class RerankResultDto(
    @SerialName("index") val index: Int = 0,
    @SerialName("score") val score: Float = 0.0f,
)

@Serializable
data class RerankResponseDto(
    @SerialName("ok") val ok: Boolean = false,
    @SerialName("error") val error: String = "",
    @SerialName("results") val results: List<RerankResultDto> = emptyList(),
)

@Serializable
data class AudioEncodeResponseDto(
    @SerialName("ok") val ok: Boolean = false,
    @SerialName("embedding") val embedding: List<Float> = emptyList(),
    @SerialName("n_frames") val nFrames: Int = 0,
    @SerialName("mel_bins") val melBins: Int = 80,
    @SerialName("sample_rate") val sampleRate: Int = 16000,
    @SerialName("active_device") val activeDevice: String = "",
    @SerialName("latency_ms") val latencyMs: Double = 0.0,
    @SerialName("fallback_to_cpu") val fallbackToCpu: Boolean = false,
    @SerialName("error") val error: String = "",
)

@Serializable
data class SteeringVectorDto(
    @SerialName("id") val id: String = "",
    @SerialName("name") val name: String = "",
    @SerialName("path") val path: String = "",
    @SerialName("model_hint") val modelHint: String = "",
    @SerialName("n_embd") val nEmbd: Int = 0,
    @SerialName("n_layers") val nLayers: Int = 0,
    @SerialName("alpha") val alpha: Float = 1.0f,
    @SerialName("layer_start") val layerStart: Int = 1,
    @SerialName("layer_end") val layerEnd: Int = -1,
    @SerialName("normalize") val normalize: Boolean = false,
    @SerialName("enabled") val enabled: Boolean = true,
    @SerialName("use_rms_scaling") val useRmsScaling: Boolean = false,
    @SerialName("rho") val rho: Float = 0.30f,
    @SerialName("method") val method: String = "",
    @SerialName("pooling") val pooling: String = "",
    @SerialName("neutral_pca_k") val neutralPcaK: Int = 0,
    @SerialName("has_neutral_rms") val hasNeutralRms: Boolean = false,
)

@Serializable
data class SteeringLoadResultDto(
    @SerialName("ok") val ok: Boolean = false,
    @SerialName("id") val id: String = "",
    @SerialName("error") val error: String = "",
    @SerialName("vectors") val vectors: List<SteeringVectorDto> = emptyList(),
)

@Serializable
data class SteeringStateDto(
    @SerialName("vectors") val vectors: List<SteeringVectorDto> = emptyList(),
)

@Serializable
data class CaaPromptPairDto(
    @SerialName("positive") val positive: String,
    @SerialName("negative") val negative: String,
)

@Serializable
data class CaaExtractResultDto(
    @SerialName("ok") val ok: Boolean = false,
    @SerialName("id") val id: String = "",
    @SerialName("output_path") val outputPath: String = "",
    @SerialName("n_embd") val nEmbd: Int = 0,
    @SerialName("n_layers") val nLayers: Int = 0,
    @SerialName("pair_count") val pairCount: Int = 0,
    @SerialName("latency_ms") val latencyMs: Double = 0.0,
    @SerialName("error") val error: String = "",
)

@Serializable
data class LayerActivationStatDto(
    @SerialName("layer") val layer: Int = 0,
    @SerialName("l2_norm") val l2Norm: Float = 0.0f,
    @SerialName("delta_norm") val deltaNorm: Float = 0.0f,
    @SerialName("cos_to_final") val cosToFinal: Float = 0.0f,
    @SerialName("vector_cosines") val vectorCosines: Map<String, Float> = emptyMap(),
)

@Serializable
data class TopLogitDto(
    @SerialName("token_id") val tokenId: Int = 0,
    @SerialName("token") val token: String = "",
    @SerialName("logit") val logit: Float = 0.0f,
    @SerialName("prob") val prob: Float = 0.0f,
)

@Serializable
data class ActivationProbeResultDto(
    @SerialName("ok") val ok: Boolean = false,
    @SerialName("prompt_tokens") val promptTokens: Int = 0,
    @SerialName("n_layers") val nLayers: Int = 0,
    @SerialName("n_embd") val nEmbd: Int = 0,
    @SerialName("steering_applied") val steeringApplied: Boolean = false,
    @SerialName("latency_ms") val latencyMs: Double = 0.0,
    @SerialName("layers") val layers: List<LayerActivationStatDto> = emptyList(),
    @SerialName("top_logits") val topLogits: List<TopLogitDto> = emptyList(),
    @SerialName("error") val error: String = "",
)

/** notedream::GenerationParams (notedream_engine.hpp). */
@Serializable
data class GenerationParamsDto(
    @SerialName("prompt") val prompt: String = "",
    @SerialName("max_tokens") val maxTokens: Int = 256,
    @SerialName("temperature") val temperature: Float = 0.7f,
    @SerialName("top_p") val topP: Float = 0.9f,
    @SerialName("top_k") val topK: Int = 40,
    @SerialName("min_p") val minP: Float = 0.05f,
    @SerialName("repeat_penalty") val repeatPenalty: Float = 1.1f,
    @SerialName("frequency_penalty") val frequencyPenalty: Float = 0.0f,
    @SerialName("presence_penalty") val presencePenalty: Float = 0.0f,
    @SerialName("stop_sequences") val stopSequences: List<String> = emptyList(),
    @SerialName("seed") val seed: Int = -1,
    @SerialName("steering_overrides") val steeringOverrides: List<SteeringOverrideDto> = emptyList(),
    @SerialName("disable_default_steering") val disableDefaultSteering: Boolean = false,
)

/** notedream::TelemetrySnapshot (types.hpp). */
@Serializable
data class TelemetrySnapshotDto(
    @SerialName("prefill_tok_s") val prefillTokPerSec: Float = 0.0f,
    @SerialName("decode_tok_s") val decodeTokPerSec: Float = 0.0f,
    @SerialName("cpu_util_pct") val cpuUtilPct: Float = 0.0f,
    @SerialName("gpu_util_pct") val gpuUtilPct: Float = 0.0f,
    @SerialName("npu_util_pct") val npuUtilPct: Float = 0.0f,
    @SerialName("ram_used_bytes") val ramUsedBytes: Long = 0L,
    @SerialName("thermal_level") val thermalLevel: ThermalLevel = ThermalLevel.NONE,
    @SerialName("active_micro_batch_size") val activeMicroBatchSize: Int = 0,
    @SerialName("contention_factor") val contentionFactor: Float = 1.0f,
)

/** notedream::HardwareCapabilities via capabilities_to_json() (hardware_probe.cpp). */
@Serializable
data class HardwareCapabilitiesDto(
    @SerialName("soc") val soc: String = "",
    @SerialName("cpu") val cpu: CpuTopologyDto = CpuTopologyDto(),
    @SerialName("vulkan") val vulkan: VulkanCapsDto = VulkanCapsDto(),
    @SerialName("opencl") val opencl: OpenClCapsDto = OpenClCapsDto(),
    @SerialName("nnapi") val nnapi: NnapiCapsDto = NnapiCapsDto(),
    @SerialName("qnn") val qnn: QnnCapsDto = QnnCapsDto(),
    @SerialName("ram") val ram: RamCapsDto = RamCapsDto(),
)

@Serializable
data class CpuTopologyDto(
    @SerialName("total_cores") val totalCores: Int = 0,
    @SerialName("prime_cores") val primeCores: List<Int> = emptyList(),
    @SerialName("gold_cores") val goldCores: List<Int> = emptyList(),
    @SerialName("silver_cores") val silverCores: List<Int> = emptyList(),
    @SerialName("big_core_mask") val bigCoreMask: Int = 0,
    @SerialName("little_core_mask") val littleCoreMask: Int = 0,
)

@Serializable
data class VulkanCapsDto(
    @SerialName("available") val available: Boolean = false,
    @SerialName("fp16_storage") val fp16Storage: Boolean = false,
    @SerialName("device_name") val deviceName: String = "",
)

@Serializable
data class OpenClCapsDto(
    @SerialName("available") val available: Boolean = false,
)

@Serializable
data class NnapiCapsDto(
    @SerialName("hexagon") val hexagon: Boolean = false,
    @SerialName("device_name") val deviceName: String = "",
)

@Serializable
data class QnnCapsDto(
    @SerialName("v66") val v66: Boolean = false,
)

@Serializable
data class RamCapsDto(
    @SerialName("total_bytes") val totalBytes: Long = 0L,
    @SerialName("available_bytes") val availableBytes: Long = 0L,
)

/** notedream::AcceleratorCaps (roofline_model.hpp). */
@Serializable
data class AcceleratorCapsDto(
    @SerialName("peak_gops") val peakGops: Double = 0.0,
    @SerialName("mem_bw_gb_s") val memBwGbPerSec: Double = 0.0,
    @SerialName("dispatch_overhead_us") val dispatchOverheadUs: Double = 0.0,
    @SerialName("available") val available: Boolean = false,
)

/** notedream::ContentionEntry (roofline_model.hpp). */
@Serializable
data class ContentionEntryDto(
    @SerialName("alpha_mem") val alphaMem: Double = 1.0,
    @SerialName("alpha_compute") val alphaCompute: Double = 1.0,
)

/** RooflineModel::to_json() output. */
@Serializable
data class RooflineProfileDto(
    @SerialName("cpu") val cpu: AcceleratorCapsDto = AcceleratorCapsDto(),
    @SerialName("gpu") val gpu: AcceleratorCapsDto = AcceleratorCapsDto(),
    @SerialName("npu") val npu: AcceleratorCapsDto = AcceleratorCapsDto(),
    @SerialName("subset_contention") val subsetContention: List<ContentionEntryDto> = emptyList(),
    @SerialName("thermal_scale") val thermalScale: Double = 1.0,
)

// ---------------------------------------------------------------------------
// Callback
// ---------------------------------------------------------------------------

/** Per-token callback. Return false to cancel the in-flight generation. */
fun interface TokenStreamCallback {
    /**
     * Invoked from the native decode thread for each token piece.
     * [isFinal] is true for the terminal (empty) piece.
     * @return true to continue, false to cancel generation.
     */
    fun onToken(piece: String, isFinal: Boolean): Boolean
}

// ---------------------------------------------------------------------------
// NativeEngine
// ---------------------------------------------------------------------------

/**
 * Kotlin facade over libnotedream_engine.so.
 *
 * All public wrappers are safe to call from any thread; the native engine
 * serialises state behind its own mutex.
 */
class NativeEngine : AutoCloseable {

    companion object {
        init {
            System.loadLibrary("notedream_engine")
        }

        private val JSON = Json {
            ignoreUnknownKeys = true
            isLenient = true
            coerceInputValues = true
            encodeDefaults = true
        }
    }

    // --- JNI bindings: Java_com_notedream_engine_NativeEngine_* (jni_bridge.cpp) ---

    private external fun nativeCreate(): Long

    private external fun nativeDestroy(handle: Long)

    private external fun nativeProbeHardwareJson(handle: Long): String?

    private external fun nativeRunRooflineCalibrationJson(handle: Long): String?

    private external fun nativeGetRooflineProfileJson(handle: Long): String?

    private external fun nativeInspectModelJson(handle: Long, ggufPath: String): String?

    private external fun nativeLoadModel(
        handle: Long,
        ggufPath: String,
        mode: Int,
        gpuBackend: Int,
        npuBackend: Int,
        nGpuLayers: Int,
        npuPrefillRatio: Float,
        microBatchSize: Int,
        bigCoreAffinity: Int,
        nThreads: Int,
        contextSize: Int,
        kvQuant: Int,
        flashAttention: Boolean,
        useMmap: Boolean,
        useMlock: Boolean,
        speculativeDecoding: Boolean,
        draftModelPath: String,
        ramCeilingBytes: Long,
        thermalGuard: Boolean,
    ): Boolean

    private external fun nativeUnloadModel(handle: Long)

    private external fun nativeIsModelLoaded(handle: Long): Boolean

    private external fun nativeOnThermalStatusChanged(handle: Long, level: Int)

    private external fun nativeGenerate(
        handle: Long,
        prompt: String,
        maxTokens: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        minP: Float,
        repeatPenalty: Float,
        frequencyPenalty: Float,
        presencePenalty: Float,
        stopSequences: Array<String>,
        seed: Int,
        callback: Any,
    ): Boolean

    private external fun nativeCancelGeneration(handle: Long)

    private external fun nativeComputeEmbeddings(handle: Long, text: String): FloatArray?

    private external fun nativeGetTelemetryJson(handle: Long): String?

    private external fun nativeGenerateSteered(
        handle: Long,
        prompt: String,
        maxTokens: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        minP: Float,
        repeatPenalty: Float,
        frequencyPenalty: Float,
        presencePenalty: Float,
        stopSequences: Array<String>,
        seed: Int,
        steeringIds: Array<String>,
        steeringAlphas: FloatArray,
        steeringLayerStarts: IntArray,
        steeringLayerEnds: IntArray,
        disableDefaultSteering: Boolean,
        callback: CallbackAdapter,
    ): Boolean

    private external fun nativeLoadSidecarJson(
        handle: Long,
        role: Int,
        backend: Int,
        modelPath: String,
        contextSize: Int,
        nThreads: Int,
        nGpuLayers: Int,
        ramCeilingBytes: Long,
    ): String?
    private external fun nativeUnloadSidecar(handle: Long, role: Int)
    private external fun nativeGetSidecarsJson(handle: Long): String?
    private external fun nativeSidecarEmbedBatchJson(handle: Long, texts: Array<String>): String?
    private external fun nativeSidecarRerankJson(
        handle: Long,
        query: String,
        documents: Array<String>,
        topN: Int,
    ): String?
    private external fun nativeSidecarEncodeAudioJson(
        handle: Long,
        audioBytes: ByteArray,
        sampleRate: Int,
        isWav: Boolean,
    ): String?

    private external fun nativeLoadSteeringVectorJson(
        handle: Long,
        path: String,
        alpha: Float,
        layerStart: Int,
        layerEnd: Int,
        normalize: Boolean,
        enabled: Boolean,
    ): String?
    private external fun nativeUpdateSteeringVector(
        handle: Long,
        id: String,
        alpha: Float,
        layerStart: Int,
        layerEnd: Int,
        normalize: Boolean,
        enabled: Boolean,
    ): Boolean
    private external fun nativeUpdateSteeringVectorExtended(
        handle: Long,
        id: String,
        alpha: Float,
        layerStart: Int,
        layerEnd: Int,
        normalize: Boolean,
        enabled: Boolean,
        useRmsScaling: Boolean,
        rho: Float,
    ): Boolean
    private external fun nativeRemoveSteeringVector(handle: Long, id: String): Boolean
    private external fun nativeClearSteeringVectors(handle: Long)
    private external fun nativeListSteeringVectorsJson(handle: Long): String?
    private external fun nativeExtractCaaVectorJson(
        handle: Long,
        name: String,
        outputPath: String,
        positives: Array<String>,
        negatives: Array<String>,
        layerStart: Int,
        layerEnd: Int,
        normalize: Boolean,
        autoLoad: Boolean,
        initialAlpha: Float,
    ): String?
    private external fun nativeProbeActivationsJson(
        handle: Long,
        prompt: String,
        topK: Int,
        applySteering: Boolean,
    ): String?

    private external fun nativeExtractContrastiveValenceJson(
        handle: Long,
        requestJson: String,
    ): String?
    private external fun nativeRunKvPersistenceJson(
        handle: Long,
        requestJson: String,
    ): String?
    private external fun nativeProbeLogitLensJson(
        handle: Long,
        requestJson: String,
    ): String?
    private external fun nativeAnalyzeVectorGeometryJson(
        handle: Long,
        requestJson: String,
    ): String?
    private external fun nativeCalibrateDoseJson(
        handle: Long,
        requestJson: String,
    ): String?

    // --- Instance state ------------------------------------------------------

    private val handle: Long = nativeCreate()

    @Volatile
    private var closed: Boolean = false

    /** Adapter handed to JNI; the native side resolves onToken(Ljava/lang/String;Z)Z. */
    private inner class CallbackAdapter(private val delegate: TokenStreamCallback) {
        fun onToken(piece: String, isFinal: Boolean): Boolean = delegate.onToken(piece, isFinal)
    }

    private fun ensureOpen() {
        check(!closed) { "NativeEngine already closed" }
    }

    // --- Safe wrappers -------------------------------------------------------

    /** Probes CPU/GPU/NPU topology and accelerator runtimes for this device. */
    fun probeHardwareJson(): HardwareCapabilitiesDto {
        ensureOpen()
        val raw = nativeProbeHardwareJson(handle) ?: return HardwareCapabilitiesDto()
        return JSON.decodeFromString(HardwareCapabilitiesDto.serializer(), raw)
    }

    /** Runs the roofline micro-benchmark and returns the calibrated profile. */
    fun runRooflineCalibrationJson(): RooflineProfileDto {
        ensureOpen()
        val raw = nativeRunRooflineCalibrationJson(handle) ?: return RooflineProfileDto()
        return JSON.decodeFromString(RooflineProfileDto.serializer(), raw)
    }

    /** Returns the currently active roofline profile. */
    fun getRooflineProfileJson(): RooflineProfileDto {
        ensureOpen()
        val raw = nativeGetRooflineProfileJson(handle) ?: return RooflineProfileDto()
        return JSON.decodeFromString(RooflineProfileDto.serializer(), raw)
    }

    /** Inspects a GGUF file on disk without loading it. */
    fun inspectModel(path: String): ModelMetadataDto {
        ensureOpen()
        val raw = nativeInspectModelJson(handle, path) ?: return ModelMetadataDto()
        return JSON.decodeFromString(ModelMetadataDto.serializer(), raw)
    }

    /** Loads (or reloads) a GGUF model under [config]. Returns true on success. */
    fun loadModel(path: String, config: EngineConfigDto): Boolean {
        ensureOpen()
        return nativeLoadModel(
            handle,
            path,
            config.mode.nativeValue,
            config.gpuBackend.nativeValue,
            config.npuBackend.nativeValue,
            config.nGpuLayers,
            config.npuPrefillRatio,
            config.microBatchSize,
            config.bigCoreAffinity,
            config.nThreads,
            config.contextSize,
            config.kvQuant.nativeValue,
            config.flashAttention,
            config.useMmap,
            config.useMlock,
            config.speculativeDecoding,
            config.draftModelPath,
            config.ramCeilingBytes,
            config.thermalGuard,
        )
    }

    /** Releases the loaded model and its KV cache. */
    fun unloadModel() {
        ensureOpen()
        nativeUnloadModel(handle)
    }

    /** True while a model is resident. */
    fun isModelLoaded(): Boolean {
        ensureOpen()
        return nativeIsModelLoaded(handle)
    }

    /** Notifies the engine of a thermal state change (DVFS / thermal guard). */
    fun onThermalStatusChanged(level: ThermalLevel) {
        ensureOpen()
        nativeOnThermalStatusChanged(handle, level.nativeValue)
    }

    /**
     * Runs generation, streaming token pieces to [callback].
     * Returns false on error; a callback returning false cancels (still success).
     */
    fun generate(params: GenerationParamsDto, callback: TokenStreamCallback): Boolean {
        ensureOpen()
        if (params.steeringOverrides.isEmpty() && !params.disableDefaultSteering) {
            return nativeGenerate(
                handle,
                params.prompt,
                params.maxTokens,
                params.temperature,
                params.topP,
                params.topK,
                params.minP,
                params.repeatPenalty,
                params.frequencyPenalty,
                params.presencePenalty,
                params.stopSequences.toTypedArray(),
                params.seed,
                CallbackAdapter(callback),
            )
        }
        return nativeGenerateSteered(
            handle,
            params.prompt,
            params.maxTokens,
            params.temperature,
            params.topP,
            params.topK,
            params.minP,
            params.repeatPenalty,
            params.frequencyPenalty,
            params.presencePenalty,
            params.stopSequences.toTypedArray(),
            params.seed,
            params.steeringOverrides.map { it.id }.toTypedArray(),
            params.steeringOverrides.map { it.alpha }.toFloatArray(),
            params.steeringOverrides.map { it.layerStart }.toIntArray(),
            params.steeringOverrides.map { it.layerEnd }.toIntArray(),
            params.disableDefaultSteering,
            CallbackAdapter(callback),
        )
    }

    /** Requests cancellation of an in-flight generate() from another thread. */
    fun cancelGeneration() {
        ensureOpen()
        nativeCancelGeneration(handle)
    }

    /** Computes an L2-normalised embedding vector for [text]. */
    fun computeEmbeddings(text: String): FloatArray {
        ensureOpen()
        return nativeComputeEmbeddings(handle, text) ?: FloatArray(0)
    }

    /** Latest telemetry snapshot produced by the engine. */
    fun getTelemetry(): TelemetrySnapshotDto {
        ensureOpen()
        val raw = nativeGetTelemetryJson(handle) ?: return TelemetrySnapshotDto()
        return JSON.decodeFromString(TelemetrySnapshotDto.serializer(), raw)
    }

    // --- Concurrent Vulkan / Hexagon 698 Sidecars ---------------------------

    fun loadSidecar(
        role: SidecarRole,
        backend: SidecarBackend,
        modelPath: String,
        contextSize: Int = 512,
        nThreads: Int = 4,
        nGpuLayers: Int = 99,
        ramCeilingBytes: Long = 0L,
    ): SidecarLoadResultDto {
        ensureOpen()
        val raw = nativeLoadSidecarJson(
            handle, role.nativeValue, backend.nativeValue, modelPath,
            contextSize, nThreads, nGpuLayers, ramCeilingBytes,
        ) ?: return SidecarLoadResultDto(ok = false, error = "null JNI response")
        return JSON.decodeFromString(SidecarLoadResultDto.serializer(), raw)
    }

    fun unloadSidecar(role: SidecarRole) {
        ensureOpen()
        nativeUnloadSidecar(handle, role.nativeValue)
    }

    fun getSidecars(): List<SidecarStatusDto> {
        ensureOpen()
        val raw = nativeGetSidecarsJson(handle) ?: return emptyList()
        return JSON.decodeFromString(kotlinx.serialization.builtins.ListSerializer(SidecarStatusDto.serializer()), raw)
    }

    fun sidecarEmbedBatch(texts: List<String>): SidecarEmbedResponseDto {
        ensureOpen()
        val raw = nativeSidecarEmbedBatchJson(handle, texts.toTypedArray())
            ?: return SidecarEmbedResponseDto(ok = false, error = "null JNI response")
        return JSON.decodeFromString(SidecarEmbedResponseDto.serializer(), raw)
    }

    fun sidecarRerank(query: String, documents: List<String>, topN: Int = 0): RerankResponseDto {
        ensureOpen()
        val raw = nativeSidecarRerankJson(handle, query, documents.toTypedArray(), topN)
            ?: return RerankResponseDto(ok = false, error = "null JNI response")
        return JSON.decodeFromString(RerankResponseDto.serializer(), raw)
    }

    fun sidecarEncodeAudio(
        audioBytes: ByteArray,
        sampleRate: Int = 16000,
        isWav: Boolean = true,
    ): AudioEncodeResponseDto {
        ensureOpen()
        val raw = nativeSidecarEncodeAudioJson(handle, audioBytes, sampleRate, isWav)
            ?: return AudioEncodeResponseDto(ok = false, error = "null JNI response")
        return JSON.decodeFromString(AudioEncodeResponseDto.serializer(), raw)
    }

    // --- Interpretability & Steering Vectors --------------------------------

    fun loadSteeringVector(
        path: String,
        alpha: Float = 1.0f,
        layerStart: Int = 1,
        layerEnd: Int = -1,
        normalize: Boolean = false,
        enabled: Boolean = true,
    ): SteeringLoadResultDto {
        ensureOpen()
        val raw = nativeLoadSteeringVectorJson(handle, path, alpha, layerStart, layerEnd, normalize, enabled)
            ?: return SteeringLoadResultDto(ok = false, error = "null JNI response")
        return JSON.decodeFromString(SteeringLoadResultDto.serializer(), raw)
    }

    fun updateSteeringVector(
        id: String,
        alpha: Float,
        layerStart: Int,
        layerEnd: Int,
        normalize: Boolean,
        enabled: Boolean,
    ): Boolean {
        ensureOpen()
        return nativeUpdateSteeringVector(handle, id, alpha, layerStart, layerEnd, normalize, enabled)
    }

    fun updateSteeringVectorExtended(
        id: String,
        alpha: Float,
        layerStart: Int,
        layerEnd: Int,
        normalize: Boolean,
        enabled: Boolean,
        useRmsScaling: Boolean,
        rho: Float,
    ): Boolean {
        ensureOpen()
        return nativeUpdateSteeringVectorExtended(
            handle, id, alpha, layerStart, layerEnd, normalize, enabled, useRmsScaling, rho,
        )
    }

    fun removeSteeringVector(id: String): Boolean {
        ensureOpen()
        return nativeRemoveSteeringVector(handle, id)
    }

    fun clearSteeringVectors() {
        ensureOpen()
        nativeClearSteeringVectors(handle)
    }

    fun listSteeringVectors(): SteeringStateDto {
        ensureOpen()
        val raw = nativeListSteeringVectorsJson(handle) ?: return SteeringStateDto()
        return JSON.decodeFromString(SteeringStateDto.serializer(), raw)
    }

    fun extractCaaVector(
        name: String,
        outputPath: String,
        pairs: List<CaaPromptPairDto>,
        layerStart: Int = 1,
        layerEnd: Int = -1,
        normalize: Boolean = true,
        autoLoad: Boolean = true,
        initialAlpha: Float = 1.0f,
    ): CaaExtractResultDto {
        ensureOpen()
        val raw = nativeExtractCaaVectorJson(
            handle,
            name,
            outputPath,
            pairs.map { it.positive }.toTypedArray(),
            pairs.map { it.negative }.toTypedArray(),
            layerStart,
            layerEnd,
            normalize,
            autoLoad,
            initialAlpha,
        ) ?: return CaaExtractResultDto(ok = false, error = "null JNI response")
        return JSON.decodeFromString(CaaExtractResultDto.serializer(), raw)
    }

    fun probeActivations(
        prompt: String,
        topK: Int = 10,
        applySteering: Boolean = true,
    ): ActivationProbeResultDto {
        ensureOpen()
        val raw = nativeProbeActivationsJson(handle, prompt, topK, applySteering)
            ?: return ActivationProbeResultDto(ok = false, error = "null JNI response")
        return JSON.decodeFromString(ActivationProbeResultDto.serializer(), raw)
    }

    // --- Stage 4a InterpLab (JSON API) --------------------------------------

    fun extractContrastiveValenceJson(requestJson: String): String {
        ensureOpen()
        return nativeExtractContrastiveValenceJson(handle, requestJson)
            ?: """{"ok":false,"error":"null JNI response"}"""
    }

    fun runKvPersistenceJson(requestJson: String): String {
        ensureOpen()
        return nativeRunKvPersistenceJson(handle, requestJson)
            ?: """{"ok":false,"error":"null JNI response"}"""
    }

    fun probeLogitLensJson(requestJson: String): String {
        ensureOpen()
        return nativeProbeLogitLensJson(handle, requestJson)
            ?: """{"ok":false,"error":"null JNI response"}"""
    }

    fun analyzeVectorGeometryJson(requestJson: String): String {
        ensureOpen()
        return nativeAnalyzeVectorGeometryJson(handle, requestJson)
            ?: """{"ok":false,"error":"null JNI response"}"""
    }

    fun calibrateDoseJson(requestJson: String): String {
        ensureOpen()
        return nativeCalibrateDoseJson(handle, requestJson)
            ?: """{"ok":false,"error":"null JNI response"}"""
    }

    /** Destroys the native engine. Idempotent. */
    override fun close() {
        if (closed) return
        closed = true
        nativeDestroy(handle)
    }
}