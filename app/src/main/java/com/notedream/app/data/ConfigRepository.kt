package com.notedream.app.data

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.floatPreferencesKey
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.longPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import com.notedream.app.service.EngineController
import com.notedream.app.service.SamplingDefaults
import com.notedream.engine.EngineConfigDto
import com.notedream.engine.ExecutionMode
import com.notedream.engine.GpuBackendType
import com.notedream.engine.KvCacheQuant
import com.notedream.engine.NpuBackendType
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map

private val Context.noteDreamDataStore: DataStore<Preferences> by preferencesDataStore(
    name = "notedream_config",
)

/**
 * Persisted application + NoteDream engine settings.
 * Matches the contract read by [com.notedream.app.service.BootReceiver].
 */
data class AppPreferences(
    // Model paths
    val modelDirectoryPath: String = "/sdcard/Download/models",
    val primaryModelPath: String = "",
    val draftModelPath: String = "",
    // Server & IPC
    val bindHost: String = "0.0.0.0",
    val port: Int = 8080,
    val apiKey: String = "",
    val requireAuth: Boolean = false,
    val enableMdns: Boolean = true,
    val autoStartOnBoot: Boolean = false,
    val allowExternalAidl: Boolean = true,
    // Hardware / Scheduler configuration (verified SD865+ Note 20 Ultra optimal defaults)
    val mode: ExecutionMode = ExecutionMode.CPU_ONLY,
    val gpuBackend: GpuBackendType = GpuBackendType.NONE,
    val npuBackend: NpuBackendType = NpuBackendType.NONE,
    val nGpuLayers: Int = 0,
    val npuPrefillRatio: Float = 0.0f,
    val microBatchSize: Int = 256,
    val lockBigCores: Boolean = true,
    val nThreads: Int = 4,
    val contextSize: Int = 4096,
    val kvQuant: KvCacheQuant = KvCacheQuant.Q8_0,
    val flashAttention: Boolean = true,
    val useMmap: Boolean = false,
    val useMlock: Boolean = false,
    val speculativeDecoding: Boolean = false,
    val ramCeilingBytes: Long = EngineController.DEFAULT_RAM_CEILING_BYTES,
    val thermalGuard: Boolean = true,
    val autoCompactThresholdTokens: Int = 3072,
    // Sampling & Model Setup defaults
    val temperature: Float = 0.70f,
    val topP: Float = 0.90f,
    val topK: Int = 40,
    val minP: Float = 0.05f,
    val repeatPenalty: Float = 1.10f,
    val frequencyPenalty: Float = 0.00f,
    val presencePenalty: Float = 0.00f,
    val maxTokens: Int = 512,
    val seed: Int = -1,
    val defaultSystemPrompt: String = "",
    // Sidecar workers & Interpretability persistence
    val sidecarConfigsJson: String = "[]",
    val steeringDirectoryPath: String = "/sdcard/Android/data/com.notedream.app/files/steering",
    val steeringVectorsJson: String = "[]",
) {
    /**
     * Returns a copy with all 16 inference/scheduler settings set to the verified
     * SD865+ optimal preset while preserving model paths and server/IPC settings.
     */
    fun withOptimalConfig(): AppPreferences = copy(
        mode = ExecutionMode.CPU_ONLY,
        gpuBackend = GpuBackendType.NONE,
        npuBackend = NpuBackendType.NONE,
        nGpuLayers = 0,
        npuPrefillRatio = 0.0f,
        microBatchSize = 256,
        lockBigCores = true,
        nThreads = 4,
        contextSize = 4096,
        kvQuant = KvCacheQuant.Q8_0,
        flashAttention = true,
        useMmap = false,
        useMlock = false,
        speculativeDecoding = false,
        ramCeilingBytes = EngineController.DEFAULT_RAM_CEILING_BYTES,
        thermalGuard = true,
    )

    /** Resets all Sampling & Model Setup fields to their defaults. */
    fun withDefaultSampling(): AppPreferences = copy(
        temperature = 0.70f,
        topP = 0.90f,
        topK = 40,
        minP = 0.05f,
        repeatPenalty = 1.10f,
        frequencyPenalty = 0.00f,
        presencePenalty = 0.00f,
        maxTokens = 512,
        seed = -1,
        defaultSystemPrompt = "",
    )

    fun toSamplingDefaults(): SamplingDefaults = SamplingDefaults(
        temperature = temperature.coerceIn(0f, 2f),
        topP = topP.coerceIn(0.05f, 1f),
        topK = topK.coerceIn(0, 200),
        minP = minP.coerceIn(0f, 0.50f),
        repeatPenalty = repeatPenalty.coerceIn(1f, 1.50f),
        frequencyPenalty = frequencyPenalty.coerceIn(0f, 2f),
        presencePenalty = presencePenalty.coerceIn(0f, 2f),
        maxTokens = maxTokens.coerceIn(64, 4096),
        seed = seed,
        defaultSystemPrompt = defaultSystemPrompt,
    )

    /** Converts persisted settings to [EngineConfigDto] for [EngineController]. */
    fun toEngineConfigDto(): EngineConfigDto = EngineConfigDto(
        mode = mode,
        gpuBackend = gpuBackend,
        npuBackend = npuBackend,
        nGpuLayers = nGpuLayers,
        npuPrefillRatio = npuPrefillRatio.coerceIn(0f, 1f),
        microBatchSize = microBatchSize.coerceIn(1, 512),
        bigCoreAffinity = if (lockBigCores) BIG_CORE_MASK_SM8250 else 0,
        nThreads = nThreads.coerceIn(1, 8),
        contextSize = contextSize.coerceIn(256, 32768),
        kvQuant = kvQuant,
        flashAttention = flashAttention,
        useMmap = useMmap,
        useMlock = useMlock,
        speculativeDecoding = speculativeDecoding,
        draftModelPath = draftModelPath,
        ramCeilingBytes = if (ramCeilingBytes > 0L) ramCeilingBytes else EngineController.DEFAULT_RAM_CEILING_BYTES,
        thermalGuard = thermalGuard,
    )

    companion object {
        /** Snapdragon 865+ (SM8250-AB): CPUs 4-6 Gold A77 + CPU 7 Prime A77. */
        const val BIG_CORE_MASK_SM8250: Int = 0xF0

        const val OPTIMAL_PRESET_SUMMARY: String =
            "SD865+ Optimal: CPU_ONLY \u00b7 4\u00d7 A77 (0xF0) \u00b7 CPU_REPACK \u00b7 Q8_0 KV \u00b7 FA \u00b7 no-mmap"

        /** Upper bound for auto-compaction threshold: strictly < [contextSize]. */
        fun maxAutoCompactThreshold(contextSize: Int): Int {
            val safeCtx = contextSize.coerceAtLeast(0)
            return (safeCtx - 256).coerceAtLeast(128).coerceAtMost((safeCtx - 1).coerceAtLeast(0))
        }

        /** Clamps [threshold] to `0` (Off) or `[min..max]`, always strictly `< contextSize`. */
        fun clampAutoCompactThreshold(threshold: Int, contextSize: Int): Int {
            if (threshold <= 0) return 0
            val maxAllowed = maxAutoCompactThreshold(contextSize)
            if (maxAllowed <= 0) return 0
            val minAllowed = 128.coerceAtMost(maxAllowed)
            return threshold.coerceIn(minAllowed, maxAllowed)
        }
    }
}

/**
 * Jetpack DataStore Preferences repository for model, scheduler, LAN, and IPC settings.
 */
class ConfigRepository(private val context: Context) {

    private object Keys {
        val MODEL_DIR = stringPreferencesKey("model_directory_path")
        val PRIMARY_MODEL = stringPreferencesKey("primary_model_path")
        val DRAFT_MODEL = stringPreferencesKey("draft_model_path")

        val BIND_HOST = stringPreferencesKey("bind_host")
        val PORT = intPreferencesKey("port")
        val API_KEY = stringPreferencesKey("api_key")
        val REQUIRE_AUTH = booleanPreferencesKey("require_auth")
        val ENABLE_MDNS = booleanPreferencesKey("enable_mdns")
        val AUTO_START_BOOT = booleanPreferencesKey("auto_start_on_boot")
        val ALLOW_EXTERNAL_AIDL = booleanPreferencesKey("allow_external_aidl")

        val MODE = intPreferencesKey("mode")
        val GPU_BACKEND = intPreferencesKey("gpu_backend")
        val NPU_BACKEND = intPreferencesKey("npu_backend")
        val N_GPU_LAYERS = intPreferencesKey("n_gpu_layers")
        val NPU_PREFILL_RATIO = floatPreferencesKey("npu_prefill_ratio")
        val MICRO_BATCH_SIZE = intPreferencesKey("micro_batch_size")
        val LOCK_BIG_CORES = booleanPreferencesKey("lock_big_cores")
        val N_THREADS = intPreferencesKey("n_threads")
        val CONTEXT_SIZE = intPreferencesKey("context_size")
        val KV_QUANT = intPreferencesKey("kv_quant")
        val FLASH_ATTENTION = booleanPreferencesKey("flash_attention")
        val USE_MMAP = booleanPreferencesKey("use_mmap")
        val USE_MLOCK = booleanPreferencesKey("use_mlock")
        val SPECULATIVE_DECODING = booleanPreferencesKey("speculative_decoding")
        val RAM_CEILING_BYTES = longPreferencesKey("ram_ceiling_bytes")
        val THERMAL_GUARD = booleanPreferencesKey("thermal_guard")
        val AUTO_COMPACT_THRESHOLD_TOKENS = intPreferencesKey("auto_compact_threshold_tokens")
        val TEMPERATURE = floatPreferencesKey("sampling_temperature")
        val TOP_P = floatPreferencesKey("sampling_top_p")
        val TOP_K = intPreferencesKey("sampling_top_k")
        val MIN_P = floatPreferencesKey("sampling_min_p")
        val REPEAT_PENALTY = floatPreferencesKey("sampling_repeat_penalty")
        val FREQUENCY_PENALTY = floatPreferencesKey("sampling_frequency_penalty")
        val PRESENCE_PENALTY = floatPreferencesKey("sampling_presence_penalty")
        val MAX_TOKENS = intPreferencesKey("sampling_max_tokens")
        val SEED = intPreferencesKey("sampling_seed")
        val DEFAULT_SYSTEM_PROMPT = stringPreferencesKey("default_system_prompt")
        val SIDECAR_CONFIGS_JSON = stringPreferencesKey("sidecar_configs_json")
        val STEERING_DIR = stringPreferencesKey("steering_directory_path")
        val STEERING_VECTORS_JSON = stringPreferencesKey("steering_vectors_json")
    }

    val preferencesFlow: Flow<AppPreferences> = context.noteDreamDataStore.data.map { p ->
        p.toAppPreferences()
    }

    suspend fun loadSnapshot(): AppPreferences =
        context.noteDreamDataStore.data.first().toAppPreferences()

    suspend fun save(prefs: AppPreferences) {
        context.noteDreamDataStore.edit { p ->
            p[Keys.MODEL_DIR] = prefs.modelDirectoryPath
            p[Keys.PRIMARY_MODEL] = prefs.primaryModelPath
            p[Keys.DRAFT_MODEL] = prefs.draftModelPath

            p[Keys.BIND_HOST] = prefs.bindHost
            p[Keys.PORT] = prefs.port.coerceIn(1024, 65535)
            p[Keys.API_KEY] = prefs.apiKey
            p[Keys.REQUIRE_AUTH] = prefs.requireAuth
            p[Keys.ENABLE_MDNS] = prefs.enableMdns
            p[Keys.AUTO_START_BOOT] = prefs.autoStartOnBoot
            p[Keys.ALLOW_EXTERNAL_AIDL] = prefs.allowExternalAidl

            p[Keys.MODE] = prefs.mode.nativeValue
            p[Keys.GPU_BACKEND] = prefs.gpuBackend.nativeValue
            p[Keys.NPU_BACKEND] = prefs.npuBackend.nativeValue
            p[Keys.N_GPU_LAYERS] = prefs.nGpuLayers.coerceAtLeast(0)
            p[Keys.NPU_PREFILL_RATIO] = prefs.npuPrefillRatio.coerceIn(0f, 1f)
            p[Keys.MICRO_BATCH_SIZE] = prefs.microBatchSize.coerceIn(1, 512)
            p[Keys.LOCK_BIG_CORES] = prefs.lockBigCores
            p[Keys.N_THREADS] = prefs.nThreads.coerceIn(1, 8)
            val clampedCtx = prefs.contextSize.coerceIn(256, 32768)
            p[Keys.CONTEXT_SIZE] = clampedCtx
            p[Keys.KV_QUANT] = prefs.kvQuant.nativeValue
            p[Keys.FLASH_ATTENTION] = prefs.flashAttention
            p[Keys.USE_MMAP] = prefs.useMmap
            p[Keys.USE_MLOCK] = prefs.useMlock
            p[Keys.SPECULATIVE_DECODING] = prefs.speculativeDecoding
            p[Keys.RAM_CEILING_BYTES] = prefs.ramCeilingBytes.coerceAtLeast(1L * 1024L * 1024L * 1024L)
            p[Keys.THERMAL_GUARD] = prefs.thermalGuard
            p[Keys.AUTO_COMPACT_THRESHOLD_TOKENS] =
                AppPreferences.clampAutoCompactThreshold(prefs.autoCompactThresholdTokens, clampedCtx)
            p[Keys.TEMPERATURE] = prefs.temperature.coerceIn(0f, 2f)
            p[Keys.TOP_P] = prefs.topP.coerceIn(0.05f, 1f)
            p[Keys.TOP_K] = prefs.topK.coerceIn(0, 200)
            p[Keys.MIN_P] = prefs.minP.coerceIn(0f, 0.50f)
            p[Keys.REPEAT_PENALTY] = prefs.repeatPenalty.coerceIn(1f, 1.50f)
            p[Keys.FREQUENCY_PENALTY] = prefs.frequencyPenalty.coerceIn(0f, 2f)
            p[Keys.PRESENCE_PENALTY] = prefs.presencePenalty.coerceIn(0f, 2f)
            p[Keys.MAX_TOKENS] = prefs.maxTokens.coerceIn(64, 4096)
            p[Keys.SEED] = prefs.seed
            p[Keys.DEFAULT_SYSTEM_PROMPT] = prefs.defaultSystemPrompt
            p[Keys.SIDECAR_CONFIGS_JSON] = prefs.sidecarConfigsJson
            p[Keys.STEERING_DIR] = prefs.steeringDirectoryPath
            p[Keys.STEERING_VECTORS_JSON] = prefs.steeringVectorsJson
        }
    }

    suspend fun update(transform: (AppPreferences) -> AppPreferences) {
        context.noteDreamDataStore.edit { mutable ->
            val updated = transform(mutable.toAppPreferences())
            mutable[Keys.MODEL_DIR] = updated.modelDirectoryPath
            mutable[Keys.PRIMARY_MODEL] = updated.primaryModelPath
            mutable[Keys.DRAFT_MODEL] = updated.draftModelPath
            mutable[Keys.BIND_HOST] = updated.bindHost
            mutable[Keys.PORT] = updated.port.coerceIn(1024, 65535)
            mutable[Keys.API_KEY] = updated.apiKey
            mutable[Keys.REQUIRE_AUTH] = updated.requireAuth
            mutable[Keys.ENABLE_MDNS] = updated.enableMdns
            mutable[Keys.AUTO_START_BOOT] = updated.autoStartOnBoot
            mutable[Keys.ALLOW_EXTERNAL_AIDL] = updated.allowExternalAidl
            mutable[Keys.MODE] = updated.mode.nativeValue
            mutable[Keys.GPU_BACKEND] = updated.gpuBackend.nativeValue
            mutable[Keys.NPU_BACKEND] = updated.npuBackend.nativeValue
            mutable[Keys.N_GPU_LAYERS] = updated.nGpuLayers.coerceAtLeast(0)
            mutable[Keys.NPU_PREFILL_RATIO] = updated.npuPrefillRatio.coerceIn(0f, 1f)
            mutable[Keys.MICRO_BATCH_SIZE] = updated.microBatchSize.coerceIn(1, 512)
            mutable[Keys.LOCK_BIG_CORES] = updated.lockBigCores
            mutable[Keys.N_THREADS] = updated.nThreads.coerceIn(1, 8)
            val clampedCtx = updated.contextSize.coerceIn(256, 32768)
            mutable[Keys.CONTEXT_SIZE] = clampedCtx
            mutable[Keys.KV_QUANT] = updated.kvQuant.nativeValue
            mutable[Keys.FLASH_ATTENTION] = updated.flashAttention
            mutable[Keys.USE_MMAP] = updated.useMmap
            mutable[Keys.USE_MLOCK] = updated.useMlock
            mutable[Keys.SPECULATIVE_DECODING] = updated.speculativeDecoding
            mutable[Keys.RAM_CEILING_BYTES] =
                updated.ramCeilingBytes.coerceAtLeast(1L * 1024L * 1024L * 1024L)
            mutable[Keys.THERMAL_GUARD] = updated.thermalGuard
            mutable[Keys.AUTO_COMPACT_THRESHOLD_TOKENS] =
                AppPreferences.clampAutoCompactThreshold(updated.autoCompactThresholdTokens, clampedCtx)
            mutable[Keys.TEMPERATURE] = updated.temperature.coerceIn(0f, 2f)
            mutable[Keys.TOP_P] = updated.topP.coerceIn(0.05f, 1f)
            mutable[Keys.TOP_K] = updated.topK.coerceIn(0, 200)
            mutable[Keys.MIN_P] = updated.minP.coerceIn(0f, 0.50f)
            mutable[Keys.REPEAT_PENALTY] = updated.repeatPenalty.coerceIn(1f, 1.50f)
            mutable[Keys.FREQUENCY_PENALTY] = updated.frequencyPenalty.coerceIn(0f, 2f)
            mutable[Keys.PRESENCE_PENALTY] = updated.presencePenalty.coerceIn(0f, 2f)
            mutable[Keys.MAX_TOKENS] = updated.maxTokens.coerceIn(64, 4096)
            mutable[Keys.SEED] = updated.seed
            mutable[Keys.DEFAULT_SYSTEM_PROMPT] = updated.defaultSystemPrompt
            mutable[Keys.SIDECAR_CONFIGS_JSON] = updated.sidecarConfigsJson
            mutable[Keys.STEERING_DIR] = updated.steeringDirectoryPath
            mutable[Keys.STEERING_VECTORS_JSON] = updated.steeringVectorsJson
        }
    }

    private fun Preferences.toAppPreferences(): AppPreferences {
        val defaults = AppPreferences()
            val ctxSize = (this[Keys.CONTEXT_SIZE] ?: defaults.contextSize).coerceIn(256, 32768)
            return AppPreferences(
                modelDirectoryPath = this[Keys.MODEL_DIR] ?: defaults.modelDirectoryPath,
                primaryModelPath = this[Keys.PRIMARY_MODEL] ?: defaults.primaryModelPath,
                draftModelPath = this[Keys.DRAFT_MODEL] ?: defaults.draftModelPath,
                bindHost = this[Keys.BIND_HOST] ?: defaults.bindHost,
                port = this[Keys.PORT] ?: defaults.port,
                apiKey = this[Keys.API_KEY] ?: defaults.apiKey,
                requireAuth = this[Keys.REQUIRE_AUTH] ?: defaults.requireAuth,
                enableMdns = this[Keys.ENABLE_MDNS] ?: defaults.enableMdns,
                autoStartOnBoot = this[Keys.AUTO_START_BOOT] ?: defaults.autoStartOnBoot,
                allowExternalAidl = this[Keys.ALLOW_EXTERNAL_AIDL] ?: defaults.allowExternalAidl,
                mode = ExecutionMode.entries.firstOrNull { it.nativeValue == this[Keys.MODE] }
                    ?: defaults.mode,
                gpuBackend = GpuBackendType.entries.firstOrNull { it.nativeValue == this[Keys.GPU_BACKEND] }
                    ?: defaults.gpuBackend,
                npuBackend = NpuBackendType.entries.firstOrNull { it.nativeValue == this[Keys.NPU_BACKEND] }
                    ?: defaults.npuBackend,
                nGpuLayers = this[Keys.N_GPU_LAYERS] ?: defaults.nGpuLayers,
                npuPrefillRatio = this[Keys.NPU_PREFILL_RATIO] ?: defaults.npuPrefillRatio,
                microBatchSize = this[Keys.MICRO_BATCH_SIZE] ?: defaults.microBatchSize,
                lockBigCores = this[Keys.LOCK_BIG_CORES] ?: defaults.lockBigCores,
                nThreads = this[Keys.N_THREADS] ?: defaults.nThreads,
                contextSize = ctxSize,
                kvQuant = KvCacheQuant.entries.firstOrNull { it.nativeValue == this[Keys.KV_QUANT] }
                    ?: defaults.kvQuant,
                flashAttention = this[Keys.FLASH_ATTENTION] ?: defaults.flashAttention,
                useMmap = this[Keys.USE_MMAP] ?: defaults.useMmap,
                useMlock = this[Keys.USE_MLOCK] ?: defaults.useMlock,
                speculativeDecoding = this[Keys.SPECULATIVE_DECODING] ?: defaults.speculativeDecoding,
                ramCeilingBytes = this[Keys.RAM_CEILING_BYTES] ?: defaults.ramCeilingBytes,
                thermalGuard = this[Keys.THERMAL_GUARD] ?: defaults.thermalGuard,
                autoCompactThresholdTokens = AppPreferences.clampAutoCompactThreshold(
                    this[Keys.AUTO_COMPACT_THRESHOLD_TOKENS] ?: defaults.autoCompactThresholdTokens,
                    ctxSize,
                ),
                temperature = this[Keys.TEMPERATURE] ?: defaults.temperature,
                topP = this[Keys.TOP_P] ?: defaults.topP,
                topK = this[Keys.TOP_K] ?: defaults.topK,
                minP = this[Keys.MIN_P] ?: defaults.minP,
                repeatPenalty = this[Keys.REPEAT_PENALTY] ?: defaults.repeatPenalty,
                frequencyPenalty = this[Keys.FREQUENCY_PENALTY] ?: defaults.frequencyPenalty,
                presencePenalty = this[Keys.PRESENCE_PENALTY] ?: defaults.presencePenalty,
                maxTokens = this[Keys.MAX_TOKENS] ?: defaults.maxTokens,
                seed = this[Keys.SEED] ?: defaults.seed,
                defaultSystemPrompt = this[Keys.DEFAULT_SYSTEM_PROMPT] ?: defaults.defaultSystemPrompt,
                sidecarConfigsJson = this[Keys.SIDECAR_CONFIGS_JSON] ?: defaults.sidecarConfigsJson,
                steeringDirectoryPath = this[Keys.STEERING_DIR] ?: defaults.steeringDirectoryPath,
                steeringVectorsJson = this[Keys.STEERING_VECTORS_JSON] ?: defaults.steeringVectorsJson,
            )
    }
}
