// EngineController.kt — thread-safe singleton facade over the native engine.
//
// Wraps com.notedream.engine.NativeEngine behind kotlinx StateFlows so the
// UI layer can observe telemetry, capabilities, roofline, model and server
// state without touching JNI directly. All engine access is serialized via a
// Mutex and dispatched off the main thread.

package com.notedream.app.service

import android.content.Context
import com.notedream.app.data.DiscoveredVectorInfo
import com.notedream.app.data.ExperimentRepository
import com.notedream.app.data.ExperimentRunSummary
import com.notedream.app.data.ModelDiscoveryProfile
import com.notedream.app.data.VectorDiscoveryRepository
import com.notedream.app.interp.ValenceBenchmarks
import com.notedream.engine.ActivationProbeResultDto
import com.notedream.engine.AudioEncodeResponseDto
import com.notedream.engine.CaaExtractResultDto
import com.notedream.engine.CaaPromptPairDto
import com.notedream.engine.EngineConfigDto
import com.notedream.engine.GenerationParamsDto
import com.notedream.engine.HardwareCapabilitiesDto
import com.notedream.engine.KvCacheQuant
import com.notedream.engine.ModelMetadataDto
import com.notedream.engine.NativeEngine
import com.notedream.engine.RerankResponseDto
import com.notedream.engine.RooflineProfileDto
import com.notedream.engine.SidecarBackend
import com.notedream.engine.SidecarEmbedResponseDto
import com.notedream.engine.SidecarLoadResultDto
import com.notedream.engine.SidecarRole
import com.notedream.engine.SidecarStatusDto
import com.notedream.engine.SteeringLoadResultDto
import com.notedream.engine.SteeringStateDto
import com.notedream.engine.SteeringVectorDto
import com.notedream.engine.TelemetrySnapshotDto
import com.notedream.engine.ThermalLevel
import com.notedream.engine.TokenStreamCallback
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.floatOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.longOrNull
import kotlinx.serialization.json.put
import java.io.File
import java.time.Instant
import java.util.Collections
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.floor

/**
 * Persisted sampling & model-setup defaults shared across Config, Chat, and the
 * OpenAI-compatible LAN server when client requests omit sampling fields.
 */
data class SamplingDefaults(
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
)

/**
 * Shared, thread-safe singleton wrapping [NativeEngine].
 *
 * Native library loading happens lazily on first access; an [UnsatisfiedLinkError]
 * is captured into [lastError] so UI/tests can inspect the failure cleanly
 * instead of crashing the process.
 */
object EngineController {

    /**
     * ~8.0 GB safe RSS ceiling on the 12 GB Galaxy Note 20 Ultra to avoid
     * Samsung lmkd kills. Used whenever a config leaves
     * [EngineConfigDto.ramCeilingBytes] at 0.
     */
    const val DEFAULT_RAM_CEILING_BYTES: Long = 8L * 1024L * 1024L * 1024L

    // --- Engine lifecycle ----------------------------------------------------

    private val engineMutex = Mutex()
    private val sidecarMutex = Mutex() // Dedicated mutex so sidecars run concurrently with CPU LLM.

    private val _lastError = MutableStateFlow<String?>(null)

    @Volatile
    private var engineInstance: NativeEngine? = null

    /**
     * Lazily constructs [NativeEngine], catching [UnsatisfiedLinkError] so a
     * missing/incompatible libnotedream_engine.so degrades to an inspectable
     * error state rather than a process crash.
     */
    private val engine: NativeEngine?
        get() = engineInstance ?: synchronized(this) {
            engineInstance ?: runCatching { NativeEngine() }
                .onSuccess { engineInstance = it }
                .getOrElse { e ->
                    if (e is UnsatisfiedLinkError) {
                        _lastError.value = e.message ?: e.toString()
                    } else {
                        _lastError.value = "Engine init failed: ${e.message ?: e}"
                    }
                    null
                }
        }

    // --- Observable state ----------------------------------------------------

    private val _telemetry = MutableStateFlow(TelemetrySnapshotDto())
    val telemetry: StateFlow<TelemetrySnapshotDto> = _telemetry.asStateFlow()

    private val _hardwareCapabilities = MutableStateFlow(HardwareCapabilitiesDto())
    val hardwareCapabilities: StateFlow<HardwareCapabilitiesDto> = _hardwareCapabilities.asStateFlow()

    private val _rooflineProfile = MutableStateFlow(RooflineProfileDto())
    val rooflineProfile: StateFlow<RooflineProfileDto> = _rooflineProfile.asStateFlow()

    private val _availableModels = MutableStateFlow<List<ModelMetadataDto>>(emptyList())
    val availableModels: StateFlow<List<ModelMetadataDto>> = _availableModels.asStateFlow()

    private val _activeModel = MutableStateFlow<ModelMetadataDto?>(null)
    val activeModel: StateFlow<ModelMetadataDto?> = _activeModel.asStateFlow()

    private val _activeConfig = MutableStateFlow(EngineConfigDto())
    val activeConfig: StateFlow<EngineConfigDto> = _activeConfig.asStateFlow()

    private val _samplingDefaults = MutableStateFlow(SamplingDefaults())
    val samplingDefaults: StateFlow<SamplingDefaults> = _samplingDefaults.asStateFlow()

    fun updateSamplingDefaults(defaults: SamplingDefaults) {
        _samplingDefaults.value = defaults
    }

    private val _serverRunning = MutableStateFlow(false)
    val serverRunning: StateFlow<Boolean> = _serverRunning.asStateFlow()

    private val _serverUrl = MutableStateFlow("")
    val serverUrl: StateFlow<String> = _serverUrl.asStateFlow()

    private val _connectedClientCount = MutableStateFlow(0)
    val connectedClientCount: StateFlow<Int> = _connectedClientCount.asStateFlow()

    val lastError: StateFlow<String?> = _lastError.asStateFlow()

    private val _activeRequestId = MutableStateFlow<String?>(null)
    val activeRequestId: StateFlow<String?> = _activeRequestId.asStateFlow()

    private val _isBusy = MutableStateFlow(false)
    val isBusy: StateFlow<Boolean> = _isBusy.asStateFlow()

    private val _sidecars = MutableStateFlow<List<SidecarStatusDto>>(emptyList())
    val sidecars: StateFlow<List<SidecarStatusDto>> = _sidecars.asStateFlow()

    private val _steeringState = MutableStateFlow(SteeringStateDto())
    val steeringState: StateFlow<SteeringStateDto> = _steeringState.asStateFlow()

    private val _steeringMasterEnabled = MutableStateFlow(true)
    val steeringMasterEnabled: StateFlow<Boolean> = _steeringMasterEnabled.asStateFlow()

    private val _pausedSteeringVectorIds = MutableStateFlow<Set<String>>(emptySet())
    val pausedSteeringVectorIds: StateFlow<Set<String>> = _pausedSteeringVectorIds.asStateFlow()

    private val _lastProbe = MutableStateFlow<ActivationProbeResultDto?>(null)
    val lastProbe: StateFlow<ActivationProbeResultDto?> = _lastProbe.asStateFlow()

    private val _availableSteeringFiles = MutableStateFlow<List<String>>(emptyList())
    val availableSteeringFiles: StateFlow<List<String>> = _availableSteeringFiles.asStateFlow()

    private val _catalogExtractionProgress = MutableStateFlow<String?>(null)
    val catalogExtractionProgress: StateFlow<String?> = _catalogExtractionProgress.asStateFlow()

    private val _activeDiscoveryProfile = MutableStateFlow<ModelDiscoveryProfile?>(null)
    val activeDiscoveryProfile: StateFlow<ModelDiscoveryProfile?> = _activeDiscoveryProfile.asStateFlow()

    private val autoDiscoveryCancelled = AtomicBoolean(false)
    private val abortActiveGeneration = AtomicBoolean(false)

    data class DiscoveredLayerSelection(
        val bestLayer: Int,
        val optimalLayer: Int = bestLayer,
        val probePeakLayer: Int = bestLayer,
        val probePeakAuroc: Double = 0.0,
        val cvAuroc: Double,
        val cvCohensD: Double,
        val neutralRms: Double,
        val posNegAntiCosine: Double,
    )

    private val _recentExperiments = MutableStateFlow<List<ExperimentRunSummary>>(emptyList())
    val recentExperiments: StateFlow<List<ExperimentRunSummary>> = _recentExperiments.asStateFlow()

    private val _lastValenceExtractionJson = MutableStateFlow<String?>(null)
    val lastValenceExtractionJson: StateFlow<String?> = _lastValenceExtractionJson.asStateFlow()

    private val _lastKvPersistenceJson = MutableStateFlow<String?>(null)
    val lastKvPersistenceJson: StateFlow<String?> = _lastKvPersistenceJson.asStateFlow()

    private val _lastLogitLensJson = MutableStateFlow<String?>(null)
    val lastLogitLensJson: StateFlow<String?> = _lastLogitLensJson.asStateFlow()

    private val _lastVectorGeometryJson = MutableStateFlow<String?>(null)
    val lastVectorGeometryJson: StateFlow<String?> = _lastVectorGeometryJson.asStateFlow()

    private val _lastDoseCalibrationJson = MutableStateFlow<String?>(null)
    val lastDoseCalibrationJson: StateFlow<String?> = _lastDoseCalibrationJson.asStateFlow()

    val AUTO_DISCOVER_CANDIDATE_RHOS: List<Double> =
        listOf(0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35)

    private val interpJson = Json {
        ignoreUnknownKeys = true
        isLenient = true
    }

    @Volatile
    private var experimentRepository: ExperimentRepository? = null

    @Volatile
    private var vectorDiscoveryRepository: VectorDiscoveryRepository? = null

    fun initStorage(context: Context) {
        val baseDir = context.getExternalFilesDir(null) ?: context.filesDir
        configureStorageRoot(baseDir)
    }

    fun configureStorageRoot(baseDir: File) {
        val repo = ExperimentRepository(baseDir)
        experimentRepository = repo
        val discRepo = VectorDiscoveryRepository(baseDir)
        vectorDiscoveryRepository = discRepo
        _recentExperiments.value = repo.listRuns(50)
        _activeDiscoveryProfile.value = _activeModel.value?.let { meta ->
            discRepo.loadProfile(VectorDiscoveryRepository.computeModelKey(meta))
        }
    }

    fun getExperimentRepository(): ExperimentRepository {
        experimentRepository?.let { return it }
        val androidDir = File("/sdcard/Android/data/com.notedream.app/files")
        val fallback = if (androidDir.exists() || androidDir.parentFile?.canWrite() == true) {
            androidDir
        } else {
            File(System.getProperty("java.io.tmpdir", "/tmp"), "notedream_files")
        }
        val repo = ExperimentRepository(fallback)
        experimentRepository = repo
        return repo
    }

    fun getDiscoveryRepository(): VectorDiscoveryRepository {
        vectorDiscoveryRepository?.let { return it }
        val androidDir = File("/sdcard/Android/data/com.notedream.app/files")
        val fallback = if (androidDir.exists() || androidDir.parentFile?.canWrite() == true) {
            androidDir
        } else {
            File(System.getProperty("java.io.tmpdir", "/tmp"), "notedream_files")
        }
        val repo = VectorDiscoveryRepository(fallback)
        vectorDiscoveryRepository = repo
        return repo
    }

    /** Request ids cancelled via [cancelRequest]; checked by the token callback. */
    private val cancelledRequestIds: MutableSet<String> =
        Collections.synchronizedSet(HashSet())

    // --- Hardware / roofline -------------------------------------------------

    /** Probes CPU/GPU/NPU topology and accelerator runtimes for this device. */
    suspend fun probeHardware(): HardwareCapabilitiesDto = withContext(Dispatchers.IO) {
        engineMutex.withLock {
            val caps = engine?.probeHardwareJson() ?: HardwareCapabilitiesDto()
            _hardwareCapabilities.value = caps
            caps
        }
    }

    /** Returns the currently calibrated roofline profile. */
    suspend fun refreshRoofline(): RooflineProfileDto = withContext(Dispatchers.IO) {
        engineMutex.withLock {
            val profile = engine?.getRooflineProfileJson() ?: RooflineProfileDto()
            _rooflineProfile.value = profile
            profile
        }
    }

    /** Runs the roofline micro-benchmark and publishes the calibrated profile. */
    suspend fun runRooflineCalibration(): RooflineProfileDto = withContext(Dispatchers.IO) {
        engineMutex.withLock {
            val profile = engine?.runRooflineCalibrationJson() ?: RooflineProfileDto()
            _rooflineProfile.value = profile
            profile
        }
    }

    // --- Model discovery / loading -------------------------------------------

    /**
     * Scans [dir] recursively (up to depth 2) for `.gguf` files and inspects
     * each with [NativeEngine.inspectModel].
     */
    suspend fun scanDirectory(dir: File): List<ModelMetadataDto> = withContext(Dispatchers.IO) {
        engineMutex.withLock {
            val e = engine
            val found = mutableListOf<File>()
            if (e != null && dir.isDirectory) {
                collectGguf(dir, depth = 0, maxDepth = 2, out = found)
                _availableModels.value = found.mapNotNull { f ->
                    runCatching { e.inspectModel(f.absolutePath) }.getOrNull()
                }
            }
            _availableModels.value
        }
    }

    private fun collectGguf(dir: File, depth: Int, maxDepth: Int, out: MutableList<File>) {
        val children = dir.listFiles() ?: return
        for (child in children) {
            if (child.isFile && child.name.endsWith(".gguf", ignoreCase = true)) {
                out += child
            } else if (child.isDirectory && depth < maxDepth) {
                collectGguf(child, depth + 1, maxDepth, out)
            }
        }
    }

    /** Inspects a single GGUF file without loading it. Null if engine unavailable. */
    suspend fun inspectSingleModel(path: String): ModelMetadataDto? = withContext(Dispatchers.IO) {
        engineMutex.withLock {
            val e = engine ?: return@withLock null
            runCatching { e.inspectModel(path) }.getOrNull()
        }
    }

    /**
     * Estimates total RAM (weights + KV cache + 256 MiB runtime overhead) for
     * [metadata] under [config], scaling KV cache by effective context length
     * and [KvCacheQuant].
     */
    internal fun estimateRamBytes(metadata: ModelMetadataDto, config: EngineConfigDto): Long {
        if (metadata.fileSizeBytes <= 0L && metadata.kvCacheBytesPerToken <= 0L) {
            return metadata.estimatedRamBytes.coerceAtLeast(0L)
        }
        val requestedCtx = if (config.contextSize > 0) config.contextSize.toLong() else 4096L
        val effectiveCtx = if (metadata.contextLength > 0) {
            minOf(requestedCtx, metadata.contextLength.toLong())
        } else {
            requestedCtx
        }
        val f16KvBytes = metadata.kvCacheBytesPerToken.coerceAtLeast(0L) * effectiveCtx
        val kvBytes = when (config.kvQuant) {
            KvCacheQuant.F16 -> f16KvBytes
            KvCacheQuant.Q8_0 -> (f16KvBytes * 17L) / 32L
            KvCacheQuant.Q4_0 -> (f16KvBytes * 9L) / 32L
        }
        val runtimeOverhead = 256L * 1024L * 1024L
        return metadata.fileSizeBytes.coerceAtLeast(0L) + kvBytes + runtimeOverhead
    }

    /**
     * Loads (or reloads) the GGUF model at [path]. Enforces the RAM ceiling:
     * the effective ceiling is [EngineConfigDto.ramCeilingBytes] when positive,
     * otherwise [DEFAULT_RAM_CEILING_BYTES].
     */
    suspend fun loadModel(path: String, config: EngineConfigDto): Result<ModelMetadataDto> =
        withContext(Dispatchers.IO) {
            engineMutex.withLock {
                val e = engine
                    ?: return@withLock Result.failure(
                        IllegalStateException("Native engine unavailable: ${_lastError.value}")
                    )
                val ceiling =
                    if (config.ramCeilingBytes > 0L) config.ramCeilingBytes else DEFAULT_RAM_CEILING_BYTES
                val effectiveConfig = config.copy(ramCeilingBytes = ceiling)
                _activeConfig.value = effectiveConfig
                runCatching {
                    val metadata = e.inspectModel(path)
                    val neededRam = estimateRamBytes(metadata, effectiveConfig)
                    if (neededRam > ceiling) {
                        throw IllegalArgumentException(
                            "Model needs $neededRam bytes but ceiling is $ceiling bytes"
                        )
                    }
                    val switchingModels = _activeModel.value?.path?.let { it != path } ?: false
                    if (switchingModels) {
                        e.clearSteeringVectors()
                        _steeringState.value = SteeringStateDto()
                        _activeDiscoveryProfile.value = null
                        _pausedSteeringVectorIds.value = emptySet()
                        _steeringMasterEnabled.value = true
                    }
                    if (!e.loadModel(path, effectiveConfig)) {
                        throw IllegalStateException("nativeLoadModel returned false for $path")
                    }
                    _activeModel.value = metadata
                    val modelKey = VectorDiscoveryRepository.computeModelKey(metadata)
                    _activeDiscoveryProfile.value = getDiscoveryRepository().loadProfile(modelKey)
                    _steeringState.value = e.listSteeringVectors()
                    if (switchingModels) {
                        _pausedSteeringVectorIds.value = emptySet()
                        _steeringMasterEnabled.value = true
                    }
                    scanSteeringDirectoryLocked(getExperimentRepository().steeringDir())
                    metadata
                }
            }
        }

    /** Releases the loaded model and its KV cache. */
    suspend fun unloadModel() = withContext(Dispatchers.IO) {
        engineMutex.withLock {
            engine?.clearSteeringVectors()
            engine?.unloadModel()
            _activeModel.value = null
            _activeDiscoveryProfile.value = null
            _steeringState.value = SteeringStateDto()
            _pausedSteeringVectorIds.value = emptySet()
            _steeringMasterEnabled.value = true
        }
    }

    /** Updates [activeConfig]; reloads the current model if one is resident. */
    suspend fun updateConfig(config: EngineConfigDto) = withContext(Dispatchers.IO) {
        engineMutex.withLock {
            _activeConfig.value = config
            val path = _activeModel.value?.path ?: return@withLock
            val e = engine ?: return@withLock
            val ceiling =
                if (config.ramCeilingBytes > 0L) config.ramCeilingBytes else DEFAULT_RAM_CEILING_BYTES
            runCatching { e.loadModel(path, config.copy(ramCeilingBytes = ceiling)) }
        }
    }

    // --- Generation ----------------------------------------------------------

    /**
     * Streams generation tokens via [onToken] (return false to stop early).
     * Tracks [activeRequestId]/[isBusy] and refreshes telemetry before/after.
     */
    suspend fun generateStreaming(
        requestId: String,
        params: GenerationParamsDto,
        onToken: (piece: String, isFinal: Boolean) -> Boolean,
    ): Result<Unit> = withContext(Dispatchers.Default) {
        engineMutex.withLock {
            if (!currentCoroutineContext().isActive) {
                return@withLock Result.failure(CancellationException("Generation cancelled before start"))
            }
            val e = engine
                ?: return@withLock Result.failure(
                    IllegalStateException("Native engine unavailable: ${_lastError.value}")
                )
            abortActiveGeneration.set(false)
            cancelledRequestIds.remove(requestId)
            _activeRequestId.value = requestId
            _isBusy.value = true
            refreshTelemetryLocked()
            val callerJob = currentCoroutineContext()[Job]
            val cancelHook = callerJob?.invokeOnCompletion { cause ->
                if (cause != null) {
                    cancelRequestSync(requestId)
                }
            }
            val outcome = try {
                runCatching {
                    e.generate(
                        params,
                        TokenStreamCallback { piece, isFinal ->
                            val cancelled = abortActiveGeneration.get() ||
                                cancelledRequestIds.contains(requestId) ||
                                callerJob?.isActive == false
                            if (cancelled) {
                                runCatching { engineInstance?.cancelGeneration() }
                                false
                            } else {
                                val keepGoing = onToken(piece, isFinal)
                                if (!keepGoing) {
                                    cancelRequestSync(requestId)
                                }
                                keepGoing
                            }
                        },
                    )
                }
            } finally {
                cancelHook?.dispose()
                _isBusy.value = false
                _activeRequestId.value = null
                abortActiveGeneration.set(false)
                cancelledRequestIds.remove(requestId)
                refreshTelemetryLocked()
            }
            outcome.fold(
                onSuccess = { ok ->
                    if (ok) {
                        Result.success(Unit)
                    } else {
                        Result.failure(
                            IllegalStateException("Generation failed (model not loaded or decode error)")
                        )
                    }
                },
                onFailure = { err -> Result.failure(err) },
            )
        }
    }

    /**
     * Immediately aborts any in-flight generation without waiting on [engineMutex].
     * Safe to invoke from the UI thread, HTTP disconnect handlers, or `/v1/admin/abort`.
     * Returns true if a generation was active when abort was requested.
     */
    fun abortGeneration(): Boolean {
        val wasActive = _isBusy.value || _activeRequestId.value != null
        _activeRequestId.value?.let { cancelledRequestIds.add(it) }
        abortActiveGeneration.set(true)
        runCatching { engineInstance?.cancelGeneration() }
        return wasActive
    }

    /** Non-blocking cancellation of [requestId] (never waits on [engineMutex]). */
    fun cancelRequestSync(requestId: String) {
        cancelledRequestIds.add(requestId)
        if (_activeRequestId.value == requestId) {
            abortActiveGeneration.set(true)
            runCatching { engineInstance?.cancelGeneration() }
        }
    }

    /** Cancels an in-flight generation identified by [requestId] without blocking on [engineMutex]. */
    suspend fun cancelRequest(requestId: String) {
        cancelRequestSync(requestId)
    }

    // --- Embeddings ----------------------------------------------------------

    /** Computes an L2-normalised embedding vector for [text]. */
    suspend fun computeEmbeddings(text: String): FloatArray = withContext(Dispatchers.Default) {
        val batch = computeEmbeddingsBatch(listOf(text))
        batch.firstOrNull() ?: FloatArray(0)
    }

    /**
     * Routes to the concurrent EMBEDDING sidecar when loaded (without blocking on [engineMutex]),
     * falling back to the primary LLM under [engineMutex] otherwise.
     */
    suspend fun computeEmbeddingsBatch(texts: List<String>): List<FloatArray> = withContext(Dispatchers.Default) {
        if (texts.isEmpty()) return@withContext emptyList()
        val hasEmbedSidecar = _sidecars.value.any { it.role == SidecarRole.EMBEDDING && it.loaded }
        if (hasEmbedSidecar) {
            val res = sidecarEmbedBatch(texts)
            if (res.ok && res.embeddings.isNotEmpty()) {
                return@withContext res.embeddings.map { it.toFloatArray() }
            }
        }
        engineMutex.withLock {
            val e = engine ?: return@withLock emptyList()
            texts.map { e.computeEmbeddings(it) }
        }
    }

    // --- Concurrent Vulkan / Hexagon 698 Sidecars ---------------------------

    suspend fun refreshSidecars(): List<SidecarStatusDto> = withContext(Dispatchers.IO) {
        sidecarMutex.withLock {
            val list = engine?.getSidecars() ?: emptyList()
            _sidecars.value = list
            list
        }
    }

    suspend fun loadSidecar(
        role: SidecarRole,
        backend: SidecarBackend,
        modelPath: String,
        contextSize: Int = 512,
        nThreads: Int = 4,
        nGpuLayers: Int = 99,
        ramCeilingBytes: Long = DEFAULT_RAM_CEILING_BYTES,
    ): SidecarLoadResultDto = withContext(Dispatchers.IO) {
        sidecarMutex.withLock {
            val e = engine ?: return@withLock SidecarLoadResultDto(ok = false, error = "Engine unavailable")
            val res = e.loadSidecar(role, backend, modelPath, contextSize, nThreads, nGpuLayers, ramCeilingBytes)
            _sidecars.value = e.getSidecars()
            res
        }
    }

    suspend fun unloadSidecar(role: SidecarRole) = withContext(Dispatchers.IO) {
        sidecarMutex.withLock {
            val e = engine ?: return@withLock
            e.unloadSidecar(role)
            _sidecars.value = e.getSidecars()
        }
    }

    suspend fun sidecarEmbedBatch(texts: List<String>): SidecarEmbedResponseDto = withContext(Dispatchers.Default) {
        sidecarMutex.withLock {
            val e = engine ?: return@withLock SidecarEmbedResponseDto(ok = false, error = "Engine unavailable")
            val res = e.sidecarEmbedBatch(texts)
            _sidecars.value = e.getSidecars()
            res
        }
    }

    suspend fun sidecarRerank(
        query: String,
        documents: List<String>,
        topN: Int = 0,
    ): RerankResponseDto = withContext(Dispatchers.Default) {
        sidecarMutex.withLock {
            val e = engine ?: return@withLock RerankResponseDto(ok = false, error = "Engine unavailable")
            val res = e.sidecarRerank(query, documents, topN)
            _sidecars.value = e.getSidecars()
            res
        }
    }

    suspend fun sidecarEncodeAudio(
        audioBytes: ByteArray,
        sampleRate: Int = 16000,
        isWav: Boolean = true,
    ): AudioEncodeResponseDto = withContext(Dispatchers.Default) {
        sidecarMutex.withLock {
            val e = engine ?: return@withLock AudioEncodeResponseDto(ok = false, error = "Engine unavailable")
            val res = e.sidecarEncodeAudio(audioBytes, sampleRate, isWav)
            _sidecars.value = e.getSidecars()
            res
        }
    }

    // --- Interpretability & Steering Vectors --------------------------------

    suspend fun scanSteeringDirectory(dir: File): List<String> = withContext(Dispatchers.IO) {
        scanSteeringDirectoryLocked(dir)
    }

    suspend fun refreshActiveDiscoveryProfile(): ModelDiscoveryProfile? = withContext(Dispatchers.IO) {
        val meta = _activeModel.value
        val profile = meta?.let { getDiscoveryRepository().loadProfile(VectorDiscoveryRepository.computeModelKey(it)) }
        _activeDiscoveryProfile.value = profile
        profile
    }

    fun selectOptimalSteeringLayer(layersJson: JsonArray?, nLayers: Int): DiscoveredLayerSelection {
        val safeLayers = nLayers.coerceAtLeast(1)
        val midLayer = if (safeLayers <= 2) 0 else safeLayers / 2
        val probeMin = if (safeLayers <= 2) 0 else maxOf(1, floor(safeLayers * 0.25).toInt())
        val probeMax = if (safeLayers <= 2) {
            safeLayers - 1
        } else {
            minOf(safeLayers - 2, floor(safeLayers * 0.85).toInt()).coerceAtLeast(probeMin)
        }
        val steerMin = if (safeLayers <= 2) 0 else maxOf(1, floor(safeLayers * 0.35).toInt())
        val steerMax = if (safeLayers <= 2) {
            safeLayers - 1
        } else {
            minOf(safeLayers - 2, floor(safeLayers * 0.65).toInt()).coerceAtLeast(steerMin)
        }

        data class LayerCand(
            val layer: Int,
            val cvAuroc: Double,
            val cvCohensD: Double,
            val neutralRms: Double,
            val posNegAntiCosine: Double,
        )

        val allEntries = layersJson?.mapNotNull { elem ->
            val obj = elem as? JsonObject ?: return@mapNotNull null
            val layer = (obj["layer"] as? JsonPrimitive)?.intOrNull ?: return@mapNotNull null
            val auc = (obj["cv_auroc_clean"] as? JsonPrimitive)?.doubleOrNull ?: 0.0
            val d = (obj["cv_cohens_d_clean"] as? JsonPrimitive)?.doubleOrNull ?: 0.0
            val rms = (obj["neutral_rms"] as? JsonPrimitive)?.doubleOrNull ?: 0.0
            val anti = (obj["pos_neg_anti_cosine"] as? JsonPrimitive)?.doubleOrNull ?: 0.0
            LayerCand(
                layer = layer,
                cvAuroc = auc,
                cvCohensD = d,
                neutralRms = rms,
                posNegAntiCosine = anti,
            )
        }.orEmpty()

        if (allEntries.isEmpty()) {
            return DiscoveredLayerSelection(
                bestLayer = midLayer,
                optimalLayer = midLayer,
                probePeakLayer = midLayer,
                probePeakAuroc = 0.0,
                cvAuroc = 0.0,
                cvCohensD = 0.0,
                neutralRms = 0.0,
                posNegAntiCosine = 0.0,
            )
        }

        fun pickBest(pool: List<LayerCand>): LayerCand = pool.maxBy { cand ->
            cand.cvAuroc * 1000.0 + cand.cvCohensD.coerceIn(0.0, 20.0) * 1e-3 - abs(cand.layer - midLayer) * 1e-6
        }

        val probePool = allEntries.filter { it.layer in probeMin..probeMax }.ifEmpty { allEntries }
        val probeBest = pickBest(probePool)
        val steerPool = allEntries.filter { it.layer in steerMin..steerMax }
        val steerBest = if (steerPool.isNotEmpty()) pickBest(steerPool) else probeBest

        return DiscoveredLayerSelection(
            bestLayer = steerBest.layer,
            optimalLayer = steerBest.layer,
            probePeakLayer = probeBest.layer,
            probePeakAuroc = probeBest.cvAuroc,
            cvAuroc = steerBest.cvAuroc,
            cvCohensD = steerBest.cvCohensD,
            neutralRms = steerBest.neutralRms,
            posNegAntiCosine = steerBest.posNegAntiCosine,
        )
    }

    fun findCatalogVectorFile(
        entry: ValenceBenchmarks.VectorCatalogEntry,
        steeringDir: File = getExperimentRepository().steeringDir(),
        activeMeta: ModelMetadataDto? = _activeModel.value,
        activeProfile: ModelDiscoveryProfile? = _activeDiscoveryProfile.value,
    ): File? {
        val slugs = listOf(entry.fileSlug) + entry.alternateSlugs

        if (activeMeta != null) {
            val profilePath = activeProfile?.vectors?.get(entry.presetId)?.filePath
            if (!profilePath.isNullOrBlank()) {
                val f = File(profilePath)
                if (f.isFile) return f
            }
            val modelKey = VectorDiscoveryRepository.computeModelKey(activeMeta)
            val modelDir = File(File(steeringDir, "models"), modelKey)
            for (slug in slugs) {
                val candidate = File(modelDir, "$slug.gguf")
                if (candidate.isFile) return candidate
            }
            return null
        }

        for (slug in slugs) {
            val candidate = File(steeringDir, "$slug.gguf")
            if (candidate.isFile) return candidate
        }
        return null
    }

    fun findLoadedCatalogVector(
        entry: ValenceBenchmarks.VectorCatalogEntry,
        vectors: List<SteeringVectorDto> = _steeringState.value.vectors,
    ): SteeringVectorDto? {
        val matchNames = (listOf(entry.fileSlug, entry.presetId) + entry.alternateSlugs)
            .map { it.lowercase() }
            .toSet()
        return vectors.firstOrNull { vec ->
            val vName = vec.name.lowercase()
            val fStem = File(vec.path).nameWithoutExtension.lowercase()
            vName in matchNames || fStem in matchNames
        }
    }

    suspend fun setCatalogSliderValue(
        entry: ValenceBenchmarks.VectorCatalogEntry,
        dose: Float,
        defaultRho: Float? = null,
    ): Boolean {
        val existing = findLoadedCatalogVector(entry)
        val profile = _activeDiscoveryProfile.value
        val discovered = profile?.vectors?.get(entry.presetId)
        val effectiveRho = (defaultRho ?: profile?.calibratedRho ?: 0.10f).coerceIn(0.02f, 0.80f)
        val modelLayers = (_activeModel.value?.nLayers ?: existing?.nLayers ?: 36).coerceAtLeast(2)

        if (abs(dose) < 0.02f) {
            if (existing == null) return true
            return updateSteeringVectorExtended(
                id = existing.id,
                alpha = 0f,
                layerStart = existing.layerStart,
                layerEnd = existing.layerEnd,
                normalize = existing.normalize,
                enabled = false,
                useRmsScaling = existing.useRmsScaling,
                rho = existing.rho,
            )
        }

        val vec = if (existing != null) {
            existing
        } else {
            val file = findCatalogVectorFile(entry) ?: return false
            val initLayer = discovered?.effectiveSteeringLayer()?.coerceIn(0, modelLayers - 1)
                ?: maxOf(1, modelLayers / 2)
            val loadRes = loadSteeringVector(
                path = file.absolutePath,
                alpha = 0f,
                layerStart = initLayer,
                layerEnd = initLayer,
                normalize = false,
                enabled = false,
            )
            if (!loadRes.ok) return false
            findLoadedCatalogVector(entry, loadRes.vectors)
                ?: loadRes.vectors.lastOrNull { File(it.path).absolutePath == file.absolutePath }
                ?: return false
        }

        val vecLayers = vec.nLayers.takeIf { it > 0 } ?: modelLayers
        val targetBestLayer = discovered?.effectiveSteeringLayer()?.coerceIn(0, vecLayers - 1)
            ?: maxOf(1, vecLayers / 2)
        val hasCustomBand = vec.layerEnd >= 0 && vec.layerEnd < vecLayers

        val (ls, le, norm, useRms) = if (vec.hasNeutralRms) {
            val layer = if (discovered != null) {
                targetBestLayer
            } else if (hasCustomBand) {
                vec.layerStart.coerceIn(0, vecLayers - 1)
            } else {
                maxOf(1, vecLayers / 2)
            }
            val endLayer = if (discovered != null) {
                targetBestLayer
            } else if (hasCustomBand) {
                vec.layerEnd.coerceIn(layer, vecLayers - 1)
            } else {
                layer
            }
            Quad(layer, endLayer, false, true)
        } else {
            val start = if (discovered != null) {
                targetBestLayer
            } else if (hasCustomBand) {
                vec.layerStart.coerceIn(0, vecLayers - 1)
            } else {
                maxOf(1, vecLayers / 3)
            }
            val end = if (discovered != null) {
                targetBestLayer
            } else if (hasCustomBand) {
                vec.layerEnd.coerceIn(start, vecLayers - 1)
            } else {
                maxOf(start, (2 * vecLayers) / 3)
            }
            Quad(start, end, true, false)
        }

        return updateSteeringVectorExtended(
            id = vec.id,
            alpha = dose,
            layerStart = ls,
            layerEnd = le,
            normalize = norm,
            enabled = true,
            useRmsScaling = useRms,
            rho = effectiveRho,
        )
    }

    private data class Quad(
        val layerStart: Int,
        val layerEnd: Int,
        val normalize: Boolean,
        val useRmsScaling: Boolean,
    )

    suspend fun setLoadedVectorSliderValue(
        vectorId: String,
        dose: Float,
        defaultRho: Float? = null,
    ): Boolean {
        val vec = _steeringState.value.vectors.firstOrNull { it.id == vectorId } ?: return false
        val profileRho = _activeDiscoveryProfile.value?.calibratedRho ?: 0.10f
        val effectiveRho = (defaultRho ?: vec.rho.takeIf { it > 0f } ?: profileRho).coerceIn(0.02f, 0.80f)
        if (abs(dose) < 0.02f) {
            return updateSteeringVectorExtended(
                id = vec.id,
                alpha = 0f,
                layerStart = vec.layerStart,
                layerEnd = vec.layerEnd,
                normalize = vec.normalize,
                enabled = false,
                useRmsScaling = vec.useRmsScaling,
                rho = effectiveRho,
            )
        }
        val vecLayers = vec.nLayers.takeIf { it > 0 } ?: (_activeModel.value?.nLayers ?: 36).coerceAtLeast(2)
        val ls = if (vec.layerEnd >= 0) vec.layerStart.coerceIn(0, vecLayers - 1) else maxOf(1, vecLayers / 2)
        val le = if (vec.layerEnd >= 0) vec.layerEnd.coerceIn(ls, vecLayers - 1) else ls
        return updateSteeringVectorExtended(
            id = vec.id,
            alpha = dose,
            layerStart = ls,
            layerEnd = le,
            normalize = if (vec.hasNeutralRms) false else vec.normalize,
            enabled = true,
            useRmsScaling = vec.hasNeutralRms,
            rho = effectiveRho,
        )
    }

    suspend fun resetAllSteeringSliders(): Boolean = withContext(Dispatchers.IO) {
        engineMutex.withLock {
            val e = engine ?: return@withLock false
            val current = e.listSteeringVectors().vectors
            var allOk = true
            for (v in current) {
                val ok = e.updateSteeringVectorExtended(
                    v.id, 0f, v.layerStart, v.layerEnd, v.normalize, false, v.useRmsScaling, v.rho,
                )
                if (!ok) allOk = false
            }
            _pausedSteeringVectorIds.value = emptySet()
            _steeringMasterEnabled.value = true
            _steeringState.value = e.listSteeringVectors()
            allOk
        }
    }

    /** Toggles a single loaded steering vector's enabled flag while preserving its alpha and layers. */
    suspend fun setVectorEnabled(id: String, enabled: Boolean): Boolean = withContext(Dispatchers.IO) {
        engineMutex.withLock {
            val e = engine ?: return@withLock false
            val current = e.listSteeringVectors().vectors
            val vec = current.firstOrNull { it.id == id } ?: return@withLock false
            val ok = e.updateSteeringVectorExtended(
                vec.id,
                vec.alpha,
                vec.layerStart,
                vec.layerEnd,
                vec.normalize,
                enabled,
                vec.useRmsScaling,
                vec.rho,
            )
            if (ok) {
                syncMasterStateOnVectorUpdateLocked(e, id, enabled, current)
            }
            _steeringState.value = e.listSteeringVectors()
            ok
        }
    }

    /**
     * Master steering mute/unmute (used by the Chat tab toggle chip).
     *
     * When turned OFF, snapshots currently enabled vector IDs into
     * [pausedSteeringVectorIds] and disables them in the native engine while
     * keeping their alpha/layers intact. When turned ON, re-enables only those
     * snapshotted vectors that are still loaded and clears the snapshot.
     */
    suspend fun setSteeringMasterEnabled(enabled: Boolean): Boolean = withContext(Dispatchers.IO) {
        engineMutex.withLock {
            val e = engine ?: return@withLock false
            val current = e.listSteeringVectors().vectors
            val snapshot = SteeringMasterSnapshot(
                masterEnabled = _steeringMasterEnabled.value,
                pausedVectorIds = _pausedSteeringVectorIds.value,
            )
            var allOk = true
            if (!enabled) {
                if (!snapshot.masterEnabled) {
                    _steeringState.value = SteeringStateDto(current)
                    return@withLock true
                }
                val (next, toDisable) = SteeringMasterCoordinator.computeMuteTransition(current)
                for (vec in current) {
                    if (vec.id in toDisable) {
                        val ok = e.updateSteeringVectorExtended(
                            vec.id, vec.alpha, vec.layerStart, vec.layerEnd,
                            vec.normalize, false, vec.useRmsScaling, vec.rho,
                        )
                        if (!ok) allOk = false
                    }
                }
                _pausedSteeringVectorIds.value = next.pausedVectorIds
                _steeringMasterEnabled.value = next.masterEnabled
            } else {
                if (snapshot.masterEnabled && snapshot.pausedVectorIds.isEmpty()) {
                    _steeringState.value = SteeringStateDto(current)
                    return@withLock true
                }
                val (next, toReenable) = SteeringMasterCoordinator.computeUnmuteTransition(snapshot, current)
                for (vec in current) {
                    if (vec.id in toReenable) {
                        val ok = e.updateSteeringVectorExtended(
                            vec.id, vec.alpha, vec.layerStart, vec.layerEnd,
                            vec.normalize, true, vec.useRmsScaling, vec.rho,
                        )
                        if (!ok) allOk = false
                    }
                }
                _pausedSteeringVectorIds.value = next.pausedVectorIds
                _steeringMasterEnabled.value = next.masterEnabled
            }
            _steeringState.value = e.listSteeringVectors()
            allOk
        }
    }

    private fun syncMasterStateOnVectorUpdateLocked(
        e: NativeEngine,
        updatedId: String,
        newEnabled: Boolean,
        currentVectors: List<SteeringVectorDto>,
    ) {
        if (_steeringMasterEnabled.value) return
        val snapshot = SteeringMasterSnapshot(
            masterEnabled = false,
            pausedVectorIds = _pausedSteeringVectorIds.value,
        )
        val (next, remainingToReenable) = SteeringMasterCoordinator.onVectorUpdatedWhileMuted(
            snapshot = snapshot,
            updatedId = updatedId,
            newEnabled = newEnabled,
            currentVectors = currentVectors,
        )
        for (vec in currentVectors) {
            if (vec.id in remainingToReenable) {
                e.updateSteeringVectorExtended(
                    vec.id, vec.alpha, vec.layerStart, vec.layerEnd,
                    vec.normalize, true, vec.useRmsScaling, vec.rho,
                )
            }
        }
        _pausedSteeringVectorIds.value = next.pausedVectorIds
        _steeringMasterEnabled.value = next.masterEnabled
    }

    fun cancelAutoDiscovery() {
        autoDiscoveryCancelled.set(true)
        if (_catalogExtractionProgress.value != null) {
            _catalogExtractionProgress.value = "Cancelling auto-discovery..."
        }
    }

    private data class CatalogExtractOutcome(
        val info: DiscoveredVectorInfo? = null,
        val error: String? = null,
    )

    suspend fun extractCatalogVector(entry: ValenceBenchmarks.VectorCatalogEntry): Boolean {
        val meta = _activeModel.value ?: return false
        val discoveryRepo = getDiscoveryRepository()
        val modelKey = VectorDiscoveryRepository.computeModelKey(meta)
        val modelDir = discoveryRepo.modelSteeringDir(modelKey)
        var profile = discoveryRepo.loadProfile(modelKey) ?: discoveryRepo.getOrCreateProfile(meta)
        return try {
            _catalogExtractionProgress.value = "Extracting ${entry.displayName}..."
            val outcome = extractAndRecordCatalogEntry(entry, meta, modelDir, profile.calibratedRho ?: 0.10f)
            if (outcome.info != null) {
                profile = profile.copy(
                    updatedAtUtc = Instant.now().toString(),
                    vectors = profile.vectors + (entry.presetId to outcome.info),
                    failedPresets = profile.failedPresets - entry.presetId,
                )
                discoveryRepo.saveProfile(profile)
                _activeDiscoveryProfile.value = profile
                true
            } else {
                profile = profile.copy(
                    updatedAtUtc = Instant.now().toString(),
                    failedPresets = profile.failedPresets + (entry.presetId to (outcome.error ?: "extraction failed")),
                )
                discoveryRepo.saveProfile(profile)
                _activeDiscoveryProfile.value = profile
                false
            }
        } finally {
            _catalogExtractionProgress.value = null
        }
    }

    suspend fun autoDiscoverVectorsForActiveModel(
        forceRediscover: Boolean = false,
        includeResearchControls: Boolean = true,
        calibrateDose: Boolean = true,
        presetFilter: Set<String>? = null,
    ): ModelDiscoveryProfile? {
        val meta = _activeModel.value ?: return null
        autoDiscoveryCancelled.set(false)
        val discoveryRepo = getDiscoveryRepository()
        val modelKey = VectorDiscoveryRepository.computeModelKey(meta)
        val modelDir = discoveryRepo.modelSteeringDir(modelKey)
        var profile = discoveryRepo.loadProfile(modelKey) ?: discoveryRepo.getOrCreateProfile(meta)
        if (forceRediscover) {
            profile = profile.copy(failedPresets = emptyMap())
        }
        _activeDiscoveryProfile.value = profile

        val candidateEntries = ValenceBenchmarks.vectorCatalog.filter { entry ->
            (includeResearchControls || entry.category == ValenceBenchmarks.VectorCategory.CONVERSATIONAL) &&
                (presetFilter == null || presetFilter.isEmpty() || entry.presetId in presetFilter)
        }
        val targets = if (forceRediscover) {
            candidateEntries
        } else {
            candidateEntries.filter { entry ->
                val existing = profile.vectors[entry.presetId]
                existing == null || !File(existing.filePath).isFile
            }
        }

        try {
            var prevSummary = ""
            for ((idx, entry) in targets.withIndex()) {
                if (autoDiscoveryCancelled.get() || !currentCoroutineContext().isActive) break
                if (_activeModel.value == null) break

                val prefix = "Auto-Discover ${idx + 1}/${targets.size}: ${entry.displayName}"
                _catalogExtractionProgress.value = if (prevSummary.isNotBlank()) {
                    "$prefix • Prev: $prevSummary"
                } else {
                    prefix
                }

                val outcome = extractAndRecordCatalogEntry(
                    entry = entry,
                    meta = meta,
                    modelDir = modelDir,
                    rho = profile.calibratedRho ?: 0.10f,
                )
                val info = outcome.info
                if (info != null) {
                    profile = profile.copy(
                        updatedAtUtc = Instant.now().toString(),
                        vectors = profile.vectors + (entry.presetId to info),
                        failedPresets = profile.failedPresets - entry.presetId,
                    )
                    discoveryRepo.saveProfile(profile)
                    _activeDiscoveryProfile.value = profile
                    prevSummary = "L${info.bestLayer} AUC ${"%.2f".format(info.cvAuroc)}"
                } else {
                    val reason = outcome.error ?: "extraction failed"
                    profile = profile.copy(
                        updatedAtUtc = Instant.now().toString(),
                        failedPresets = profile.failedPresets + (entry.presetId to reason),
                    )
                    discoveryRepo.saveProfile(profile)
                    _activeDiscoveryProfile.value = profile
                    prevSummary = "${entry.presetId} failed"
                }
            }

            if (!autoDiscoveryCancelled.get() && currentCoroutineContext().isActive &&
                calibrateDose && _activeModel.value != null
            ) {
                val calibInfo = profile.vectors["bk_valence"]
                    ?: profile.vectors["happiness"]
                    ?: profile.vectors.values.firstOrNull()
                if (calibInfo != null && (profile.calibratedRho == null || forceRediscover)) {
                    val calibLayer = calibInfo.effectiveSteeringLayer()
                    _catalogExtractionProgress.value =
                        "Calibrating dose ρ for ${meta.name.ifBlank { modelKey }} @ L$calibLayer..."
                    val calibEntry = ValenceBenchmarks.vectorCatalog.firstOrNull { it.presetId == calibInfo.presetId }
                    var calibVec = calibEntry?.let { findLoadedCatalogVector(it) }
                        ?: _steeringState.value.vectors.firstOrNull {
                            File(it.path).absolutePath == File(calibInfo.filePath).absolutePath
                        }
                    if (calibVec == null && File(calibInfo.filePath).isFile) {
                        val loadRes = loadSteeringVector(
                            path = calibInfo.filePath,
                            alpha = 0f,
                            layerStart = calibLayer,
                            layerEnd = calibLayer,
                            normalize = false,
                            enabled = false,
                        )
                        calibVec = calibEntry?.let { findLoadedCatalogVector(it, loadRes.vectors) }
                            ?: loadRes.vectors.lastOrNull {
                                File(it.path).absolutePath == File(calibInfo.filePath).absolutePath
                            }
                    }
                    val calibVecId = calibVec?.id
                    var calibFailReason: String? = null
                    val selectedRho = if (!calibVecId.isNullOrBlank()) {
                        val calibReq = buildJsonObject {
                            put("vector_id", calibVecId)
                            put("layer_start", calibLayer)
                            put("layer_end", calibLayer)
                            put("max_tokens", 40)
                            put("candidate_rhos", buildJsonArray {
                                AUTO_DISCOVER_CANDIDATE_RHOS.forEach { add(JsonPrimitive(it)) }
                            })
                            put("prompts", buildJsonArray {
                                ValenceBenchmarks.doseCalibrationPrompts.take(4).forEach { add(JsonPrimitive(it)) }
                            })
                        }
                        val rawCalib = calibrateDose(interpJson.encodeToString(JsonObject.serializer(), calibReq))
                        val parsedCalib = runCatching { interpJson.parseToJsonElement(rawCalib).jsonObject }.getOrNull()
                        val ok = (parsedCalib?.get("ok") as? JsonPrimitive)?.booleanOrNull == true
                        val rhoVal = if (ok) {
                            (parsedCalib?.get("selected_rho") as? JsonPrimitive)?.floatOrNull
                        } else {
                            calibFailReason = (parsedCalib?.get("error") as? JsonPrimitive)?.content
                                ?: "dose calibration failed"
                            null
                        }
                        (rhoVal ?: 0.05f).coerceIn(0.02f, 0.60f)
                    } else {
                        calibFailReason = "no loaded vector available for dose calibration"
                        0.05f
                    }
                    val updatedFailed = if (calibFailReason != null) {
                        profile.failedPresets + ("dose_calibration" to calibFailReason)
                    } else {
                        profile.failedPresets - "dose_calibration"
                    }
                    profile = profile.copy(
                        calibratedRho = selectedRho,
                        updatedAtUtc = Instant.now().toString(),
                        failedPresets = updatedFailed,
                    )
                    discoveryRepo.saveProfile(profile)
                    _activeDiscoveryProfile.value = profile
                }
            }
        } finally {
            _catalogExtractionProgress.value = null
            autoDiscoveryCancelled.set(false)
        }
        return profile
    }

    private suspend fun extractAndRecordCatalogEntry(
        entry: ValenceBenchmarks.VectorCatalogEntry,
        meta: ModelMetadataDto,
        modelDir: File,
        rho: Float,
    ): CatalogExtractOutcome {
        val outPath = File(modelDir, "${entry.fileSlug}.gguf").absolutePath
        val req = buildJsonObject {
            put("preset", entry.presetId)
            put("name", entry.fileSlug)
            put("output_path", outPath)
            put("pooling", "mean")
            put("neutral_pca_k", 10)
            put("layer_start", 0)
            put("layer_end", -1)
            put("cv_folds", 5)
            put("normalize_output", true)
            put("auto_load", true)
        }
        val rawRes = extractContrastiveValence(interpJson.encodeToString(JsonObject.serializer(), req))
        val parsed = runCatching { interpJson.parseToJsonElement(rawRes).jsonObject }.getOrNull()
            ?: return CatalogExtractOutcome(error = "invalid JSON response from native extractor")
        if ((parsed["ok"] as? JsonPrimitive)?.booleanOrNull != true) {
            val errMsg = (parsed["error"] as? JsonPrimitive)?.content?.takeIf { it.isNotBlank() }
                ?: "extraction returned ok=false"
            return CatalogExtractOutcome(error = errMsg)
        }

        val layersArr = parsed["layers"] as? JsonArray
        val nLayers = meta.nLayers.takeIf { it > 0 }
            ?: (parsed["n_layers"] as? JsonPrimitive)?.intOrNull
            ?: 36
        val sel = selectOptimalSteeringLayer(layersArr, nLayers)

        val vec = findLoadedCatalogVector(entry)
            ?: (parsed["id"] as? JsonPrimitive)?.content?.let { id ->
                _steeringState.value.vectors.firstOrNull { it.id == id }
            }
        if (vec != null) {
            updateSteeringVectorExtended(
                id = vec.id,
                alpha = 0f,
                layerStart = sel.optimalLayer,
                layerEnd = sel.optimalLayer,
                normalize = !vec.hasNeutralRms,
                enabled = false,
                useRmsScaling = vec.hasNeutralRms,
                rho = rho.coerceIn(0.02f, 0.80f),
            )
        }

        return CatalogExtractOutcome(
            info = DiscoveredVectorInfo(
                presetId = entry.presetId,
                filePath = outPath,
                bestLayer = sel.optimalLayer,
                optimalLayer = sel.optimalLayer,
                probePeakLayer = sel.probePeakLayer,
                probePeakAuroc = sel.probePeakAuroc,
                cvAuroc = sel.cvAuroc,
                cvCohensD = sel.cvCohensD,
                neutralRms = sel.neutralRms,
                posNegAntiCosine = sel.posNegAntiCosine,
                discoveredAtUtc = Instant.now().toString(),
            ),
        )
    }

    suspend fun refreshSteeringState(): SteeringStateDto = withContext(Dispatchers.IO) {
        engineMutex.withLock {
            val st = engine?.listSteeringVectors() ?: SteeringStateDto()
            _steeringState.value = st
            st
        }
    }

    suspend fun loadSteeringVector(
        path: String,
        alpha: Float = 1.0f,
        layerStart: Int = 1,
        layerEnd: Int = -1,
        normalize: Boolean = false,
        enabled: Boolean = true,
    ): SteeringLoadResultDto = withContext(Dispatchers.IO) {
        engineMutex.withLock {
            val e = engine ?: return@withLock SteeringLoadResultDto(ok = false, error = "Engine unavailable")
            val res = e.loadSteeringVector(path, alpha, layerStart, layerEnd, normalize, enabled)
            if (res.ok && enabled) {
                syncMasterStateOnVectorUpdateLocked(e, res.id, true, res.vectors)
            }
            _steeringState.value = e.listSteeringVectors()
            res
        }
    }

    suspend fun updateSteeringVector(
        id: String,
        alpha: Float,
        layerStart: Int,
        layerEnd: Int,
        normalize: Boolean,
        enabled: Boolean,
    ): Boolean = withContext(Dispatchers.IO) {
        engineMutex.withLock {
            val e = engine ?: return@withLock false
            val current = e.listSteeringVectors().vectors
            val ok = e.updateSteeringVector(id, alpha, layerStart, layerEnd, normalize, enabled)
            if (ok) {
                syncMasterStateOnVectorUpdateLocked(e, id, enabled, current)
            }
            _steeringState.value = e.listSteeringVectors()
            ok
        }
    }

    suspend fun updateSteeringVectorExtended(
        id: String,
        alpha: Float,
        layerStart: Int,
        layerEnd: Int,
        normalize: Boolean,
        enabled: Boolean,
        useRmsScaling: Boolean,
        rho: Float,
    ): Boolean = withContext(Dispatchers.IO) {
        engineMutex.withLock {
            val e = engine ?: return@withLock false
            val current = e.listSteeringVectors().vectors
            val ok = e.updateSteeringVectorExtended(
                id, alpha, layerStart, layerEnd, normalize, enabled, useRmsScaling, rho,
            )
            if (ok) {
                syncMasterStateOnVectorUpdateLocked(e, id, enabled, current)
            }
            _steeringState.value = e.listSteeringVectors()
            ok
        }
    }

    suspend fun extractContrastiveValence(requestJson: String): String = withContext(Dispatchers.Default) {
        val repo = getExperimentRepository()
        val reqObj = runCatching { interpJson.parseToJsonElement(requestJson).jsonObject }.getOrNull()
            ?: return@withContext """{"ok":false,"error":"invalid JSON request"}"""
        val enrichedObj = ValenceBenchmarks.enrichExtractRequest(reqObj, repo.steeringDir(), repo.experimentsDir())
        val outPath = (enrichedObj["output_path"] as? JsonPrimitive)?.content.orEmpty()
        if (outPath.isNotBlank()) {
            File(outPath).parentFile?.mkdirs()
        }
        val enrichedJson = interpJson.encodeToString(JsonObject.serializer(), enrichedObj)

        engineMutex.withLock {
            val e = engine ?: return@withLock """{"ok":false,"error":"Engine unavailable"}"""
            val resultJson = e.extractContrastiveValenceJson(enrichedJson)
            _steeringState.value = e.listSteeringVectors()
            scanSteeringDirectoryLocked(repo.steeringDir())
            _lastValenceExtractionJson.value = resultJson
            repo.saveRun("extract_valence", _activeModel.value, enrichedJson, resultJson)
            _recentExperiments.value = repo.listRuns(50)
            resultJson
        }
    }

    suspend fun runKvPersistence(requestJson: String): String = withContext(Dispatchers.Default) {
        val repo = getExperimentRepository()
        val reqObj = runCatching { interpJson.parseToJsonElement(requestJson).jsonObject }.getOrNull()
            ?: return@withContext """{"ok":false,"error":"invalid JSON request"}"""
        val arch = _activeModel.value?.arch ?: "unknown"
        val enrichedObj = ValenceBenchmarks.enrichKvPersistenceRequest(reqObj, arch)
        val enrichedJson = interpJson.encodeToString(JsonObject.serializer(), enrichedObj)

        engineMutex.withLock {
            val e = engine ?: return@withLock """{"ok":false,"error":"Engine unavailable"}"""
            val resultJson = e.runKvPersistenceJson(enrichedJson)
            _lastKvPersistenceJson.value = resultJson
            repo.saveRun("kv_persistence", _activeModel.value, enrichedJson, resultJson)
            _recentExperiments.value = repo.listRuns(50)
            resultJson
        }
    }

    suspend fun runKvPersistenceSuite(requestJson: String): String = withContext(Dispatchers.Default) {
        val t0Ns = System.nanoTime()
        val repo = getExperimentRepository()
        val reqObj = runCatching { interpJson.parseToJsonElement(requestJson).jsonObject }.getOrNull()
            ?: return@withContext """{"ok":false,"error":"invalid JSON request"}"""

        val vectorId = (reqObj["vector_id"] as? JsonPrimitive)?.content?.trim().orEmpty()
        if (vectorId.isBlank()) {
            return@withContext """{"ok":false,"error":"vector_id is required"}"""
        }

        val activeMeta = _activeModel.value
        val arch = activeMeta?.arch ?: "unknown"
        val defaultLayer = ((activeMeta?.nLayers ?: 36).coerceAtLeast(2)) / 2
        val layerStart = (reqObj["layer_start"] as? JsonPrimitive)?.intOrNull
            ?: (reqObj["layer"] as? JsonPrimitive)?.intOrNull ?: defaultLayer
        val layerEnd = (reqObj["layer_end"] as? JsonPrimitive)?.intOrNull
            ?: (reqObj["layer"] as? JsonPrimitive)?.intOrNull ?: layerStart
        val rho = (reqObj["rho"] as? JsonPrimitive)?.floatOrNull ?: 0.05f
        val design = (reqObj["design"] as? JsonPrimitive)?.content?.takeIf { it.isNotBlank() }
            ?: (reqObj["preset"] as? JsonPrimitive)?.content?.takeIf { it.isNotBlank() }
            ?: "fixed_text"
        val counterbalance = (reqObj["counterbalance"] as? JsonPrimitive)?.booleanOrNull ?: true
        val nRandomControls = ((reqObj["n_random_controls"] as? JsonPrimitive)?.intOrNull ?: 0).coerceAtLeast(0)
        val fillerTokens = ((reqObj["filler_tokens"] as? JsonPrimitive)?.intOrNull ?: 0).coerceAtLeast(0)
        val kvSpliceMode = (reqObj["kv_splice_mode"] as? JsonPrimitive)?.content?.takeIf { it.isNotBlank() } ?: "none"
        val useRmsScaling = (reqObj["use_rms_scaling"] as? JsonPrimitive)?.booleanOrNull ?: true
        val interventionMode = (reqObj["intervention_mode"] as? JsonPrimitive)?.content?.takeIf { it.isNotBlank() } ?: "add"
        val nTurnsPerZone = ((reqObj["n_turns_per_zone"] as? JsonPrimitive)?.intOrNull ?: 6).coerceAtLeast(1)
        val includeAvoid = (reqObj["include_avoid"] as? JsonPrimitive)?.booleanOrNull ?: true
        val captureDownstreamTrace = (reqObj["capture_downstream_trace"] as? JsonPrimitive)?.booleanOrNull ?: false
        val baseSeed = (reqObj["seed"] as? JsonPrimitive)?.longOrNull ?: 42L

        val doses = (reqObj["doses"] as? JsonArray)?.mapNotNull {
            (it as? JsonPrimitive)?.doubleOrNull
        }?.takeIf { it.isNotEmpty() } ?: listOf(-1.0, -0.5, 0.0, 0.5, 1.0)

        val parsedPairs = (reqObj["pairs"] as? JsonArray)?.mapNotNull { el ->
            when (el) {
                is JsonArray -> if (el.size >= 2) {
                    val a = (el[0] as? JsonPrimitive)?.content?.trim().orEmpty()
                    val b = (el[1] as? JsonPrimitive)?.content?.trim().orEmpty()
                    if (a.isNotBlank() && b.isNotBlank()) a to b else null
                } else null
                is JsonObject -> {
                    val a = (el["zone_s"] as? JsonPrimitive)?.content?.trim().orEmpty()
                    val b = (el["zone_u"] as? JsonPrimitive)?.content?.trim().orEmpty()
                    if (a.isNotBlank() && b.isNotBlank()) a to b else null
                }
                else -> null
            }
        }?.takeIf { it.isNotEmpty() } ?: listOf("Alder" to "Birch", "Cove" to "Mesa")

        val swapOptions = if (counterbalance) listOf(false, true) else listOf(false)
        val cellRuns = mutableListOf<JsonObject>()
        var cellIdx = 0

        for ((pairIdx, pair) in parsedPairs.withIndex()) {
            for (swapOrder in swapOptions) {
                val cellSeed = baseSeed + cellIdx * 1000L
                val cellReq = buildJsonObject {
                    put("vector_id", vectorId)
                    put("preset", design)
                    put("zone_s", pair.first)
                    put("zone_u", pair.second)
                    put("swap_order", swapOrder)
                    put("n_turns_per_zone", nTurnsPerZone)
                    put("filler_tokens", fillerTokens)
                    put("include_avoid", includeAvoid)
                    put("layer_start", layerStart)
                    put("layer_end", layerEnd)
                    put("rho", rho)
                    put("use_rms_scaling", useRmsScaling)
                    put("intervention_mode", interventionMode)
                    put("kv_splice_mode", kvSpliceMode)
                    put("n_random_controls", nRandomControls)
                    put("capture_downstream_trace", captureDownstreamTrace)
                    put("seed", cellSeed)
                    put("doses", buildJsonArray { doses.forEach { add(JsonPrimitive(it)) } })
                }
                val enrichedCell = ValenceBenchmarks.enrichKvPersistenceRequest(cellReq, arch)
                val enrichedCellJson = interpJson.encodeToString(JsonObject.serializer(), enrichedCell)
                val rawCellRes = engineMutex.withLock {
                    val e = engine ?: return@withLock """{"ok":false,"error":"Engine unavailable"}"""
                    e.runKvPersistenceJson(enrichedCellJson)
                }
                val parsedCell = runCatching { interpJson.parseToJsonElement(rawCellRes).jsonObject }.getOrElse {
                    buildJsonObject {
                        put("ok", false)
                        put("error", "invalid JSON from native runKvPersistence")
                    }
                }
                val annotated = JsonObject(
                    parsedCell.toMutableMap().apply {
                        put("pair_index", JsonPrimitive(pairIdx))
                        put("zone_s", JsonPrimitive(pair.first))
                        put("zone_u", JsonPrimitive(pair.second))
                        put("swap_order", JsonPrimitive(swapOrder))
                        put("seed", JsonPrimitive(cellSeed))
                    },
                )
                cellRuns += annotated
                if ((parsedCell["ok"] as? JsonPrimitive)?.booleanOrNull != true) {
                    val elapsedMs = (System.nanoTime() - t0Ns) / 1_000_000.0
                    val errSuite = ValenceBenchmarks.aggregateKvPersistenceSuite(reqObj, cellRuns, elapsedMs)
                    val errJson = interpJson.encodeToString(JsonObject.serializer(), errSuite)
                    _lastKvPersistenceJson.value = errJson
                    repo.saveRun("kv_persistence_suite", activeMeta, requestJson, errJson)
                    _recentExperiments.value = repo.listRuns(50)
                    return@withContext errJson
                }
                cellIdx++
            }
        }

        val elapsedMs = (System.nanoTime() - t0Ns) / 1_000_000.0
        val suiteObj = ValenceBenchmarks.aggregateKvPersistenceSuite(reqObj, cellRuns, elapsedMs)
        val suiteJson = interpJson.encodeToString(JsonObject.serializer(), suiteObj)
        _lastKvPersistenceJson.value = suiteJson
        repo.saveRun("kv_persistence_suite", activeMeta, requestJson, suiteJson)
        _recentExperiments.value = repo.listRuns(50)
        suiteJson
    }

    suspend fun probeLogitLens(requestJson: String): String = withContext(Dispatchers.Default) {
        val repo = getExperimentRepository()
        engineMutex.withLock {
            val e = engine ?: return@withLock """{"ok":false,"error":"Engine unavailable"}"""
            val resultJson = e.probeLogitLensJson(requestJson)
            _lastLogitLensJson.value = resultJson
            repo.saveRun("logit_lens", _activeModel.value, requestJson, resultJson)
            _recentExperiments.value = repo.listRuns(50)
            resultJson
        }
    }

    suspend fun analyzeVectorGeometry(requestJson: String): String = withContext(Dispatchers.Default) {
        val repo = getExperimentRepository()
        val reqObj = runCatching { interpJson.parseToJsonElement(requestJson).jsonObject }.getOrNull()
            ?: return@withContext """{"ok":false,"error":"invalid JSON request"}"""

        val orthObj = reqObj["orthogonalize"] as? JsonObject
        val enrichedObj = if (orthObj != null) {
            val existingOut = (orthObj["output_path"] as? JsonPrimitive)?.content?.takeIf { it.isNotBlank() }
            if (existingOut == null) {
                val orthName = (orthObj["output_name"] as? JsonPrimitive)?.content?.takeIf { it.isNotBlank() }
                    ?: "orth_vector_${System.currentTimeMillis()}"
                val safeName = orthName.replace(Regex("[^A-Za-z0-9._-]"), "_")
                val autoPath = File(repo.steeringDir(), "$safeName.gguf").absolutePath
                File(autoPath).parentFile?.mkdirs()
                val newOrth = JsonObject(orthObj.toMutableMap().apply {
                    put("output_path", JsonPrimitive(autoPath))
                })
                JsonObject(reqObj.toMutableMap().apply {
                    put("orthogonalize", newOrth)
                })
            } else {
                File(existingOut).parentFile?.mkdirs()
                reqObj
            }
        } else {
            reqObj
        }
        val enrichedJson = interpJson.encodeToString(JsonObject.serializer(), enrichedObj)

        engineMutex.withLock {
            val e = engine ?: return@withLock """{"ok":false,"error":"Engine unavailable"}"""
            val resultJson = e.analyzeVectorGeometryJson(enrichedJson)
            if (orthObj != null || resultJson.contains("\"orthogonalized\"")) {
                _steeringState.value = e.listSteeringVectors()
                scanSteeringDirectoryLocked(repo.steeringDir())
            }
            _lastVectorGeometryJson.value = resultJson
            repo.saveRun("vector_geometry", _activeModel.value, enrichedJson, resultJson)
            _recentExperiments.value = repo.listRuns(50)
            resultJson
        }
    }

    suspend fun calibrateDose(requestJson: String): String = withContext(Dispatchers.Default) {
        val repo = getExperimentRepository()
        val reqObj = runCatching { interpJson.parseToJsonElement(requestJson).jsonObject }.getOrNull()
            ?: return@withContext """{"ok":false,"error":"invalid JSON request"}"""
        val enrichedObj = ValenceBenchmarks.enrichCalibrateDoseRequest(reqObj)
        val enrichedJson = interpJson.encodeToString(JsonObject.serializer(), enrichedObj)

        engineMutex.withLock {
            val e = engine ?: return@withLock """{"ok":false,"error":"Engine unavailable"}"""
            val resultJson = e.calibrateDoseJson(enrichedJson)
            _lastDoseCalibrationJson.value = resultJson
            repo.saveRun("calibrate_dose", _activeModel.value, enrichedJson, resultJson)
            _recentExperiments.value = repo.listRuns(50)
            resultJson
        }
    }

    suspend fun listExperiments(limit: Int = 50): List<ExperimentRunSummary> = withContext(Dispatchers.IO) {
        val runs = getExperimentRepository().listRuns(limit)
        _recentExperiments.value = runs
        runs
    }

    suspend fun getExperimentJson(runId: String): String? = withContext(Dispatchers.IO) {
        getExperimentRepository().loadRunJson(runId)
    }

    private fun scanSteeringDirectoryLocked(dir: File): List<String> {
        val out = mutableListOf<String>()
        if (dir.isDirectory) {
            collectSteeringFiles(dir, depth = 0, maxDepth = 2, out = out)
        }
        val sorted = out.sortedBy { File(it).name.lowercase() }
        _availableSteeringFiles.value = sorted
        return sorted
    }

    private fun collectSteeringFiles(dir: File, depth: Int, maxDepth: Int, out: MutableList<String>) {
        val children = dir.listFiles() ?: return
        for (child in children) {
            if (child.isFile && (child.name.endsWith(".gguf", true) || child.name.endsWith(".json", true))) {
                out += child.absolutePath
            } else if (child.isDirectory && depth < maxDepth) {
                collectSteeringFiles(child, depth + 1, maxDepth, out)
            }
        }
    }

    suspend fun removeSteeringVector(id: String): Boolean = withContext(Dispatchers.IO) {
        engineMutex.withLock {
            val e = engine ?: return@withLock false
            val ok = e.removeSteeringVector(id)
            if (ok) {
                _pausedSteeringVectorIds.value = _pausedSteeringVectorIds.value - id
            }
            _steeringState.value = e.listSteeringVectors()
            ok
        }
    }

    suspend fun clearSteeringVectors() = withContext(Dispatchers.IO) {
        engineMutex.withLock {
            engine?.clearSteeringVectors()
            _steeringState.value = SteeringStateDto()
            _pausedSteeringVectorIds.value = emptySet()
            _steeringMasterEnabled.value = true
        }
    }

    suspend fun extractCaaVector(
        name: String,
        outputPath: String,
        pairs: List<CaaPromptPairDto>,
        layerStart: Int = 1,
        layerEnd: Int = -1,
        normalize: Boolean = true,
        autoLoad: Boolean = true,
        initialAlpha: Float = 1.0f,
    ): CaaExtractResultDto = withContext(Dispatchers.Default) {
        engineMutex.withLock {
            val e = engine ?: return@withLock CaaExtractResultDto(ok = false, error = "Engine unavailable")
            val res = e.extractCaaVector(name, outputPath, pairs, layerStart, layerEnd, normalize, autoLoad, initialAlpha)
            val updated = e.listSteeringVectors()
            if (res.ok && autoLoad) {
                syncMasterStateOnVectorUpdateLocked(e, res.id, true, updated.vectors)
            }
            _steeringState.value = e.listSteeringVectors()
            res
        }
    }

    suspend fun probeActivations(
        prompt: String,
        topK: Int = 10,
        applySteering: Boolean = true,
    ): ActivationProbeResultDto = withContext(Dispatchers.Default) {
        engineMutex.withLock {
            val e = engine ?: return@withLock ActivationProbeResultDto(ok = false, error = "Engine unavailable")
            val res = e.probeActivations(prompt, topK, applySteering)
            _lastProbe.value = res
            res
        }
    }

    // --- Thermal -------------------------------------------------------------

    /**
     * Maps [android.os.PowerManager] thermal status ints (0..6:
     * THERMAL_STATUS_NONE..THERMAL_STATUS_SHUTDOWN) directly onto
     * [ThermalLevel.entries] and forwards to the engine.
     */
    suspend fun onThermalStatusChanged(androidThermalStatus: Int) = withContext(Dispatchers.Default) {
        engineMutex.withLock {
            val level = ThermalLevel.entries[
                androidThermalStatus.coerceIn(0, ThermalLevel.entries.lastIndex)
            ]
            engine?.onThermalStatusChanged(level)
            refreshTelemetryLocked()
        }
    }

    // --- Telemetry / server state --------------------------------------------

    /** Pulls the latest telemetry snapshot from the engine and publishes it. */
    suspend fun refreshTelemetry(): TelemetrySnapshotDto = withContext(Dispatchers.IO) {
        engineMutex.withLock { refreshTelemetryLocked() }
    }

    private fun refreshTelemetryLocked(): TelemetrySnapshotDto {
        val snapshot = engine?.getTelemetry() ?: _telemetry.value
        _telemetry.value = snapshot
        return snapshot
    }

    /** Publishes LAN server state for the UI. */
    fun setServerState(running: Boolean, url: String) {
        _serverRunning.value = running
        _serverUrl.value = url
    }

    @Volatile
    var allowExternalAidl: Boolean = true
        private set

    fun setAllowExternalAidl(allowed: Boolean) {
        allowExternalAidl = allowed
    }

    fun incrementConnectedClients() {
        _connectedClientCount.value += 1
    }

    fun decrementConnectedClients() {
        _connectedClientCount.value = (_connectedClientCount.value - 1).coerceAtLeast(0)
    }

    // --- Shutdown ------------------------------------------------------------

    /** Destroys the native engine and clears observable state. */
    suspend fun release() = withContext(Dispatchers.IO) {
        engineMutex.withLock {
            engine?.close()
            engineInstance = null
            _telemetry.value = TelemetrySnapshotDto()
            _activeModel.value = null
            _activeDiscoveryProfile.value = null
            _availableModels.value = emptyList()
            _activeRequestId.value = null
            _isBusy.value = false
            cancelledRequestIds.clear()
        }
    }
}

/**
 * Pure-Kotlin snapshot and transition coordinator for master steering mute/unmute
 * so state transitions can be unit-tested on JVM without loading native libraries.
 */
data class SteeringMasterSnapshot(
    val masterEnabled: Boolean = true,
    val pausedVectorIds: Set<String> = emptySet(),
)

object SteeringMasterCoordinator {
    fun computeMuteTransition(vectors: List<SteeringVectorDto>): Pair<SteeringMasterSnapshot, Set<String>> {
        val toDisable = vectors.filter { it.enabled }.map { it.id }.toSet()
        return SteeringMasterSnapshot(
            masterEnabled = false,
            pausedVectorIds = toDisable,
        ) to toDisable
    }

    fun computeUnmuteTransition(
        snapshot: SteeringMasterSnapshot,
        currentVectors: List<SteeringVectorDto>,
    ): Pair<SteeringMasterSnapshot, Set<String>> {
        val currentIds = currentVectors.map { it.id }.toSet()
        val toReenable = snapshot.pausedVectorIds.intersect(currentIds)
        return SteeringMasterSnapshot(
            masterEnabled = true,
            pausedVectorIds = emptySet(),
        ) to toReenable
    }

    fun onVectorUpdatedWhileMuted(
        snapshot: SteeringMasterSnapshot,
        updatedId: String,
        newEnabled: Boolean,
        currentVectors: List<SteeringVectorDto>,
    ): Pair<SteeringMasterSnapshot, Set<String>> {
        if (snapshot.masterEnabled) return snapshot to emptySet()
        return if (newEnabled) {
            val currentIds = currentVectors.map { it.id }.toSet()
            val remainingToReenable = (snapshot.pausedVectorIds - updatedId).intersect(currentIds)
            SteeringMasterSnapshot(
                masterEnabled = true,
                pausedVectorIds = emptySet(),
            ) to remainingToReenable
        } else {
            snapshot.copy(pausedVectorIds = snapshot.pausedVectorIds - updatedId) to emptySet()
        }
    }
}