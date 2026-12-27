package com.notedream.app.ui

import android.app.Application
import android.net.Uri
import android.provider.OpenableColumns
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.notedream.app.data.AppPreferences
import com.notedream.app.data.ConfigRepository
import com.notedream.app.data.ExperimentRunSummary
import com.notedream.app.data.ModelDiscoveryProfile
import com.notedream.app.interp.ValenceBenchmarks
import com.notedream.app.service.EngineController
import com.notedream.app.service.InferenceForegroundService
import com.notedream.engine.ActivationProbeResultDto
import com.notedream.engine.CaaExtractResultDto
import com.notedream.engine.CaaPromptPairDto
import com.notedream.engine.HardwareCapabilitiesDto
import com.notedream.engine.ModelMetadataDto
import com.notedream.engine.RooflineProfileDto
import com.notedream.engine.SidecarBackend
import com.notedream.engine.SidecarRole
import com.notedream.engine.SidecarStatusDto
import com.notedream.engine.SteeringStateDto
import com.notedream.engine.SteeringVectorDto
import com.notedream.engine.TelemetrySnapshotDto
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.put
import java.io.ByteArrayOutputStream
import java.io.File
import java.net.HttpURLConnection
import java.net.URLDecoder
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.SecureRandom
import java.util.Base64
import kotlin.math.PI
import kotlin.math.sin

/**
 * Shared ViewModel for the 6-tab console (Chat, Models, Steering, Sidecars, Config, Server).
 */
class MainViewModel(application: Application) : AndroidViewModel(application) {

    private val repo = ConfigRepository(application)

    val preferences: StateFlow<AppPreferences> = repo.preferencesFlow.stateIn(
        scope = viewModelScope,
        started = SharingStarted.WhileSubscribed(5_000L),
        initialValue = AppPreferences(),
    )

    val telemetry: StateFlow<TelemetrySnapshotDto> = EngineController.telemetry
    val hardware: StateFlow<HardwareCapabilitiesDto> = EngineController.hardwareCapabilities
    val roofline: StateFlow<RooflineProfileDto> = EngineController.rooflineProfile
    val models: StateFlow<List<ModelMetadataDto>> = EngineController.availableModels
    val activeModel: StateFlow<ModelMetadataDto?> = EngineController.activeModel
    val serverRunning: StateFlow<Boolean> = EngineController.serverRunning
    val serverUrl: StateFlow<String> = EngineController.serverUrl
    val connectedClients: StateFlow<Int> = EngineController.connectedClientCount
    val engineError: StateFlow<String?> = EngineController.lastError
    val isBusy: StateFlow<Boolean> = EngineController.isBusy
    val activeRequestId: StateFlow<String?> = EngineController.activeRequestId

    val sidecars: StateFlow<List<SidecarStatusDto>> = EngineController.sidecars
    val steeringState: StateFlow<SteeringStateDto> = EngineController.steeringState
    val steeringMasterEnabled: StateFlow<Boolean> = EngineController.steeringMasterEnabled
    val pausedSteeringVectorIds: StateFlow<Set<String>> = EngineController.pausedSteeringVectorIds
    val lastProbe: StateFlow<ActivationProbeResultDto?> = EngineController.lastProbe
    val availableSteeringFiles: StateFlow<List<String>> = EngineController.availableSteeringFiles
    val catalogExtractionProgress: StateFlow<String?> = EngineController.catalogExtractionProgress
    val activeDiscoveryProfile: StateFlow<ModelDiscoveryProfile?> = EngineController.activeDiscoveryProfile
    val recentExperiments: StateFlow<List<ExperimentRunSummary>> = EngineController.recentExperiments
    val lastValenceExtractionJson: StateFlow<String?> = EngineController.lastValenceExtractionJson
    val lastKvPersistenceJson: StateFlow<String?> = EngineController.lastKvPersistenceJson
    val lastLogitLensJson: StateFlow<String?> = EngineController.lastLogitLensJson
    val lastVectorGeometryJson: StateFlow<String?> = EngineController.lastVectorGeometryJson
    val lastDoseCalibrationJson: StateFlow<String?> = EngineController.lastDoseCalibrationJson

    private val uiJson = Json { ignoreUnknownKeys = true; isLenient = true }

    private val _availableSidecarModels = MutableStateFlow<List<String>>(emptyList())
    val availableSidecarModels: StateFlow<List<String>> = _availableSidecarModels.asStateFlow()

    private val _isSidecarBusy = MutableStateFlow(false)
    val isSidecarBusy: StateFlow<Boolean> = _isSidecarBusy.asStateFlow()

    private val _isSteeringBusy = MutableStateFlow(false)
    val isSteeringBusy: StateFlow<Boolean> = _isSteeringBusy.asStateFlow()

    private val _sidecarTestResult = MutableStateFlow<String?>(null)
    val sidecarTestResult: StateFlow<String?> = _sidecarTestResult.asStateFlow()

    private val _caaStatusMessage = MutableStateFlow<String?>(null)
    val caaStatusMessage: StateFlow<String?> = _caaStatusMessage.asStateFlow()

    private val _sidecarRamCeilingMb = MutableStateFlow(1024)
    val sidecarRamCeilingMb: StateFlow<Int> = _sidecarRamCeilingMb.asStateFlow()

    private val _isScanning = MutableStateFlow(false)
    val isScanning: StateFlow<Boolean> = _isScanning.asStateFlow()

    private val _isCalibrating = MutableStateFlow(false)
    val isCalibrating: StateFlow<Boolean> = _isCalibrating.asStateFlow()

    private val _isLoadingModel = MutableStateFlow(false)
    val isLoadingModel: StateFlow<Boolean> = _isLoadingModel.asStateFlow()

    private val _statusMessage = MutableStateFlow<String?>(null)
    val statusMessage: StateFlow<String?> = _statusMessage.asStateFlow()

    private val _negativeSteeringUnlocked = MutableStateFlow(false)
    val negativeSteeringUnlocked: StateFlow<Boolean> = _negativeSteeringUnlocked.asStateFlow()

    private val _chatState = MutableStateFlow(ChatUiState())
    val chatState: StateFlow<ChatUiState> = _chatState.asStateFlow()

    private var chatJob: Job? = null
    @Volatile
    private var activeChatConnection: HttpURLConnection? = null

    init {
        EngineController.initStorage(application)
        viewModelScope.launch {
            EngineController.probeHardware()
            EngineController.refreshRoofline()
            val prefs = repo.loadSnapshot()
            EngineController.setAllowExternalAidl(prefs.allowExternalAidl)
            EngineController.updateSamplingDefaults(prefs.toSamplingDefaults())
            scanModels(prefs.modelDirectoryPath)
            scanSidecarModels()
            scanSteeringDirectory(prefs.steeringDirectoryPath)
            EngineController.listExperiments()
        }
        // 1 Hz live telemetry polling while UI is active.
        viewModelScope.launch {
            while (isActive) {
                EngineController.refreshTelemetry()
                delay(1_000L)
            }
        }
    }

    fun updatePreferences(transform: (AppPreferences) -> AppPreferences) {
        viewModelScope.launch {
            repo.update(transform)
            val updated = repo.loadSnapshot()
            EngineController.setAllowExternalAidl(updated.allowExternalAidl)
            EngineController.updateSamplingDefaults(updated.toSamplingDefaults())
        }
    }

    fun scanModels(directoryPath: String = preferences.value.modelDirectoryPath) {
        viewModelScope.launch {
            _isScanning.value = true
            _statusMessage.value = null
            val dir = File(directoryPath)
            val found = EngineController.scanDirectory(dir)
            repo.update { it.copy(modelDirectoryPath = directoryPath) }
            _statusMessage.value = if (found.isEmpty()) {
                "No .gguf files found in $directoryPath"
            } else {
                "Found ${found.size} model(s)"
            }
            _isScanning.value = false
        }
    }

    fun importModelFromUri(uri: Uri) {
        viewModelScope.launch {
            _isScanning.value = true
            _statusMessage.value = "Importing GGUF into app storage..."
            val ctx = getApplication<Application>()
            val importedPath = withContext(Dispatchers.IO) {
                runCatching {
                    val fileName = resolveDisplayName(uri) ?: "imported-${System.currentTimeMillis()}.gguf"
                    val modelsDir = File(ctx.filesDir, "models").apply { mkdirs() }
                    val target = File(modelsDir, fileName)
                    ctx.contentResolver.openInputStream(uri)?.use { input ->
                        target.outputStream().use { output -> input.copyTo(output, bufferSize = 64 * 1024) }
                    } ?: error("Unable to open selected document")
                    target.absolutePath
                }
            }
            importedPath.onSuccess { path ->
                val meta = EngineController.inspectSingleModel(path)
                val parent = File(path).parent ?: File(ctx.filesDir, "models").absolutePath
                EngineController.scanDirectory(File(parent))
                repo.update { it.copy(modelDirectoryPath = parent, primaryModelPath = path) }
                _statusMessage.value = if (meta != null) {
                    "Imported ${meta.name.ifBlank { File(path).name }}"
                } else {
                    "Copied file to $path (inspection pending)"
                }
            }.onFailure { err ->
                _statusMessage.value = "Import failed: ${err.message}"
            }
            _isScanning.value = false
        }
    }

    fun selectPrimaryModel(path: String) {
        updatePreferences { it.copy(primaryModelPath = path) }
    }

    fun selectDraftModel(path: String) {
        updatePreferences { it.copy(draftModelPath = path) }
    }

    fun loadSelectedModel() {
        viewModelScope.launch {
            val prefs = repo.loadSnapshot()
            if (prefs.primaryModelPath.isBlank()) {
                _statusMessage.value = "Select a primary GGUF model first"
                return@launch
            }
            _isLoadingModel.value = true
            _statusMessage.value = "Loading ${File(prefs.primaryModelPath).name}..."
            val result = EngineController.loadModel(prefs.primaryModelPath, prefs.toEngineConfigDto())
            result.onSuccess { meta ->
                _statusMessage.value = "Loaded ${meta.name.ifBlank { File(meta.path).name }}"
            }.onFailure { err ->
                _statusMessage.value = "Load failed: ${err.message}"
            }
            _isLoadingModel.value = false
        }
    }

    fun unloadModel() {
        viewModelScope.launch {
            EngineController.unloadModel()
            _statusMessage.value = "Model unloaded"
        }
    }

    fun refreshModels() {
        scanModels(preferences.value.modelDirectoryPath)
    }

    fun deleteModel(model: ModelMetadataDto) {
        viewModelScope.launch {
            _isScanning.value = true
            val isLoaded = activeModel.value?.path == model.path
            if (isLoaded) {
                if (_chatState.value.isStreaming) {
                    stopChatGeneration()
                } else if (EngineController.isBusy.value) {
                    EngineController.abortGeneration()
                }
                EngineController.unloadModel()
            }

            val deleteResult = withContext(Dispatchers.IO) {
                deleteModelFile(model.path)
            }
            deleteResult.onSuccess { freedBytes ->
                val currentPrefs = repo.loadSnapshot()
                if (currentPrefs.primaryModelPath == model.path || currentPrefs.draftModelPath == model.path) {
                    repo.update { prefs ->
                        prefs.copy(
                            primaryModelPath = if (prefs.primaryModelPath == model.path) "" else prefs.primaryModelPath,
                            draftModelPath = if (prefs.draftModelPath == model.path) "" else prefs.draftModelPath,
                        )
                    }
                }
                val dir = currentPrefs.modelDirectoryPath
                if (dir.isNotBlank()) {
                    EngineController.scanDirectory(File(dir))
                }
                scanSidecarModels()
                val displayName = model.name.ifBlank { File(model.path).name }
                _statusMessage.value = "Deleted $displayName (${formatBytesCompact(freedBytes)})"
            }.onFailure { err ->
                _statusMessage.value = "Delete failed: ${err.message ?: "unable to delete model"}"
            }
            _isScanning.value = false
        }
    }

    fun applyConfigToActiveModel() {
        viewModelScope.launch {
            val prefs = repo.loadSnapshot()
            EngineController.updateConfig(prefs.toEngineConfigDto())
            _statusMessage.value = "Scheduler configuration applied"
        }
    }

    fun applyOptimalConfig() {
        updatePreferences { it.withOptimalConfig() }
        _statusMessage.value = "Optimal SD865+ preset set (tap Apply to reload active model)"
    }

    fun resetSamplingDefaults() {
        updatePreferences { it.withDefaultSampling() }
        _statusMessage.value = "Sampling & Model Setup defaults restored"
    }

    fun runRooflineCalibration() {
        viewModelScope.launch {
            _isCalibrating.value = true
            _statusMessage.value = "Running SD865+ roofline calibration..."
            EngineController.runRooflineCalibration()
            _statusMessage.value = "Roofline calibration complete"
            _isCalibrating.value = false
        }
    }

    fun startServer() {
        viewModelScope.launch {
            val prefs = repo.loadSnapshot()
            InferenceForegroundService.start(
                context = getApplication(),
                bindHost = prefs.bindHost,
                port = prefs.port,
                apiKey = prefs.apiKey,
                requireAuth = prefs.requireAuth,
                enableMdns = prefs.enableMdns,
            )
            _statusMessage.value = "Headless service starting on ${prefs.bindHost}:${prefs.port}"
        }
    }

    fun stopServer() {
        InferenceForegroundService.stop(getApplication())
        _statusMessage.value = "Headless service stopping"
    }

    fun generateApiKey() {
        val bytes = ByteArray(24)
        SecureRandom().nextBytes(bytes)
        val key = "nd_" + Base64.getUrlEncoder().withoutPadding().encodeToString(bytes)
        updatePreferences { it.copy(apiKey = key) }
        _statusMessage.value = "Generated new API key"
    }

    fun clearStatusMessage() {
        _statusMessage.value = null
    }

    fun setStatusMessage(message: String) {
        _statusMessage.value = message
    }

    fun resetModelDirectoryToAppStorage() {
        val ctx = getApplication<Application>()
        val base = ctx.getExternalFilesDir(null) ?: ctx.filesDir
        val appModelsDir = File(base, "models").apply { mkdirs() }.absolutePath
        scanModels(appModelsDir)
    }

    fun setSidecarRamCeilingMb(mb: Int) {
        _sidecarRamCeilingMb.value = mb.coerceIn(128, 4096)
    }

    fun scanSidecarModels() {
        viewModelScope.launch {
            val ctx = getApplication<Application>()
            val found = withContext(Dispatchers.IO) {
                val roots = listOfNotNull(
                    ctx.getExternalFilesDir(null)?.let { File(it, "models/sidecars") },
                    ctx.getExternalFilesDir(null)?.let { File(it, "models") },
                    File(ctx.filesDir, "models/sidecars"),
                    File(ctx.filesDir, "models"),
                )
                roots.flatMap { dir ->
                    if (dir.isDirectory) {
                        dir.listFiles()
                            ?.filter { it.isFile && it.name.endsWith(".gguf", ignoreCase = true) }
                            ?.map { it.absolutePath }
                            ?: emptyList()
                    } else {
                        emptyList()
                    }
                }.distinct().sorted()
            }
            _availableSidecarModels.value = found
        }
    }

    fun importSidecarModelFromUri(uri: Uri) {
        viewModelScope.launch {
            _isSidecarBusy.value = true
            _statusMessage.value = "Importing sidecar GGUF..."
            val ctx = getApplication<Application>()
            val result = withContext(Dispatchers.IO) {
                runCatching {
                    val fileName = resolveDisplayName(uri) ?: "sidecar-${System.currentTimeMillis()}.gguf"
                    val base = ctx.getExternalFilesDir(null) ?: ctx.filesDir
                    val dir = File(base, "models/sidecars").apply { mkdirs() }
                    val target = File(dir, fileName)
                    ctx.contentResolver.openInputStream(uri)?.use { input ->
                        target.outputStream().use { output -> input.copyTo(output, bufferSize = 64 * 1024) }
                    } ?: error("Unable to open selected document")
                    target.absolutePath
                }
            }
            result.onSuccess { path ->
                scanSidecarModels()
                _statusMessage.value = "Imported sidecar GGUF: ${File(path).name}"
            }.onFailure { err ->
                _statusMessage.value = "Sidecar import failed: ${err.message}"
            }
            _isSidecarBusy.value = false
        }
    }

    fun loadSidecar(
        role: SidecarRole,
        backend: SidecarBackend,
        modelPath: String,
        contextSize: Int = 512,
        nThreads: Int = 4,
        nGpuLayers: Int = 99,
    ) {
        viewModelScope.launch {
            _isSidecarBusy.value = true
            val ceilingBytes = _sidecarRamCeilingMb.value.toLong() * 1024L * 1024L
            val res = EngineController.loadSidecar(
                role = role,
                backend = backend,
                modelPath = modelPath,
                contextSize = contextSize,
                nThreads = nThreads,
                nGpuLayers = nGpuLayers,
                ramCeilingBytes = ceilingBytes,
            )
            _statusMessage.value = if (res.ok) {
                "${role.name} sidecar loaded on ${res.status.backend.name} (${res.status.activeDevice})"
            } else {
                "${role.name} load failed: ${res.error}"
            }
            _isSidecarBusy.value = false
        }
    }

    fun unloadSidecar(role: SidecarRole) {
        viewModelScope.launch {
            _isSidecarBusy.value = true
            EngineController.unloadSidecar(role)
            _statusMessage.value = "${role.name} sidecar unloaded"
            _isSidecarBusy.value = false
        }
    }

    fun testEmbeddingSidecar() {
        viewModelScope.launch {
            _isSidecarBusy.value = true
            val res = EngineController.sidecarEmbedBatch(
                listOf(
                    "Snapdragon 865+ heterogeneous mobile LLM inference",
                    "Adreno 650 Vulkan GPU compute",
                ),
            )
            _sidecarTestResult.value = if (!res.ok || res.error.isNotBlank()) {
                "Embed test error: ${res.error}"
            } else {
                val dim = res.embeddings.firstOrNull()?.size ?: 0
                val firstNorm = res.embeddings.firstOrNull()?.let { vec ->
                    kotlin.math.sqrt(vec.sumOf { (it * it).toDouble() })
                } ?: 0.0
                "Embed OK: ${res.embeddings.size}x$dim, norm=${"%.3f".format(firstNorm)}"
            }
            _isSidecarBusy.value = false
        }
    }

    fun testRerankerSidecar() {
        viewModelScope.launch {
            _isSidecarBusy.value = true
            val docs = listOf(
                "Bananas are yellow tropical fruits.",
                "Qualcomm Snapdragon 865+ combines Kryo 585 CPU, Adreno 650 GPU, and Hexagon 698 DSP.",
                "A recipe for chocolate chip cookies.",
            )
            val res = EngineController.sidecarRerank(
                query = "Which processor has Adreno 650 and Hexagon 698?",
                documents = docs,
                topN = 3,
            )
            _sidecarTestResult.value = if (!res.ok || res.error.isNotBlank()) {
                "Rerank test error: ${res.error}"
            } else {
                val top = res.results.firstOrNull()
                "Rerank OK: ${res.results.size} docs, top=#${top?.index} score=${"%.4f".format(top?.score ?: 0f)}"
            }
            _isSidecarBusy.value = false
        }
    }

    fun testAudioSidecar() {
        viewModelScope.launch {
            _isSidecarBusy.value = true
            val wav = withContext(Dispatchers.Default) { synthesizeTestWav16k(freqHz = 440.0, durationSec = 1.0) }
            val res = EngineController.sidecarEncodeAudio(wav, sampleRate = 16000, isWav = true)
            _sidecarTestResult.value = if (!res.ok || res.error.isNotBlank()) {
                "Audio test error: ${res.error}"
            } else {
                val norm = kotlin.math.sqrt(res.embedding.sumOf { (it * it).toDouble() })
                "Audio OK on ${res.activeDevice} fallback=${res.fallbackToCpu}: dim=${res.embedding.size}, frames=${res.nFrames}, ${"%.1f".format(res.latencyMs)}ms, norm=${"%.3f".format(norm)}"
            }
            _isSidecarBusy.value = false
        }
    }

    fun scanSteeringDirectory(customPath: String = "") {
        viewModelScope.launch {
            val ctx = getApplication<Application>()
            val base = ctx.getExternalFilesDir(null) ?: ctx.filesDir
            val dir = if (customPath.isNotBlank()) File(customPath) else File(base, "steering")
            dir.mkdirs()
            EngineController.scanSteeringDirectory(dir)
            repo.update { it.copy(steeringDirectoryPath = dir.absolutePath) }
        }
    }

    fun importSteeringFromUri(uri: Uri) {
        viewModelScope.launch {
            _isSteeringBusy.value = true
            val ctx = getApplication<Application>()
            val result = withContext(Dispatchers.IO) {
                runCatching {
                    val fileName = resolveDisplayName(uri) ?: "steering-${System.currentTimeMillis()}.gguf"
                    val base = ctx.getExternalFilesDir(null) ?: ctx.filesDir
                    val dir = File(base, "steering").apply { mkdirs() }
                    val target = File(dir, fileName)
                    ctx.contentResolver.openInputStream(uri)?.use { input ->
                        target.outputStream().use { output -> input.copyTo(output, bufferSize = 64 * 1024) }
                    } ?: error("Unable to open steering document")
                    target.absolutePath
                }
            }
            result.onSuccess { path ->
                scanSteeringDirectory(File(path).parent ?: "")
                _statusMessage.value = "Imported steering vector: ${File(path).name}"
            }.onFailure { err ->
                _statusMessage.value = "Steering import failed: ${err.message}"
            }
            _isSteeringBusy.value = false
        }
    }

    fun unlockNegativeSteering() {
        _negativeSteeringUnlocked.value = true
    }

    fun lockNegativeSteering() {
        _negativeSteeringUnlocked.value = false
        val toClamp = findVectorsToClampOnLock(steeringState.value.vectors)
        if (toClamp.isNotEmpty()) {
            viewModelScope.launch {
                _isSteeringBusy.value = true
                for (vec in toClamp) {
                    EngineController.updateSteeringVectorExtended(
                        id = vec.id,
                        alpha = 0f,
                        layerStart = vec.layerStart,
                        layerEnd = vec.layerEnd,
                        normalize = vec.normalize,
                        enabled = false,
                        useRmsScaling = vec.useRmsScaling,
                        rho = vec.rho,
                    )
                }
                _statusMessage.value = "Negative steering locked; negative vectors reset to 0"
                _isSteeringBusy.value = false
            }
        }
    }

    fun loadSteeringVector(
        path: String,
        alpha: Float = 1.0f,
        layerStart: Int = 1,
        layerEnd: Int = -1,
        normalize: Boolean = false,
        enabled: Boolean = true,
    ) {
        viewModelScope.launch {
            _isSteeringBusy.value = true
            val unlocked = _negativeSteeringUnlocked.value
            val safeAlpha = clampSteeringDose(alpha, unlocked)
            val safeEnabled = clampSteeringEnabled(alpha, enabled, unlocked)
            val res = EngineController.loadSteeringVector(
                path, safeAlpha, layerStart, layerEnd, normalize, safeEnabled,
            )
            _statusMessage.value = if (res.ok) {
                "Loaded steering vector ${File(path).name}"
            } else {
                "Steering load failed: ${res.error}"
            }
            _isSteeringBusy.value = false
        }
    }

    fun updateSteeringVector(
        id: String,
        alpha: Float,
        layerStart: Int,
        layerEnd: Int,
        normalize: Boolean,
        enabled: Boolean,
    ) {
        viewModelScope.launch {
            _isSteeringBusy.value = true
            val unlocked = _negativeSteeringUnlocked.value
            val safeAlpha = clampSteeringDose(alpha, unlocked)
            val safeEnabled = clampSteeringEnabled(alpha, enabled, unlocked)
            val ok = EngineController.updateSteeringVector(
                id, safeAlpha, layerStart, layerEnd, normalize, safeEnabled,
            )
            if (!ok) _statusMessage.value = "Failed to update steering vector $id"
            _isSteeringBusy.value = false
        }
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
    ) {
        viewModelScope.launch {
            _isSteeringBusy.value = true
            val unlocked = _negativeSteeringUnlocked.value
            val safeAlpha = clampSteeringDose(alpha, unlocked)
            val safeEnabled = clampSteeringEnabled(alpha, enabled, unlocked)
            val ok = EngineController.updateSteeringVectorExtended(
                id, safeAlpha, layerStart, layerEnd, normalize, safeEnabled, useRmsScaling, rho,
            )
            if (!ok) _statusMessage.value = "Failed to update steering vector $id"
            _isSteeringBusy.value = false
        }
    }

    fun removeSteeringVector(id: String) {
        viewModelScope.launch {
            _isSteeringBusy.value = true
            EngineController.removeSteeringVector(id)
            _isSteeringBusy.value = false
        }
    }

    fun clearSteeringVectors() {
        viewModelScope.launch {
            _isSteeringBusy.value = true
            EngineController.clearSteeringVectors()
            _statusMessage.value = "Cleared all steering vectors"
            _isSteeringBusy.value = false
        }
    }

    fun setCatalogSliderValue(entry: ValenceBenchmarks.VectorCatalogEntry, dose: Float) {
        viewModelScope.launch {
            val safeDose = clampSteeringDose(dose, _negativeSteeringUnlocked.value)
            val ok = EngineController.setCatalogSliderValue(entry, safeDose)
            if (!ok) {
                _statusMessage.value = if (activeModel.value == null) {
                    "Load a model in Models tab first"
                } else {
                    "Unable to apply ${entry.displayName}"
                }
            }
        }
    }

    fun setLoadedVectorSliderValue(vectorId: String, dose: Float) {
        viewModelScope.launch {
            val safeDose = clampSteeringDose(dose, _negativeSteeringUnlocked.value)
            val ok = EngineController.setLoadedVectorSliderValue(vectorId, safeDose)
            if (!ok) {
                _statusMessage.value = "Failed to update vector $vectorId"
            }
        }
    }

    fun resetAllSteeringSliders() {
        viewModelScope.launch {
            _isSteeringBusy.value = true
            EngineController.resetAllSteeringSliders()
            _statusMessage.value = "All steering sliders reset to neutral"
            _isSteeringBusy.value = false
        }
    }

    fun setSteeringMasterEnabled(enabled: Boolean) {
        viewModelScope.launch {
            _isSteeringBusy.value = true
            val ok = EngineController.setSteeringMasterEnabled(enabled)
            if (!ok) {
                _statusMessage.value = "Failed to toggle steering"
            }
            _isSteeringBusy.value = false
        }
    }

    fun toggleSteeringMaster() {
        setSteeringMasterEnabled(!steeringMasterEnabled.value)
    }

    // --- Text-Only Chat Tab --------------------------------------------------

    fun dismissChatError() {
        _chatState.update { it.copy(errorMessage = null) }
    }

    fun sendChatMessage(rawText: String) {
        val text = rawText.trim()
        if (text.isEmpty()) return
        val current = _chatState.value
        if (current.isStreaming || current.isCompacting) return

        if (!serverRunning.value) {
            _chatState.update {
                it.copy(errorMessage = "Local server is stopped. Tap Start Server to chat.")
            }
            return
        }
        val loadedModel = activeModel.value
        if (loadedModel == null) {
            _chatState.update {
                it.copy(errorMessage = "No model loaded. Load a model in Models tab first.")
            }
            return
        }

        val userMsg = ChatUiMessage(
            id = "u-${System.nanoTime()}",
            role = "user",
            content = text,
            isStreaming = false,
        )
        val assistantId = "a-${System.nanoTime()}"
        val assistantPlaceholder = ChatUiMessage(
            id = assistantId,
            role = "assistant",
            content = "",
            isStreaming = true,
        )
        val historyForRequest = current.messages + userMsg
        val summaryText = current.compactedContext?.summary

        _chatState.update {
            it.copy(
                messages = historyForRequest + assistantPlaceholder,
                isStreaming = true,
                errorMessage = null,
            )
        }

        chatJob?.cancel()
        chatJob = viewModelScope.launch {
            val prefs = repo.loadSnapshot()
            val apiKey = prefs.apiKey.takeIf { prefs.requireAuth && it.isNotBlank() }
            val modelName = loadedModel.name.ifBlank { "default" }
            val bodyJson = ChatSessionHelper.buildChatCompletionRequestJson(
                model = modelName,
                compactedSummary = summaryText,
                messages = historyForRequest,
                stream = true,
                temperature = prefs.temperature.toDouble(),
                maxTokens = prefs.maxTokens,
                topP = prefs.topP.toDouble(),
                topK = prefs.topK,
                minP = prefs.minP.toDouble(),
                repeatPenalty = prefs.repeatPenalty.toDouble(),
                frequencyPenalty = prefs.frequencyPenalty.toDouble(),
                presencePenalty = prefs.presencePenalty.toDouble(),
                seed = prefs.seed,
                defaultSystemPrompt = prefs.defaultSystemPrompt,
            )

            val result = ChatSessionHelper.streamChatCompletion(
                port = prefs.port,
                apiKey = apiKey,
                requestBodyJson = bodyJson,
                onConnectionCreated = { conn -> activeChatConnection = conn },
                onDelta = { piece ->
                    _chatState.update { state ->
                        val updated = state.messages.map { msg ->
                            if (msg.id == assistantId) msg.copy(content = msg.content + piece) else msg
                        }
                        state.copy(messages = updated)
                    }
                },
            )

            activeChatConnection = null
            result.onSuccess {
                _chatState.update { state ->
                    val cleaned = state.messages.mapNotNull { msg ->
                        if (msg.id == assistantId) {
                            if (msg.content.isBlank()) null else msg.copy(isStreaming = false)
                        } else {
                            msg
                        }
                    }
                    state.copy(messages = cleaned, isStreaming = false)
                }
                val updatedState = _chatState.value
                val threshold = prefs.autoCompactThresholdTokens
                if (threshold > 0 &&
                    updatedState.messages.size >= 2 &&
                    !updatedState.isCompacting &&
                    !updatedState.isStreaming
                ) {
                    val estTokens = ChatSessionHelper.estimateHistoryTokens(
                        compactedSummary = updatedState.compactedContext?.summary,
                        messages = updatedState.messages,
                        defaultSystemPrompt = prefs.defaultSystemPrompt,
                    )
                    if (estTokens >= threshold) {
                        compactChatContext(isAuto = true)
                    }
                }
            }.onFailure { err ->
                _chatState.update { state ->
                    val cleaned = state.messages.mapNotNull { msg ->
                        if (msg.id == assistantId) {
                            if (msg.content.isBlank()) null else msg.copy(isStreaming = false)
                        } else {
                            msg
                        }
                    }
                    state.copy(
                        messages = cleaned,
                        isStreaming = false,
                        errorMessage = err.message ?: "Chat request failed",
                    )
                }
            }
        }
    }

    fun stopChatGeneration() {
        chatJob?.cancel()
        chatJob = null
        runCatching { activeChatConnection?.disconnect() }
        activeChatConnection = null
        EngineController.abortGeneration()

        _chatState.update { state ->
            val cleaned = state.messages.mapNotNull { msg ->
                if (msg.isStreaming) {
                    if (msg.content.isBlank()) null else msg.copy(isStreaming = false)
                } else {
                    msg
                }
            }
            state.copy(messages = cleaned, isStreaming = false)
        }
    }

    /** Global one-tap stop for any active inference (Chat tab OR remote LAN / background). */
    fun stopActiveGeneration() {
        val wasActive = EngineController.abortGeneration() || _chatState.value.isStreaming
        if (_chatState.value.isStreaming) {
            stopChatGeneration()
        }
        _statusMessage.value = if (wasActive) "Generation stopped" else "No active generation"
    }

    fun newChatSession() {
        stopChatGeneration()
        _chatState.value = ChatUiState()
    }

    fun compactChatContext(isAuto: Boolean = false) {
        val current = _chatState.value
        if (current.messages.size < 2 || current.isStreaming || current.isCompacting) return
        if (!serverRunning.value) {
            _chatState.update { it.copy(errorMessage = "Start the local server before compacting.") }
            return
        }
        val loadedModel = activeModel.value
        if (loadedModel == null) {
            _chatState.update { it.copy(errorMessage = "Load a model before compacting.") }
            return
        }

        _chatState.update { it.copy(isCompacting = true, errorMessage = null) }
        if (isAuto) {
            _statusMessage.value = "Auto-compacting chat context..."
        }

        viewModelScope.launch {
            val prefs = repo.loadSnapshot()
            val apiKey = prefs.apiKey.takeIf { prefs.requireAuth && it.isNotBlank() }
            val modelName = loadedModel.name.ifBlank { "default" }
            val priorSummary = current.compactedContext?.summary
            val beforeTokens = ChatSessionHelper.estimateHistoryTokens(
                compactedSummary = priorSummary,
                messages = current.messages,
                defaultSystemPrompt = prefs.defaultSystemPrompt,
            )
            val bodyJson = ChatSessionHelper.buildCompactionRequestJson(
                model = modelName,
                priorSummary = priorSummary,
                messages = current.messages,
            )

            val result = ChatSessionHelper.postChatCompletion(
                port = prefs.port,
                apiKey = apiKey,
                requestBodyJson = bodyJson,
            )
            result.onSuccess { summary ->
                val afterTokens = ChatSessionHelper.estimateTokens("Summary of prior conversation:\n$summary")
                _chatState.update {
                    it.copy(
                        messages = emptyList(),
                        compactedContext = CompactedContextInfo(
                            summary = summary,
                            beforeTokens = beforeTokens,
                            afterTokens = afterTokens,
                        ),
                        isCompacting = false,
                        errorMessage = null,
                    )
                }
                if (isAuto) {
                    _statusMessage.value = "Auto-compacted (~$beforeTokens → ~$afterTokens tok)"
                }
            }.onFailure { err ->
                _chatState.update {
                    it.copy(
                        isCompacting = false,
                        errorMessage = err.message ?: "Context compaction failed",
                    )
                }
            }
        }
    }

    fun extractCatalogVector(entry: ValenceBenchmarks.VectorCatalogEntry) {
        viewModelScope.launch {
            _isSteeringBusy.value = true
            val ok = EngineController.extractCatalogVector(entry)
            _statusMessage.value = if (ok) {
                "Discovered & saved ${entry.displayName}"
            } else {
                "Extraction failed for ${entry.displayName}"
            }
            _isSteeringBusy.value = false
        }
    }

    fun autoDiscoverVectors(forceRediscover: Boolean = false) {
        viewModelScope.launch {
            _isSteeringBusy.value = true
            val profile = EngineController.autoDiscoverVectorsForActiveModel(
                forceRediscover = forceRediscover,
                includeResearchControls = true,
                calibrateDose = true,
            )
            _statusMessage.value = if (profile != null) {
                val rhoStr = profile.calibratedRho?.let { " • ρ=${"%.2f".format(it)}" }.orEmpty()
                val failStr = if (profile.failedPresets.isNotEmpty()) " • ${profile.failedPresets.size} failed" else ""
                "Auto-Discovery: ${profile.vectors.size}/${ValenceBenchmarks.vectorCatalog.size} ready$rhoStr$failStr"
            } else {
                "Load a model in Models tab to auto-discover vectors"
            }
            _isSteeringBusy.value = false
        }
    }

    fun cancelAutoDiscovery() {
        EngineController.cancelAutoDiscovery()
    }

    fun refreshSliderDeck() {
        viewModelScope.launch {
            val prefs = repo.loadSnapshot()
            val ctx = getApplication<Application>()
            val base = ctx.getExternalFilesDir(null) ?: ctx.filesDir
            val dir = if (prefs.steeringDirectoryPath.isNotBlank()) File(prefs.steeringDirectoryPath) else File(base, "steering")
            dir.mkdirs()
            EngineController.scanSteeringDirectory(dir)
            EngineController.refreshSteeringState()
            EngineController.refreshActiveDiscoveryProfile()
        }
    }

    fun extractCaaVector(
        name: String,
        pairs: List<CaaPromptPairDto>,
        layerStart: Int = 1,
        layerEnd: Int = -1,
        normalize: Boolean = true,
        autoLoad: Boolean = true,
        initialAlpha: Float = 1.0f,
    ) {
        viewModelScope.launch {
            _isSteeringBusy.value = true
            val ctx = getApplication<Application>()
            val base = ctx.getExternalFilesDir(null) ?: ctx.filesDir
            val dir = File(base, "steering").apply { mkdirs() }
            val safeName = name.trim().replace(Regex("[^A-Za-z0-9._-]"), "_").ifBlank { "caa_vector" }
            val outPath = File(dir, "$safeName.gguf").absolutePath
            val safeInitialAlpha = clampSteeringDose(initialAlpha, _negativeSteeringUnlocked.value)
            val res: CaaExtractResultDto = EngineController.extractCaaVector(
                name = safeName,
                outputPath = outPath,
                pairs = pairs,
                layerStart = layerStart,
                layerEnd = layerEnd,
                normalize = normalize,
                autoLoad = autoLoad,
                initialAlpha = safeInitialAlpha,
            )
            _caaStatusMessage.value = if (res.ok) {
                scanSteeringDirectory(dir.absolutePath)
                "Saved $safeName.gguf (${res.pairCount} pairs, ${res.nLayers} layers, ${"%.1f".format(res.latencyMs)}ms)"
            } else {
                "CAA failed: ${res.error}"
            }
            _isSteeringBusy.value = false
        }
    }

    fun probeActivations(prompt: String, topK: Int = 10, applySteering: Boolean = true) {
        viewModelScope.launch {
            _isSteeringBusy.value = true
            val res = EngineController.probeActivations(prompt, topK, applySteering)
            if (res.error.isNotBlank()) {
                _statusMessage.value = "Probe failed: ${res.error}"
            }
            _isSteeringBusy.value = false
        }
    }

    fun extractValencePreset(
        presetId: String,
        neutralPcaK: Int,
        pooling: String,
        layerStart: Int,
        layerEnd: Int,
        saveRaw: Boolean,
        exportVariants: Boolean,
    ) {
        viewModelScope.launch {
            _isSteeringBusy.value = true
            val req = buildJsonObject {
                put("preset", presetId)
                put("name", presetId)
                put("neutral_pca_k", neutralPcaK)
                put("pooling", pooling)
                put("layer_start", layerStart)
                put("layer_end", layerEnd)
                put("auto_load", true)
                put("save_raw", saveRaw)
                put("export_variants", exportVariants)
            }
            val rawRes = EngineController.extractContrastiveValence(uiJson.encodeToString(JsonObject.serializer(), req))
            val parsed = runCatching { uiJson.parseToJsonElement(rawRes).jsonObject }.getOrNull()
            val ok = (parsed?.get("ok") as? JsonPrimitive)?.booleanOrNull == true
            _statusMessage.value = if (ok) {
                "Extracted & saved $presetId vector"
            } else {
                "Extract failed: ${(parsed?.get("error") as? JsonPrimitive)?.content ?: "unknown error"}"
            }
            _isSteeringBusy.value = false
        }
    }

    fun runKvPersistence(
        vectorId: String,
        preset: String,
        zoneS: String,
        zoneU: String,
        layer: Int,
        rho: Float,
        kvSpliceMode: String,
        fillerTokens: Int,
        nRandomControls: Int,
        captureDownstreamTrace: Boolean,
    ) {
        viewModelScope.launch {
            _isSteeringBusy.value = true
            val arch = activeModel.value?.arch ?: "unknown"
            val req = ValenceBenchmarks.buildKvPersistenceRequestJson(
                preset = preset,
                vectorId = vectorId,
                zoneS = zoneS,
                zoneU = zoneU,
                swapOrder = false,
                nTurnsPerZone = 6,
                fillerTokens = fillerTokens,
                arch = arch,
                layerStart = layer,
                layerEnd = layer,
                rho = rho,
                useRmsScaling = true,
                kvSpliceMode = kvSpliceMode,
                nRandomControls = nRandomControls,
                captureDownstreamTrace = captureDownstreamTrace,
            )
            val rawRes = EngineController.runKvPersistence(uiJson.encodeToString(JsonObject.serializer(), req))
            val parsed = runCatching { uiJson.parseToJsonElement(rawRes).jsonObject }.getOrNull()
            val ok = (parsed?.get("ok") as? JsonPrimitive)?.booleanOrNull == true
            _statusMessage.value = if (ok) {
                "KV Persistence completed ($preset / $kvSpliceMode)"
            } else {
                "Persistence failed: ${(parsed?.get("error") as? JsonPrimitive)?.content ?: "unknown error"}"
            }
            _isSteeringBusy.value = false
        }
    }

    fun runKvPersistenceSuite(
        vectorId: String,
        design: String,
        layer: Int,
        rho: Float,
        kvSpliceMode: String,
        fillerTokens: Int,
        nRandomControls: Int,
        captureDownstreamTrace: Boolean,
    ) {
        viewModelScope.launch {
            _isSteeringBusy.value = true
            val req = buildJsonObject {
                put("vector_id", vectorId)
                put("layer", layer)
                put("rho", rho)
                put("design", design)
                put("counterbalance", true)
                put("pairs", buildJsonArray {
                    add(buildJsonArray { add(JsonPrimitive("Alder")); add(JsonPrimitive("Birch")) })
                    add(buildJsonArray { add(JsonPrimitive("Cove")); add(JsonPrimitive("Mesa")) })
                })
                put("doses", buildJsonArray {
                    listOf(-1.0, -0.5, 0.0, 0.5, 1.0).forEach { add(JsonPrimitive(it)) }
                })
                put("n_random_controls", nRandomControls)
                put("filler_tokens", fillerTokens)
                put("kv_splice_mode", kvSpliceMode)
                put("capture_downstream_trace", captureDownstreamTrace)
                put("seed", 42L)
            }
            val rawRes = EngineController.runKvPersistenceSuite(uiJson.encodeToString(JsonObject.serializer(), req))
            val parsed = runCatching { uiJson.parseToJsonElement(rawRes).jsonObject }.getOrNull()
            val ok = (parsed?.get("ok") as? JsonPrimitive)?.booleanOrNull == true
            _statusMessage.value = if (ok) {
                "Counterbalanced Suite completed ($design / $kvSpliceMode)"
            } else {
                "Suite failed: ${(parsed?.get("error") as? JsonPrimitive)?.content ?: "unknown error"}"
            }
            _isSteeringBusy.value = false
        }
    }

    fun probeLogitLens(
        prompt: String,
        layerStride: Int,
        applySteering: Boolean,
        ablateVectorId: String,
        trackedTokensCsv: String,
    ) {
        viewModelScope.launch {
            _isSteeringBusy.value = true
            val tracked = trackedTokensCsv.split(",").map { it.trim() }.filter { it.isNotEmpty() }
            val req = buildJsonObject {
                put("prompt", prompt)
                put("top_k", 10)
                put("layer_stride", layerStride.coerceAtLeast(1))
                put("apply_steering", applySteering)
                if (ablateVectorId.isNotBlank()) {
                    put("ablate_vector_id", ablateVectorId)
                }
                if (tracked.isNotEmpty()) {
                    put("tracked_tokens", buildJsonArray { tracked.forEach { add(JsonPrimitive(it)) } })
                }
            }
            val rawRes = EngineController.probeLogitLens(uiJson.encodeToString(JsonObject.serializer(), req))
            val parsed = runCatching { uiJson.parseToJsonElement(rawRes).jsonObject }.getOrNull()
            val ok = (parsed?.get("ok") as? JsonPrimitive)?.booleanOrNull == true
            if (!ok) {
                _statusMessage.value = "Logit Lens failed: ${(parsed?.get("error") as? JsonPrimitive)?.content ?: "unknown"}"
            }
            _isSteeringBusy.value = false
        }
    }

    fun analyzeVectorGeometryPairwise(vectorIds: List<String>, layer: Int) {
        viewModelScope.launch {
            _isSteeringBusy.value = true
            val req = buildJsonObject {
                put("vector_ids", buildJsonArray { vectorIds.forEach { add(JsonPrimitive(it)) } })
                put("layer", layer)
            }
            val rawRes = EngineController.analyzeVectorGeometry(uiJson.encodeToString(JsonObject.serializer(), req))
            val parsed = runCatching { uiJson.parseToJsonElement(rawRes).jsonObject }.getOrNull()
            if ((parsed?.get("ok") as? JsonPrimitive)?.booleanOrNull != true) {
                _statusMessage.value = "Geometry failed: ${(parsed?.get("error") as? JsonPrimitive)?.content ?: "unknown"}"
            }
            _isSteeringBusy.value = false
        }
    }

    fun unembedVector(vectorId: String, layer: Int) {
        viewModelScope.launch {
            _isSteeringBusy.value = true
            val req = buildJsonObject {
                put("unembed_vector_ids", buildJsonArray { add(JsonPrimitive(vectorId)) })
                put("unembed_layers", buildJsonArray { add(JsonPrimitive(layer)) })
                put("top_k", 10)
            }
            val rawRes = EngineController.analyzeVectorGeometry(uiJson.encodeToString(JsonObject.serializer(), req))
            val parsed = runCatching { uiJson.parseToJsonElement(rawRes).jsonObject }.getOrNull()
            if ((parsed?.get("ok") as? JsonPrimitive)?.booleanOrNull != true) {
                _statusMessage.value = "Unembed failed: ${(parsed?.get("error") as? JsonPrimitive)?.content ?: "unknown"}"
            }
            _isSteeringBusy.value = false
        }
    }

    fun orthogonalizeVector(targetId: String, removeIds: List<String>, outputName: String) {
        viewModelScope.launch {
            _isSteeringBusy.value = true
            val req = buildJsonObject {
                put("orthogonalize", buildJsonObject {
                    put("target_id", targetId)
                    put("remove_ids", buildJsonArray { removeIds.forEach { add(JsonPrimitive(it)) } })
                    put("output_name", outputName.ifBlank { "${targetId}_orth" })
                    put("auto_load", true)
                })
            }
            val rawRes = EngineController.analyzeVectorGeometry(uiJson.encodeToString(JsonObject.serializer(), req))
            val parsed = runCatching { uiJson.parseToJsonElement(rawRes).jsonObject }.getOrNull()
            val ok = (parsed?.get("ok") as? JsonPrimitive)?.booleanOrNull == true
            _statusMessage.value = if (ok) {
                "Orthogonalized & loaded ${outputName.ifBlank { "${targetId}_orth" }}"
            } else {
                "Orthogonalize failed: ${(parsed?.get("error") as? JsonPrimitive)?.content ?: "unknown"}"
            }
            _isSteeringBusy.value = false
        }
    }

    fun calibrateDose(vectorId: String, layerStart: Int, layerEnd: Int) {
        viewModelScope.launch {
            _isSteeringBusy.value = true
            val req = buildJsonObject {
                put("vector_id", vectorId)
                put("layer_start", layerStart)
                put("layer_end", layerEnd)
            }
            val rawRes = EngineController.calibrateDose(uiJson.encodeToString(JsonObject.serializer(), req))
            val parsed = runCatching { uiJson.parseToJsonElement(rawRes).jsonObject }.getOrNull()
            val ok = (parsed?.get("ok") as? JsonPrimitive)?.booleanOrNull == true
            _statusMessage.value = if (ok) {
                val rho = (parsed?.get("selected_rho") as? JsonPrimitive)?.content ?: "?"
                "Dose calibrated: selected_rho=$rho"
            } else {
                "Calibration failed: ${(parsed?.get("error") as? JsonPrimitive)?.content ?: "unknown"}"
            }
            _isSteeringBusy.value = false
        }
    }

    fun refreshExperiments() {
        viewModelScope.launch {
            EngineController.listExperiments()
        }
    }

    private fun synthesizeTestWav16k(freqHz: Double, durationSec: Double): ByteArray {
        val sampleRate = 16000
        val numSamples = (sampleRate * durationSec).toInt()
        val dataSize = numSamples * 2
        val out = ByteArrayOutputStream(44 + dataSize)
        val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        header.put("RIFF".toByteArray(Charsets.US_ASCII))
        header.putInt(36 + dataSize)
        header.put("WAVE".toByteArray(Charsets.US_ASCII))
        header.put("fmt ".toByteArray(Charsets.US_ASCII))
        header.putInt(16)
        header.putShort(1) // PCM
        header.putShort(1) // Mono
        header.putInt(sampleRate)
        header.putInt(sampleRate * 2)
        header.putShort(2)
        header.putShort(16)
        header.put("data".toByteArray(Charsets.US_ASCII))
        header.putInt(dataSize)
        out.write(header.array())
        val pcmBuf = ByteBuffer.allocate(dataSize).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until numSamples) {
            val sample = (sin(2.0 * PI * freqHz * i / sampleRate) * 16000.0).toInt().coerceIn(-32768, 32767)
            pcmBuf.putShort(sample.toShort())
        }
        out.write(pcmBuf.array())
        return out.toByteArray()
    }

    private fun resolveDisplayName(uri: Uri): String? {
        val resolver = getApplication<Application>().contentResolver
        return resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        }
    }

    companion object {
        fun clampSteeringDose(dose: Float, negativeUnlocked: Boolean): Float =
            if (!negativeUnlocked && dose < 0f) 0f else dose

        fun clampSteeringEnabled(dose: Float, enabled: Boolean, negativeUnlocked: Boolean): Boolean =
            if (!negativeUnlocked && dose < 0f) false else enabled

        fun findVectorsToClampOnLock(vectors: List<SteeringVectorDto>): List<SteeringVectorDto> =
            vectors.filter { it.alpha < 0f }

        /**
         * Resolves an Android SAF `OpenDocumentTree` URI string from
         * `com.android.externalstorage.documents` into a POSIX filesystem path
         * usable by `llama.cpp`. Returns `null` for unsupported or invalid URIs.
         */
        fun resolveDocumentTreePath(treeUriString: String): String? {
            val trimmed = treeUriString.trim()
            if (trimmed.isEmpty()) return null
            if (!trimmed.startsWith("content://com.android.externalstorage.documents/tree/", ignoreCase = true)) {
                return null
            }
            val afterTree = trimmed.substringAfter("/tree/")
            val beforeDoc = afterTree.substringBefore("/document/")
            val rawDocId = runCatching { URLDecoder.decode(beforeDoc, "UTF-8") }.getOrNull() ?: return null

            val colonIdx = rawDocId.indexOf(':')
            if (colonIdx <= 0) return null
            val volumeId = rawDocId.substring(0, colonIdx).trim()
            val relPath = rawDocId.substring(colonIdx + 1)
                .replace('\\', '/')
                .trim('/')

            if (volumeId.isEmpty()) return null
            if (relPath.split('/').any { it == ".." }) return null

            return when {
                volumeId.equals("primary", ignoreCase = true) -> {
                    if (relPath.isEmpty()) "/storage/emulated/0" else "/storage/emulated/0/$relPath"
                }
                volumeId.equals("home", ignoreCase = true) -> {
                    if (relPath.isEmpty()) "/storage/emulated/0/Documents" else "/storage/emulated/0/Documents/$relPath"
                }
                else -> {
                    if (relPath.isEmpty()) "/storage/$volumeId" else "/storage/$volumeId/$relPath"
                }
            }
        }

        fun isAppPrivateStoragePath(
            path: String,
            packageName: String,
            internalFilesPath: String,
            externalFilesPath: String?,
        ): Boolean {
            val normalized = path.trimEnd('/')
            if (normalized.isEmpty()) return true
            if (normalized.startsWith(internalFilesPath.trimEnd('/'))) return true
            if (!externalFilesPath.isNullOrBlank() && normalized.startsWith(externalFilesPath.trimEnd('/'))) return true
            return normalized.startsWith("/sdcard/Android/data/$packageName") ||
                normalized.startsWith("/storage/emulated/0/Android/data/$packageName")
        }

        /**
         * Safely deletes a `.gguf` model file on disk, returning the freed byte
         * count on success or a descriptive failure if the path is invalid,
         * missing, not a regular `.gguf` file, or cannot be deleted.
         */
        fun deleteModelFile(path: String): Result<Long> {
            val trimmed = path.trim()
            if (trimmed.isEmpty()) {
                return Result.failure(IllegalArgumentException("Model path is blank"))
            }
            val file = File(trimmed)
            if (!file.exists()) {
                return Result.failure(IllegalArgumentException("Model file not found: ${file.name}"))
            }
            if (!file.isFile) {
                return Result.failure(IllegalArgumentException("Path is not a regular file: ${file.name}"))
            }
            if (!file.name.endsWith(".gguf", ignoreCase = true)) {
                return Result.failure(IllegalArgumentException("Refusing to delete non-GGUF file: ${file.name}"))
            }
            val sizeBytes = file.length()
            if (!file.delete()) {
                return Result.failure(IllegalStateException("Failed to delete ${file.name}"))
            }
            return Result.success(sizeBytes)
        }

        fun formatBytesCompact(bytes: Long): String = when {
            bytes >= 1024L * 1024L * 1024L -> String.format(java.util.Locale.US, "%.2f GB", bytes / (1024.0 * 1024.0 * 1024.0))
            bytes >= 1024L * 1024L -> String.format(java.util.Locale.US, "%.1f MB", bytes / (1024.0 * 1024.0))
            bytes >= 1024L -> String.format(java.util.Locale.US, "%.0f KB", bytes / 1024.0)
            else -> "$bytes B"
        }
    }
}
