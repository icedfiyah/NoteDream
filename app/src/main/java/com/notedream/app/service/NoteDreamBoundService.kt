package com.notedream.app.service

import android.app.Service
import android.content.Intent
import android.os.Binder
import android.os.IBinder
import android.os.Process
import android.os.RemoteException
import android.os.SharedMemory
import android.util.Log
import com.notedream.app.data.ConfigRepository
import com.notedream.app.server.OpenAiProtocol
import com.notedream.app.server.SteeringActionRequest
import com.notedream.engine.EngineConfigDto
import com.notedream.engine.ExecutionMode
import com.notedream.engine.GenerationParamsDto
import com.notedream.engine.GpuBackendType
import com.notedream.engine.KvCacheQuant
import com.notedream.engine.NpuBackendType
import com.notedream.engine.SidecarBackend
import com.notedream.engine.SidecarRole
import kotlinx.serialization.builtins.ListSerializer
import kotlinx.serialization.builtins.serializer
import kotlinx.serialization.encodeToString
import com.notedream.ipc.EngineConfigParcel
import com.notedream.ipc.INoteDreamService
import com.notedream.ipc.ITokenCallback
import com.notedream.ipc.InferenceRequestParcel
import com.notedream.ipc.ModelMetadataParcel
import com.notedream.ipc.SharedMemoryTransport
import com.notedream.ipc.TelemetryParcel
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import java.util.concurrent.atomic.AtomicInteger

/**
 * Bound service exposing the NoteDream inference engine to other Android apps
 * over AIDL, with zero-copy support via SharedMemory for large prompts.
 *
 * Every AIDL method is a thin, explicit mapping layer between the [com.notedream.ipc]
 * parcel types and the [com.notedream.engine] DTOs consumed by [EngineController];
 * no field is silently dropped.
 */
class NoteDreamBoundService : Service() {

    private companion object {
        const val TAG = "NoteDreamBoundService"
    }

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    /**
     * Number of clients currently bound. [onUnbind] decrements it; [onDestroy]
     * only drains whatever is still outstanding, so a client that already
     * unbound is never decremented twice.
     */
    private val isBoundCount = AtomicInteger(0)

    @Volatile
    private var aidlPolicyLoaded = false

    private val aidlPolicyLock = Any()

    /**
     * Rejects cross-UID AIDL callers when external IPC is disabled in Settings.
     * Same-UID callers are always allowed. On a cold service launch (before
     * MainViewModel runs), lazily seeds the cached flag from DataStore once.
     */
    private fun requireCallerAllowed() {
        if (Binder.getCallingUid() == Process.myUid()) return
        if (!aidlPolicyLoaded) {
            synchronized(aidlPolicyLock) {
                if (!aidlPolicyLoaded) {
                    val allowed = runBlocking {
                        ConfigRepository(applicationContext).loadSnapshot().allowExternalAidl
                    }
                    EngineController.setAllowExternalAidl(allowed)
                    aidlPolicyLoaded = true
                }
            }
        }
        if (!EngineController.allowExternalAidl) {
            throw SecurityException("External AIDL access is disabled in NoteDream settings")
        }
    }

    private val binder = object : INoteDreamService.Stub() {

        override fun getTelemetry(): TelemetryParcel {
            requireCallerAllowed()
            val t = runBlocking { EngineController.refreshTelemetry() }
            val active = EngineController.activeModel.value
            return TelemetryParcel(
                prefillTokS = t.prefillTokPerSec,
                decodeTokS = t.decodeTokPerSec,
                cpuUtilPct = t.cpuUtilPct,
                gpuUtilPct = t.gpuUtilPct,
                npuUtilPct = t.npuUtilPct,
                ramUsedBytes = t.ramUsedBytes,
                thermalLevel = t.thermalLevel.nativeValue,
                activeMicroBatchSize = t.activeMicroBatchSize,
                contentionFactor = t.contentionFactor,
                modelLoaded = active != null,
                activeModelName = active?.name ?: ""
            )
        }

        override fun listModels(): List<ModelMetadataParcel> {
            requireCallerAllowed()
            return EngineController.availableModels.value.orEmpty().map { m ->
                ModelMetadataParcel(
                    path = m.path,
                    name = m.name,
                    arch = m.arch,
                    quantType = m.quantType,
                    paramCount = m.paramCount,
                    nLayers = m.nLayers,
                    contextLength = m.contextLength,
                    fileSizeBytes = m.fileSizeBytes,
                    estimatedRamBytes = m.estimatedRamBytes
                )
            }
        }

        override fun loadModel(ggufPath: String, config: EngineConfigParcel): Boolean {
            requireCallerAllowed()
            val dto = EngineConfigDto(
                mode = ExecutionMode.entries.getOrElse(config.mode) { ExecutionMode.AUTO_ROOFLINE },
                gpuBackend = GpuBackendType.entries.getOrElse(config.gpuBackend) { GpuBackendType.VULKAN },
                npuBackend = NpuBackendType.entries.getOrElse(config.npuBackend) { NpuBackendType.NONE },
                nGpuLayers = config.nGpuLayers,
                npuPrefillRatio = config.npuPrefillRatio,
                microBatchSize = config.microBatchSize,
                bigCoreAffinity = if (config.bigCoreAffinity) 0xF0 else 0,
                nThreads = config.nThreads,
                contextSize = config.contextSize,
                kvQuant = KvCacheQuant.entries.getOrElse(config.kvQuant) { KvCacheQuant.F16 },
                flashAttention = config.flashAttention,
                speculativeDecoding = config.speculativeDecoding,
                draftModelPath = config.draftModelPath
            )
            return runBlocking { EngineController.loadModel(ggufPath, dto).isSuccess }
        }

        override fun unloadModel() {
            requireCallerAllowed()
            serviceScope.launch { EngineController.unloadModel() }
        }

        override fun generate(request: InferenceRequestParcel, callback: ITokenCallback) {
            requireCallerAllowed()
            streamGeneration(request, callback)
        }

        override fun generateSharedMemory(
            request: InferenceRequestParcel,
            promptMemory: SharedMemory,
            promptByteLength: Int,
            callback: ITokenCallback
        ) {
            requireCallerAllowed()
            val decodedPrompt = try {
                SharedMemoryTransport.readUtf8(promptMemory, promptByteLength)
            } finally {
                runCatching { promptMemory.close() }
            }
            streamGeneration(request.copy(prompt = decodedPrompt), callback)
        }

        override fun cancelRequest(requestId: String) {
            requireCallerAllowed()
            serviceScope.launch { EngineController.cancelRequest(requestId) }
        }

        override fun computeEmbeddings(text: String): FloatArray {
            requireCallerAllowed()
            return runBlocking { EngineController.computeEmbeddings(text) }
        }

        override fun getSidecarsJson(): String {
            requireCallerAllowed()
            return OpenAiProtocol.json.encodeToString(EngineController.sidecars.value)
        }

        override fun loadSidecarJson(role: String, backend: String, modelPath: String): String {
            requireCallerAllowed()
            val parsedRole = runCatching { SidecarRole.valueOf(role.uppercase()) }
                .getOrDefault(SidecarRole.EMBEDDING)
            val parsedBackend = runCatching { SidecarBackend.valueOf(backend.uppercase()) }
                .getOrDefault(SidecarBackend.VULKAN)
            val result = runBlocking {
                EngineController.loadSidecar(parsedRole, parsedBackend, modelPath)
            }
            return OpenAiProtocol.json.encodeToString(result)
        }

        override fun unloadSidecar(role: String): Boolean {
            requireCallerAllowed()
            val parsedRole = runCatching { SidecarRole.valueOf(role.uppercase()) }
                .getOrDefault(SidecarRole.EMBEDDING)
            runBlocking { EngineController.unloadSidecar(parsedRole) }
            return true
        }

        override fun rerankJson(query: String, documentsJson: String, topN: Int): String {
            requireCallerAllowed()
            val docs = OpenAiProtocol.json.decodeFromString(
                ListSerializer(String.serializer()),
                documentsJson,
            )
            val result = runBlocking { EngineController.sidecarRerank(query, docs, topN) }
            return OpenAiProtocol.json.encodeToString(result)
        }

        override fun encodeAudioSharedMemory(
            audioMemory: SharedMemory,
            byteLength: Int,
            sampleRate: Int,
            isWav: Boolean,
        ): String {
            requireCallerAllowed()
            val audioBytes = try {
                if (byteLength <= 0) {
                    ByteArray(0)
                } else {
                    val buf = audioMemory.mapReadOnly()
                    try {
                        ByteArray(byteLength).also { dst -> buf.get(dst) }
                    } finally {
                        SharedMemory.unmap(buf)
                    }
                }
            } finally {
                runCatching { audioMemory.close() }
            }
            val result = runBlocking {
                EngineController.sidecarEncodeAudio(audioBytes, sampleRate, isWav)
            }
            return OpenAiProtocol.json.encodeToString(result)
        }

        override fun getSteeringStateJson(): String {
            requireCallerAllowed()
            return OpenAiProtocol.json.encodeToString(EngineController.steeringState.value)
        }

        override fun applySteeringJson(requestJson: String): String {
            requireCallerAllowed()
            val req = OpenAiProtocol.json.decodeFromString<SteeringActionRequest>(requestJson)
            return runBlocking {
                when (req.action.lowercase()) {
                    "load" -> {
                        val res = EngineController.loadSteeringVector(
                            path = req.path,
                            alpha = req.alpha,
                            layerStart = req.layerStart,
                            layerEnd = req.layerEnd,
                            normalize = req.normalize,
                            enabled = req.enabled,
                        )
                        OpenAiProtocol.json.encodeToString(res)
                    }
                    "update" -> {
                        EngineController.updateSteeringVector(
                            id = req.id,
                            alpha = req.alpha,
                            layerStart = req.layerStart,
                            layerEnd = req.layerEnd,
                            normalize = req.normalize,
                            enabled = req.enabled,
                        )
                        OpenAiProtocol.json.encodeToString(EngineController.steeringState.value)
                    }
                    "remove" -> {
                        EngineController.removeSteeringVector(req.id)
                        OpenAiProtocol.json.encodeToString(EngineController.steeringState.value)
                    }
                    "clear" -> {
                        EngineController.clearSteeringVectors()
                        OpenAiProtocol.json.encodeToString(EngineController.steeringState.value)
                    }
                    else -> OpenAiProtocol.json.encodeToString(EngineController.steeringState.value)
                }
            }
        }

        override fun probeActivationsJson(prompt: String, topK: Int, applySteering: Boolean): String {
            requireCallerAllowed()
            val result = runBlocking {
                EngineController.probeActivations(prompt, topK, applySteering)
            }
            return OpenAiProtocol.json.encodeToString(result)
        }

        /**
         * Streams generation tokens to the client callback.
         *
         * [ITokenCallback] is a `oneway` AIDL interface, so [ITokenCallback.onToken]
         * returns Unit — delivery success is signalled by the absence of a
         * [RemoteException]. A dead client therefore yields `false` here, which
         * cancels the in-flight generation inside [EngineController].
         */
        private fun streamGeneration(request: InferenceRequestParcel, callback: ITokenCallback) {
            val params = GenerationParamsDto(
                prompt = request.prompt,
                maxTokens = request.maxTokens,
                temperature = request.temperature,
                topP = request.topP,
                topK = request.topK,
                repeatPenalty = request.repeatPenalty,
                stopSequences = request.stopSequences,
                seed = request.seed
            )
            serviceScope.launch {
                try {
                    EngineController.generateStreaming(request.requestId, params) { piece, isFinal ->
                        try {
                            callback.onToken(request.requestId, piece, isFinal)
                            true
                        } catch (e: RemoteException) {
                            Log.w(TAG, "Token callback for ${request.requestId} is gone", e)
                            false
                        }
                    }.onFailure { err ->
                        try {
                            callback.onError(request.requestId, err.message ?: "generation failed")
                        } catch (_: RemoteException) {
                            // Client already disconnected; nothing left to report.
                        }
                    }
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    Log.e(TAG, "Generation failed for ${request.requestId}", e)
                    runCatching {
                        callback.onError(request.requestId, e.message ?: "generation failed")
                    }
                }
            }
        }
    }

    override fun onBind(intent: Intent?): IBinder {
        isBoundCount.incrementAndGet()
        EngineController.incrementConnectedClients()
        return binder
    }

    override fun onUnbind(intent: Intent?): Boolean {
        if (isBoundCount.decrementAndGet() >= 0) {
            EngineController.decrementConnectedClients()
        }
        // Return true so a re-binding client gets onRebind() instead of a fresh onBind().
        return true
    }

    override fun onDestroy() {
        // Drain only the binds that never saw an onUnbind(); avoids double-decrement.
        val remaining = isBoundCount.getAndSet(0).coerceAtLeast(0)
        repeat(remaining) { EngineController.decrementConnectedClients() }
        serviceScope.cancel()
        super.onDestroy()
    }
}