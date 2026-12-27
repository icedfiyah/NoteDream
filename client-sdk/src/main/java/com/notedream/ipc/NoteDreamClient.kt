package com.notedream.ipc

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.IBinder
import kotlinx.coroutines.CancellableContinuation
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import kotlin.coroutines.resume

/**
 * Public Kotlin Coroutines client SDK for binding to [NoteDreamBoundService]
 * from separate on-device Android apps.
 *
 * Example:
 * ```
 * NoteDreamClient(context).use { client ->
 *     if (client.connect()) {
 *         client.streamCompletion(request).collect { token -> ... }
 *     }
 * }
 * ```
 */
class NoteDreamClient(private val context: Context) : AutoCloseable {

    companion object {
        /** Package hosting the NoteDream inference service. */
        const val SERVICE_PACKAGE: String = "com.notedream.app"

        /** Intent action used to bind to [NoteDreamBoundService]. */
        const val SERVICE_ACTION: String = "com.notedream.ipc.BIND_SERVICE"
    }

    /** Events emitted by [streamCompletion]. */
    sealed class TokenEvent {
        data class Chunk(
            val requestId: String,
            val piece: String,
            val isFinal: Boolean,
        ) : TokenEvent()

        data class Error(
            val requestId: String,
            val message: String,
        ) : TokenEvent()
    }

    @Volatile
    private var service: INoteDreamService? = null

    @Volatile
    private var bound: Boolean = false

    /**
     * The [ServiceConnection] currently registered with [Context.bindService].
     * Held so [disconnect] can unbind the *same* instance that was bound, and
     * so [connect] can cancel the binding if the timeout expires first.
     */
    @Volatile
    private var activeConnection: ServiceConnection? = null

    private fun newConnection(
        onConnected: (IBinder) -> Unit,
        onDisconnected: () -> Unit,
    ): ServiceConnection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, binder: IBinder?) {
            if (binder == null) {
                onDisconnected()
                return
            }
            service = INoteDreamService.Stub.asInterface(binder)
            bound = true
            onConnected(binder)
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            service = null
            bound = false
            onDisconnected()
        }
    }

    /**
     * Binds to `com.notedream.app.service.NoteDreamBoundService` via an
     * explicit [Intent] targeting [SERVICE_PACKAGE] with [SERVICE_ACTION],
     * suspending cleanly until `onServiceConnected` fires or [timeoutMs]
     * elapses.
     *
     * The whole bind is wrapped in [withTimeoutOrNull], so a slow or dead
     * service returns false instead of hanging; the pending binding is
     * unbound on timeout/cancellation.
     *
     * @return true if the service was bound within the timeout.
     */
    suspend fun connect(timeoutMs: Long = 5_000L): Boolean {
        if (bound && service != null) return true

        val intent = Intent(SERVICE_ACTION).setClassName(
            SERVICE_PACKAGE,
            "$SERVICE_PACKAGE.service.NoteDreamBoundService",
        )

        // The deadline must wrap the suspension, not follow it.
        return withTimeoutOrNull(timeoutMs) {
            suspendCancellableCoroutine { continuation: CancellableContinuation<Boolean> ->
                val connection = newConnection(
                    onConnected = {
                        if (continuation.isActive) continuation.resume(true)
                    },
                    onDisconnected = {
                        if (continuation.isActive) continuation.resume(false)
                    },
                )
                activeConnection = connection

                val started = runCatching {
                    context.bindService(intent, connection, Context.BIND_AUTO_CREATE)
                }.getOrDefault(false)

                if (!started) {
                    activeConnection = null
                    if (continuation.isActive) continuation.resume(false)
                    return@suspendCancellableCoroutine
                }

                continuation.invokeOnCancellation {
                    runCatching { context.unbindService(connection) }
                    if (activeConnection === connection) activeConnection = null
                    bound = false
                    service = null
                }
            }
        } ?: false
    }

    /**
     * Unbinds from the service, if currently bound. Idempotent: safe to call
     * when never connected, and safe to call from [close].
     */
    fun disconnect() {
        val connection = activeConnection
        activeConnection = null
        bound = false
        service = null
        if (connection != null) {
            runCatching { context.unbindService(connection) }
        }
    }

    override fun close() {
        disconnect()
    }

    /** @return true if the service is currently bound and usable. */
    fun isConnected(): Boolean = bound && service != null

    private fun requireService(): INoteDreamService =
        service ?: error("NoteDreamClient is not connected. Call connect() first.")

    /** Fetches engine telemetry from the service. */
    suspend fun getTelemetry(): TelemetryParcel = withContext(Dispatchers.IO) {
        requireService().getTelemetry()
    }

    /** Lists all models currently known to the engine. */
    suspend fun listModels(): List<ModelMetadataParcel> = withContext(Dispatchers.IO) {
        requireService().listModels()
    }

    /**
     * Loads a GGUF model from [ggufPath] with the given [config].
     *
     * @return true if the engine accepted and loaded the model.
     */
    suspend fun loadModel(ggufPath: String, config: EngineConfigParcel): Boolean =
        withContext(Dispatchers.IO) {
            requireService().loadModel(ggufPath, config)
        }

    /** Unloads the currently resident model and releases its KV cache. */
    suspend fun unloadModel() = withContext(Dispatchers.IO) {
        requireService().unloadModel()
    }

    /**
     * Streams a completion for [request] as a [Flow] of [TokenEvent].
     *
     * If `request.prompt` exceeds [INLINE_PROMPT_LIMIT_BYTES] (UTF-8), the
     * prompt is transferred via [SharedMemoryTransport] using
     * `generateSharedMemory()` instead of the inline `generate()` path, to
     * avoid Android Binder's 1 MB `TransactionTooLargeException`. In that case
     * the request is re-sent with an empty inline prompt and
     * `useSharedMemory = true`, so the large text is not duplicated in the
     * Binder parcel.
     *
     * The stream closes itself after the terminal `isFinal` token or an error;
     * on cancellation (awaitClose) the remote request is cancelled and any
     * shared-memory payload is closed.
     */
    fun streamCompletion(request: InferenceRequestParcel): Flow<TokenEvent> = callbackFlow {
        val service = requireService()
        val promptBytes = request.prompt.toByteArray(Charsets.UTF_8).size
        val useShared = promptBytes > INLINE_PROMPT_LIMIT_BYTES

        var payload: SharedPromptPayload? = null
        if (useShared) {
            payload = SharedMemoryTransport.writeUtf8("notedream-prompt", request.prompt)
        }

        val callback = object : ITokenCallback.Stub() {
            override fun onToken(requestId: String, piece: String, isFinal: Boolean) {
                trySend(TokenEvent.Chunk(requestId, piece, isFinal))
                if (isFinal) close()
            }

            override fun onError(requestId: String, message: String) {
                trySend(TokenEvent.Error(requestId, message))
                close()
            }
        }

        // AIDL: void generate(InferenceRequestParcel, ITokenCallback) and
        // void generateSharedMemory(InferenceRequestParcel, SharedMemory, int, ITokenCallback).
        // Both return void, so the request id comes from the request itself.
        if (useShared) {
            val shared = payload!!
            service.generateSharedMemory(
                request.copy(prompt = "", useSharedMemory = true),
                shared.sharedMemory,
                shared.byteLength,
                callback,
            )
        } else {
            service.generate(request, callback)
        }

        awaitClose {
            runCatching { service.cancelRequest(request.requestId) }
            runCatching { payload?.close() }
        }
    }

    /** Computes embeddings for [text] via the engine. */
    suspend fun computeEmbeddings(text: String): FloatArray = withContext(Dispatchers.IO) {
        requireService().computeEmbeddings(text)
    }

    suspend fun getSidecarsJson(): String = withContext(Dispatchers.IO) {
        requireService().getSidecarsJson()
    }

    suspend fun loadSidecarJson(role: String, backend: String, modelPath: String): String =
        withContext(Dispatchers.IO) {
            requireService().loadSidecarJson(role, backend, modelPath)
        }

    suspend fun unloadSidecar(role: String): Boolean = withContext(Dispatchers.IO) {
        requireService().unloadSidecar(role)
    }

    suspend fun rerankJson(query: String, documentsJson: String, topN: Int = 0): String =
        withContext(Dispatchers.IO) {
            requireService().rerankJson(query, documentsJson, topN)
        }

    suspend fun encodeAudioBytes(audioBytes: ByteArray, sampleRate: Int = 16000, isWav: Boolean = true): String =
        withContext(Dispatchers.IO) {
            val shm = android.os.SharedMemory.create("notedream-audio", audioBytes.size.coerceAtLeast(1))
            try {
                val buf = shm.mapReadWrite()
                try {
                    buf.put(audioBytes)
                } finally {
                    android.os.SharedMemory.unmap(buf)
                }
                requireService().encodeAudioSharedMemory(shm, audioBytes.size, sampleRate, isWav)
            } finally {
                runCatching { shm.close() }
            }
        }

    suspend fun getSteeringStateJson(): String = withContext(Dispatchers.IO) {
        requireService().getSteeringStateJson()
    }

    suspend fun applySteeringJson(requestJson: String): String = withContext(Dispatchers.IO) {
        requireService().applySteeringJson(requestJson)
    }

    suspend fun probeActivationsJson(prompt: String, topK: Int = 10, applySteering: Boolean = true): String =
        withContext(Dispatchers.IO) {
            requireService().probeActivationsJson(prompt, topK, applySteering)
        }
}
