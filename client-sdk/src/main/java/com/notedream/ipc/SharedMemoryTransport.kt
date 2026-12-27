package com.notedream.ipc

import android.os.SharedMemory
import android.system.OsConstants

/**
 * Large-prompt transport for NoteDream IPC.
 *
 * Android Binder transactions are capped at ~1 MB; exceeding this raises
 * [android.os.TransactionTooLargeException]. Prompts larger than
 * [INLINE_PROMPT_LIMIT_BYTES] are therefore passed via [SharedMemory]
 * (zero-copy, cross-process) instead of inline in the AIDL parcel.
 */
const val INLINE_PROMPT_LIMIT_BYTES: Int = 64 * 1024 // 64 KB threshold

/**
 * A [SharedMemory] region carrying a UTF-8 encoded prompt, plus its exact
 * byte length so the reader knows how many bytes to consume.
 *
 * Callers must [close] the payload when done (e.g. in `awaitClose` of a
 * [kotlinx.coroutines.flow.callbackFlow]) to release the mapping.
 */
data class SharedPromptPayload(
    val sharedMemory: SharedMemory,
    val byteLength: Int,
) : AutoCloseable {
    override fun close() {
        sharedMemory.close()
    }
}

/**
 * Creates and reads [SharedMemory] payloads for prompt transfer.
 */
object SharedMemoryTransport {

    /**
     * Creates a named [SharedMemory] of the given [name], writes [text]
     * encoded as UTF-8 into it, then protects it read-only so the receiving
     * process can map it zero-copy.
     *
     * [SharedMemory.create] rejects sizes <= 0, so an empty [text] still gets
     * a 1-byte region; [SharedPromptPayload.byteLength] reports the true
     * payload size (0 for empty text) so the reader decodes nothing.
     *
     * The returned [SharedPromptPayload] must be closed by the sender after
     * the receiver has mapped the region.
     */
    fun writeUtf8(name: String, text: String): SharedPromptPayload {
        val bytes = text.toByteArray(Charsets.UTF_8)
        // SharedMemory.create(name, size) throws for size <= 0; pad to 1 byte.
        val regionSize = maxOf(1, bytes.size)
        val memory = SharedMemory.create(name, regionSize)
        // Android's SharedMemory.mapReadWrite() takes no arguments.
        val buffer = memory.mapReadWrite()
        try {
            buffer.put(bytes)
        } finally {
            SharedMemory.unmap(buffer) // unmap the read-write mapping
        }
        // Freeze the region: receivers map it PROT_READ only (zero-copy sharing).
        // setProtect takes a single protection constant.
        memory.setProtect(OsConstants.PROT_READ)
        return SharedPromptPayload(memory, bytes.size)
    }

    /**
     * Maps [memory] read-only and decodes exactly [byteLength] UTF-8 bytes
     * into a [String]. The mapping is always unmapped in [finally].
     *
     * Returns "" when [byteLength] <= 0 (empty prompt), since there is
     * nothing to map or decode.
     */
    fun readUtf8(memory: SharedMemory, byteLength: Int): String {
        if (byteLength <= 0) return ""
        // Android's SharedMemory.mapReadOnly() takes no arguments.
        val buffer = memory.mapReadOnly()
        try {
            val bytes = ByteArray(byteLength)
            buffer.get(bytes)
            return String(bytes, Charsets.UTF_8)
        } finally {
            SharedMemory.unmap(buffer)
        }
    }
}
