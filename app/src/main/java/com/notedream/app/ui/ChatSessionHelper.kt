package com.notedream.app.ui

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import java.io.BufferedReader
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL
import java.nio.charset.StandardCharsets

data class ChatUiMessage(
    val id: String,
    val role: String, // "user" | "assistant"
    val content: String,
    val isStreaming: Boolean = false,
)

data class CompactedContextInfo(
    val summary: String,
    val beforeTokens: Int,
    val afterTokens: Int,
)

data class ChatUiState(
    val messages: List<ChatUiMessage> = emptyList(),
    val compactedContext: CompactedContextInfo? = null,
    val isStreaming: Boolean = false,
    val isCompacting: Boolean = false,
    val errorMessage: String? = null,
)

sealed class SseParseResult {
    data class Delta(val text: String) : SseParseResult()
    data object Done : SseParseResult()
    data object Ignore : SseParseResult()
    data class Error(val message: String) : SseParseResult()
}

/**
 * Pure-Kotlin helper for NoteDream's text-only Chat tab.
 *
 * Strictly builds plain `{role, content}` OpenAI `/v1/chat/completions` payloads
 * with zero `tools`, `tool_choice`, or multimodal attachments.
 */
object ChatSessionHelper {

    private val json = Json {
        ignoreUnknownKeys = true
        isLenient = true
    }

    fun estimateTokens(text: String): Int {
        if (text.isEmpty()) return 0
        return ((text.length + 3) / 4).coerceAtLeast(1)
    }

    fun estimateHistoryTokens(
        compactedSummary: String?,
        messages: List<ChatUiMessage>,
        defaultSystemPrompt: String = "",
    ): Int {
        val systemTokens = if (defaultSystemPrompt.isNotBlank()) {
            estimateTokens(defaultSystemPrompt.trim())
        } else {
            0
        }
        val summaryTokens = if (!compactedSummary.isNullOrBlank()) {
            estimateTokens("Summary of prior conversation:\n$compactedSummary")
        } else {
            0
        }
        return systemTokens + summaryTokens + messages.sumOf { estimateTokens(it.content) }
    }

    fun buildMessagesPayload(
        compactedSummary: String?,
        messages: List<ChatUiMessage>,
        defaultSystemPrompt: String = "",
    ): JsonArray = buildJsonArray {
        if (defaultSystemPrompt.isNotBlank()) {
            add(
                buildJsonObject {
                    put("role", "system")
                    put("content", defaultSystemPrompt.trim())
                },
            )
        }
        if (!compactedSummary.isNullOrBlank()) {
            add(
                buildJsonObject {
                    put("role", "system")
                    put("content", "Summary of prior conversation:\n${compactedSummary.trim()}")
                },
            )
        }
        for (msg in messages) {
            if (msg.content.isNotBlank()) {
                add(
                    buildJsonObject {
                        put("role", msg.role)
                        put("content", msg.content)
                    },
                )
            }
        }
    }

    fun buildChatCompletionRequestJson(
        model: String,
        compactedSummary: String?,
        messages: List<ChatUiMessage>,
        stream: Boolean = true,
        temperature: Double = 0.7,
        maxTokens: Int = 512,
        topP: Double = 0.9,
        topK: Int = 40,
        minP: Double = 0.05,
        repeatPenalty: Double = 1.1,
        frequencyPenalty: Double = 0.0,
        presencePenalty: Double = 0.0,
        seed: Int = -1,
        defaultSystemPrompt: String = "",
    ): String {
        val payload = buildJsonObject {
            put("model", model.ifBlank { "default" })
            put("messages", buildMessagesPayload(compactedSummary, messages, defaultSystemPrompt))
            put("stream", stream)
            put("temperature", temperature)
            put("top_p", topP)
            put("top_k", topK)
            put("min_p", minP)
            put("repeat_penalty", repeatPenalty)
            put("frequency_penalty", frequencyPenalty)
            put("presence_penalty", presencePenalty)
            put("max_tokens", maxTokens)
            if (seed >= 0) {
                put("seed", seed)
            }
        }
        return json.encodeToString(JsonObject.serializer(), payload)
    }

    fun buildCompactionRequestJson(
        model: String,
        priorSummary: String?,
        messages: List<ChatUiMessage>,
    ): String {
        val transcript = buildString {
            if (!priorSummary.isNullOrBlank()) {
                append("Prior summary:\n").append(priorSummary.trim()).append("\n\n")
            }
            for (msg in messages) {
                val speaker = if (msg.role == "user") "User" else "Assistant"
                append(speaker).append(": ").append(msg.content.trim()).append('\n')
            }
        }.trim()

        val prompt = buildString {
            append("Concisely summarize the conversation below, preserving key facts, ")
            append("decisions, user preferences, and open questions.\n\n")
            append("Conversation:\n")
            append(transcript)
        }

        val compactionMessages = buildJsonArray {
            add(
                buildJsonObject {
                    put("role", "system")
                    put("content", "You summarize conversations concisely and accurately.")
                },
            )
            add(
                buildJsonObject {
                    put("role", "user")
                    put("content", prompt)
                },
            )
        }

        val payload = buildJsonObject {
            put("model", model.ifBlank { "default" })
            put("messages", compactionMessages)
            put("stream", false)
            put("temperature", 0.2)
            put("max_tokens", 256)
        }
        return json.encodeToString(JsonObject.serializer(), payload)
    }

    fun parseSseLine(rawLine: String): SseParseResult {
        val trimmed = rawLine.trim()
        if (trimmed.isEmpty() || trimmed.startsWith(":") || !trimmed.startsWith("data:")) {
            return SseParseResult.Ignore
        }
        val data = trimmed.removePrefix("data:").trim()
        if (data.isEmpty()) return SseParseResult.Ignore
        if (data == "[DONE]") return SseParseResult.Done

        val obj = runCatching { json.parseToJsonElement(data).jsonObject }.getOrNull()
            ?: return SseParseResult.Ignore

        val errorObj = obj["error"] as? JsonObject
        if (errorObj != null) {
            val msg = (errorObj["message"] as? JsonPrimitive)?.contentOrNull
                ?: "Streaming error"
            return SseParseResult.Error(msg)
        }

        val choices = obj["choices"] as? JsonArray ?: return SseParseResult.Ignore
        val firstChoice = choices.firstOrNull() as? JsonObject ?: return SseParseResult.Ignore
        val delta = firstChoice["delta"] as? JsonObject ?: return SseParseResult.Ignore
        val contentPrimitive = delta["content"] as? JsonPrimitive ?: return SseParseResult.Ignore
        if (!contentPrimitive.isString) return SseParseResult.Ignore
        val text = contentPrimitive.content
        return if (text.isNotEmpty()) SseParseResult.Delta(text) else SseParseResult.Ignore
    }

    fun parseNonStreamingCompletionText(rawJson: String): Result<String> {
        val obj = runCatching { json.parseToJsonElement(rawJson).jsonObject }.getOrNull()
            ?: return Result.failure(IllegalStateException("Invalid server JSON response"))

        val errorObj = obj["error"] as? JsonObject
        if (errorObj != null) {
            val msg = (errorObj["message"] as? JsonPrimitive)?.contentOrNull ?: "Server error"
            return Result.failure(IllegalStateException(msg))
        }

        val choices = runCatching { obj["choices"]?.jsonArray }.getOrNull()
            ?: return Result.failure(IllegalStateException("Missing choices in response"))
        val first = choices.firstOrNull() as? JsonObject
            ?: return Result.failure(IllegalStateException("Empty choices in response"))
        val messageObj = first["message"] as? JsonObject
            ?: return Result.failure(IllegalStateException("Missing message in response"))
        val content = (messageObj["content"] as? JsonPrimitive)?.contentOrNull?.trim().orEmpty()
        return if (content.isNotEmpty()) {
            Result.success(content)
        } else {
            Result.failure(IllegalStateException("Model returned an empty summary"))
        }
    }

    private fun extractHttpErrorMessage(conn: HttpURLConnection, code: Int): String {
        val errText = runCatching {
            conn.errorStream?.bufferedReader(StandardCharsets.UTF_8)?.use { it.readText() }
        }.getOrNull().orEmpty()
        if (errText.isNotBlank()) {
            val parsed = runCatching { json.parseToJsonElement(errText).jsonObject }.getOrNull()
            val msg = ((parsed?.get("error") as? JsonObject)?.get("message") as? JsonPrimitive)?.contentOrNull
            if (!msg.isNullOrBlank()) return "HTTP $code: $msg"
        }
        return "HTTP $code from local server"
    }

    suspend fun streamChatCompletion(
        port: Int,
        apiKey: String?,
        requestBodyJson: String,
        onConnectionCreated: (HttpURLConnection) -> Unit = {},
        onDelta: (String) -> Unit,
    ): Result<Unit> = withContext(Dispatchers.IO) {
        var conn: HttpURLConnection? = null
        try {
            val url = URL("http://127.0.0.1:$port/v1/chat/completions")
            conn = (url.openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                doInput = true
                useCaches = false
                connectTimeout = 10_000
                readTimeout = 120_000
                setRequestProperty("Content-Type", "application/json; charset=utf-8")
                setRequestProperty("Accept", "text/event-stream")
                if (!apiKey.isNullOrBlank()) {
                    setRequestProperty("Authorization", "Bearer $apiKey")
                }
            }
            onConnectionCreated(conn)

            OutputStreamWriter(conn.outputStream, StandardCharsets.UTF_8).use { writer ->
                writer.write(requestBodyJson)
                writer.flush()
            }

            val code = conn.responseCode
            if (code >= 400) {
                return@withContext Result.failure(IllegalStateException(extractHttpErrorMessage(conn, code)))
            }

            BufferedReader(InputStreamReader(conn.inputStream, StandardCharsets.UTF_8)).use { reader ->
                while (currentCoroutineContext().isActive) {
                    val line = reader.readLine() ?: break
                    when (val parsed = parseSseLine(line)) {
                        is SseParseResult.Delta -> onDelta(parsed.text)
                        SseParseResult.Done -> break
                        is SseParseResult.Error -> return@withContext Result.failure(IllegalStateException(parsed.message))
                        SseParseResult.Ignore -> Unit
                    }
                }
            }
            Result.success(Unit)
        } catch (ce: CancellationException) {
            throw ce
        } catch (t: Throwable) {
            if (!currentCoroutineContext().isActive) {
                Result.success(Unit)
            } else {
                Result.failure(t)
            }
        } finally {
            runCatching { conn?.disconnect() }
        }
    }

    suspend fun postChatCompletion(
        port: Int,
        apiKey: String?,
        requestBodyJson: String,
    ): Result<String> = withContext(Dispatchers.IO) {
        var conn: HttpURLConnection? = null
        try {
            val url = URL("http://127.0.0.1:$port/v1/chat/completions")
            conn = (url.openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                doInput = true
                useCaches = false
                connectTimeout = 10_000
                readTimeout = 120_000
                setRequestProperty("Content-Type", "application/json; charset=utf-8")
                setRequestProperty("Accept", "application/json")
                if (!apiKey.isNullOrBlank()) {
                    setRequestProperty("Authorization", "Bearer $apiKey")
                }
            }

            OutputStreamWriter(conn.outputStream, StandardCharsets.UTF_8).use { writer ->
                writer.write(requestBodyJson)
                writer.flush()
            }

            val code = conn.responseCode
            if (code >= 400) {
                return@withContext Result.failure(IllegalStateException(extractHttpErrorMessage(conn, code)))
            }

            val body = BufferedReader(InputStreamReader(conn.inputStream, StandardCharsets.UTF_8)).use {
                it.readText()
            }
            parseNonStreamingCompletionText(body)
        } catch (ce: CancellationException) {
            throw ce
        } catch (t: Throwable) {
            Result.failure(t)
        } finally {
            runCatching { conn?.disconnect() }
        }
    }
}
