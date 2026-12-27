package com.notedream.app.server

import com.notedream.app.data.ModelDiscoveryProfile
import com.notedream.app.data.VectorDiscoveryRepository
import com.notedream.app.interp.ValenceBenchmarks
import com.notedream.app.service.EngineController
import com.notedream.app.service.SamplingDefaults
import com.notedream.engine.ActivationProbeResultDto
import com.notedream.engine.AudioEncodeResponseDto
import com.notedream.engine.CaaExtractResultDto
import com.notedream.engine.CaaPromptPairDto
import com.notedream.engine.EngineConfigDto
import com.notedream.engine.GenerationParamsDto
import com.notedream.engine.HardwareCapabilitiesDto
import com.notedream.engine.ModelMetadataDto
import com.notedream.engine.RooflineProfileDto
import com.notedream.engine.SidecarBackend
import com.notedream.engine.SidecarRole
import com.notedream.engine.SidecarStatusDto
import com.notedream.engine.SteeringOverrideDto
import com.notedream.engine.SteeringVectorDto
import com.notedream.engine.TelemetrySnapshotDto
import io.ktor.http.ContentType
import io.ktor.http.HttpMethod
import io.ktor.http.HttpStatusCode
import io.ktor.serialization.kotlinx.json.json
import io.ktor.server.application.Application
import io.ktor.server.application.ApplicationCall
import io.ktor.server.application.install
import io.ktor.server.cio.CIO
import io.ktor.server.engine.EmbeddedServer
import io.ktor.server.engine.embeddedServer
import io.ktor.server.plugins.BadRequestException
import io.ktor.server.plugins.CannotTransformContentToTypeException
import io.ktor.server.plugins.contentnegotiation.ContentNegotiation
import io.ktor.server.plugins.cors.routing.CORS
import io.ktor.server.plugins.statuspages.StatusPages
import io.ktor.server.request.header
import io.ktor.server.request.receiveText
import io.ktor.server.response.respond
import io.ktor.server.response.respondText
import io.ktor.server.response.respondTextWriter
import io.ktor.server.routing.delete
import io.ktor.server.routing.get
import io.ktor.server.routing.post
import io.ktor.server.routing.routing
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.KSerializer
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import kotlinx.serialization.serializer
import java.io.IOException
import java.util.Base64
import java.util.logging.Logger

// ---------------------------------------------------------------------------
// OpenAI-compatible wire DTOs (strictly @Serializable — no Map<String, Any?>)
// ---------------------------------------------------------------------------

@Serializable
data class StreamOptions(
    @SerialName("include_usage") val includeUsage: Boolean? = null,
)

@Serializable
data class UsageInfo(
    @SerialName("prompt_tokens") val promptTokens: Int = 0,
    @SerialName("completion_tokens") val completionTokens: Int = 0,
    @SerialName("total_tokens") val totalTokens: Int = 0,
)

@Serializable
data class ChatMessage(
    val role: String? = "user",
    val content: JsonElement? = null,
    val name: String? = null,
    @SerialName("tool_calls") val toolCalls: JsonElement? = null,
    @SerialName("tool_call_id") val toolCallId: String? = null,
    val refusal: String? = null,
    @SerialName("reasoning_content") val reasoningContent: String? = null,
) {
    constructor(role: String, content: String) : this(
        role = role,
        content = JsonPrimitive(content),
    )

    fun normalizedRole(): String = when (val r = role?.trim()?.lowercase()) {
        null, "" -> "user"
        "developer" -> "system"
        else -> r
    }

    fun extractText(): String = OpenAiProtocol.extractTextFromElement(content)
}

@Serializable
data class ChatCompletionRequest(
    val model: String? = null,
    val messages: List<ChatMessage>? = null,
    val stream: Boolean? = null,
    @SerialName("stream_options") val streamOptions: StreamOptions? = null,
    @SerialName("max_tokens") val maxTokens: Int? = null,
    @SerialName("max_completion_tokens") val maxCompletionTokens: Int? = null,
    val temperature: Float? = null,
    @SerialName("top_p") val topP: Float? = null,
    @SerialName("top_k") val topK: Int? = null,
    @SerialName("min_p") val minP: Float? = null,
    @SerialName("repeat_penalty") val repeatPenalty: Float? = null,
    @SerialName("repetition_penalty") val repetitionPenalty: Float? = null,
    @SerialName("frequency_penalty") val frequencyPenalty: Float? = null,
    @SerialName("presence_penalty") val presencePenalty: Float? = null,
    val stop: JsonElement? = null,
    val seed: Long? = null,
    val n: Int? = null,
    val user: String? = null,
    val logprobs: Boolean? = null,
    @SerialName("top_logprobs") val topLogprobs: Int? = null,
    @SerialName("response_format") val responseFormat: JsonElement? = null,
    val tools: JsonElement? = null,
    @SerialName("tool_choice") val toolChoice: JsonElement? = null,
    @SerialName("logit_bias") val logitBias: JsonElement? = null,
    val steering: List<SteeringOverrideDto>? = null,
    @SerialName("disable_default_steering") val disableDefaultSteering: Boolean? = null,
) {
    fun resolvedMessages(): List<ChatMessage> = messages.orEmpty()

    fun isStreaming(): Boolean = stream ?: false

    fun includeUsage(): Boolean = streamOptions?.includeUsage == true

    fun resolvedMaxTokens(defaults: SamplingDefaults = SamplingDefaults()): Int =
        (maxCompletionTokens ?: maxTokens ?: defaults.maxTokens).coerceIn(1, 8192)

    fun resolvedTemperature(defaults: SamplingDefaults = SamplingDefaults()): Float =
        (temperature ?: defaults.temperature).coerceIn(0f, 5f)

    fun resolvedTopP(defaults: SamplingDefaults = SamplingDefaults()): Float =
        (topP ?: defaults.topP).coerceIn(0f, 1f)

    fun resolvedTopK(defaults: SamplingDefaults = SamplingDefaults()): Int =
        (topK ?: defaults.topK).coerceAtLeast(0)

    fun resolvedMinP(defaults: SamplingDefaults = SamplingDefaults()): Float =
        (minP ?: defaults.minP).coerceIn(0f, 1f)

    fun resolvedRepeatPenalty(defaults: SamplingDefaults = SamplingDefaults()): Float =
        (repeatPenalty ?: repetitionPenalty ?: defaults.repeatPenalty).coerceAtLeast(0.1f)

    fun resolvedFrequencyPenalty(defaults: SamplingDefaults = SamplingDefaults()): Float =
        (frequencyPenalty ?: defaults.frequencyPenalty).coerceIn(0f, 5f)

    fun resolvedPresencePenalty(defaults: SamplingDefaults = SamplingDefaults()): Float =
        (presencePenalty ?: defaults.presencePenalty).coerceIn(0f, 5f)

    fun resolvedStopSequences(): List<String> = OpenAiProtocol.extractStopSequences(stop)

    fun resolvedSeed(defaults: SamplingDefaults = SamplingDefaults()): Int =
        seed?.toInt() ?: defaults.seed

    fun resolvedSteering(): List<SteeringOverrideDto> = steering.orEmpty()

    fun resolvedDisableDefaultSteering(): Boolean = disableDefaultSteering ?: false
}

@Serializable
data class CompletionRequest(
    val model: String? = null,
    val prompt: JsonElement? = null,
    val stream: Boolean? = null,
    @SerialName("stream_options") val streamOptions: StreamOptions? = null,
    @SerialName("max_tokens") val maxTokens: Int? = null,
    val temperature: Float? = null,
    @SerialName("top_p") val topP: Float? = null,
    @SerialName("top_k") val topK: Int? = null,
    @SerialName("min_p") val minP: Float? = null,
    @SerialName("repeat_penalty") val repeatPenalty: Float? = null,
    @SerialName("repetition_penalty") val repetitionPenalty: Float? = null,
    @SerialName("frequency_penalty") val frequencyPenalty: Float? = null,
    @SerialName("presence_penalty") val presencePenalty: Float? = null,
    val stop: JsonElement? = null,
    val seed: Long? = null,
    val n: Int? = null,
    val user: String? = null,
    val suffix: String? = null,
    val echo: Boolean? = null,
    val logprobs: Int? = null,
    val steering: List<SteeringOverrideDto>? = null,
    @SerialName("disable_default_steering") val disableDefaultSteering: Boolean? = null,
) {
    fun resolvedPrompt(): String = OpenAiProtocol.extractPromptString(prompt)

    fun isStreaming(): Boolean = stream ?: false

    fun includeUsage(): Boolean = streamOptions?.includeUsage == true

    fun resolvedMaxTokens(defaults: SamplingDefaults = SamplingDefaults()): Int =
        (maxTokens ?: defaults.maxTokens).coerceIn(1, 8192)

    fun resolvedTemperature(defaults: SamplingDefaults = SamplingDefaults()): Float =
        (temperature ?: defaults.temperature).coerceIn(0f, 5f)

    fun resolvedTopP(defaults: SamplingDefaults = SamplingDefaults()): Float =
        (topP ?: defaults.topP).coerceIn(0f, 1f)

    fun resolvedTopK(defaults: SamplingDefaults = SamplingDefaults()): Int =
        (topK ?: defaults.topK).coerceAtLeast(0)

    fun resolvedMinP(defaults: SamplingDefaults = SamplingDefaults()): Float =
        (minP ?: defaults.minP).coerceIn(0f, 1f)

    fun resolvedRepeatPenalty(defaults: SamplingDefaults = SamplingDefaults()): Float =
        (repeatPenalty ?: repetitionPenalty ?: defaults.repeatPenalty).coerceAtLeast(0.1f)

    fun resolvedFrequencyPenalty(defaults: SamplingDefaults = SamplingDefaults()): Float =
        (frequencyPenalty ?: defaults.frequencyPenalty).coerceIn(0f, 5f)

    fun resolvedPresencePenalty(defaults: SamplingDefaults = SamplingDefaults()): Float =
        (presencePenalty ?: defaults.presencePenalty).coerceIn(0f, 5f)

    fun resolvedStopSequences(): List<String> = OpenAiProtocol.extractStopSequences(stop)

    fun resolvedSeed(defaults: SamplingDefaults = SamplingDefaults()): Int =
        seed?.toInt() ?: defaults.seed

    fun resolvedSteering(): List<SteeringOverrideDto> = steering.orEmpty()

    fun resolvedDisableDefaultSteering(): Boolean = disableDefaultSteering ?: false
}

@Serializable
data class EmbeddingRequest(
    val model: String? = null,
    val input: JsonElement? = null,
    @SerialName("encoding_format") val encodingFormat: String? = null,
    val dimensions: Int? = null,
    val user: String? = null,
) {
    fun inputsList(): List<String> = when (val elem = input) {
        null, is JsonNull -> emptyList()
        is JsonPrimitive -> listOf(elem.content)
        is JsonArray -> elem.mapNotNull { item ->
            if (item is JsonPrimitive && item !is JsonNull) item.content else null
        }
        else -> emptyList()
    }
}

@Serializable
data class RerankRequest(
    val model: String? = null,
    val query: String = "",
    val documents: List<String> = emptyList(),
    @SerialName("top_n") val topN: Int? = null,
    @SerialName("return_documents") val returnDocuments: Boolean? = null,
)

@Serializable
data class RerankApiEntry(
    val index: Int,
    @SerialName("relevance_score") val relevanceScore: Float,
    val document: String? = null,
)

@Serializable
data class RerankApiResponse(
    val model: String = "",
    val results: List<RerankApiEntry> = emptyList(),
)

@Serializable
data class AudioEmbedRequest(
    @SerialName("audio_base64") val audioBase64: String = "",
    val format: String? = null,
    @SerialName("sample_rate") val sampleRate: Int? = null,
)

@Serializable
data class SidecarLoadRequest(
    val role: SidecarRole = SidecarRole.EMBEDDING,
    val backend: SidecarBackend = SidecarBackend.VULKAN,
    val path: String = "",
    @SerialName("context_size") val contextSize: Int? = null,
    @SerialName("n_threads") val nThreads: Int? = null,
    @SerialName("n_gpu_layers") val nGpuLayers: Int? = null,
)

@Serializable
data class SidecarUnloadRequest(
    val role: SidecarRole = SidecarRole.EMBEDDING,
)

@Serializable
data class SteeringActionRequest(
    val action: String = "load", // "load" | "update" | "remove" | "clear"
    val id: String = "",
    val path: String = "",
    val alpha: Float = 1.0f,
    @SerialName("layer_start") val layerStart: Int = 1,
    @SerialName("layer_end") val layerEnd: Int = -1,
    val normalize: Boolean = false,
    val enabled: Boolean = true,
    @SerialName("use_rms_scaling") val useRmsScaling: Boolean? = null,
    val rho: Float? = null,
)

@Serializable
data class CaaExtractApiRequest(
    val name: String = "caa_vector",
    @SerialName("output_path") val outputPath: String = "",
    val pairs: List<CaaPromptPairDto> = emptyList(),
    @SerialName("layer_start") val layerStart: Int = 1,
    @SerialName("layer_end") val layerEnd: Int = -1,
    val normalize: Boolean = true,
    @SerialName("auto_load") val autoLoad: Boolean = true,
    @SerialName("initial_alpha") val initialAlpha: Float = 1.0f,
)

@Serializable
data class ActivationProbeApiRequest(
    val prompt: String = "",
    @SerialName("top_k") val topK: Int = 10,
    @SerialName("apply_steering") val applySteering: Boolean = true,
)

@Serializable
data class AdminLoadRequest(
    val path: String,
    val config: EngineConfigDto = EngineConfigDto(),
)

@Serializable
data class AdminConfigRequest(
    val config: EngineConfigDto = EngineConfigDto(),
)

@Serializable
data class ErrorDetail(
    val message: String,
    val type: String = "invalid_request_error",
    val param: JsonElement = JsonNull,
    val code: String? = "invalid_request",
)

@Serializable
data class ErrorEnvelope(val error: ErrorDetail)

@Serializable
data class HealthResponse(
    val status: String,
    @SerialName("model_loaded") val modelLoaded: Boolean,
    @SerialName("active_model") val activeModel: String,
    val busy: Boolean,
)

@Serializable
data class OpenAiModelEntry(
    val id: String,
    @SerialName("object") val obj: String = "model",
    val created: Long = System.currentTimeMillis() / 1000L,
    @SerialName("owned_by") val ownedBy: String = "notedream",
    val path: String = "",
    val arch: String = "",
    @SerialName("quant_type") val quantType: String = "",
    @SerialName("param_count") val paramCount: Long = 0L,
    @SerialName("context_length") val contextLength: Int = 0,
)

@Serializable
data class ModelListResponse(
    @SerialName("object") val obj: String = "list",
    val data: List<OpenAiModelEntry>,
)

@Serializable
data class MetricsResponse(
    val telemetry: TelemetrySnapshotDto,
    val hardware: HardwareCapabilitiesDto,
    val roofline: RooflineProfileDto,
    @SerialName("active_model") val activeModel: ModelMetadataDto? = null,
    @SerialName("active_config") val activeConfig: EngineConfigDto,
    @SerialName("connected_clients") val connectedClients: Int,
    @SerialName("server_url") val serverUrl: String,
    val sidecars: List<SidecarStatusDto> = emptyList(),
    @SerialName("steering_active_count") val steeringActiveCount: Int = 0,
)

@Serializable
data class ChatChoice(
    val index: Int = 0,
    val message: ChatMessage,
    @SerialName("finish_reason") val finishReason: String = "stop",
)

@Serializable
data class ChatCompletionResponse(
    val id: String,
    @SerialName("object") val obj: String = "chat.completion",
    val created: Long = System.currentTimeMillis() / 1000L,
    val model: String,
    val choices: List<ChatChoice>,
    val usage: UsageInfo? = null,
)

@Serializable
data class CompletionChoice(
    val index: Int = 0,
    val text: String,
    @SerialName("finish_reason") val finishReason: JsonElement = JsonPrimitive("stop"),
)

@Serializable
data class CompletionResponse(
    val id: String,
    @SerialName("object") val obj: String = "text_completion",
    val created: Long = System.currentTimeMillis() / 1000L,
    val model: String,
    val choices: List<CompletionChoice>,
    val usage: UsageInfo? = null,
)

@Serializable
data class EmbeddingEntry(
    @SerialName("object") val obj: String = "embedding",
    val index: Int = 0,
    val embedding: List<Float>,
)

@Serializable
data class EmbeddingResponse(
    @SerialName("object") val obj: String = "list",
    val data: List<EmbeddingEntry>,
    val model: String,
    val usage: UsageInfo? = null,
)

@Serializable
data class AdminLoadResponse(
    val loaded: Boolean,
    val model: String = "",
    val error: String = "",
)

@Serializable
data class AdminUnloadResponse(val unloaded: Boolean)

@Serializable
data class AdminAbortResponse(
    val aborted: Boolean,
    @SerialName("cancelled_request_id") val cancelledRequestId: String? = null,
)

@Serializable
data class AdminConfigResponse(
    @SerialName("config_updated") val configUpdated: Boolean,
    val config: EngineConfigDto,
)

@Serializable
data class ChatStreamDelta(
    val role: String? = null,
    val content: String? = null,
)

@Serializable
data class ChatStreamChoice(
    val index: Int = 0,
    val delta: ChatStreamDelta,
    @SerialName("finish_reason") val finishReason: JsonElement = JsonNull,
)

@Serializable
data class ChatCompletionChunk(
    val id: String,
    @SerialName("object") val obj: String = "chat.completion.chunk",
    val created: Long = System.currentTimeMillis() / 1000L,
    val model: String,
    val choices: List<ChatStreamChoice>,
    val usage: UsageInfo? = null,
)

@Serializable
data class CompletionStreamChunk(
    val id: String,
    @SerialName("object") val obj: String = "text_completion",
    val created: Long = System.currentTimeMillis() / 1000L,
    val model: String,
    val choices: List<CompletionChoice>,
    val usage: UsageInfo? = null,
)

@Serializable
private data class SseError(val error: ErrorDetail)

class InvalidJsonRequestException(message: String, cause: Throwable? = null) :
    IllegalArgumentException(message, cause)

// ---------------------------------------------------------------------------
// Pure protocol helpers — unit-testable on JVM without Android or Ktor
// ---------------------------------------------------------------------------

object OpenAiProtocol {

    const val SSE_DONE = "data: [DONE]\n\n"

    @OptIn(ExperimentalSerializationApi::class)
    val json: Json = Json {
        ignoreUnknownKeys = true
        isLenient = true
        coerceInputValues = true
        allowSpecialFloatingPointValues = true
        explicitNulls = false
        encodeDefaults = true
    }

    fun formatSseData(jsonPayload: String): String = "data: $jsonPayload\n\n"

    fun extractTextFromElement(element: JsonElement?): String = when (element) {
        null, is JsonNull -> ""
        is JsonPrimitive -> element.content
        is JsonArray -> element.mapNotNull { item ->
            when (item) {
                is JsonNull -> null
                is JsonPrimitive -> item.content.takeIf { it.isNotEmpty() }
                is JsonObject -> {
                    val str = (item["text"] as? JsonPrimitive)?.contentOrNull
                        ?: (item["input_text"] as? JsonPrimitive)?.contentOrNull
                        ?: (item["content"] as? JsonPrimitive)?.contentOrNull
                    str?.takeIf { it.isNotEmpty() }
                }
                else -> null
            }
        }.joinToString("\n")
        is JsonObject -> {
            (element["text"] as? JsonPrimitive)?.contentOrNull
                ?: (element["input_text"] as? JsonPrimitive)?.contentOrNull
                ?: (element["content"] as? JsonPrimitive)?.contentOrNull
                ?: element.toString()
        }
    }

    fun extractPromptString(element: JsonElement?): String = when (element) {
        null, is JsonNull -> ""
        is JsonPrimitive -> element.content
        is JsonArray -> element.mapNotNull { item ->
            if (item is JsonPrimitive && item !is JsonNull) item.content else null
        }.joinToString("\n")
        else -> element.toString()
    }

    fun extractStopSequences(stop: JsonElement?): List<String> = when (stop) {
        null, is JsonNull -> emptyList()
        is JsonPrimitive -> listOfNotNull(stop.contentOrNull?.takeIf { it.isNotEmpty() })
        is JsonArray -> stop.mapNotNull { item ->
            (item as? JsonPrimitive)?.takeIf { it !is JsonNull }?.contentOrNull?.takeIf { it.isNotEmpty() }
        }
        else -> emptyList()
    }

    fun estimateTokenCount(text: String): Int {
        if (text.isEmpty()) return 0
        return ((text.length + 3) / 4).coerceAtLeast(1)
    }

    fun formatPromptFromMessages(messages: List<ChatMessage>): String =
        messages.joinToString(separator = "\n") { "${it.normalizedRole()}: ${it.extractText()}" }

    fun formatChatPrompt(messages: List<ChatMessage>, arch: String): String {
        val lower = arch.lowercase()
        return when {
            lower.startsWith("qwen") -> buildString {
                for (msg in messages) {
                    append("<|im_start|>")
                    append(msg.normalizedRole())
                    append('\n')
                    append(msg.extractText())
                    append("<|im_end|>\n")
                }
                append("<|im_start|>assistant\n")
            }

            lower.startsWith("llama") -> buildString {
                append("<|begin_of_text|>")
                for (msg in messages) {
                    append("<|start_header_id|>")
                    append(msg.normalizedRole())
                    append("<|end_header_id|>\n\n")
                    append(msg.extractText())
                    append("<|eot_id|>")
                }
                append("<|start_header_id|>assistant<|end_header_id|>\n\n")
            }

            lower.startsWith("gemma") -> buildString {
                var systemPrefix = ""
                for (msg in messages) {
                    val role = msg.normalizedRole()
                    val text = msg.extractText()
                    if (role == "system") {
                        systemPrefix = if (systemPrefix.isEmpty()) text else "$systemPrefix\n$text"
                        continue
                    }
                    val mappedRole = if (role == "assistant") "model" else "user"
                    append("<start_of_turn>")
                    append(mappedRole)
                    append('\n')
                    if (mappedRole == "user" && systemPrefix.isNotEmpty()) {
                        append(systemPrefix)
                        append("\n\n")
                        systemPrefix = ""
                    }
                    append(text)
                    append("<end_of_turn>\n")
                }
                if (systemPrefix.isNotEmpty()) {
                    append("<start_of_turn>user\n")
                    append(systemPrefix)
                    append("<end_of_turn>\n")
                }
                append("<start_of_turn>model\n")
            }

            lower.startsWith("mistral") || lower.startsWith("mixtral") -> buildString {
                var systemPrefix = ""
                var inUserTurn = false
                for (msg in messages) {
                    val role = msg.normalizedRole()
                    val text = msg.extractText()
                    when (role) {
                        "system" -> {
                            systemPrefix = if (systemPrefix.isEmpty()) text else "$systemPrefix\n$text"
                        }
                        "assistant" -> {
                            if (inUserTurn) {
                                append(" [/INST] ")
                                inUserTurn = false
                            }
                            append(text)
                            append("</s>")
                        }
                        else -> {
                            if (!inUserTurn) {
                                append("[INST] ")
                                inUserTurn = true
                            } else {
                                append('\n')
                            }
                            if (systemPrefix.isNotEmpty()) {
                                append(systemPrefix)
                                append("\n\n")
                                systemPrefix = ""
                            }
                            append(text)
                        }
                    }
                }
                if (systemPrefix.isNotEmpty()) {
                    append("[INST] ")
                    append(systemPrefix)
                    append(" [/INST]")
                } else if (inUserTurn) {
                    append(" [/INST]")
                }
            }

            lower.startsWith("phi") -> buildString {
                for (msg in messages) {
                    append("<|")
                    append(msg.normalizedRole())
                    append("|>\n")
                    append(msg.extractText())
                    append("<|end|>\n")
                }
                append("<|assistant|>\n")
            }

            else -> buildString {
                append(formatPromptFromMessages(messages))
                if (messages.isNotEmpty()) append('\n')
                append("assistant:")
            }
        }
    }

    fun defaultStopSequences(arch: String): List<String> {
        val lower = arch.lowercase()
        return when {
            lower.startsWith("qwen") -> listOf("<|im_end|>", "<|endoftext|>")
            lower.startsWith("llama") -> listOf("<|eot_id|>", "<|end_of_text|>")
            lower.startsWith("gemma") -> listOf("<end_of_turn>", "<eos>")
            lower.startsWith("mistral") || lower.startsWith("mixtral") -> listOf("</s>", "[/INST]")
            lower.startsWith("phi") -> listOf("<|end|>", "<|endoftext|>")
            else -> emptyList()
        }
    }

    /**
     * Constant-time API key comparison supporting `Authorization: Bearer <key>`
     * and optional `x-api-key: <key>`.
     * When [expectedApiKey] is blank, authentication is considered open.
     */
    fun isAuthorized(
        authHeader: String?,
        expectedApiKey: String,
        apiKeyHeader: String? = null,
    ): Boolean {
        if (expectedApiKey.isBlank()) return true
        val token = extractBearerToken(authHeader) ?: apiKeyHeader?.trim()?.takeIf { it.isNotEmpty() }
            ?: return false
        if (token.length != expectedApiKey.length) return false
        var diff = 0
        for (i in token.indices) {
            diff = diff or (token[i].code xor expectedApiKey[i].code)
        }
        return diff == 0
    }

    private fun extractBearerToken(authHeader: String?): String? {
        val header = authHeader ?: return null
        val prefix = "Bearer "
        if (!header.startsWith(prefix)) return null
        return header.substring(prefix.length).trim()
    }
}

// ---------------------------------------------------------------------------
// Embedded Ktor 3.0.3 CIO Server
// ---------------------------------------------------------------------------

class OpenAiApiServer(
    private val bindHost: String = "0.0.0.0",
    private val port: Int = 8080,
    private val apiKey: String = "",
    private val requireAuthForAdmin: Boolean = true,
    private val requireAuthForAll: Boolean = false,
    private val samplingDefaultsProvider: () -> SamplingDefaults = { EngineController.samplingDefaults.value },
) {
    private val logger = Logger.getLogger("OpenAiApiServer")
    private var server: EmbeddedServer<*, *>? = null

    private fun requiresAuth(adminRoute: Boolean): Boolean =
        apiKey.isNotBlank() && (requireAuthForAll || (adminRoute && requireAuthForAdmin))

    fun start() {
        if (server != null) return
        val instance = embeddedServer(CIO, host = bindHost, port = port) { module() }
        instance.start(wait = false)
        server = instance
        EngineController.setServerState(true, "http://$bindHost:$port/v1")
    }

    fun stop() {
        val instance = server ?: return
        runCatching { instance.stop(500, 1500) }
        server = null
        EngineController.setServerState(false, "")
    }

    internal fun Application.module() {
        install(CORS) {
            anyHost()
            allowNonSimpleContentTypes = true
            allowMethod(HttpMethod.Get)
            allowMethod(HttpMethod.Post)
            allowMethod(HttpMethod.Put)
            allowMethod(HttpMethod.Delete)
            allowMethod(HttpMethod.Options)
            allowMethod(HttpMethod.Head)
            allowHeader("Authorization")
            allowHeader("Content-Type")
            allowHeader("Accept")
            allowHeader("Origin")
            allowHeader("X-API-Key")
            allowHeader("x-api-key")
            allowHeader("X-Requested-With")
            allowHeader("X-Title")
            allowHeader("HTTP-Referer")
            allowHeader("Cache-Control")
            allowHeader("User-Agent")
            allowHeader("OpenAI-Beta")
            allowHeader("OpenAI-Organization")
        }

        install(ContentNegotiation) {
            json(OpenAiProtocol.json)
        }

        install(StatusPages) {
            exception<InvalidJsonRequestException> { call, cause ->
                call.respond(
                    HttpStatusCode.BadRequest,
                    ErrorEnvelope(
                        ErrorDetail(
                            message = cause.message ?: "invalid JSON request",
                            type = "invalid_request_error",
                            param = JsonNull,
                            code = "invalid_request",
                        ),
                    ),
                )
            }
            exception<BadRequestException> { call, cause ->
                call.respond(
                    HttpStatusCode.BadRequest,
                    ErrorEnvelope(
                        ErrorDetail(
                            message = cause.message ?: "bad request",
                            type = "invalid_request_error",
                            param = JsonNull,
                            code = "invalid_request",
                        ),
                    ),
                )
            }
            exception<CannotTransformContentToTypeException> { call, cause ->
                call.respond(
                    HttpStatusCode.BadRequest,
                    ErrorEnvelope(
                        ErrorDetail(
                            message = cause.message ?: "unsupported request payload",
                            type = "invalid_request_error",
                            param = JsonNull,
                            code = "invalid_request",
                        ),
                    ),
                )
            }
            exception<SerializationException> { call, cause ->
                call.respond(
                    HttpStatusCode.BadRequest,
                    ErrorEnvelope(
                        ErrorDetail(
                            message = cause.message ?: "malformed JSON payload",
                            type = "invalid_request_error",
                            param = JsonNull,
                            code = "invalid_request",
                        ),
                    ),
                )
            }
            exception<IllegalArgumentException> { call, cause ->
                call.respond(
                    HttpStatusCode.BadRequest,
                    ErrorEnvelope(
                        ErrorDetail(
                            message = cause.message ?: "invalid request argument",
                            type = "invalid_request_error",
                            param = JsonNull,
                            code = "invalid_request",
                        ),
                    ),
                )
            }
            exception<Throwable> { call, cause ->
                call.respond(
                    HttpStatusCode.InternalServerError,
                    ErrorEnvelope(
                        ErrorDetail(
                            message = cause.message ?: cause.toString(),
                            type = "server_error",
                            param = JsonNull,
                            code = "internal_error",
                        ),
                    ),
                )
            }
        }

        routing {
            get("/health") {
                val active = EngineController.activeModel.value
                call.respond(
                    HealthResponse(
                        status = "ok",
                        modelLoaded = active != null,
                        activeModel = active?.name ?: "",
                        busy = EngineController.isBusy.value,
                    ),
                )
            }

            get("/v1/models") {
                val active = EngineController.activeModel.value
                val data = buildList {
                    active?.toOpenAiModel()?.let { add(it) }
                    EngineController.availableModels.value.forEach { model ->
                        val entry = model.toOpenAiModel()
                        if (none { it.id == entry.id }) add(entry)
                    }
                }
                call.respond(ModelListResponse(data = data))
            }

            get("/v1/metrics") {
                call.respond(
                    MetricsResponse(
                        telemetry = EngineController.telemetry.value,
                        hardware = EngineController.hardwareCapabilities.value,
                        roofline = EngineController.rooflineProfile.value,
                        activeModel = EngineController.activeModel.value,
                        activeConfig = EngineController.activeConfig.value,
                        connectedClients = EngineController.connectedClientCount.value,
                        serverUrl = EngineController.serverUrl.value,
                        sidecars = EngineController.sidecars.value,
                        steeringActiveCount = EngineController.steeringState.value.vectors.count { it.enabled },
                    ),
                )
            }

            post("/v1/chat/completions") {
                if (requiresAuth(adminRoute = false) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@post
                }
                val req = call.receiveJsonBody<ChatCompletionRequest>(logger)
                val messages = req.resolvedMessages()
                if (messages.isEmpty()) {
                    call.respondBadRequest("messages must not be empty", param = "messages")
                    return@post
                }
                val defaults = samplingDefaultsProvider()
                val effectiveMessages = if (defaults.defaultSystemPrompt.isNotBlank() &&
                    messages.none { it.normalizedRole() == "system" }
                ) {
                    listOf(ChatMessage("system", defaults.defaultSystemPrompt.trim())) + messages
                } else {
                    messages
                }
                val activeModel = EngineController.activeModel.value
                val modelName = req.model?.ifBlank { activeModel?.name ?: "" } ?: (activeModel?.name ?: "")
                val arch = activeModel?.arch ?: ""
                val prompt = OpenAiProtocol.formatChatPrompt(effectiveMessages, arch)
                val maxTokens = req.resolvedMaxTokens(defaults)
                val stops = (req.resolvedStopSequences() + OpenAiProtocol.defaultStopSequences(arch)).distinct()
                val params = GenerationParamsDto(
                    prompt = prompt,
                    maxTokens = maxTokens,
                    temperature = req.resolvedTemperature(defaults),
                    topP = req.resolvedTopP(defaults),
                    topK = req.resolvedTopK(defaults),
                    minP = req.resolvedMinP(defaults),
                    repeatPenalty = req.resolvedRepeatPenalty(defaults),
                    frequencyPenalty = req.resolvedFrequencyPenalty(defaults),
                    presencePenalty = req.resolvedPresencePenalty(defaults),
                    stopSequences = stops,
                    seed = req.resolvedSeed(defaults),
                    steeringOverrides = req.resolvedSteering(),
                    disableDefaultSteering = req.resolvedDisableDefaultSteering(),
                )
                val requestId = "chat-${System.nanoTime()}"
                val promptTokens = OpenAiProtocol.estimateTokenCount(prompt)
                if (req.isStreaming()) {
                    call.respondChatSse(
                        requestId = requestId,
                        params = params,
                        model = modelName,
                        promptTokens = promptTokens,
                        includeUsage = req.includeUsage(),
                    )
                } else {
                    val sb = StringBuilder()
                    var completionTokens = 0
                    val callJob = currentCoroutineContext()[Job]
                    val result = try {
                        EngineController.generateStreaming(requestId, params) { piece, isFinal ->
                            if (callJob?.isActive == false) {
                                EngineController.cancelRequestSync(requestId)
                                return@generateStreaming false
                            }
                            if (!isFinal && piece.isNotEmpty()) {
                                sb.append(piece)
                                completionTokens += 1
                            }
                            true
                        }
                    } catch (ce: CancellationException) {
                        EngineController.cancelRequestSync(requestId)
                        throw ce
                    } catch (io: IOException) {
                        EngineController.cancelRequestSync(requestId)
                        throw io
                    }
                    result.fold(
                        onSuccess = {
                            val finishReason = if (completionTokens >= maxTokens) "length" else "stop"
                            call.respond(
                                ChatCompletionResponse(
                                    id = "chatcmpl-$requestId",
                                    model = modelName,
                                    choices = listOf(
                                        ChatChoice(
                                            message = ChatMessage(
                                                role = "assistant",
                                                content = sb.toString(),
                                            ),
                                            finishReason = finishReason,
                                        ),
                                    ),
                                    usage = UsageInfo(
                                        promptTokens = promptTokens,
                                        completionTokens = completionTokens,
                                        totalTokens = promptTokens + completionTokens,
                                    ),
                                ),
                            )
                        },
                        onFailure = { err ->
                            call.respond(
                                HttpStatusCode.ServiceUnavailable,
                                ErrorEnvelope(
                                    ErrorDetail(
                                        message = err.message ?: "generation failed",
                                        type = "server_error",
                                        param = JsonNull,
                                        code = "engine_unavailable",
                                    ),
                                ),
                            )
                        },
                    )
                }
            }

            post("/v1/completions") {
                if (requiresAuth(adminRoute = false) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@post
                }
                val req = call.receiveJsonBody<CompletionRequest>(logger)
                val defaults = samplingDefaultsProvider()
                val modelName = req.model?.ifBlank { EngineController.activeModel.value?.name ?: "" }
                    ?: (EngineController.activeModel.value?.name ?: "")
                val prompt = req.resolvedPrompt()
                val maxTokens = req.resolvedMaxTokens(defaults)
                val params = GenerationParamsDto(
                    prompt = prompt,
                    maxTokens = maxTokens,
                    temperature = req.resolvedTemperature(defaults),
                    topP = req.resolvedTopP(defaults),
                    topK = req.resolvedTopK(defaults),
                    minP = req.resolvedMinP(defaults),
                    repeatPenalty = req.resolvedRepeatPenalty(defaults),
                    frequencyPenalty = req.resolvedFrequencyPenalty(defaults),
                    presencePenalty = req.resolvedPresencePenalty(defaults),
                    stopSequences = req.resolvedStopSequences(),
                    seed = req.resolvedSeed(defaults),
                    steeringOverrides = req.resolvedSteering(),
                    disableDefaultSteering = req.resolvedDisableDefaultSteering(),
                )
                val requestId = "cmpl-${System.nanoTime()}"
                val promptTokens = OpenAiProtocol.estimateTokenCount(prompt)
                if (req.isStreaming()) {
                    call.respondCompletionSse(
                        requestId = requestId,
                        params = params,
                        model = modelName,
                        promptTokens = promptTokens,
                        includeUsage = req.includeUsage(),
                    )
                } else {
                    val sb = StringBuilder()
                    var completionTokens = 0
                    val callJob = currentCoroutineContext()[Job]
                    val result = try {
                        EngineController.generateStreaming(requestId, params) { piece, isFinal ->
                            if (callJob?.isActive == false) {
                                EngineController.cancelRequestSync(requestId)
                                return@generateStreaming false
                            }
                            if (!isFinal && piece.isNotEmpty()) {
                                sb.append(piece)
                                completionTokens += 1
                            }
                            true
                        }
                    } catch (ce: CancellationException) {
                        EngineController.cancelRequestSync(requestId)
                        throw ce
                    } catch (io: IOException) {
                        EngineController.cancelRequestSync(requestId)
                        throw io
                    }
                    result.fold(
                        onSuccess = {
                            val finishReason = if (completionTokens >= maxTokens) "length" else "stop"
                            call.respond(
                                CompletionResponse(
                                    id = requestId,
                                    model = modelName,
                                    choices = listOf(
                                        CompletionChoice(
                                            text = sb.toString(),
                                            finishReason = JsonPrimitive(finishReason),
                                        ),
                                    ),
                                    usage = UsageInfo(
                                        promptTokens = promptTokens,
                                        completionTokens = completionTokens,
                                        totalTokens = promptTokens + completionTokens,
                                    ),
                                ),
                            )
                        },
                        onFailure = { err ->
                            call.respond(
                                HttpStatusCode.ServiceUnavailable,
                                ErrorEnvelope(
                                    ErrorDetail(
                                        message = err.message ?: "generation failed",
                                        type = "server_error",
                                        param = JsonNull,
                                        code = "engine_unavailable",
                                    ),
                                ),
                            )
                        },
                    )
                }
            }

            post("/v1/embeddings") {
                if (requiresAuth(adminRoute = false) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@post
                }
                val req = call.receiveJsonBody<EmbeddingRequest>(logger)
                val inputs = req.inputsList()
                if (inputs.isEmpty()) {
                    call.respondBadRequest("input must not be empty", param = "input")
                    return@post
                }
                val embedSidecar = EngineController.sidecars.value.firstOrNull {
                    it.role == SidecarRole.EMBEDDING && it.loaded
                }
                val modelName = req.model?.ifBlank {
                    embedSidecar?.modelName ?: EngineController.activeModel.value?.name ?: ""
                } ?: (embedSidecar?.modelName ?: EngineController.activeModel.value?.name ?: "")
                val vectors = EngineController.computeEmbeddingsBatch(inputs)
                val promptTokens = inputs.sumOf { OpenAiProtocol.estimateTokenCount(it) }
                call.respond(
                    EmbeddingResponse(
                        data = vectors.mapIndexed { idx, vec ->
                            EmbeddingEntry(index = idx, embedding = vec.toList())
                        },
                        model = modelName,
                        usage = UsageInfo(
                            promptTokens = promptTokens,
                            completionTokens = 0,
                            totalTokens = promptTokens,
                        ),
                    ),
                )
            }

            post("/v1/rerank") {
                if (requiresAuth(adminRoute = false) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@post
                }
                val req = call.receiveJsonBody<RerankRequest>(logger)
                val rerankRes = EngineController.sidecarRerank(req.query, req.documents, req.topN ?: 0)
                if (!rerankRes.ok) {
                    call.respond(
                        HttpStatusCode.ServiceUnavailable,
                        ErrorEnvelope(
                            ErrorDetail(
                                message = rerankRes.error.ifBlank { "reranker sidecar unavailable" },
                                type = "server_error",
                                code = "sidecar_unavailable",
                            ),
                        ),
                    )
                    return@post
                }
                val modelName = req.model?.ifBlank {
                    EngineController.sidecars.value.firstOrNull { it.role == SidecarRole.RERANKER }?.modelName
                        ?: "reranker"
                } ?: (EngineController.sidecars.value.firstOrNull { it.role == SidecarRole.RERANKER }?.modelName
                    ?: "reranker")
                val returnDocs = req.returnDocuments ?: true
                call.respond(
                    RerankApiResponse(
                        model = modelName,
                        results = rerankRes.results.map { r ->
                            RerankApiEntry(
                                index = r.index,
                                relevanceScore = r.score,
                                document = if (returnDocs) req.documents.getOrNull(r.index) else null,
                            )
                        },
                    ),
                )
            }

            post("/v1/audio/embeddings") {
                if (requiresAuth(adminRoute = false) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@post
                }
                val req = call.receiveJsonBody<AudioEmbedRequest>(logger)
                val bytes = runCatching { Base64.getDecoder().decode(req.audioBase64) }.getOrNull()
                if (bytes == null || bytes.isEmpty()) {
                    call.respondBadRequest("invalid audio_base64", param = "audio_base64")
                    return@post
                }
                val res = EngineController.sidecarEncodeAudio(
                    audioBytes = bytes,
                    sampleRate = req.sampleRate ?: 16000,
                    isWav = (req.format ?: "wav").equals("wav", ignoreCase = true),
                )
                if (!res.ok) {
                    call.respond(
                        HttpStatusCode.ServiceUnavailable,
                        ErrorEnvelope(
                            ErrorDetail(
                                message = res.error,
                                type = "server_error",
                                code = "sidecar_unavailable",
                            ),
                        ),
                    )
                    return@post
                }
                call.respond(res)
            }

            get("/v1/admin/sidecars") {
                if (requiresAuth(adminRoute = true) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@get
                }
                call.respond(EngineController.refreshSidecars())
            }

            post("/v1/admin/sidecars/load") {
                if (requiresAuth(adminRoute = true) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@post
                }
                val req = call.receiveJsonBody<SidecarLoadRequest>(logger)
                val res = EngineController.loadSidecar(
                    role = req.role,
                    backend = req.backend,
                    modelPath = req.path,
                    contextSize = req.contextSize ?: 512,
                    nThreads = req.nThreads ?: 4,
                    nGpuLayers = req.nGpuLayers ?: 99,
                )
                if (res.ok) {
                    call.respond(res)
                } else {
                    call.respond(HttpStatusCode.InternalServerError, res)
                }
            }

            post("/v1/admin/sidecars/unload") {
                if (requiresAuth(adminRoute = true) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@post
                }
                val req = call.receiveJsonBody<SidecarUnloadRequest>(logger)
                EngineController.unloadSidecar(req.role)
                call.respond(EngineController.refreshSidecars())
            }

            get("/v1/interpretability/steering") {
                if (requiresAuth(adminRoute = false) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@get
                }
                call.respond(EngineController.refreshSteeringState())
            }

            post("/v1/interpretability/steering") {
                if (requiresAuth(adminRoute = true) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@post
                }
                val req = call.receiveJsonBody<SteeringActionRequest>(logger)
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
                        call.respond(res)
                    }
                    "update" -> {
                        if (req.useRmsScaling != null || req.rho != null) {
                            val existing = EngineController.steeringState.value.vectors
                                .firstOrNull { it.id == req.id || it.name == req.id }
                            EngineController.updateSteeringVectorExtended(
                                id = req.id,
                                alpha = req.alpha,
                                layerStart = req.layerStart,
                                layerEnd = req.layerEnd,
                                normalize = req.normalize,
                                enabled = req.enabled,
                                useRmsScaling = req.useRmsScaling ?: existing?.useRmsScaling ?: false,
                                rho = req.rho ?: existing?.rho ?: 0.30f,
                            )
                        } else {
                            EngineController.updateSteeringVector(
                                id = req.id,
                                alpha = req.alpha,
                                layerStart = req.layerStart,
                                layerEnd = req.layerEnd,
                                normalize = req.normalize,
                                enabled = req.enabled,
                            )
                        }
                        call.respond(EngineController.refreshSteeringState())
                    }
                    "remove" -> {
                        EngineController.removeSteeringVector(req.id)
                        call.respond(EngineController.refreshSteeringState())
                    }
                    "clear" -> {
                        EngineController.clearSteeringVectors()
                        call.respond(EngineController.refreshSteeringState())
                    }
                    else -> call.respondBadRequest("unknown steering action", param = "action")
                }
            }

            delete("/v1/interpretability/steering") {
                if (requiresAuth(adminRoute = true) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@delete
                }
                EngineController.clearSteeringVectors()
                call.respond(EngineController.refreshSteeringState())
            }

            post("/v1/interpretability/extract_caa") {
                if (requiresAuth(adminRoute = true) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@post
                }
                val req = call.receiveJsonBody<CaaExtractApiRequest>(logger)
                val outPath = req.outputPath.ifBlank {
                    "/sdcard/Android/data/com.notedream.app/files/steering/${req.name.replace(Regex("[^a-zA-Z0-9._-]"), "_")}.gguf"
                }
                java.io.File(outPath).parentFile?.mkdirs()
                val res = EngineController.extractCaaVector(
                    name = req.name,
                    outputPath = outPath,
                    pairs = req.pairs,
                    layerStart = req.layerStart,
                    layerEnd = req.layerEnd,
                    normalize = req.normalize,
                    autoLoad = req.autoLoad,
                    initialAlpha = req.initialAlpha,
                )
                if (res.ok) call.respond(res) else call.respond(HttpStatusCode.InternalServerError, res)
            }

            post("/v1/interpretability/probe") {
                if (requiresAuth(adminRoute = false) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@post
                }
                val req = call.receiveJsonBody<ActivationProbeApiRequest>(logger)
                val res = EngineController.probeActivations(req.prompt, req.topK, req.applySteering)
                if (res.ok) call.respond(res) else call.respond(HttpStatusCode.ServiceUnavailable, res)
            }

            get("/v1/interpretability/last_probe") {
                if (requiresAuth(adminRoute = false) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@get
                }
                val snap = EngineController.lastProbe.value
                if (snap == null) {
                    call.respond(
                        HttpStatusCode.NotFound,
                        ErrorEnvelope(
                            ErrorDetail(
                                message = "no probe captured yet",
                                type = "invalid_request_error",
                                code = "not_found",
                            ),
                        ),
                    )
                } else {
                    call.respond(snap)
                }
            }

            get("/v1/interpretability/benchmarks") {
                if (requiresAuth(adminRoute = false) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@get
                }
                val pack = call.request.queryParameters["pack"]
                val steeringDir = EngineController.getExperimentRepository().steeringDir()
                val activeMeta = EngineController.activeModel.value
                val modelSteeringDir = activeMeta?.let {
                    EngineController.getDiscoveryRepository().modelSteeringDir(
                        VectorDiscoveryRepository.computeModelKey(it),
                    )
                }
                val catalog = ValenceBenchmarks.benchmarksCatalogJson(pack, steeringDir, modelSteeringDir)
                val ok = (catalog["ok"] as? JsonPrimitive)?.booleanOrNull ?: false
                val status = if (ok) HttpStatusCode.OK else HttpStatusCode.NotFound
                call.respondText(
                    OpenAiProtocol.json.encodeToString(JsonObject.serializer(), catalog),
                    ContentType.Application.Json,
                    status,
                )
            }

            get("/v1/interpretability/discovery_profile") {
                if (requiresAuth(adminRoute = false) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@get
                }
                val activeMeta = EngineController.activeModel.value
                if (activeMeta == null) {
                    val emptyObj = buildJsonObject {
                        put("discovered", false)
                        put("model_key", "")
                    }
                    call.respondText(
                        OpenAiProtocol.json.encodeToString(JsonObject.serializer(), emptyObj),
                        ContentType.Application.Json,
                        HttpStatusCode.OK,
                    )
                    return@get
                }
                val modelKey = VectorDiscoveryRepository.computeModelKey(activeMeta)
                val profile = EngineController.refreshActiveDiscoveryProfile()
                if (profile == null) {
                    val missingObj = buildJsonObject {
                        put("discovered", false)
                        put("model_key", modelKey)
                    }
                    call.respondText(
                        OpenAiProtocol.json.encodeToString(JsonObject.serializer(), missingObj),
                        ContentType.Application.Json,
                        HttpStatusCode.OK,
                    )
                } else {
                    val profileEl = OpenAiProtocol.json.encodeToJsonElement(ModelDiscoveryProfile.serializer(), profile).jsonObject
                    val out = JsonObject(
                        profileEl.toMutableMap().apply {
                            put("discovered", JsonPrimitive(profile.vectors.isNotEmpty()))
                        },
                    )
                    call.respondText(
                        OpenAiProtocol.json.encodeToString(JsonObject.serializer(), out),
                        ContentType.Application.Json,
                        HttpStatusCode.OK,
                    )
                }
            }

            post("/v1/interpretability/auto_discover") {
                if (requiresAuth(adminRoute = true) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@post
                }
                val rawText = runCatching { call.receiveText() }.getOrDefault("")
                val reqObj = if (rawText.isBlank()) {
                    JsonObject(emptyMap())
                } else {
                    runCatching { OpenAiProtocol.json.parseToJsonElement(rawText).jsonObject }.getOrElse { e ->
                        throw InvalidJsonRequestException("Malformed JSON object: ${e.message ?: "invalid syntax"}", e)
                    }
                }
                if (EngineController.activeModel.value == null) {
                    call.respondModelNotLoaded()
                    return@post
                }
                val force = (reqObj["force"] as? JsonPrimitive)?.booleanOrNull ?: false
                val includeControls = (reqObj["include_controls"] as? JsonPrimitive)?.booleanOrNull ?: true
                val calibrateDose = (reqObj["calibrate_dose"] as? JsonPrimitive)?.booleanOrNull ?: true
                val presets = (reqObj["presets"] as? JsonArray)
                    ?.mapNotNull { (it as? JsonPrimitive)?.contentOrNull?.takeIf { s -> s.isNotBlank() } }
                    ?.toSet()
                val profile = EngineController.autoDiscoverVectorsForActiveModel(
                    forceRediscover = force,
                    includeResearchControls = includeControls,
                    calibrateDose = calibrateDose,
                    presetFilter = presets,
                )
                if (profile == null) {
                    call.respondModelNotLoaded()
                    return@post
                }
                val profileEl = OpenAiProtocol.json.encodeToJsonElement(ModelDiscoveryProfile.serializer(), profile).jsonObject
                val out = JsonObject(
                    profileEl.toMutableMap().apply {
                        put("ok", JsonPrimitive(true))
                        put("discovered", JsonPrimitive(profile.vectors.isNotEmpty()))
                    },
                )
                call.respondText(
                    OpenAiProtocol.json.encodeToString(JsonObject.serializer(), out),
                    ContentType.Application.Json,
                    HttpStatusCode.OK,
                )
            }

            post("/v1/interpretability/extract_valence") {
                if (requiresAuth(adminRoute = true) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@post
                }
                val reqObj = call.receiveJsonObject(logger)
                val preset = (reqObj["preset"] as? JsonPrimitive)?.contentOrNull?.takeIf { it.isNotBlank() }
                if (preset != null && !ValenceBenchmarks.corpusPacks.containsKey(preset) &&
                    (!reqObj.containsKey("positive_passages") || !reqObj.containsKey("negative_passages"))
                ) {
                    call.respondBadRequest("unknown benchmark preset: $preset", param = "preset")
                    return@post
                }
                if (EngineController.activeModel.value == null) {
                    call.respondModelNotLoaded()
                    return@post
                }
                val rawReq = OpenAiProtocol.json.encodeToString(JsonObject.serializer(), reqObj)
                val resultJson = EngineController.extractContrastiveValence(rawReq)
                call.respondInterpJson(resultJson)
            }

            post("/v1/interpretability/kv_persistence") {
                if (requiresAuth(adminRoute = true) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@post
                }
                val reqObj = call.receiveJsonObject(logger)
                val preset = (reqObj["preset"] as? JsonPrimitive)?.contentOrNull?.takeIf { it.isNotBlank() }
                val validPresets = setOf("fixed_text", "bare", "third_person_maya", "maya")
                if (preset != null && preset.lowercase() !in validPresets &&
                    (!reqObj.containsKey("segments") || !reqObj.containsKey("probes"))
                ) {
                    call.respondBadRequest("unknown kv_persistence preset: $preset", param = "preset")
                    return@post
                }
                if (EngineController.activeModel.value == null) {
                    call.respondModelNotLoaded()
                    return@post
                }
                val rawReq = OpenAiProtocol.json.encodeToString(JsonObject.serializer(), reqObj)
                val resultJson = EngineController.runKvPersistence(rawReq)
                call.respondInterpJson(resultJson)
            }

            post("/v1/interpretability/kv_persistence_suite") {
                if (requiresAuth(adminRoute = true) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@post
                }
                val reqObj = call.receiveJsonObject(logger)
                val vectorId = (reqObj["vector_id"] as? JsonPrimitive)?.contentOrNull?.trim().orEmpty()
                if (vectorId.isBlank()) {
                    call.respondBadRequest("vector_id is required", param = "vector_id")
                    return@post
                }
                val design = ((reqObj["design"] ?: reqObj["preset"]) as? JsonPrimitive)?.contentOrNull?.takeIf { it.isNotBlank() }
                val validPresets = setOf("fixed_text", "bare", "third_person_maya", "maya")
                if (design != null && design.lowercase() !in validPresets) {
                    call.respondBadRequest("unknown kv_persistence_suite design: $design", param = "design")
                    return@post
                }
                if (EngineController.activeModel.value == null) {
                    call.respondModelNotLoaded()
                    return@post
                }
                val rawReq = OpenAiProtocol.json.encodeToString(JsonObject.serializer(), reqObj)
                val resultJson = EngineController.runKvPersistenceSuite(rawReq)
                call.respondInterpJson(resultJson)
            }

            post("/v1/interpretability/logit_lens") {
                if (requiresAuth(adminRoute = false) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@post
                }
                val reqObj = call.receiveJsonObject(logger)
                if (EngineController.activeModel.value == null) {
                    call.respondModelNotLoaded()
                    return@post
                }
                val rawReq = OpenAiProtocol.json.encodeToString(JsonObject.serializer(), reqObj)
                val resultJson = EngineController.probeLogitLens(rawReq)
                call.respondInterpJson(resultJson)
            }

            post("/v1/interpretability/vector_geometry") {
                if (requiresAuth(adminRoute = false) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@post
                }
                val reqObj = call.receiveJsonObject(logger)
                if (EngineController.activeModel.value == null) {
                    call.respondModelNotLoaded()
                    return@post
                }
                val rawReq = OpenAiProtocol.json.encodeToString(JsonObject.serializer(), reqObj)
                val resultJson = EngineController.analyzeVectorGeometry(rawReq)
                call.respondInterpJson(resultJson)
            }

            post("/v1/interpretability/calibrate_dose") {
                if (requiresAuth(adminRoute = true) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@post
                }
                val reqObj = call.receiveJsonObject(logger)
                if (EngineController.activeModel.value == null) {
                    call.respondModelNotLoaded()
                    return@post
                }
                val rawReq = OpenAiProtocol.json.encodeToString(JsonObject.serializer(), reqObj)
                val resultJson = EngineController.calibrateDose(rawReq)
                call.respondInterpJson(resultJson)
            }

            get("/v1/interpretability/experiments") {
                if (requiresAuth(adminRoute = false) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@get
                }
                val limit = call.request.queryParameters["limit"]?.toIntOrNull()?.coerceIn(1, 200) ?: 50
                val runs = EngineController.listExperiments(limit)
                call.respond(runs)
            }

            get("/v1/interpretability/experiments/{id}") {
                if (requiresAuth(adminRoute = false) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@get
                }
                val id = call.parameters["id"].orEmpty()
                val raw = EngineController.getExperimentJson(id)
                if (raw == null) {
                    call.respond(
                        HttpStatusCode.NotFound,
                        ErrorEnvelope(
                            ErrorDetail(
                                message = "experiment not found: $id",
                                type = "invalid_request_error",
                                code = "not_found",
                            ),
                        ),
                    )
                } else {
                    call.respondText(raw, ContentType.Application.Json, HttpStatusCode.OK)
                }
            }

            post("/v1/admin/load") {
                if (requiresAuth(adminRoute = true) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@post
                }
                val req = call.receiveJsonBody<AdminLoadRequest>(logger)
                EngineController.loadModel(req.path, req.config).fold(
                    onSuccess = { meta ->
                        call.respond(AdminLoadResponse(loaded = true, model = meta.name))
                    },
                    onFailure = { err ->
                        call.respond(
                            HttpStatusCode.InternalServerError,
                            AdminLoadResponse(loaded = false, error = err.message ?: "load failed"),
                        )
                    },
                )
            }

            post("/v1/admin/unload") {
                if (requiresAuth(adminRoute = true) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@post
                }
                EngineController.unloadModel()
                call.respond(AdminUnloadResponse(unloaded = true))
            }

            post("/v1/admin/config") {
                if (requiresAuth(adminRoute = true) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@post
                }
                val req = call.receiveJsonBody<AdminConfigRequest>(logger)
                EngineController.updateConfig(req.config)
                call.respond(
                    AdminConfigResponse(
                        configUpdated = true,
                        config = EngineController.activeConfig.value,
                    ),
                )
            }

            post("/v1/admin/calibrate") {
                if (requiresAuth(adminRoute = true) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@post
                }
                val profile = EngineController.runRooflineCalibration()
                call.respond(profile)
            }

            post("/v1/admin/abort") {
                if (requiresAuth(adminRoute = true) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@post
                }
                val activeId = EngineController.activeRequestId.value
                val aborted = EngineController.abortGeneration()
                call.respond(AdminAbortResponse(aborted = aborted, cancelledRequestId = activeId))
            }

            delete("/v1/admin/model") {
                if (requiresAuth(adminRoute = true) && !call.isAuthorized(apiKey)) {
                    call.respondUnauthorized()
                    return@delete
                }
                EngineController.unloadModel()
                call.respond(AdminUnloadResponse(unloaded = true))
            }
        }
    }
}

private suspend inline fun <reified T> ApplicationCall.receiveJsonBody(logger: Logger): T {
    val raw = try {
        receiveText()
    } catch (e: Throwable) {
        logger.warning("Failed reading request body: ${e.message}")
        throw InvalidJsonRequestException("Unable to read request body: ${e.message ?: "unknown"}", e)
    }
    if (raw.isBlank()) {
        throw InvalidJsonRequestException("Request body must not be empty")
    }
    return decodeJsonBody(raw, serializer<T>(), logger)
}

private suspend fun ApplicationCall.receiveJsonObject(logger: Logger): JsonObject {
    val raw = try {
        receiveText()
    } catch (e: Throwable) {
        logger.warning("Failed reading request body: ${e.message}")
        throw InvalidJsonRequestException("Unable to read request body: ${e.message ?: "unknown"}", e)
    }
    if (raw.isBlank()) {
        throw InvalidJsonRequestException("Request body must not be empty")
    }
    return try {
        OpenAiProtocol.json.parseToJsonElement(raw).jsonObject
    } catch (e: Throwable) {
        val snippet = raw.replace(Regex("[\\r\\n]+"), " ").take(240)
        logger.warning("JSON object decode failed (${e.message}); payload snippet=$snippet")
        throw InvalidJsonRequestException("Malformed JSON object: ${e.message ?: "invalid syntax"}", e)
    }
}

private suspend fun ApplicationCall.respondModelNotLoaded() {
    respond(
        HttpStatusCode.ServiceUnavailable,
        ErrorEnvelope(
            ErrorDetail(
                message = "no primary model loaded",
                type = "server_error",
                param = JsonNull,
                code = "model_not_loaded",
            ),
        ),
    )
}

private suspend fun ApplicationCall.respondInterpJson(resultJson: String) {
    val ok = runCatching {
        (OpenAiProtocol.json.parseToJsonElement(resultJson).jsonObject["ok"] as? JsonPrimitive)?.booleanOrNull
    }.getOrNull() ?: false
    val status = if (ok) HttpStatusCode.OK else HttpStatusCode.BadRequest
    respondText(resultJson, ContentType.Application.Json, status)
}

private fun <T> decodeJsonBody(
    raw: String,
    deserializer: KSerializer<T>,
    logger: Logger,
): T {
    return try {
        OpenAiProtocol.json.decodeFromString(deserializer, raw)
    } catch (e: SerializationException) {
        val snippet = raw.replace(Regex("[\\r\\n]+"), " ").take(240)
        logger.warning("JSON decode failed (${e.message}); payload snippet=$snippet")
        throw InvalidJsonRequestException("Malformed JSON request: ${e.message ?: "invalid syntax"}", e)
    } catch (e: IllegalArgumentException) {
        val snippet = raw.replace(Regex("[\\r\\n]+"), " ").take(240)
        logger.warning("JSON argument error (${e.message}); payload snippet=$snippet")
        throw InvalidJsonRequestException("Invalid JSON request: ${e.message ?: "bad argument"}", e)
    }
}

private fun ApplicationCall.isAuthorized(expectedApiKey: String): Boolean =
    OpenAiProtocol.isAuthorized(
        authHeader = request.header("Authorization"),
        expectedApiKey = expectedApiKey,
        apiKeyHeader = request.header("x-api-key"),
    )

private suspend fun ApplicationCall.respondUnauthorized() {
    respond(
        HttpStatusCode.Unauthorized,
        ErrorEnvelope(
            ErrorDetail(
                message = "unauthorized",
                type = "authentication_error",
                param = JsonNull,
                code = "invalid_api_key",
            ),
        ),
    )
}

private suspend fun ApplicationCall.respondBadRequest(message: String, param: String? = null) {
    respond(
        HttpStatusCode.BadRequest,
        ErrorEnvelope(
            ErrorDetail(
                message = message,
                type = "invalid_request_error",
                param = param?.let { JsonPrimitive(it) } ?: JsonNull,
                code = "invalid_request",
            ),
        ),
    )
}

private suspend fun ApplicationCall.respondChatSse(
    requestId: String,
    params: GenerationParamsDto,
    model: String,
    promptTokens: Int,
    includeUsage: Boolean,
) {
    val createdSec = System.currentTimeMillis() / 1000L
    val chunkId = "chatcmpl-$requestId"
    respondTextWriter(contentType = ContentType.Text.EventStream) {
        var sentRole = false
        var completionTokens = 0
        fun sendRoleChunkIfNeeded() {
            if (!sentRole) {
                sentRole = true
                val roleChunk = ChatCompletionChunk(
                    id = chunkId,
                    created = createdSec,
                    model = model,
                    choices = listOf(
                        ChatStreamChoice(
                            delta = ChatStreamDelta(role = "assistant", content = ""),
                            finishReason = JsonNull,
                        ),
                    ),
                )
                write(
                    OpenAiProtocol.formatSseData(
                        OpenAiProtocol.json.encodeToString(ChatCompletionChunk.serializer(), roleChunk),
                    ),
                )
            }
        }
        val callJob = currentCoroutineContext()[Job]
        val genResult = try {
            EngineController.generateStreaming(requestId, params) { piece, isFinal ->
                if (callJob?.isActive == false) {
                    EngineController.cancelRequestSync(requestId)
                    return@generateStreaming false
                }
                try {
                    sendRoleChunkIfNeeded()
                    if (!isFinal) {
                        if (piece.isNotEmpty()) {
                            completionTokens += 1
                            val contentChunk = ChatCompletionChunk(
                                id = chunkId,
                                created = createdSec,
                                model = model,
                                choices = listOf(
                                    ChatStreamChoice(
                                        delta = ChatStreamDelta(content = piece),
                                        finishReason = JsonNull,
                                    ),
                                ),
                            )
                            write(
                                OpenAiProtocol.formatSseData(
                                    OpenAiProtocol.json.encodeToString(ChatCompletionChunk.serializer(), contentChunk),
                                ),
                            )
                        }
                    } else {
                        if (piece.isNotEmpty()) {
                            completionTokens += 1
                            val tailChunk = ChatCompletionChunk(
                                id = chunkId,
                                created = createdSec,
                                model = model,
                                choices = listOf(
                                    ChatStreamChoice(
                                        delta = ChatStreamDelta(content = piece),
                                        finishReason = JsonNull,
                                    ),
                                ),
                            )
                            write(
                                OpenAiProtocol.formatSseData(
                                    OpenAiProtocol.json.encodeToString(ChatCompletionChunk.serializer(), tailChunk),
                                ),
                            )
                        }
                        val finishReason = if (completionTokens >= params.maxTokens) "length" else "stop"
                        val finalChunk = ChatCompletionChunk(
                            id = chunkId,
                            created = createdSec,
                            model = model,
                            choices = listOf(
                                ChatStreamChoice(
                                    delta = ChatStreamDelta(),
                                    finishReason = JsonPrimitive(finishReason),
                                ),
                            ),
                        )
                        write(
                            OpenAiProtocol.formatSseData(
                                OpenAiProtocol.json.encodeToString(ChatCompletionChunk.serializer(), finalChunk),
                            ),
                        )
                        if (includeUsage) {
                            val usageChunk = ChatCompletionChunk(
                                id = chunkId,
                                created = createdSec,
                                model = model,
                                choices = emptyList(),
                                usage = UsageInfo(
                                    promptTokens = promptTokens,
                                    completionTokens = completionTokens,
                                    totalTokens = promptTokens + completionTokens,
                                ),
                            )
                            write(
                                OpenAiProtocol.formatSseData(
                                    OpenAiProtocol.json.encodeToString(ChatCompletionChunk.serializer(), usageChunk),
                                ),
                            )
                        }
                        write(OpenAiProtocol.SSE_DONE)
                    }
                    flush()
                    true
                } catch (_: IOException) {
                    EngineController.cancelRequestSync(requestId)
                    false
                } catch (_: CancellationException) {
                    EngineController.cancelRequestSync(requestId)
                    false
                }
            }
        } catch (ce: CancellationException) {
            EngineController.cancelRequestSync(requestId)
            throw ce
        } catch (io: IOException) {
            EngineController.cancelRequestSync(requestId)
            throw io
        }
        genResult.onFailure { err ->
            if (callJob?.isActive != false) {
                runCatching {
                    val payload = OpenAiProtocol.json.encodeToString(
                        SseError.serializer(),
                        SseError(
                            ErrorDetail(
                                message = err.message ?: "generation failed",
                                type = "server_error",
                                param = JsonNull,
                                code = "engine_unavailable",
                            ),
                        ),
                    )
                    write(OpenAiProtocol.formatSseData(payload))
                    write(OpenAiProtocol.SSE_DONE)
                    flush()
                }
            }
        }
    }
}

private suspend fun ApplicationCall.respondCompletionSse(
    requestId: String,
    params: GenerationParamsDto,
    model: String,
    promptTokens: Int,
    includeUsage: Boolean,
) {
    val createdSec = System.currentTimeMillis() / 1000L
    respondTextWriter(contentType = ContentType.Text.EventStream) {
        var completionTokens = 0
        val callJob = currentCoroutineContext()[Job]
        val genResult = try {
            EngineController.generateStreaming(requestId, params) { piece, isFinal ->
                if (callJob?.isActive == false) {
                    EngineController.cancelRequestSync(requestId)
                    return@generateStreaming false
                }
                try {
                    if (!isFinal) {
                        if (piece.isNotEmpty()) {
                            completionTokens += 1
                        }
                        val chunk = CompletionStreamChunk(
                            id = requestId,
                            created = createdSec,
                            model = model,
                            choices = listOf(
                                CompletionChoice(
                                    text = piece,
                                    finishReason = JsonNull,
                                ),
                            ),
                        )
                        write(
                            OpenAiProtocol.formatSseData(
                                OpenAiProtocol.json.encodeToString(CompletionStreamChunk.serializer(), chunk),
                            ),
                        )
                    } else {
                        if (piece.isNotEmpty()) {
                            completionTokens += 1
                            val tailChunk = CompletionStreamChunk(
                                id = requestId,
                                created = createdSec,
                                model = model,
                                choices = listOf(
                                    CompletionChoice(
                                        text = piece,
                                        finishReason = JsonNull,
                                    ),
                                ),
                            )
                            write(
                                OpenAiProtocol.formatSseData(
                                    OpenAiProtocol.json.encodeToString(CompletionStreamChunk.serializer(), tailChunk),
                                ),
                            )
                        }
                        val finishReason = if (completionTokens >= params.maxTokens) "length" else "stop"
                        val finalChunk = CompletionStreamChunk(
                            id = requestId,
                            created = createdSec,
                            model = model,
                            choices = listOf(
                                CompletionChoice(
                                    text = "",
                                    finishReason = JsonPrimitive(finishReason),
                                ),
                            ),
                        )
                        write(
                            OpenAiProtocol.formatSseData(
                                OpenAiProtocol.json.encodeToString(CompletionStreamChunk.serializer(), finalChunk),
                            ),
                        )
                        if (includeUsage) {
                            val usageChunk = CompletionStreamChunk(
                                id = requestId,
                                created = createdSec,
                                model = model,
                                choices = emptyList(),
                                usage = UsageInfo(
                                    promptTokens = promptTokens,
                                    completionTokens = completionTokens,
                                    totalTokens = promptTokens + completionTokens,
                                ),
                            )
                            write(
                                OpenAiProtocol.formatSseData(
                                    OpenAiProtocol.json.encodeToString(CompletionStreamChunk.serializer(), usageChunk),
                                ),
                            )
                        }
                        write(OpenAiProtocol.SSE_DONE)
                    }
                    flush()
                    true
                } catch (_: IOException) {
                    EngineController.cancelRequestSync(requestId)
                    false
                } catch (_: CancellationException) {
                    EngineController.cancelRequestSync(requestId)
                    false
                }
            }
        } catch (ce: CancellationException) {
            EngineController.cancelRequestSync(requestId)
            throw ce
        } catch (io: IOException) {
            EngineController.cancelRequestSync(requestId)
            throw io
        }
        genResult.onFailure { err ->
            if (callJob?.isActive != false) {
                runCatching {
                    val payload = OpenAiProtocol.json.encodeToString(
                        SseError.serializer(),
                        SseError(
                            ErrorDetail(
                                message = err.message ?: "generation failed",
                                type = "server_error",
                                param = JsonNull,
                                code = "engine_unavailable",
                            ),
                        ),
                    )
                    write(OpenAiProtocol.formatSseData(payload))
                    write(OpenAiProtocol.SSE_DONE)
                    flush()
                }
            }
        }
    }
}

private fun ModelMetadataDto.toOpenAiModel(): OpenAiModelEntry = OpenAiModelEntry(
    id = name.ifBlank { path },
    path = path,
    arch = arch,
    quantType = quantType,
    paramCount = paramCount,
    contextLength = contextLength,
)
