package com.notedream.app

import com.notedream.app.data.AppPreferences
import com.notedream.app.server.ActivationProbeApiRequest
import com.notedream.app.server.AdminLoadRequest
import com.notedream.app.server.AudioEmbedRequest
import com.notedream.app.server.CaaExtractApiRequest
import com.notedream.app.server.ChatChoice
import com.notedream.app.server.ChatCompletionChunk
import com.notedream.app.server.ChatCompletionRequest
import com.notedream.app.server.ChatCompletionResponse
import com.notedream.app.server.ChatMessage
import com.notedream.app.server.ChatStreamChoice
import com.notedream.app.server.ChatStreamDelta
import com.notedream.app.server.CompletionChoice
import com.notedream.app.server.CompletionRequest
import com.notedream.app.server.CompletionStreamChunk
import com.notedream.app.server.EmbeddingRequest
import com.notedream.app.server.ErrorDetail
import com.notedream.app.server.ErrorEnvelope
import com.notedream.app.server.OpenAiApiServer
import com.notedream.app.server.OpenAiProtocol
import com.notedream.app.server.RerankRequest
import com.notedream.app.server.SteeringActionRequest
import com.notedream.app.server.UsageInfo
import com.notedream.app.service.EngineController
import com.notedream.engine.EngineConfigDto
import com.notedream.engine.ExecutionMode
import com.notedream.engine.GpuBackendType
import com.notedream.engine.KvCacheQuant
import com.notedream.engine.NpuBackendType
import io.ktor.server.cio.CIO
import io.ktor.server.engine.embeddedServer
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.JsonNull
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.net.HttpURLConnection
import java.net.ServerSocket
import java.net.URL

class OpenAiApiTests {

    @Test
    fun formatSseData_wrapsPayloadWithDoubleNewline() {
        val frame = OpenAiProtocol.formatSseData("""{"id":"1"}""")
        assertEquals("data: {\"id\":\"1\"}\n\n", frame)
        assertEquals("data: [DONE]\n\n", OpenAiProtocol.SSE_DONE)
    }

    @Test
    fun formatPromptFromMessages_preservesRoleAndOrder() {
        val prompt = OpenAiProtocol.formatPromptFromMessages(
            listOf(
                ChatMessage(role = "system", content = "Be concise."),
                ChatMessage(role = "user", content = "Hi"),
            ),
        )
        assertEquals("system: Be concise.\nuser: Hi", prompt)
    }

    @Test
    fun formatChatPrompt_supportsDeveloperRoleAndMultipleArchitectures() {
        val msgs = listOf(
            ChatMessage(role = "developer", content = "Be terse."),
            ChatMessage(role = "user", content = "Hello"),
        )
        val qwen = OpenAiProtocol.formatChatPrompt(msgs, "qwen2")
        assertTrue(qwen.contains("<|im_start|>system\nBe terse.<|im_end|>"))
        assertTrue(qwen.endsWith("<|im_start|>assistant\n"))

        val llama = OpenAiProtocol.formatChatPrompt(msgs, "llama")
        assertTrue(llama.startsWith("<|begin_of_text|><|start_header_id|>system<|end_header_id|>"))
        assertTrue(llama.endsWith("<|start_header_id|>assistant<|end_header_id|>\n\n"))

        val gemma = OpenAiProtocol.formatChatPrompt(msgs, "gemma2")
        assertTrue(gemma.contains("<start_of_turn>user\nBe terse.\n\nHello<end_of_turn>"))
        assertTrue(gemma.endsWith("<start_of_turn>model\n"))

        val mistral = OpenAiProtocol.formatChatPrompt(msgs, "mistral")
        assertTrue(mistral.contains("[INST] Be terse.\n\nHello [/INST]"))

        val phi = OpenAiProtocol.formatChatPrompt(msgs, "phi3")
        assertTrue(phi.contains("<|system|>\nBe terse.<|end|>"))
        assertTrue(phi.endsWith("<|assistant|>\n"))

        assertEquals(listOf("<|im_end|>", "<|endoftext|>"), OpenAiProtocol.defaultStopSequences("qwen2"))
        assertEquals(listOf("<|eot_id|>", "<|end_of_text|>"), OpenAiProtocol.defaultStopSequences("llama"))
    }

    @Test
    fun isAuthorized_handlesBearerAndXApiKeyModes() {
        assertTrue(OpenAiProtocol.isAuthorized(null, ""))
        assertTrue(OpenAiProtocol.isAuthorized("Bearer anything", "   "))
        assertFalse(OpenAiProtocol.isAuthorized(null, "secret"))
        assertFalse(OpenAiProtocol.isAuthorized("Basic secret", "secret"))
        assertFalse(OpenAiProtocol.isAuthorized("Bearer wrong!", "secret"))
        assertFalse(OpenAiProtocol.isAuthorized("Bearer SECRET", "secret"))
        assertTrue(OpenAiProtocol.isAuthorized("Bearer secret", "secret"))
        assertTrue(OpenAiProtocol.isAuthorized(null, "secret", apiKeyHeader = "secret"))
        assertFalse(OpenAiProtocol.isAuthorized(null, "secret", apiKeyHeader = "wrong"))
    }

    @Test
    fun chatCompletionRequest_handlesMultimodalNullsAndFrontendExtensions() {
        val multimodalRaw = """
            {
              "model": "qwen-3b",
              "messages": [
                {"role": "developer", "content": null},
                {
                  "role": "user",
                  "content": [
                    {"type": "text", "text": "Hi"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                  ],
                  "name": "alice"
                }
              ],
              "stream": null,
              "stream_options": {"include_usage": true},
              "max_tokens": null,
              "max_completion_tokens": 512,
              "temperature": null,
              "top_p": null,
              "min_p": 0.05,
              "repetition_penalty": 1.15,
              "stop": "END_STOP",
              "seed": 1700000000123,
              "tools": [{"type": "function", "function": {"name": "get_weather"}}],
              "response_format": {"type": "json_object"},
              "reasoning_effort": "low",
              "parallel_tool_calls": false,
              "steering": null
            }
        """.trimIndent()

        val req = OpenAiProtocol.json.decodeFromString(ChatCompletionRequest.serializer(), multimodalRaw)
        assertEquals(2, req.resolvedMessages().size)
        assertEquals("system", req.resolvedMessages()[0].normalizedRole())
        assertEquals("", req.resolvedMessages()[0].extractText())
        assertEquals("Hi", req.resolvedMessages()[1].extractText())
        assertFalse(req.isStreaming())
        assertTrue(req.includeUsage())
        assertEquals(512, req.resolvedMaxTokens())
        assertEquals(0.7f, req.resolvedTemperature(), 1e-5f)
        assertEquals(0.9f, req.resolvedTopP(), 1e-5f)
        assertEquals(1.15f, req.resolvedRepeatPenalty(), 1e-5f)
        assertEquals(listOf("END_STOP"), req.resolvedStopSequences())
        assertEquals(1700000000123L.toInt(), req.resolvedSeed())
        assertTrue(req.resolvedSteering().isEmpty())
    }

    @Test
    fun requestDtos_deserializeSnakeCaseOpenAiJson() {
        val chatRaw = """
            {
              "model": "llama-3b",
              "messages": [{"role": "user", "content": "Hello"}],
              "stream": true,
              "max_tokens": 128,
              "temperature": 0.4,
              "top_p": 0.85,
              "top_k": 32,
              "repeat_penalty": 1.05,
              "stop": ["</s>"],
              "seed": 42
            }
        """.trimIndent()
        val chat = OpenAiProtocol.json.decodeFromString(ChatCompletionRequest.serializer(), chatRaw)
        assertEquals("llama-3b", chat.model)
        assertTrue(chat.isStreaming())
        assertEquals(128, chat.resolvedMaxTokens())
        assertEquals(0.4f, chat.resolvedTemperature(), 1e-5f)
        assertEquals(42, chat.resolvedSeed())
        assertEquals(listOf("</s>"), chat.resolvedStopSequences())

        val comp = OpenAiProtocol.json.decodeFromString(
            CompletionRequest.serializer(),
            """{"prompt":"test","max_tokens":64,"stream":false,"stop":"<|end|>","seed":null}""",
        )
        assertEquals("test", comp.resolvedPrompt())
        assertEquals(64, comp.resolvedMaxTokens())
        assertFalse(comp.isStreaming())
        assertEquals(listOf("<|end|>"), comp.resolvedStopSequences())
        assertEquals(-1, comp.resolvedSeed())

        val compArr = OpenAiProtocol.json.decodeFromString(
            CompletionRequest.serializer(),
            """{"prompt":["line1","line2"],"max_tokens":null,"stop":null}""",
        )
        assertEquals("line1\nline2", compArr.resolvedPrompt())
        assertEquals(512, compArr.resolvedMaxTokens())
        assertTrue(compArr.resolvedStopSequences().isEmpty())

        val emb = OpenAiProtocol.json.decodeFromString(
            EmbeddingRequest.serializer(),
            """{"model":"embed","input":"note20"}""",
        )
        assertEquals(listOf("note20"), emb.inputsList())

        val embBatch = OpenAiProtocol.json.decodeFromString(
            EmbeddingRequest.serializer(),
            """{"model":"embed","input":["a",{"nested":1},"b",null]}""",
        )
        assertEquals(listOf("a", "b"), embBatch.inputsList())

        val embEmpty = OpenAiProtocol.json.decodeFromString(
            EmbeddingRequest.serializer(),
            """{"model":"embed","input":null}""",
        )
        assertTrue(embEmpty.inputsList().isEmpty())

        val rerank = OpenAiProtocol.json.decodeFromString(
            RerankRequest.serializer(),
            """{"model":"rerank","query":"q","documents":["d1","d2"],"top_n":1,"return_documents":false}""",
        )
        assertEquals("q", rerank.query)
        assertEquals(listOf("d1", "d2"), rerank.documents)
        assertEquals(1, rerank.topN)
        assertEquals(false, rerank.returnDocuments)

        val audio = OpenAiProtocol.json.decodeFromString(
            AudioEmbedRequest.serializer(),
            """{"audio_base64":"UklGRg==","format":"wav","sample_rate":16000}""",
        )
        assertEquals("UklGRg==", audio.audioBase64)
        assertEquals("wav", audio.format)
        assertEquals(16000, audio.sampleRate)

        val steerChat = OpenAiProtocol.json.decodeFromString(
            ChatCompletionRequest.serializer(),
            """{"messages":[{"role":"user","content":"Hi"}],"disable_default_steering":true,"steering":[{"id":"v1","alpha":-1.5}]}""",
        )
        assertTrue(steerChat.resolvedDisableDefaultSteering())
        assertEquals(1, steerChat.resolvedSteering().size)
        assertEquals("v1", steerChat.resolvedSteering()[0].id)
        assertEquals(-1.5f, steerChat.resolvedSteering()[0].alpha, 1e-5f)

        val steerAction = OpenAiProtocol.json.decodeFromString(
            SteeringActionRequest.serializer(),
            """{"action":"load","path":"/sdcard/v.gguf","alpha":1.2,"layer_start":4,"layer_end":20,"normalize":true}""",
        )
        assertEquals("load", steerAction.action)
        assertEquals(4, steerAction.layerStart)
        assertEquals(20, steerAction.layerEnd)
        assertTrue(steerAction.normalize)

        val caa = OpenAiProtocol.json.decodeFromString(
            CaaExtractApiRequest.serializer(),
            """{"name":"concise","output_path":"/sdcard/c.gguf","pairs":[{"positive":"short","negative":"long"}],"initial_alpha":0.8}""",
        )
        assertEquals("concise", caa.name)
        assertEquals(1, caa.pairs.size)
        assertEquals(0.8f, caa.initialAlpha, 1e-5f)

        val probe = OpenAiProtocol.json.decodeFromString(
            ActivationProbeApiRequest.serializer(),
            """{"prompt":"Hello","top_k":5,"apply_steering":false}""",
        )
        assertEquals("Hello", probe.prompt)
        assertEquals(5, probe.topK)
        assertFalse(probe.applySteering)

        val admin = OpenAiProtocol.json.decodeFromString(
            AdminLoadRequest.serializer(),
            """{"path":"/sdcard/models/m.gguf","config":{"mode":"GPU_CPU","gpu_backend":"OPENCL"}}""",
        )
        assertEquals("/sdcard/models/m.gguf", admin.path)
        assertEquals(ExecutionMode.GPU_CPU, admin.config.mode)
        assertEquals(GpuBackendType.OPENCL, admin.config.gpuBackend)
    }

    @Test
    fun responseDtos_serializeCreatedUsageAndExplicitNullFinishReason() {
        val chatChunk = ChatCompletionChunk(
            id = "chatcmpl-1",
            created = 1700000000L,
            model = "qwen",
            choices = listOf(
                ChatStreamChoice(
                    index = 0,
                    delta = ChatStreamDelta(content = "Hi"),
                    finishReason = JsonNull,
                ),
            ),
        )
        val chatChunkJson = OpenAiProtocol.json.encodeToString(ChatCompletionChunk.serializer(), chatChunk)
        assertTrue(chatChunkJson.contains(""""created":1700000000"""))
        assertTrue(chatChunkJson.contains(""""finish_reason":null"""))
        assertFalse(chatChunkJson.contains(""""role":null"""))

        val compChunk = CompletionStreamChunk(
            id = "cmpl-1",
            created = 1700000000L,
            model = "qwen",
            choices = listOf(CompletionChoice(index = 0, text = "Hi", finishReason = JsonNull)),
        )
        val compChunkJson = OpenAiProtocol.json.encodeToString(CompletionStreamChunk.serializer(), compChunk)
        assertTrue(compChunkJson.contains(""""finish_reason":null"""))
        assertTrue(compChunkJson.contains(""""created":1700000000"""))

        val resp = ChatCompletionResponse(
            id = "chatcmpl-1",
            created = 1700000000L,
            model = "qwen",
            choices = listOf(ChatChoice(message = ChatMessage("assistant", "Hello"))),
            usage = UsageInfo(promptTokens = 5, completionTokens = 2, totalTokens = 7),
        )
        val respJson = OpenAiProtocol.json.encodeToString(ChatCompletionResponse.serializer(), resp)
        assertTrue(respJson.contains(""""prompt_tokens":5"""))
        assertTrue(respJson.contains(""""total_tokens":7"""))

        val errJson = OpenAiProtocol.json.encodeToString(
            ErrorEnvelope.serializer(),
            ErrorEnvelope(ErrorDetail(message = "bad input", type = "invalid_request_error", param = JsonNull, code = "invalid_request")),
        )
        assertTrue(errJson.contains(""""type":"invalid_request_error""""))
        assertTrue(errJson.contains(""""param":null"""))
        assertTrue(errJson.contains(""""code":"invalid_request""""))
    }

    @Test
    fun httpServer_handlesTextPlainMalformedJsonEmptyMessagesAndAuthCleanly() = runBlocking {
        val port = ServerSocket(0).use { it.localPort }
        val api = OpenAiApiServer(
            bindHost = "127.0.0.1",
            port = port,
            apiKey = "nd_secret",
            requireAuthForAdmin = true,
            requireAuthForAll = false,
        )
        val server = embeddedServer(CIO, host = "127.0.0.1", port = port) {
            with(api) { module() }
        }.start(wait = false)
        try {
            // 1. GET /health
            val healthConn = (URL("http://127.0.0.1:$port/health").openConnection() as HttpURLConnection)
            assertEquals(200, healthConn.responseCode)
            val healthBody = healthConn.inputStream.bufferedReader().readText()
            assertTrue(healthBody.contains(""""status":"ok""""))

            // 2. POST /v1/chat/completions with text/plain and invalid JSON -> 400 (never 500)
            val badJsonConn = (URL("http://127.0.0.1:$port/v1/chat/completions").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                setRequestProperty("Content-Type", "text/plain")
            }
            badJsonConn.outputStream.use { it.write("{not valid json".toByteArray()) }
            assertEquals(400, badJsonConn.responseCode)
            val badJsonBody = badJsonConn.errorStream.bufferedReader().readText()
            assertTrue(badJsonBody.contains("invalid_request_error"))

            // 3. POST /v1/chat/completions with empty messages -> 400
            val emptyMsgConn = (URL("http://127.0.0.1:$port/v1/chat/completions").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                setRequestProperty("Content-Type", "text/plain")
            }
            emptyMsgConn.outputStream.use { it.write("""{"model":"x","messages":[]}""".toByteArray()) }
            assertEquals(400, emptyMsgConn.responseCode)
            val emptyMsgBody = emptyMsgConn.errorStream.bufferedReader().readText()
            assertTrue(emptyMsgBody.contains("messages must not be empty"))

            // 4. POST /v1/embeddings with null input -> 400
            val emptyEmbConn = (URL("http://127.0.0.1:$port/v1/embeddings").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
            }
            emptyEmbConn.outputStream.use { it.write("""{"model":"embed","input":null}""".toByteArray()) }
            assertEquals(400, emptyEmbConn.responseCode)

            // 5. Admin route without key -> 401; with x-api-key -> 200
            val unauthAdmin = (URL("http://127.0.0.1:$port/v1/admin/sidecars").openConnection() as HttpURLConnection)
            assertEquals(401, unauthAdmin.responseCode)

            val xApiKeyAdmin = (URL("http://127.0.0.1:$port/v1/admin/sidecars").openConnection() as HttpURLConnection).apply {
                setRequestProperty("x-api-key", "nd_secret")
            }
            assertEquals(200, xApiKeyAdmin.responseCode)

            // 6. POST /v1/admin/abort without key -> 401; with Bearer key -> 200
            val unauthAbort = (URL("http://127.0.0.1:$port/v1/admin/abort").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
            }
            unauthAbort.outputStream.close()
            assertEquals(401, unauthAbort.responseCode)

            val authAbort = (URL("http://127.0.0.1:$port/v1/admin/abort").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                setRequestProperty("Authorization", "Bearer nd_secret")
            }
            authAbort.outputStream.close()
            assertEquals(200, authAbort.responseCode)
            val abortBody = authAbort.inputStream.bufferedReader().readText()
            assertTrue(abortBody.contains(""""aborted":false"""))
        } finally {
            server.stop(200, 500)
        }
    }

    @Test
    fun engineController_abortAndCancelAreNonBlockingWhenIdle() = runBlocking {
        assertFalse(EngineController.abortGeneration())
        EngineController.cancelRequestSync("chat-test-123")
        EngineController.cancelRequest("chat-test-456")
        assertFalse(EngineController.isBusy.value)
        assertNull(EngineController.activeRequestId.value)
    }

    @Test
    fun optimalConfig_defaultsAndPresetPreserveServerAndModelSettings() {
        val defaults = AppPreferences()
        assertEquals(ExecutionMode.CPU_ONLY, defaults.mode)
        assertEquals(GpuBackendType.NONE, defaults.gpuBackend)
        assertEquals(NpuBackendType.NONE, defaults.npuBackend)
        assertEquals(0, defaults.nGpuLayers)
        assertEquals(0.0f, defaults.npuPrefillRatio, 1e-6f)
        assertEquals(256, defaults.microBatchSize)
        assertTrue(defaults.lockBigCores)
        assertEquals(4, defaults.nThreads)
        assertEquals(4096, defaults.contextSize)
        assertEquals(KvCacheQuant.Q8_0, defaults.kvQuant)
        assertTrue(defaults.flashAttention)
        assertFalse(defaults.useMmap)
        assertFalse(defaults.useMlock)
        assertFalse(defaults.speculativeDecoding)
        assertEquals(EngineController.DEFAULT_RAM_CEILING_BYTES, defaults.ramCeilingBytes)
        assertTrue(defaults.thermalGuard)

        val engineDefaults = EngineConfigDto()
        assertEquals(ExecutionMode.CPU_ONLY, engineDefaults.mode)
        assertEquals(GpuBackendType.NONE, engineDefaults.gpuBackend)
        assertEquals(NpuBackendType.NONE, engineDefaults.npuBackend)
        assertEquals(0, engineDefaults.nGpuLayers)
        assertEquals(0.0f, engineDefaults.npuPrefillRatio, 1e-6f)
        assertEquals(256, engineDefaults.microBatchSize)
        assertEquals(AppPreferences.BIG_CORE_MASK_SM8250, engineDefaults.bigCoreAffinity)
        assertEquals(4, engineDefaults.nThreads)
        assertEquals(4096, engineDefaults.contextSize)
        assertEquals(KvCacheQuant.Q8_0, engineDefaults.kvQuant)
        assertTrue(engineDefaults.flashAttention)
        assertFalse(engineDefaults.useMmap)
        assertFalse(engineDefaults.useMlock)
        assertFalse(engineDefaults.speculativeDecoding)
        assertEquals(0L, engineDefaults.ramCeilingBytes)
        assertTrue(engineDefaults.thermalGuard)

        val customized = AppPreferences(
            modelDirectoryPath = "/sdcard/custom/models",
            primaryModelPath = "/sdcard/custom/models/qwen.gguf",
            draftModelPath = "/sdcard/custom/models/draft.gguf",
            bindHost = "127.0.0.1",
            port = 6942,
            apiKey = "nd_test_key",
            requireAuth = true,
            enableMdns = false,
            autoStartOnBoot = true,
            allowExternalAidl = false,
            mode = ExecutionMode.GPU_CPU,
            gpuBackend = GpuBackendType.VULKAN,
            npuBackend = NpuBackendType.NNAPI_HEXAGON,
            nGpuLayers = 24,
            npuPrefillRatio = 0.5f,
            microBatchSize = 64,
            lockBigCores = false,
            nThreads = 6,
            contextSize = 8192,
            kvQuant = KvCacheQuant.F16,
            flashAttention = false,
            useMmap = true,
            useMlock = true,
            speculativeDecoding = true,
            ramCeilingBytes = 4L * 1024L * 1024L * 1024L,
            thermalGuard = false,
            sidecarConfigsJson = """[{"role":"EMBEDDING"}]""",
            steeringDirectoryPath = "/sdcard/custom/steering",
            steeringVectorsJson = """[{"id":"s1"}]""",
        )

        val reset = customized.withOptimalConfig()
        assertEquals("/sdcard/custom/models", reset.modelDirectoryPath)
        assertEquals("/sdcard/custom/models/qwen.gguf", reset.primaryModelPath)
        assertEquals("/sdcard/custom/models/draft.gguf", reset.draftModelPath)
        assertEquals("""[{"role":"EMBEDDING"}]""", reset.sidecarConfigsJson)
        assertEquals("/sdcard/custom/steering", reset.steeringDirectoryPath)
        assertEquals("""[{"id":"s1"}]""", reset.steeringVectorsJson)
        assertEquals("127.0.0.1", reset.bindHost)
        assertEquals(6942, reset.port)
        assertEquals("nd_test_key", reset.apiKey)
        assertTrue(reset.requireAuth)
        assertFalse(reset.enableMdns)
        assertTrue(reset.autoStartOnBoot)
        assertFalse(reset.allowExternalAidl)

        assertEquals(ExecutionMode.CPU_ONLY, reset.mode)
        assertEquals(GpuBackendType.NONE, reset.gpuBackend)
        assertEquals(NpuBackendType.NONE, reset.npuBackend)
        assertEquals(0, reset.nGpuLayers)
        assertEquals(0.0f, reset.npuPrefillRatio, 1e-6f)
        assertEquals(256, reset.microBatchSize)
        assertTrue(reset.lockBigCores)
        assertEquals(4, reset.nThreads)
        assertEquals(4096, reset.contextSize)
        assertEquals(KvCacheQuant.Q8_0, reset.kvQuant)
        assertTrue(reset.flashAttention)
        assertFalse(reset.useMmap)
        assertFalse(reset.useMlock)
        assertFalse(reset.speculativeDecoding)
        assertEquals(EngineController.DEFAULT_RAM_CEILING_BYTES, reset.ramCeilingBytes)
        assertTrue(reset.thermalGuard)
    }

    @Test
    fun gemma3RamEstimate_fitsUnderDefault8GbCeiling() {
        val gemmaMeta = com.notedream.engine.ModelMetadataDto(
            path = "/data/user/0/com.notedream.app/files/models/gemma3-4b-it-abliterated.Q4_K_M.gguf",
            name = "Gemma3 4b It Abliterated",
            arch = "gemma3",
            quantType = "Q4_K_M",
            nLayers = 34,
            nHeads = 8,
            nKvHeads = 4,
            nEmbd = 2560,
            contextLength = 131072,
            fileSizeBytes = 2_489_894_464L,
            estimatedRamBytes = 3_328_755_264L,
            kvCacheBytesPerToken = 139_264L,
        )
        val cfg = com.notedream.engine.EngineConfigDto(
            contextSize = 4096,
            kvQuant = KvCacheQuant.Q8_0,
            ramCeilingBytes = EngineController.DEFAULT_RAM_CEILING_BYTES,
        )
        val needed = EngineController.estimateRamBytes(gemmaMeta, cfg)
        val fiveGb = 5L * 1024L * 1024L * 1024L
        assertTrue("Expected < 5 GiB, got $needed", needed in (gemmaMeta.fileSizeBytes + 1) until fiveGb)
        assertTrue("Must fit under 8 GiB ceiling", needed < EngineController.DEFAULT_RAM_CEILING_BYTES)
    }
}
