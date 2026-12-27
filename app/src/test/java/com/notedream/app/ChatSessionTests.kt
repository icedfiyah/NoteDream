package com.notedream.app

import com.notedream.app.server.ChatCompletionRequest
import com.notedream.app.server.OpenAiProtocol
import com.notedream.app.service.SteeringMasterCoordinator
import com.notedream.app.service.SteeringMasterSnapshot
import com.notedream.app.ui.ChatSessionHelper
import com.notedream.app.ui.ChatUiMessage
import com.notedream.app.ui.MainViewModel
import com.notedream.app.ui.SseParseResult
import com.notedream.engine.SteeringVectorDto
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ChatSessionTests {

    private val json = Json { ignoreUnknownKeys = true }

    @Test
    fun buildChatCompletionRequestJson_isStrictlyTextOnlyWithoutTools() {
        val messages = listOf(
            ChatUiMessage(id = "1", role = "user", content = "Hello"),
            ChatUiMessage(id = "2", role = "assistant", content = "Hi there!"),
            ChatUiMessage(id = "3", role = "user", content = "How are you?"),
        )

        val withSummaryRaw = ChatSessionHelper.buildChatCompletionRequestJson(
            model = "qwen2.5-3b-instruct",
            compactedSummary = "User prefers concise answers.",
            messages = messages,
            stream = true,
        )
        val withSummaryObj = json.parseToJsonElement(withSummaryRaw).jsonObject
        assertFalse(withSummaryObj.containsKey("tools"))
        assertFalse(withSummaryObj.containsKey("tool_choice"))
        assertEquals(true, withSummaryObj["stream"]?.jsonPrimitive?.booleanOrNull)

        val serializedMsgs = withSummaryObj["messages"]!!.jsonArray
        assertEquals(4, serializedMsgs.size)
        assertEquals("system", serializedMsgs[0].jsonObject["role"]?.jsonPrimitive?.content)
        assertTrue(
            serializedMsgs[0].jsonObject["content"]?.jsonPrimitive?.content
                ?.startsWith("Summary of prior conversation:\nUser prefers concise answers.") == true,
        )
        assertEquals("user", serializedMsgs[1].jsonObject["role"]?.jsonPrimitive?.content)
        assertEquals("Hello", serializedMsgs[1].jsonObject["content"]?.jsonPrimitive?.content)
        assertEquals("assistant", serializedMsgs[2].jsonObject["role"]?.jsonPrimitive?.content)
        assertEquals("user", serializedMsgs[3].jsonObject["role"]?.jsonPrimitive?.content)

        // When New Session clears compactedSummary, no system summary is emitted
        val freshRaw = ChatSessionHelper.buildChatCompletionRequestJson(
            model = "qwen2.5-3b-instruct",
            compactedSummary = null,
            messages = listOf(ChatUiMessage(id = "4", role = "user", content = "Fresh start")),
            stream = true,
        )
        val freshObj = json.parseToJsonElement(freshRaw).jsonObject
        assertFalse(freshObj.containsKey("tools"))
        assertFalse(freshObj.containsKey("tool_choice"))
        val freshMsgs = freshObj["messages"]!!.jsonArray
        assertEquals(1, freshMsgs.size)
        assertEquals("user", freshMsgs[0].jsonObject["role"]?.jsonPrimitive?.content)
        assertEquals("Fresh start", freshMsgs[0].jsonObject["content"]?.jsonPrimitive?.content)
    }

    @Test
    fun buildCompactionRequestJson_usesNonStreamingLowTempNoTools() {
        val messages = listOf(
            ChatUiMessage(id = "1", role = "user", content = "We chose Kotlin."),
            ChatUiMessage(id = "2", role = "assistant", content = "Understood, Kotlin selected."),
        )
        val raw = ChatSessionHelper.buildCompactionRequestJson(
            model = "qwen2.5-3b-instruct",
            priorSummary = "Earlier decision: ARM64.",
            messages = messages,
        )
        val obj = json.parseToJsonElement(raw).jsonObject
        assertFalse(obj.containsKey("tools"))
        assertFalse(obj.containsKey("tool_choice"))
        assertEquals(false, obj["stream"]?.jsonPrimitive?.booleanOrNull)
        assertEquals(0.2, obj["temperature"]?.jsonPrimitive?.doubleOrNull ?: -1.0, 1e-6)
        assertEquals(256, obj["max_tokens"]?.jsonPrimitive?.intOrNull)

        val userPrompt = obj["messages"]!!.jsonArray[1].jsonObject["content"]!!.jsonPrimitive.content
        assertTrue(userPrompt.contains("Earlier decision: ARM64."))
        assertTrue(userPrompt.contains("User: We chose Kotlin."))
        assertTrue(userPrompt.contains("Assistant: Understood, Kotlin selected."))
    }

    @Test
    fun parseSseLine_handlesDeltasEmptyDoneAndMalformedLines() {
        assertEquals(
            SseParseResult.Delta("Hello"),
            ChatSessionHelper.parseSseLine("""data: {"id":"1","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}"""),
        )
        assertEquals(
            SseParseResult.Ignore,
            ChatSessionHelper.parseSseLine("""data: {"id":"1","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}"""),
        )
        assertEquals(
            SseParseResult.Ignore,
            ChatSessionHelper.parseSseLine("""data: {"id":"1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"""),
        )
        assertEquals(
            SseParseResult.Done,
            ChatSessionHelper.parseSseLine("data: [DONE]"),
        )
        assertEquals(
            SseParseResult.Ignore,
            ChatSessionHelper.parseSseLine(": ping"),
        )
        assertEquals(
            SseParseResult.Ignore,
            ChatSessionHelper.parseSseLine(""),
        )
        assertEquals(
            SseParseResult.Ignore,
            ChatSessionHelper.parseSseLine("data: {malformed-json"),
        )
        assertEquals(
            SseParseResult.Error("model_not_loaded"),
            ChatSessionHelper.parseSseLine("""data: {"error":{"message":"model_not_loaded"}}"""),
        )
    }

    @Test
    fun steeringMasterCoordinator_preservesPausedIdsAcrossMuteUnmuteAndRemoval() {
        val vectors = listOf(
            SteeringVectorDto(id = "vec_happy", alpha = 0.85f, layerStart = 27, layerEnd = 27, enabled = true),
            SteeringVectorDto(id = "vec_roleplay", alpha = 1.0f, layerStart = 20, layerEnd = 20, enabled = true),
            SteeringVectorDto(id = "vec_arousal", alpha = 0.0f, layerStart = 17, layerEnd = 17, enabled = false),
        )

        // Mute OFF: snapshots only enabled vectors
        val (muted, toDisable) = SteeringMasterCoordinator.computeMuteTransition(vectors)
        assertFalse(muted.masterEnabled)
        assertEquals(setOf("vec_happy", "vec_roleplay"), muted.pausedVectorIds)
        assertEquals(setOf("vec_happy", "vec_roleplay"), toDisable)

        // Simulate vec_roleplay removed while muted, vec_happy still present (disabled in engine, alpha preserved)
        val vectorsAfterRemoval = listOf(
            SteeringVectorDto(id = "vec_happy", alpha = 0.85f, layerStart = 27, layerEnd = 27, enabled = false),
            SteeringVectorDto(id = "vec_arousal", alpha = 0.0f, layerStart = 17, layerEnd = 17, enabled = false),
        )
        val (unmuted, toReenable) = SteeringMasterCoordinator.computeUnmuteTransition(muted, vectorsAfterRemoval)
        assertTrue(unmuted.masterEnabled)
        assertTrue(unmuted.pausedVectorIds.isEmpty())
        assertEquals(setOf("vec_happy"), toReenable)

        // Enabling a slider while muted flips master back ON and re-enables remaining paused vectors
        val mutedWithBoth = SteeringMasterSnapshot(
            masterEnabled = false,
            pausedVectorIds = setOf("vec_happy", "vec_roleplay"),
        )
        val (autoUnmuted, remainingToEnable) = SteeringMasterCoordinator.onVectorUpdatedWhileMuted(
            snapshot = mutedWithBoth,
            updatedId = "vec_arousal",
            newEnabled = true,
            currentVectors = vectors,
        )
        assertTrue(autoUnmuted.masterEnabled)
        assertTrue(autoUnmuted.pausedVectorIds.isEmpty())
        assertEquals(setOf("vec_happy", "vec_roleplay"), remainingToEnable)

        // Disabling a vector while muted drops it from paused snapshot without unmuting
        val (stillMuted, noneToEnable) = SteeringMasterCoordinator.onVectorUpdatedWhileMuted(
            snapshot = mutedWithBoth,
            updatedId = "vec_happy",
            newEnabled = false,
            currentVectors = vectors,
        )
        assertFalse(stillMuted.masterEnabled)
        assertEquals(setOf("vec_roleplay"), stillMuted.pausedVectorIds)
        assertTrue(noneToEnable.isEmpty())
    }

    @Test
    fun resolveDocumentTreePath_resolvesPrimaryHomeSdCardAndRejectsInvalid() {
        assertEquals(
            "/storage/emulated/0",
            MainViewModel.resolveDocumentTreePath("content://com.android.externalstorage.documents/tree/primary%3A"),
        )
        assertEquals(
            "/storage/emulated/0/Download/models",
            MainViewModel.resolveDocumentTreePath("content://com.android.externalstorage.documents/tree/primary%3ADownload%2Fmodels"),
        )
        assertEquals(
            "/storage/emulated/0/Documents/GGUF",
            MainViewModel.resolveDocumentTreePath("content://com.android.externalstorage.documents/tree/home%3AGGUF"),
        )
        assertEquals(
            "/storage/ABCD-1234/LLMs",
            MainViewModel.resolveDocumentTreePath("content://com.android.externalstorage.documents/tree/ABCD-1234%3ALLMs"),
        )
        assertNull(MainViewModel.resolveDocumentTreePath(""))
        assertNull(MainViewModel.resolveDocumentTreePath("not-a-uri"))
        assertNull(MainViewModel.resolveDocumentTreePath("content://com.android.providers.downloads.documents/tree/downloads"))
        assertNull(MainViewModel.resolveDocumentTreePath("content://com.android.externalstorage.documents/tree/primary%3A..%2Fetc"))
    }

    @Test
    fun deleteModelFile_deletesGgufAndRejectsMissingOrNonGguf() {
        val tempDir = java.nio.file.Files.createTempDirectory("notedream_model_delete_test").toFile()
        try {
            val ggufFile = java.io.File(tempDir, "test-model.gguf")
            ggufFile.writeBytes(ByteArray(2048) { 0x42 })
            val txtFile = java.io.File(tempDir, "notes.txt")
            txtFile.writeText("keep me")

            val deleted = MainViewModel.deleteModelFile(ggufFile.absolutePath)
            assertTrue(deleted.isSuccess)
            assertEquals(2048L, deleted.getOrThrow())
            assertFalse(ggufFile.exists())

            val missing = MainViewModel.deleteModelFile(ggufFile.absolutePath)
            assertTrue(missing.isFailure)

            val nonGguf = MainViewModel.deleteModelFile(txtFile.absolutePath)
            assertTrue(nonGguf.isFailure)
            assertTrue(txtFile.exists())

            val blank = MainViewModel.deleteModelFile("   ")
            assertTrue(blank.isFailure)

            val dirDelete = MainViewModel.deleteModelFile(tempDir.absolutePath)
            assertTrue(dirDelete.isFailure)
            assertTrue(tempDir.exists())
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun clampAutoCompactThreshold_enforcesStrictlyBelowContextSizeAndZeroOff() {
        assertEquals(0, com.notedream.app.data.AppPreferences.clampAutoCompactThreshold(0, 4096))
        assertEquals(0, com.notedream.app.data.AppPreferences.clampAutoCompactThreshold(-100, 4096))
        assertEquals(3072, com.notedream.app.data.AppPreferences.clampAutoCompactThreshold(3072, 4096))
        // Exceeding contextSize or shrinking contextSize must clamp strictly < contextSize
        val atFourK = com.notedream.app.data.AppPreferences.clampAutoCompactThreshold(4096, 4096)
        assertTrue(atFourK in 128 until 4096)
        assertEquals(3840, atFourK)
        val shrunk = com.notedream.app.data.AppPreferences.clampAutoCompactThreshold(3072, 1024)
        assertTrue(shrunk in 128 until 1024)
        assertEquals(768, shrunk)
        val tiny = com.notedream.app.data.AppPreferences.clampAutoCompactThreshold(512, 256)
        assertTrue(tiny in 1 until 256)
    }

    @Test
    fun samplingDefaults_serializeIntoChatRequestAndFallbackWhenOmitted() {
        val prefs = com.notedream.app.data.AppPreferences(
            temperature = 0.55f,
            topP = 0.85f,
            topK = 64,
            minP = 0.08f,
            repeatPenalty = 1.15f,
            frequencyPenalty = 0.25f,
            presencePenalty = 0.35f,
            maxTokens = 768,
            seed = 42,
            defaultSystemPrompt = "Be concise and accurate.",
        )
        val defaults = prefs.toSamplingDefaults()
        val reqJson = ChatSessionHelper.buildChatCompletionRequestJson(
            model = "gemma3-4b",
            compactedSummary = null,
            messages = listOf(ChatUiMessage("u1", "user", "Hi")),
            stream = true,
            temperature = defaults.temperature.toDouble(),
            maxTokens = defaults.maxTokens,
            topP = defaults.topP.toDouble(),
            topK = defaults.topK,
            minP = defaults.minP.toDouble(),
            repeatPenalty = defaults.repeatPenalty.toDouble(),
            frequencyPenalty = defaults.frequencyPenalty.toDouble(),
            presencePenalty = defaults.presencePenalty.toDouble(),
            seed = defaults.seed,
            defaultSystemPrompt = defaults.defaultSystemPrompt,
        )
        val parsed = OpenAiProtocol.json.decodeFromString(
            com.notedream.app.server.ChatCompletionRequest.serializer(),
            reqJson,
        )
        assertEquals(0.55f, parsed.resolvedTemperature(), 1e-4f)
        assertEquals(0.85f, parsed.resolvedTopP(), 1e-4f)
        assertEquals(64, parsed.resolvedTopK())
        assertEquals(0.08f, parsed.resolvedMinP(), 1e-4f)
        assertEquals(1.15f, parsed.resolvedRepeatPenalty(), 1e-4f)
        assertEquals(0.25f, parsed.resolvedFrequencyPenalty(), 1e-4f)
        assertEquals(0.35f, parsed.resolvedPresencePenalty(), 1e-4f)
        assertEquals(768, parsed.resolvedMaxTokens())
        assertEquals(42, parsed.resolvedSeed())
        assertEquals("system", parsed.resolvedMessages().first().normalizedRole())
        assertEquals("Be concise and accurate.", parsed.resolvedMessages().first().extractText())

        // Omitted client sampling fields must fall back to persisted SamplingDefaults.
        val sparseReq = OpenAiProtocol.json.decodeFromString(
            com.notedream.app.server.ChatCompletionRequest.serializer(),
            """{"messages":[{"role":"user","content":"Hello"}]}""",
        )
        assertEquals(0.55f, sparseReq.resolvedTemperature(defaults), 1e-4f)
        assertEquals(0.85f, sparseReq.resolvedTopP(defaults), 1e-4f)
        assertEquals(64, sparseReq.resolvedTopK(defaults))
        assertEquals(0.08f, sparseReq.resolvedMinP(defaults), 1e-4f)
        assertEquals(1.15f, sparseReq.resolvedRepeatPenalty(defaults), 1e-4f)
        assertEquals(0.25f, sparseReq.resolvedFrequencyPenalty(defaults), 1e-4f)
        assertEquals(0.35f, sparseReq.resolvedPresencePenalty(defaults), 1e-4f)
        assertEquals(768, sparseReq.resolvedMaxTokens(defaults))
        assertEquals(42, sparseReq.resolvedSeed(defaults))
    }
}
