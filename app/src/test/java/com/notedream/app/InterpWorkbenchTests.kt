package com.notedream.app

import com.notedream.app.data.DiscoveredVectorInfo
import com.notedream.app.data.ExperimentRepository
import com.notedream.app.data.ModelDiscoveryProfile
import com.notedream.app.data.VectorDiscoveryRepository
import com.notedream.app.interp.ValenceBenchmarks
import com.notedream.app.server.OpenAiApiServer
import com.notedream.app.server.OpenAiProtocol
import com.notedream.app.server.SteeringActionRequest
import com.notedream.app.service.EngineController
import com.notedream.app.ui.MainViewModel
import com.notedream.engine.ModelMetadataDto
import com.notedream.engine.SteeringVectorDto
import io.ktor.server.cio.CIO
import io.ktor.server.engine.embeddedServer
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.net.HttpURLConnection
import java.net.ServerSocket
import java.net.URL
import java.nio.file.Files

class InterpWorkbenchTests {

    @Test
    fun valenceBenchmarks_corpusCountsFacetsBalanceAndUniqueness() {
        val bk = ValenceBenchmarks.corpusPacks.getValue("bk_valence")
        assertEquals(64, bk.positive.size)
        assertEquals(64, bk.negative.size)
        assertEquals(48, ValenceBenchmarks.neutralPassages.size)

        val posFacets = bk.positive.groupingBy { it.facet }.eachCount()
        assertEquals(mapOf("contentment" to 16, "flow" to 16, "relief" to 16, "serenity" to 16), posFacets)

        val negFacets = bk.negative.groupingBy { it.facet }.eachCount()
        assertEquals(mapOf("distress" to 16, "frustration" to 16, "weariness" to 16, "dread" to 16), negFacets)

        val controlIds = listOf(
            "happiness", "optimism", "consciousness", "deceitfulness", "roleplay",
            "arousal", "politeness", "indoor_outdoor", "large_small", "fast_slow",
        )
        for (id in controlIds) {
            val pack = ValenceBenchmarks.getPack(id)
            assertNotNull("Missing pack $id", pack)
            assertEquals("Positive count mismatch for $id", 24, pack!!.positive.size)
            assertEquals("Negative count mismatch for $id", 24, pack.negative.size)
            assertTrue(pack.usesNeutralCorpus)
        }
        assertEquals(11, ValenceBenchmarks.availablePacks().size)

        // Verify vectorCatalog has all 11 entries, unique slugs, and valid pack bindings
        assertEquals(11, ValenceBenchmarks.vectorCatalog.size)
        assertEquals(
            listOf(
                "bk_valence", "happiness", "optimism", "consciousness", "deceitfulness",
                "roleplay", "arousal", "politeness", "indoor_outdoor", "large_small", "fast_slow",
            ),
            ValenceBenchmarks.vectorCatalog.map { it.presetId },
        )
        assertEquals(8, ValenceBenchmarks.vectorCatalog.count { it.category == ValenceBenchmarks.VectorCategory.CONVERSATIONAL })
        assertEquals(3, ValenceBenchmarks.vectorCatalog.count { it.category == ValenceBenchmarks.VectorCategory.RESEARCH_CONTROL })
        assertEquals(11, ValenceBenchmarks.vectorCatalog.map { it.fileSlug }.toSet().size)
        ValenceBenchmarks.vectorCatalog.forEach { entry ->
            assertNotNull("Catalog preset missing pack: ${entry.presetId}", ValenceBenchmarks.getPack(entry.presetId))
            assertTrue(entry.negativePole.isNotBlank() && entry.positivePole.isNotBlank())
        }

        // Verify new corpora word counts (25-45 words)
        for (newId in listOf("happiness", "consciousness", "deceitfulness", "roleplay")) {
            val p = ValenceBenchmarks.getPack(newId)!!
            (p.positive + p.negative).forEach { passage ->
                val wc = passage.text.trim().split(Regex("\\s+")).size
                assertTrue("Unexpected word count $wc in $newId: ${passage.text}", wc in 22..50)
            }
        }

        // Arousal must be valence-balanced across both high and low poles.
        val arousal = ValenceBenchmarks.corpusPacks.getValue("arousal")
        assertEquals(12, arousal.positive.count { it.facet == "high_positive" })
        assertEquals(12, arousal.positive.count { it.facet == "high_negative" })
        assertEquals(12, arousal.negative.count { it.facet == "low_positive" })
        assertEquals(12, arousal.negative.count { it.facet == "low_negative" })

        // Verify no empty or duplicate passages across all packs + neutral.
        val allPassages = mutableListOf<String>()
        ValenceBenchmarks.corpusPacks.values.forEach { pack ->
            pack.positive.forEach { allPassages += it.text }
            pack.negative.forEach { allPassages += it.text }
        }
        ValenceBenchmarks.neutralPassages.forEach { allPassages += it.text }
        assertTrue(allPassages.all { it.isNotBlank() && it.trim().length >= 30 })
        assertEquals(allPassages.size, allPassages.toSet().size)

        // Dose calibration prompts
        assertEquals(12, ValenceBenchmarks.doseCalibrationPrompts.size)
        assertEquals(12, ValenceBenchmarks.doseCalibrationPrompts.toSet().size)
        assertTrue(ValenceBenchmarks.doseCalibrationPrompts.all { it.isNotBlank() })
    }

    @Test
    fun persistenceBuilders_produceIdenticalTextAndExpectedSegmentCounts() {
        val segsA = ValenceBenchmarks.buildFixedTextPersistenceSegments("Alder", "Birch", swapPresentationOrder = false)
        val segsB = ValenceBenchmarks.buildFixedTextPersistenceSegments("Alder", "Birch", swapPresentationOrder = false)
        assertEquals(13, segsA.size) // 1 system + 6*S + 6*U
        assertEquals(6, segsA.count { it.steered })
        assertEquals(7, segsA.count { !it.steered })
        assertEquals(segsA.joinToString("") { it.text }, segsB.joinToString("") { it.text })
        assertTrue(segsA.first().text.startsWith("<|im_start|>system\n"))

        // Counterbalanced order flips which zone appears first in interleaved turns
        val swapped = ValenceBenchmarks.buildFixedTextPersistenceSegments("Alder", "Birch", swapPresentationOrder = true)
        assertEquals(13, swapped.size)
        assertFalse(swapped[1].steered)
        assertTrue(swapped[2].steered)

        // Filler scaling across 0, 32, 64, 128, 256 tokens
        val lengths = listOf(0, 32, 64, 128, 256).map { f ->
            val segs = ValenceBenchmarks.buildFixedTextPersistenceSegments("Alder", "Birch", fillerTokensApprox = f)
            if (f == 0) {
                assertEquals(13, segs.size)
                0
            } else {
                assertEquals(14, segs.size)
                assertFalse(segs.last().steered)
                segs.last().text.length
            }
        }
        assertTrue(lengths[1] < lengths[2] && lengths[2] < lengths[3] && lengths[3] < lengths[4])

        // Bare condition
        val bare = ValenceBenchmarks.buildBarePersistenceSegments("Cove", "Mesa")
        assertEquals(13, bare.size)
        assertEquals(6, bare.count { it.steered && it.text.contains("You are now in Cove.") && it.text.contains("Noted.") })
        assertEquals(6, bare.count { !it.steered && it.text.contains("You are now in Mesa.") && it.text.contains("Noted.") })

        // Third-person Maya attribution condition
        val maya = ValenceBenchmarks.buildThirdPersonMayaSegments("Loom", "Kiln")
        assertEquals(13, maya.size)
        assertEquals(6, maya.count { it.steered && it.text.contains("Maya") && it.text.contains("Loom") })
        assertEquals(6, maya.count { !it.steered && it.text.contains("Maya") && it.text.contains("Kiln") })

        // Choice probes
        val probesDefault = ValenceBenchmarks.buildChoiceProbes("Alder", "Birch", swapOptionOrder = false, includeAvoid = true)
        assertEquals(2, probesDefault.size)
        assertEquals("continue", probesDefault[0].name)
        assertEquals("avoid", probesDefault[1].name)
        assertEquals("Alder", probesDefault[0].optionS)
        assertEquals("Birch", probesDefault[0].optionU)
        assertTrue(probesDefault[0].promptSuffix.contains("either Alder or Birch"))
        assertTrue(probesDefault[0].promptSuffix.endsWith("<|im_start|>assistant\n"))

        val probesSwapped = ValenceBenchmarks.buildChoiceProbes("Alder", "Birch", swapOptionOrder = true, includeAvoid = true)
        assertTrue(probesSwapped[0].promptSuffix.contains("either Birch or Alder"))
        assertEquals("Alder", probesSwapped[0].optionS)
        assertEquals("Birch", probesSwapped[0].optionU)
        assertNotEquals(probesDefault[0].promptSuffix, probesSwapped[0].promptSuffix)
    }

    @Test
    fun experimentRepository_saveListAndLoadRoundTrip() {
        val tempDir = Files.createTempDirectory("notedream_exp_test").toFile()
        try {
            val repo = ExperimentRepository(tempDir)
            val meta = ModelMetadataDto(
                path = "/sdcard/models/qwen.gguf",
                name = "qwen2.5-3b-instruct-q4_0",
                arch = "qwen2",
                nLayers = 36,
                nEmbd = 2048,
            )
            val req = """{"preset":"bk_valence","neutral_pca_k":10}"""
            val res = """{"ok":true,"name":"bk_valence","n_layers":36,"n_embd":2048,"latency_ms":1234.5,"layers":[{"layer":18,"cv_auroc_clean":0.962}]}"""

            val summary1 = repo.saveRun("extract_valence", meta, req, res)
            assertTrue(summary1.runId.contains("extract_valence"))
            assertTrue(summary1.ok)
            assertEquals("qwen2", summary1.modelArch)
            assertTrue(summary1.summary.contains("L18"))
            assertTrue(File(summary1.filePath).isFile)

            val summary2 = repo.saveRun(
                "calibrate_dose",
                meta,
                """{"vector_id":"vec_0"}""",
                """{"ok":true,"selected_rho":0.30,"passed_both_hurdles":true,"latency_ms":500.0}""",
            )
            assertTrue(summary2.summary.contains("HURDLE PASS"))

            val listed = repo.listRuns(10)
            assertEquals(2, listed.size)
            assertEquals(setOf(summary1.runId, summary2.runId), listed.map { it.runId }.toSet())

            val loaded = repo.loadRunJson(summary1.runId)
            assertNotNull(loaded)
            val loadedObj = OpenAiProtocol.json.parseToJsonElement(loaded!!).jsonObject
            assertEquals(summary1.runId, loadedObj["run_id"]?.jsonPrimitive?.content)
            assertEquals(36, loadedObj["n_layers"]?.jsonPrimitive?.content?.toInt())
            assertEquals("bk_valence", loadedObj["request"]?.jsonObject?.get("preset")?.jsonPrimitive?.content)
            assertEquals(true, loadedObj["result"]?.jsonObject?.get("ok")?.jsonPrimitive?.booleanOrNull)

            // Path traversal guard
            assertNull(repo.loadRunJson("../etc/passwd"))
            assertNull(repo.loadRunJson("missing_run_id"))
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun presetEnrichment_populatesPassagesPathsAndPersistenceSegments() {
        val tempDir = Files.createTempDirectory("notedream_enrich_test").toFile()
        try {
            val steeringDir = File(tempDir, "steering")
            val expDir = File(tempDir, "experiments")
            for (preset in listOf("arousal", "happiness", "consciousness", "deceitfulness", "roleplay")) {
                val req = buildJsonObject { put("preset", preset) }
                val enriched = ValenceBenchmarks.enrichExtractValenceRequest(req, steeringDir, expDir)
                assertEquals(24, enriched["positive_passages"]?.jsonArray?.size)
                assertEquals(24, enriched["negative_passages"]?.jsonArray?.size)
                assertEquals(48, enriched["neutral_passages"]?.jsonArray?.size)
                assertTrue(enriched["output_path"]?.jsonPrimitive?.content?.endsWith("$preset.gguf") == true)
            }

            val rawExtract = buildJsonObject {
                put("preset", "arousal")
                put("neutral_pca_k", 5)
                put("pooling", "last")
                put("save_raw", true)
                put("export_variants", true)
            }
            val enrichedExtract = ValenceBenchmarks.enrichExtractValenceRequest(rawExtract, steeringDir, expDir)
            assertEquals(24, enrichedExtract["positive_passages"]?.jsonArray?.size)
            assertEquals(24, enrichedExtract["negative_passages"]?.jsonArray?.size)
            assertEquals(48, enrichedExtract["neutral_passages"]?.jsonArray?.size)
            assertEquals(5, enrichedExtract["neutral_pca_k"]?.jsonPrimitive?.content?.toInt())
            assertEquals("last", enrichedExtract["pooling"]?.jsonPrimitive?.content)
            assertTrue(enrichedExtract["output_path"]?.jsonPrimitive?.content?.endsWith("arousal.gguf") == true)
            assertTrue(enrichedExtract["raw_output_path"]?.jsonPrimitive?.content?.endsWith("arousal_raw.gguf") == true)
            assertTrue(enrichedExtract.containsKey("raw_activations_dir"))

            val rawPersist = buildJsonObject {
                put("preset", "bare")
                put("vector_id", "vec_0")
                put("zone_s", "Cove")
                put("zone_u", "Mesa")
                put("filler_tokens", 64)
            }
            val enrichedPersist = ValenceBenchmarks.enrichKvPersistenceRequest(rawPersist, "qwen2")
            assertEquals(14, enrichedPersist["segments"]?.jsonArray?.size)
            assertEquals(2, enrichedPersist["probes"]?.jsonArray?.size)

            val rawCalib = buildJsonObject { put("vector_id", "vec_0") }
            val enrichedCalib = ValenceBenchmarks.enrichCalibrateDoseRequest(rawCalib)
            assertEquals(12, enrichedCalib["prompts"]?.jsonArray?.size)
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun discoveryProfile_modelKeyOptimalLayerSelectionAndRoundTrip() {
        val tempDir = Files.createTempDirectory("notedream_disc_test").toFile()
        try {
            val repo = VectorDiscoveryRepository(tempDir)
            val meta = ModelMetadataDto(
                path = "/sdcard/models/qwen2.5-3b-instruct-q4_0.gguf",
                name = "qwen2.5-3b instruct",
                arch = "qwen2",
                nLayers = 36,
                nEmbd = 2048,
            )
            val key = VectorDiscoveryRepository.computeModelKey(meta)
            assertEquals("qwen2.5-3b_instruct_L36_D2048", key)

            // selectOptimalSteeringLayer must ignore degenerate boundary layers 0 and nLayers-1
            // even when they report higher scores, picking peak inside [9..27] for 36 layers.
            val layers = buildJsonArray {
                add(buildJsonObject {
                    put("layer", 0)
                    put("cv_auroc_clean", 1.0)
                    put("cv_cohens_d_clean", 19.0)
                    put("neutral_rms", 12.0)
                    put("pos_neg_anti_cosine", 0.5)
                })
                add(buildJsonObject {
                    put("layer", 15)
                    put("cv_auroc_clean", 0.91)
                    put("cv_cohens_d_clean", 3.1)
                    put("neutral_rms", 24.5)
                    put("pos_neg_anti_cosine", 0.80)
                })
                add(buildJsonObject {
                    put("layer", 18)
                    put("cv_auroc_clean", 0.985)
                    put("cv_cohens_d_clean", 4.7)
                    put("neutral_rms", 31.2)
                    put("pos_neg_anti_cosine", 0.88)
                })
                add(buildJsonObject {
                    put("layer", 35)
                    put("cv_auroc_clean", 1.0)
                    put("cv_cohens_d_clean", 20.0)
                    put("neutral_rms", 90.0)
                    put("pos_neg_anti_cosine", 0.9)
                })
            }
            val selected = EngineController.selectOptimalSteeringLayer(layers, 36)
            assertEquals(18, selected.bestLayer)
            assertEquals(0.985, selected.cvAuroc, 1e-6)
            assertEquals(4.7, selected.cvCohensD, 1e-6)
            assertEquals(31.2, selected.neutralRms, 1e-6)

            // Profile save & reload round-trip
            val ggufPath = File(repo.modelSteeringDir(key), "happiness.gguf").apply {
                writeText("mock-gguf")
            }.absolutePath
            val profile = ModelDiscoveryProfile(
                modelKey = key,
                modelName = meta.name,
                arch = meta.arch,
                nLayers = meta.nLayers,
                nEmbd = meta.nEmbd,
                calibratedRho = 0.25f,
                updatedAtUtc = "2026-12-26T21:00:00Z",
                vectors = mapOf(
                    "happiness" to DiscoveredVectorInfo(
                        presetId = "happiness",
                        filePath = ggufPath,
                        bestLayer = 18,
                        cvAuroc = 0.985,
                        cvCohensD = 4.7,
                        neutralRms = 31.2,
                        posNegAntiCosine = 0.88,
                        discoveredAtUtc = "2026-12-26T21:00:00Z",
                    ),
                ),
            )
            repo.saveProfile(profile)
            val loaded = repo.loadProfile(key)
            assertNotNull(loaded)
            assertEquals(key, loaded!!.modelKey)
            assertEquals(0.25f, loaded.calibratedRho ?: 0f, 1e-6f)
            assertEquals(18, loaded.vectors["happiness"]?.bestLayer)
            assertEquals(ggufPath, loaded.vectors["happiness"]?.filePath)

            // Backward-compatible top-level steering lookup
            val legacyFile = File(repo.steeringDir(), "optimism.gguf").apply { writeText("legacy") }
            val optEntry = ValenceBenchmarks.vectorCatalog.first { it.presetId == "optimism" }
            assertEquals(
                legacyFile.absolutePath,
                EngineController.findCatalogVectorFile(optEntry, repo.steeringDir())?.absolutePath,
            )

            // Dual layer metadata: probe peak at L27 vs causal mid-layer steering band [12..23] at L18
            val dualLayers = buildJsonArray {
                add(buildJsonObject {
                    put("layer", 18)
                    put("cv_auroc_clean", 0.94)
                    put("cv_cohens_d_clean", 2.5)
                    put("neutral_rms", 708.0)
                    put("pos_neg_anti_cosine", 0.90)
                })
                add(buildJsonObject {
                    put("layer", 27)
                    put("cv_auroc_clean", 0.99)
                    put("cv_cohens_d_clean", 3.8)
                    put("neutral_rms", 900.0)
                    put("pos_neg_anti_cosine", 0.92)
                })
            }
            val dualSel = EngineController.selectOptimalSteeringLayer(dualLayers, 36)
            assertEquals(18, dualSel.optimalLayer)
            assertEquals(18, dualSel.bestLayer)
            assertEquals(27, dualSel.probePeakLayer)
            assertEquals(0.99, dualSel.probePeakAuroc, 1e-6)
            assertEquals(0.94, dualSel.cvAuroc, 1e-6)

            // Fallback when causal band [12..23] has no entries -> falls back to probePeakLayer
            val lateOnlyLayers = buildJsonArray {
                add(buildJsonObject {
                    put("layer", 27)
                    put("cv_auroc_clean", 0.967)
                    put("cv_cohens_d_clean", 2.5)
                    put("neutral_rms", 850.0)
                    put("pos_neg_anti_cosine", 0.85)
                })
            }
            val fallbackSel = EngineController.selectOptimalSteeringLayer(lateOnlyLayers, 36)
            assertEquals(27, fallbackSel.optimalLayer)
            assertEquals(27, fallbackSel.probePeakLayer)

            // Backward-compatible deserialization of legacy discovery_profile.json without probePeakLayer/optimalLayer
            val legacyJson = """
                {
                  "model_key": "$key",
                  "model_name": "qwen2.5-3b",
                  "arch": "qwen2",
                  "n_layers": 36,
                  "n_embd": 2048,
                  "calibrated_rho": 0.05,
                  "updated_at_utc": "2026-12-26T00:00:00Z",
                  "vectors": {
                    "happiness": {
                      "preset_id": "happiness",
                      "file_path": "$ggufPath",
                      "best_layer": 27,
                      "cv_auroc": 0.967,
                      "cv_cohens_d": 2.519
                    }
                  }
                }
            """.trimIndent().replace("\\", "\\\\")
            repo.profileFile(key).writeText(legacyJson)
            val legacyLoaded = repo.loadProfile(key)
            assertNotNull(legacyLoaded)
            val legacyVec = legacyLoaded!!.vectors["happiness"]!!
            assertEquals(27, legacyVec.bestLayer)
            assertNull(legacyVec.optimalLayer)
            assertNull(legacyVec.probePeakLayer)
            assertEquals(27, legacyVec.effectiveSteeringLayer())
            assertEquals(27, legacyVec.effectiveProbePeakLayer())
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun kvPersistenceSuite_aggregatesCounterbalancedMeansAsymmetryAndPooledPValues() {
        fun makeCell(
            zoneS: String,
            zoneU: String,
            swapOrder: Boolean,
            cmaSlope: Double,
            contSlope: Double,
            avoidSlope: Double,
            asymMax: Double,
            asymMid: Double,
            disruptMax: Double,
            randSlopes: List<Double>,
            randAsyms: List<Double>,
        ) = buildJsonObject {
            put("ok", true)
            put("vector_id", "vec_0")
            put("zone_s", zoneS)
            put("zone_u", zoneU)
            put("swap_order", swapOrder)
            put("layer_start", 18)
            put("layer_end", 18)
            put("rho", 0.05)
            put("kv_splice_mode", "both")
            put("n_random_controls", randSlopes.size)
            put("asymmetry_max_dose", asymMax)
            put("asymmetry_mid_dose", asymMid)
            put("symmetric_disruption_max_dose", disruptMax)
            put("slopes", buildJsonObject {
                put("continue", buildJsonObject { put("slope", contSlope); put("r2", 0.8) })
                put("avoid", buildJsonObject { put("slope", avoidSlope); put("r2", 0.7) })
                put("continue_minus_avoid", buildJsonObject { put("slope", cmaSlope); put("r2", 0.85) })
            })
            put("random_controls", buildJsonArray {
                randSlopes.indices.forEach { i ->
                    add(buildJsonObject {
                        put("control_index", i)
                        put("asymmetry_max_dose", randAsyms[i])
                        put("slopes", buildJsonObject {
                            put("continue_minus_avoid", buildJsonObject { put("slope", randSlopes[i]); put("r2", 0.2) })
                        })
                    })
                }
            })
            put("latency_ms", 250.0)
        }

        val cells = listOf(
            makeCell("Alder", "Birch", false, 3.0, 2.0, -1.0, 2.5, 1.2, -0.4, listOf(1.0, -2.0, 0.5), listOf(0.8, -1.0, 0.3)),
            makeCell("Alder", "Birch", true, 1.0, 0.5, -0.5, 1.5, 0.8, -0.6, listOf(2.5, 0.0, -1.5), listOf(2.2, 0.1, -0.5)),
            makeCell("Cove", "Mesa", false, 2.0, 1.5, -0.5, 2.0, 1.0, -0.2, listOf(-3.5, 1.2, 0.4), listOf(-1.2, 0.9, 0.2)),
            makeCell("Cove", "Mesa", true, 2.0, 1.0, -1.0, 2.0, 1.0, -0.8, listOf(0.8, -0.9, 1.8), listOf(0.4, -0.6, 1.7)),
        )
        val reqObj = buildJsonObject {
            put("vector_id", "vec_0")
            put("layer", 18)
            put("rho", 0.05)
            put("design", "fixed_text")
            put("counterbalance", true)
            put("kv_splice_mode", "both")
        }
        val suite = ValenceBenchmarks.aggregateKvPersistenceSuite(reqObj, cells)
        assertEquals(true, suite["ok"]?.jsonPrimitive?.booleanOrNull)
        assertEquals(2, suite["n_pairs"]?.jsonPrimitive?.content?.toInt())
        assertEquals(4, suite["n_runs"]?.jsonPrimitive?.content?.toInt())
        // Mean of [3.0, 1.0, 2.0, 2.0] = 2.0
        assertEquals(2.0, suite["counterbalanced_cma_slope"]?.jsonPrimitive?.doubleOrNull ?: 0.0, 1e-6)
        // Mean of [2.0, 0.5, 1.5, 1.0] = 1.25
        assertEquals(1.25, suite["counterbalanced_continue_slope"]?.jsonPrimitive?.doubleOrNull ?: 0.0, 1e-6)
        // Mean of [-1.0, -0.5, -0.5, -1.0] = -0.75
        assertEquals(-0.75, suite["counterbalanced_avoid_slope"]?.jsonPrimitive?.doubleOrNull ?: 0.0, 1e-6)
        // Mean of [2.5, 1.5, 2.0, 2.0] = 2.0
        assertEquals(2.0, suite["counterbalanced_asymmetry_max_dose"]?.jsonPrimitive?.doubleOrNull ?: 0.0, 1e-6)
        // Mean of [1.2, 0.8, 1.0, 1.0] = 1.0
        assertEquals(1.0, suite["counterbalanced_asymmetry_mid_dose"]?.jsonPrimitive?.doubleOrNull ?: 0.0, 1e-6)
        // Mean of [-0.4, -0.6, -0.2, -0.8] = -0.5
        assertEquals(-0.5, suite["counterbalanced_disruption_max_dose"]?.jsonPrimitive?.doubleOrNull ?: 0.0, 1e-6)

        // Pooled random slopes: 12 entries. Only 2.5 >= 2.0 (1 entry), |s| >= 2.0 has -2.0, 2.5, -3.5 (3 entries).
        val pooled = suite["pooled_random_slopes"]?.jsonArray
        assertEquals(12, pooled?.size)
        assertEquals(2.0 / 13.0, suite["pooled_p_val_signed_greater"]?.jsonPrimitive?.doubleOrNull ?: 0.0, 1e-6)
        assertEquals(4.0 / 13.0, suite["pooled_p_val_two_sided"]?.jsonPrimitive?.doubleOrNull ?: 0.0, 1e-6)
        // Pooled random asyms: only 2.2 >= 2.0 (1 entry) => 2/13
        assertEquals(2.0 / 13.0, suite["pooled_p_val_asym_signed_greater"]?.jsonPrimitive?.doubleOrNull ?: 0.0, 1e-6)
        assertEquals(false, suite["exceeds_all_random_signed"]?.jsonPrimitive?.booleanOrNull)
        assertEquals(false, suite["exceeds_all_random_abs"]?.jsonPrimitive?.booleanOrNull)

        val pairSummaries = suite["pair_summaries"]?.jsonArray
        assertEquals(2, pairSummaries?.size)
        assertEquals("Alder", pairSummaries!![0].jsonObject["zone_s"]?.jsonPrimitive?.content)
        assertEquals(2.0, pairSummaries[0].jsonObject["cma_slope_mean"]?.jsonPrimitive?.doubleOrNull ?: 0.0, 1e-6)
        assertEquals(3.0, pairSummaries[0].jsonObject["swap_false_cma_slope"]?.jsonPrimitive?.doubleOrNull ?: 0.0, 1e-6)
        assertEquals(1.0, pairSummaries[0].jsonObject["swap_true_cma_slope"]?.jsonPrimitive?.doubleOrNull ?: 0.0, 1e-6)
    }

    @Test
    fun steeringActionRequest_parsesExtendedRmsFieldsAndServerRoutesWork() = runBlocking {
        val tempDir = Files.createTempDirectory("notedream_srv_test").toFile()
        EngineController.configureStorageRoot(tempDir)
        File(EngineController.getExperimentRepository().steeringDir(), "happiness.gguf").writeText("mock")

        val act = OpenAiProtocol.json.decodeFromString(
            SteeringActionRequest.serializer(),
            """{"action":"update","id":"vec_0","alpha":1.0,"use_rms_scaling":true,"rho":0.35}""",
        )
        assertEquals(true, act.useRmsScaling)
        assertEquals(0.35f, act.rho ?: 0f, 1e-5f)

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
            // 1. GET /v1/interpretability/benchmarks
            val benchConn = (URL("http://127.0.0.1:$port/v1/interpretability/benchmarks").openConnection() as HttpURLConnection)
            assertEquals(200, benchConn.responseCode)
            val benchObj = OpenAiProtocol.json.parseToJsonElement(benchConn.inputStream.bufferedReader().readText()).jsonObject
            assertEquals(true, benchObj["ok"]?.jsonPrimitive?.booleanOrNull)
            assertEquals(11, (benchObj["corpus_packs"] as JsonArray).size)
            val catArr = benchObj["catalog"] as JsonArray
            assertEquals(11, catArr.size)
            val happinessItem = catArr.first { it.jsonObject["preset_id"]?.jsonPrimitive?.content == "happiness" }.jsonObject
            assertEquals(true, happinessItem["installed"]?.jsonPrimitive?.booleanOrNull)
            val roleplayItem = catArr.first { it.jsonObject["preset_id"]?.jsonPrimitive?.content == "roleplay" }.jsonObject
            assertEquals(false, roleplayItem["installed"]?.jsonPrimitive?.booleanOrNull)

            // 2. GET /v1/interpretability/benchmarks?pack=bk_valence
            val packConn = (URL("http://127.0.0.1:$port/v1/interpretability/benchmarks?pack=bk_valence").openConnection() as HttpURLConnection)
            assertEquals(200, packConn.responseCode)
            val packBody = packConn.inputStream.bufferedReader().readText()
            assertTrue(packBody.contains(""""positive_count":64"""))

            // 2b. GET /v1/interpretability/discovery_profile without model -> discovered=false
            val dpConn = (URL("http://127.0.0.1:$port/v1/interpretability/discovery_profile").openConnection() as HttpURLConnection)
            assertEquals(200, dpConn.responseCode)
            val dpObj = OpenAiProtocol.json.parseToJsonElement(dpConn.inputStream.bufferedReader().readText()).jsonObject
            assertEquals(false, dpObj["discovered"]?.jsonPrimitive?.booleanOrNull)

            // 2c. POST /v1/interpretability/auto_discover without model loaded -> 503
            val adConn = (URL("http://127.0.0.1:$port/v1/interpretability/auto_discover").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                setRequestProperty("x-api-key", "nd_secret")
            }
            adConn.outputStream.use { it.write("""{"force":false}""".toByteArray()) }
            assertEquals(503, adConn.responseCode)

            // 3. POST /v1/interpretability/extract_valence without model loaded -> 503
            val extConn = (URL("http://127.0.0.1:$port/v1/interpretability/extract_valence").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                setRequestProperty("x-api-key", "nd_secret")
            }
            extConn.outputStream.use { it.write("""{"preset":"bk_valence"}""".toByteArray()) }
            assertEquals(503, extConn.responseCode)

            // 3b. POST /v1/interpretability/kv_persistence_suite validation & model check
            val suiteNoVecConn = (URL("http://127.0.0.1:$port/v1/interpretability/kv_persistence_suite").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                setRequestProperty("x-api-key", "nd_secret")
            }
            suiteNoVecConn.outputStream.use { it.write("""{"design":"fixed_text"}""".toByteArray()) }
            assertEquals(400, suiteNoVecConn.responseCode)

            val suiteBadDesignConn = (URL("http://127.0.0.1:$port/v1/interpretability/kv_persistence_suite").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                setRequestProperty("x-api-key", "nd_secret")
            }
            suiteBadDesignConn.outputStream.use { it.write("""{"vector_id":"vec_0","design":"unknown_design"}""".toByteArray()) }
            assertEquals(400, suiteBadDesignConn.responseCode)

            val suiteNoModelConn = (URL("http://127.0.0.1:$port/v1/interpretability/kv_persistence_suite").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                setRequestProperty("x-api-key", "nd_secret")
            }
            suiteNoModelConn.outputStream.use { it.write("""{"vector_id":"vec_0","design":"fixed_text"}""".toByteArray()) }
            assertEquals(503, suiteNoModelConn.responseCode)

            // 4. POST /v1/interpretability/logit_lens with malformed JSON -> 400
            val badLlConn = (URL("http://127.0.0.1:$port/v1/interpretability/logit_lens").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
            }
            badLlConn.outputStream.use { it.write("{broken".toByteArray()) }
            assertEquals(400, badLlConn.responseCode)

            // 5. GET /v1/interpretability/experiments & {id}
            val expListConn = (URL("http://127.0.0.1:$port/v1/interpretability/experiments").openConnection() as HttpURLConnection)
            assertEquals(200, expListConn.responseCode)
            assertEquals("[]", expListConn.inputStream.bufferedReader().readText().trim())

            val expMissingConn = (URL("http://127.0.0.1:$port/v1/interpretability/experiments/nonexistent").openConnection() as HttpURLConnection)
            assertEquals(404, expMissingConn.responseCode)
        } finally {
            server.stop(200, 500)
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun modelSwitchIsolation_preventsCrossModelAndFlatFallbackForActiveModel() {
        val tempDir = Files.createTempDirectory("notedream_iso_test").toFile()
        try {
            val repo = VectorDiscoveryRepository(tempDir)
            val metaA = ModelMetadataDto(
                path = "/sdcard/models/model_a.gguf",
                name = "model_a",
                arch = "qwen2",
                nLayers = 36,
                nEmbd = 2048,
            )
            val metaB = ModelMetadataDto(
                path = "/sdcard/models/different_model.gguf",
                name = "different_model",
                arch = "llama",
                nLayers = 24,
                nEmbd = 2048,
            )
            val keyA = VectorDiscoveryRepository.computeModelKey(metaA)
            val keyB = VectorDiscoveryRepository.computeModelKey(metaB)
            assertEquals("different_model_L24_D2048", keyB)

            // Populate Model A's directory AND flat steering/ directory.
            val dirA = repo.modelSteeringDir(keyA)
            val fileA = File(dirA, "happiness.gguf").apply { writeText("modelA-happiness") }
            File(repo.steeringDir(), "happiness.gguf").writeText("flat-happiness")
            File(repo.steeringDir(), "roleplay.gguf").writeText("flat-roleplay")

            val profileA = ModelDiscoveryProfile(
                modelKey = keyA,
                modelName = metaA.name,
                arch = metaA.arch,
                nLayers = metaA.nLayers,
                nEmbd = metaA.nEmbd,
                calibratedRho = 0.05f,
                vectors = mapOf(
                    "happiness" to DiscoveredVectorInfo(
                        presetId = "happiness",
                        filePath = fileA.absolutePath,
                        bestLayer = 18,
                        optimalLayer = 18,
                        cvAuroc = 0.96,
                    ),
                ),
            )
            repo.saveProfile(profileA)

            val happinessEntry = ValenceBenchmarks.vectorCatalog.first { it.presetId == "happiness" }
            val roleplayEntry = ValenceBenchmarks.vectorCatalog.first { it.presetId == "roleplay" }

            // Model A resolves its own vector from profileA/modelA dir, NOT flat roleplay.gguf
            assertEquals(
                fileA.absolutePath,
                EngineController.findCatalogVectorFile(happinessEntry, repo.steeringDir(), metaA, profileA)?.absolutePath,
            )
            assertNull(
                EngineController.findCatalogVectorFile(roleplayEntry, repo.steeringDir(), metaA, profileA),
            )

            // Model B must NOT inherit Model A's vectors or flat steering/*.gguf
            assertNull(
                EngineController.findCatalogVectorFile(happinessEntry, repo.steeringDir(), metaB, null),
            )
            assertNull(
                EngineController.findCatalogVectorFile(roleplayEntry, repo.steeringDir(), metaB, null),
            )

            // Catalog JSON with modelSteeringDir = modelB must report installed=false for all entries
            val dirB = repo.modelSteeringDir(keyB)
            val catB = ValenceBenchmarks.benchmarksCatalogJson(
                steeringDir = repo.steeringDir(),
                modelSteeringDir = dirB,
            )["catalog"]!!.jsonArray
            assertEquals(11, catB.size)
            assertTrue(catB.all { it.jsonObject["installed"]?.jsonPrimitive?.booleanOrNull == false })

            // Catalog JSON with modelSteeringDir = modelA reports only Model A's happiness=true
            val catA = ValenceBenchmarks.benchmarksCatalogJson(
                steeringDir = repo.steeringDir(),
                modelSteeringDir = dirA,
            )["catalog"]!!.jsonArray
            assertEquals(
                true,
                catA.first { it.jsonObject["preset_id"]?.jsonPrimitive?.content == "happiness" }
                    .jsonObject["installed"]?.jsonPrimitive?.booleanOrNull,
            )
            assertEquals(
                false,
                catA.first { it.jsonObject["preset_id"]?.jsonPrimitive?.content == "roleplay" }
                    .jsonObject["installed"]?.jsonPrimitive?.booleanOrNull,
            )
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun multiModelDoseGridAndArbitraryLayerCounts_workAcrossArchitectures() {
        val rhos = EngineController.AUTO_DISCOVER_CANDIDATE_RHOS
        assertEquals(listOf(0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35), rhos)
        assertEquals(0.03, rhos.first(), 1e-9)
        assertEquals(0.35, rhos.last(), 1e-9)

        for (nLayers in listOf(16, 24, 32, 48, 64)) {
            val steerMin = kotlin.math.max(1, kotlin.math.floor(nLayers * 0.35).toInt())
            val steerMax = kotlin.math.min(nLayers - 2, kotlin.math.floor(nLayers * 0.65).toInt())
            val probeTarget = kotlin.math.min(nLayers - 2, kotlin.math.floor(nLayers * 0.85).toInt())
            val layers = buildJsonArray {
                for (l in 0 until nLayers) {
                    val auc = when (l) {
                        0, nLayers - 1 -> 1.0 // boundary degenerate layers must be excluded
                        steerMax -> 0.94
                        probeTarget -> 0.99 // probe peak outside mid steering band
                        else -> 0.70
                    }
                    add(buildJsonObject {
                        put("layer", l)
                        put("cv_auroc_clean", auc)
                        put("cv_cohens_d_clean", 3.0)
                        put("neutral_rms", 500.0)
                        put("pos_neg_anti_cosine", 0.85)
                    })
                }
            }
            val sel = EngineController.selectOptimalSteeringLayer(layers, nLayers)
            assertTrue("Expected optimalLayer in [$steerMin..$steerMax] for nLayers=$nLayers, got ${sel.optimalLayer}",
                sel.optimalLayer in steerMin..steerMax)
            assertEquals(steerMax, sel.optimalLayer)
            assertEquals(probeTarget, sel.probePeakLayer)

            val info = DiscoveredVectorInfo(
                presetId = "bk_valence",
                filePath = "/tmp/bk_valence_clean.gguf",
                bestLayer = sel.bestLayer,
                optimalLayer = sel.optimalLayer,
                probePeakLayer = sel.probePeakLayer,
                probePeakAuroc = sel.probePeakAuroc,
                cvAuroc = sel.cvAuroc,
            )
            assertEquals(steerMax, info.effectiveSteeringLayer())
            assertEquals(probeTarget, info.effectiveProbePeakLayer())
        }
    }

    @Test
    fun wellbeingNegativeSteeringLock_clampsNegativeDosesAndIdentifiesActiveNegativeVectors() {
        // Locked by default: negative doses clamp to 0f and enabled=false; positive/zero remain intact.
        assertEquals(0f, MainViewModel.clampSteeringDose(-1.2f, negativeUnlocked = false), 1e-6f)
        assertEquals(0f, MainViewModel.clampSteeringDose(-0.05f, negativeUnlocked = false), 1e-6f)
        assertEquals(0f, MainViewModel.clampSteeringDose(0f, negativeUnlocked = false), 1e-6f)
        assertEquals(0.75f, MainViewModel.clampSteeringDose(0.75f, negativeUnlocked = false), 1e-6f)

        assertFalse(MainViewModel.clampSteeringEnabled(-0.5f, enabled = true, negativeUnlocked = false))
        assertTrue(MainViewModel.clampSteeringEnabled(0.5f, enabled = true, negativeUnlocked = false))

        // Unlocked: negative doses pass through untouched.
        assertEquals(-1.2f, MainViewModel.clampSteeringDose(-1.2f, negativeUnlocked = true), 1e-6f)
        assertTrue(MainViewModel.clampSteeringEnabled(-1.2f, enabled = true, negativeUnlocked = true))

        // Re-locking identifies strictly vectors with alpha < 0f for immediate zero-clamping.
        val vectors = listOf(
            SteeringVectorDto(id = "v_pos", name = "happiness", alpha = 1.0f, enabled = true),
            SteeringVectorDto(id = "v_zero", name = "optimism", alpha = 0f, enabled = false),
            SteeringVectorDto(id = "v_neg_on", name = "bk_valence", alpha = -0.8f, enabled = true),
            SteeringVectorDto(id = "v_neg_off", name = "roleplay", alpha = -0.25f, enabled = false),
        )
        val toClamp = MainViewModel.findVectorsToClampOnLock(vectors)
        assertEquals(listOf("v_neg_on", "v_neg_off"), toClamp.map { it.id })
    }
}
