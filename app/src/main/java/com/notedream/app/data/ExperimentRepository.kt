package com.notedream.app.data

import android.content.Context
import com.notedream.engine.ModelMetadataDto
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import java.io.File
import java.security.SecureRandom
import java.time.Instant
import java.time.ZoneOffset
import java.time.format.DateTimeFormatter

@Serializable
data class ExperimentRunSummary(
    @SerialName("run_id") val runId: String = "",
    @SerialName("timestamp_utc") val timestampUtc: String = "",
    val kind: String = "",
    @SerialName("model_id") val modelId: String = "",
    @SerialName("model_arch") val modelArch: String = "",
    @SerialName("n_layers") val nLayers: Int = 0,
    @SerialName("n_embd") val nEmbd: Int = 0,
    val ok: Boolean = false,
    @SerialName("latency_ms") val latencyMs: Double = 0.0,
    val summary: String = "",
    @SerialName("file_path") val filePath: String = "",
)

/**
 * Persistent JSON archive for mechanistic interpretability runs under
 * `<externalFilesDir>/experiments/<runId>.json`.
 */
class ExperimentRepository(private val baseDir: File) {

    constructor(context: Context) : this(context.getExternalFilesDir(null) ?: context.filesDir)

    companion object {
        private val FILE_TS_FMT: DateTimeFormatter =
            DateTimeFormatter.ofPattern("yyyyMMdd_HHmmss").withZone(ZoneOffset.UTC)
        private val ISO_TS_FMT: DateTimeFormatter =
            DateTimeFormatter.ISO_INSTANT
        private val RNG = SecureRandom()
        private val JSON = Json {
            ignoreUnknownKeys = true
            isLenient = true
            prettyPrint = true
            encodeDefaults = true
        }
    }

    fun experimentsDir(): File = File(baseDir, "experiments").apply { mkdirs() }

    fun steeringDir(): File = File(baseDir, "steering").apply { mkdirs() }

    fun saveRun(
        kind: String,
        modelMeta: ModelMetadataDto?,
        requestJson: String,
        resultJson: String,
    ): ExperimentRunSummary {
        val now = Instant.now()
        val safeKind = kind.trim().lowercase().replace(Regex("[^a-z0-9._-]"), "_").ifBlank { "run" }
        val randHex = "%06x".format(RNG.nextInt(0x1000000))
        val runId = "${FILE_TS_FMT.format(now)}_${safeKind}_$randHex"
        val tsUtc = ISO_TS_FMT.format(now)

        val reqElem = parseElementOrString(requestJson)
        val resElem = parseElementOrString(resultJson)

        val modelId = modelMeta?.name?.ifBlank { File(modelMeta.path).name } ?: ""
        val modelArch = modelMeta?.arch ?: ""
        val nLayers = modelMeta?.nLayers ?: extractInt(resElem, "n_layers") ?: 0
        val nEmbd = modelMeta?.nEmbd ?: extractInt(resElem, "n_embd") ?: 0

        val envelope = buildJsonObject {
            put("run_id", runId)
            put("timestamp_utc", tsUtc)
            put("kind", safeKind)
            put("model_id", modelId)
            put("model_arch", modelArch)
            put("n_layers", nLayers)
            put("n_embd", nEmbd)
            put("request", reqElem)
            put("result", resElem)
        }

        val target = File(experimentsDir(), "$runId.json")
        target.writeText(JSON.encodeToString(JsonObject.serializer(), envelope), Charsets.UTF_8)

        return summarizeEnvelope(envelope, target.absolutePath)
    }

    fun listRuns(limit: Int = 50): List<ExperimentRunSummary> {
        val dir = experimentsDir()
        val files = dir.listFiles { f -> f.isFile && f.name.endsWith(".json", ignoreCase = true) }
            ?.sortedByDescending { it.name }
            ?: return emptyList()

        val out = mutableListOf<ExperimentRunSummary>()
        for (file in files) {
            if (out.size >= limit.coerceAtLeast(1)) break
            val parsed = runCatching {
                JSON.parseToJsonElement(file.readText(Charsets.UTF_8)).jsonObject
            }.getOrNull() ?: continue
            if (!parsed.containsKey("run_id") || !parsed.containsKey("result")) continue
            out += summarizeEnvelope(parsed, file.absolutePath)
        }
        return out
    }

    fun loadRunJson(runId: String): String? {
        val safeId = runId.trim().replace(Regex("[^A-Za-z0-9._-]"), "")
        if (safeId.isBlank() || safeId != runId.trim()) return null
        val target = File(experimentsDir(), "$safeId.json")
        if (!target.isFile) return null
        return runCatching { target.readText(Charsets.UTF_8) }.getOrNull()
    }

    private fun parseElementOrString(raw: String): JsonElement =
        runCatching { JSON.parseToJsonElement(raw) }.getOrElse {
            if (raw.isBlank()) JsonNull else JsonPrimitive(raw)
        }

    private fun extractInt(elem: JsonElement, key: String): Int? =
        (elem as? JsonObject)?.get(key)?.let { (it as? JsonPrimitive)?.intOrNull }

    private fun summarizeEnvelope(env: JsonObject, filePath: String): ExperimentRunSummary {
        val runId = env["run_id"]?.jsonPrimitive?.content ?: File(filePath).nameWithoutExtension
        val ts = env["timestamp_utc"]?.jsonPrimitive?.content ?: ""
        val kind = env["kind"]?.jsonPrimitive?.content ?: ""
        val modelId = env["model_id"]?.jsonPrimitive?.content ?: ""
        val modelArch = env["model_arch"]?.jsonPrimitive?.content ?: ""
        val nLayers = env["n_layers"]?.jsonPrimitive?.intOrNull ?: 0
        val nEmbd = env["n_embd"]?.jsonPrimitive?.intOrNull ?: 0
        val resObj = env["result"] as? JsonObject
        val ok = resObj?.get("ok")?.let { (it as? JsonPrimitive)?.booleanOrNull } ?: false
        val latencyMs = resObj?.get("latency_ms")?.let { (it as? JsonPrimitive)?.doubleOrNull } ?: 0.0
        val summary = buildSummaryLine(kind, resObj, ok)
        return ExperimentRunSummary(
            runId = runId,
            timestampUtc = ts,
            kind = kind,
            modelId = modelId,
            modelArch = modelArch,
            nLayers = nLayers,
            nEmbd = nEmbd,
            ok = ok,
            latencyMs = latencyMs,
            summary = summary,
            filePath = filePath,
        )
    }

    private fun buildSummaryLine(kind: String, res: JsonObject?, ok: Boolean): String {
        if (res == null) return "empty result"
        if (!ok) {
            val err = (res["error"] as? JsonPrimitive)?.content ?: "failed"
            return "ERR: $err"
        }
        return when (kind) {
            "extract_valence", "extract" -> {
                val name = (res["name"] as? JsonPrimitive)?.content ?: "vec"
                val layers = runCatching { res["layers"]?.jsonArray }.getOrNull()
                val peak = layers?.maxByOrNull {
                    (it.jsonObject["cv_auroc_clean"] as? JsonPrimitive)?.doubleOrNull ?: 0.0
                }?.jsonObject
                val peakL = peak?.get("layer")?.jsonPrimitive?.intOrNull
                val peakAuc = peak?.get("cv_auroc_clean")?.jsonPrimitive?.doubleOrNull
                if (peakL != null && peakAuc != null) {
                    "$name • L$peakL peak AUROC=${"%.3f".format(peakAuc)}"
                } else {
                    "$name extracted"
                }
            }
            "kv_persistence" -> {
                val vecId = (res["vector_id"] as? JsonPrimitive)?.content ?: ""
                val splice = (res["kv_splice_mode"] as? JsonPrimitive)?.content ?: "none"
                val slopes = res["slopes"] as? JsonObject
                val cma = slopes?.get("continue_minus_avoid") as? JsonObject
                    ?: slopes?.get("continue") as? JsonObject
                val slope = cma?.get("slope")?.jsonPrimitive?.doubleOrNull
                val r2 = cma?.get("r2")?.jsonPrimitive?.doubleOrNull
                val exceeds = (res["exceeds_all_random"] as? JsonPrimitive)?.booleanOrNull
                buildString {
                    append(vecId)
                    if (splice != "none") append(" [$splice]")
                    if (slope != null) append(" • slope=${"%.3f".format(slope)}")
                    if (r2 != null) append(" R2=${"%.2f".format(r2)}")
                    if (exceeds != null) append(if (exceeds) " • >RAND" else " • <=rand")
                }
            }
            "kv_persistence_suite" -> {
                val vecId = (res["vector_id"] as? JsonPrimitive)?.content ?: ""
                val cma = res["counterbalanced_cma_slope"]?.jsonPrimitive?.doubleOrNull
                val asym = res["counterbalanced_asymmetry_max_dose"]?.jsonPrimitive?.doubleOrNull
                val pSigned = res["pooled_p_val_signed_greater"]?.jsonPrimitive?.doubleOrNull
                buildString {
                    append("SUITE ").append(vecId)
                    if (cma != null) append(" • cma=${"%.3f".format(cma)}")
                    if (asym != null) append(" asym=${"%.3f".format(asym)}")
                    if (pSigned != null) append(" p=${"%.3f".format(pSigned)}")
                }
            }
            "logit_lens" -> {
                val nTok = res["prompt_tokens"]?.jsonPrimitive?.intOrNull ?: 0
                val nLay = (res["layers"] as? kotlinx.serialization.json.JsonArray)?.size ?: 0
                "LogitLens • $nTok tok • $nLay probed layers"
            }
            "vector_geometry" -> {
                val parts = mutableListOf<String>()
                if (res.containsKey("pairwise")) parts += "pairwise"
                if (res.containsKey("unembed")) parts += "unembed"
                if (res.containsKey("orthogonalized")) {
                    val orthName = (res["orthogonalized"]?.jsonObject?.get("name") as? JsonPrimitive)?.content ?: "orth"
                    parts += "orth=$orthName"
                }
                parts.joinToString(" • ").ifBlank { "geometry" }
            }
            "calibrate_dose" -> {
                val rho = res["selected_rho"]?.jsonPrimitive?.doubleOrNull
                val passed = (res["passed_both_hurdles"] as? JsonPrimitive)?.booleanOrNull ?: false
                "rho=${rho?.let { "%.2f".format(it) } ?: "?"} • ${if (passed) "HURDLE PASS" else "fallback"}"
            }
            else -> "ok"
        }
    }
}
