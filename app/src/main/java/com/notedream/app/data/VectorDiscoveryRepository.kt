package com.notedream.app.data

import android.content.Context
import com.notedream.engine.ModelMetadataDto
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.File
import java.time.Instant

@Serializable
data class DiscoveredVectorInfo(
    @SerialName("preset_id") val presetId: String = "",
    @SerialName("file_path") val filePath: String = "",
    @SerialName("best_layer") val bestLayer: Int = 1,
    @SerialName("optimal_layer") val optimalLayer: Int? = null,
    @SerialName("probe_peak_layer") val probePeakLayer: Int? = null,
    @SerialName("probe_peak_auroc") val probePeakAuroc: Double? = null,
    @SerialName("cv_auroc") val cvAuroc: Double = 0.0,
    @SerialName("cv_cohens_d") val cvCohensD: Double = 0.0,
    @SerialName("neutral_rms") val neutralRms: Double = 0.0,
    @SerialName("pos_neg_anti_cosine") val posNegAntiCosine: Double = 0.0,
    @SerialName("discovered_at_utc") val discoveredAtUtc: String = "",
) {
    fun effectiveSteeringLayer(): Int = optimalLayer ?: bestLayer

    fun effectiveProbePeakLayer(): Int = probePeakLayer ?: bestLayer
}

@Serializable
data class ModelDiscoveryProfile(
    @SerialName("model_key") val modelKey: String = "",
    @SerialName("model_name") val modelName: String = "",
    @SerialName("arch") val arch: String = "",
    @SerialName("n_layers") val nLayers: Int = 0,
    @SerialName("n_embd") val nEmbd: Int = 0,
    @SerialName("calibrated_rho") val calibratedRho: Float? = null,
    @SerialName("updated_at_utc") val updatedAtUtc: String = "",
    @SerialName("vectors") val vectors: Map<String, DiscoveredVectorInfo> = emptyMap(),
    @SerialName("failed_presets") val failedPresets: Map<String, String> = emptyMap(),
)

/**
 * Per-model steering vector discovery storage and profile persistence.
 *
 * Vectors are stored under `<baseDir>/steering/models/<modelKey>/<slug>.gguf`
 * alongside `<baseDir>/steering/models/<modelKey>/discovery_profile.json`.
 */
class VectorDiscoveryRepository(private val baseDir: File) {

    constructor(context: Context) : this(context.getExternalFilesDir(null) ?: context.filesDir)

    companion object {
        private val JSON = Json {
            ignoreUnknownKeys = true
            isLenient = true
            prettyPrint = true
            encodeDefaults = true
        }

        fun sanitizeModelId(raw: String): String =
            raw.trim()
                .replace(Regex("[^A-Za-z0-9._-]+"), "_")
                .trim('_')
                .ifBlank { "model" }

        fun computeModelKey(meta: ModelMetadataDto): String {
            val rawId = meta.name.ifBlank { File(meta.path).nameWithoutExtension }
            return "${sanitizeModelId(rawId)}_L${meta.nLayers}_D${meta.nEmbd}"
        }
    }

    fun steeringDir(): File = File(baseDir, "steering").apply { mkdirs() }

    fun modelsSteeringRoot(): File = File(steeringDir(), "models").apply { mkdirs() }

    fun modelSteeringDir(modelKey: String): File {
        val safeKey = sanitizeModelId(modelKey)
        return File(modelsSteeringRoot(), safeKey).apply { mkdirs() }
    }

    fun profileFile(modelKey: String): File {
        val safeKey = sanitizeModelId(modelKey)
        return File(File(modelsSteeringRoot(), safeKey), "discovery_profile.json")
    }

    fun loadProfile(modelKey: String): ModelDiscoveryProfile? {
        val file = profileFile(modelKey)
        if (!file.isFile) return null
        return runCatching {
            JSON.decodeFromString(ModelDiscoveryProfile.serializer(), file.readText(Charsets.UTF_8))
        }.getOrNull()
    }

    fun getOrCreateProfile(meta: ModelMetadataDto): ModelDiscoveryProfile {
        val key = computeModelKey(meta)
        val existing = loadProfile(key)
        if (existing != null) {
            return existing.copy(
                modelKey = key,
                modelName = meta.name.ifBlank { existing.modelName },
                arch = meta.arch.ifBlank { existing.arch },
                nLayers = meta.nLayers.takeIf { it > 0 } ?: existing.nLayers,
                nEmbd = meta.nEmbd.takeIf { it > 0 } ?: existing.nEmbd,
            )
        }
        return ModelDiscoveryProfile(
            modelKey = key,
            modelName = meta.name.ifBlank { File(meta.path).nameWithoutExtension },
            arch = meta.arch,
            nLayers = meta.nLayers,
            nEmbd = meta.nEmbd,
            calibratedRho = null,
            updatedAtUtc = Instant.now().toString(),
            vectors = emptyMap(),
        )
    }

    fun saveProfile(profile: ModelDiscoveryProfile): ModelDiscoveryProfile {
        val updated = if (profile.updatedAtUtc.isBlank()) {
            profile.copy(updatedAtUtc = Instant.now().toString())
        } else {
            profile
        }
        val dir = modelSteeringDir(updated.modelKey)
        val target = File(dir, "discovery_profile.json")
        target.writeText(JSON.encodeToString(ModelDiscoveryProfile.serializer(), updated), Charsets.UTF_8)
        return updated
    }
}
