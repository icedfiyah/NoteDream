package com.notedream.ipc

import android.os.Parcelable
import kotlinx.parcelize.Parcelize

@Parcelize
data class ModelMetadataParcel(
    val path: String,
    val name: String,
    val arch: String,
    val quantType: String,
    val paramCount: Long,
    val nLayers: Int,
    val contextLength: Int,
    val fileSizeBytes: Long,
    val estimatedRamBytes: Long
) : Parcelable

@Parcelize
data class InferenceRequestParcel(
    val requestId: String,
    val prompt: String,
    val maxTokens: Int = 256,
    val temperature: Float = 0.7f,
    val topP: Float = 0.9f,
    val topK: Int = 40,
    val repeatPenalty: Float = 1.1f,
    val stopSequences: List<String> = emptyList(),
    val seed: Int = -1,
    val useSharedMemory: Boolean = false
) : Parcelable

@Parcelize
data class EngineConfigParcel(
    val mode: Int = 0,
    val gpuBackend: Int = 0,
    val npuBackend: Int = 0,
    val nGpuLayers: Int = 0,
    val npuPrefillRatio: Float = 0.0f,
    val microBatchSize: Int = 64,
    val bigCoreAffinity: Boolean = true,
    val nThreads: Int = 4,
    val contextSize: Int = 4096,
    val kvQuant: Int = 1,
    val flashAttention: Boolean = true,
    val speculativeDecoding: Boolean = false,
    val draftModelPath: String = ""
) : Parcelable

@Parcelize
data class TelemetryParcel(
    val prefillTokS: Float = 0f,
    val decodeTokS: Float = 0f,
    val cpuUtilPct: Float = 0f,
    val gpuUtilPct: Float = 0f,
    val npuUtilPct: Float = 0f,
    val ramUsedBytes: Long = 0L,
    val thermalLevel: Int = 0,
    val activeMicroBatchSize: Int = 0,
    val contentionFactor: Float = 1f,
    val modelLoaded: Boolean = false,
    val activeModelName: String = ""
) : Parcelable