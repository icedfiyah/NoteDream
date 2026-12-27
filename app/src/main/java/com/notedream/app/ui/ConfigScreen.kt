package com.notedream.app.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.ui.unit.dp
import com.notedream.app.data.AppPreferences
import com.notedream.engine.ExecutionMode
import com.notedream.engine.GpuBackendType
import com.notedream.engine.KvCacheQuant
import com.notedream.engine.NpuBackendType
import java.util.Locale
import kotlin.math.roundToInt

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ConfigScreen(viewModel: MainViewModel) {
    val prefs by viewModel.preferences.collectAsState()
    val roofline by viewModel.roofline.collectAsState()
    val hardware by viewModel.hardware.collectAsState()
    val isCalibrating by viewModel.isCalibrating.collectAsState()

    LazyColumn(
        modifier = Modifier
            .fillMaxSize()
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        // Roofline Calibration card
        item {
            Card(
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(modifier = Modifier.padding(14.dp)) {
                    Text("Roofline Calibration", style = MaterialTheme.typography.titleMedium)
                    Spacer(Modifier.height(4.dp))
                    Text(
                        text = "SoC: ${hardware.soc.ifBlank { "SM8250-AB (Snapdragon 865+)" }} • " +
                            "Thermal scale: ${String.format(Locale.US, "%.2f", roofline.thermalScale)}",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Spacer(Modifier.height(8.dp))
                    AccelMetricRow("CPU (A77)", roofline.cpu.available, roofline.cpu.peakGops, roofline.cpu.memBwGbPerSec)
                    AccelMetricRow("GPU (Adreno 650)", roofline.gpu.available, roofline.gpu.peakGops, roofline.gpu.memBwGbPerSec)
                    AccelMetricRow("NPU (Hexagon 698)", roofline.npu.available, roofline.npu.peakGops, roofline.npu.memBwGbPerSec)
                    if (roofline.subsetContention.isNotEmpty()) {
                        Spacer(Modifier.height(6.dp))
                        val worstMem = roofline.subsetContention.minOfOrNull { it.alphaMem } ?: 1.0
                        val worstCompute = roofline.subsetContention.minOfOrNull { it.alphaCompute } ?: 1.0
                        Text(
                            text = "Contention floor — α_mem: ${String.format(Locale.US, "%.2f", worstMem)} • " +
                                "α_compute: ${String.format(Locale.US, "%.2f", worstCompute)}",
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Spacer(Modifier.height(10.dp))
                    Button(
                        onClick = { viewModel.runRooflineCalibration() },
                        enabled = !isCalibrating,
                    ) {
                        if (isCalibrating) {
                            CircularProgressIndicator(modifier = Modifier.size(16.dp), strokeWidth = 2.dp)
                            Spacer(Modifier.width(8.dp))
                        }
                        Text(if (isCalibrating) "Calibrating..." else "Run Roofline Calibration")
                    }
                }
            }
        }

        // Sampling & Model Setup
        item {
            var seedText by remember(prefs.seed) { mutableStateOf(prefs.seed.toString()) }
            var systemPromptText by remember(prefs.defaultSystemPrompt) {
                mutableStateOf(prefs.defaultSystemPrompt)
            }
            Card(
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(modifier = Modifier.padding(14.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text("Sampling & Model Setup", style = MaterialTheme.typography.titleMedium)
                        FilledTonalButton(onClick = { viewModel.resetSamplingDefaults() }) {
                            Text("Reset Sampling")
                        }
                    }
                    Spacer(Modifier.height(6.dp))

                    Text(
                        text = "Temperature: ${String.format(Locale.US, "%.2f", prefs.temperature)}",
                        style = MaterialTheme.typography.bodySmall,
                    )
                    Slider(
                        value = prefs.temperature,
                        onValueChange = { v ->
                            val snapped = ((v * 20f).roundToInt() / 20f).coerceIn(0f, 2f)
                            viewModel.updatePreferences { it.copy(temperature = snapped) }
                        },
                        valueRange = 0f..2f,
                    )

                    Text(
                        text = "Top-P: ${String.format(Locale.US, "%.2f", prefs.topP)}",
                        style = MaterialTheme.typography.bodySmall,
                    )
                    Slider(
                        value = prefs.topP,
                        onValueChange = { v ->
                            val snapped = ((v * 20f).roundToInt() / 20f).coerceIn(0.05f, 1f)
                            viewModel.updatePreferences { it.copy(topP = snapped) }
                        },
                        valueRange = 0.05f..1f,
                    )

                    Text(
                        text = if (prefs.topK == 0) "Top-K: Off (0)" else "Top-K: ${prefs.topK}",
                        style = MaterialTheme.typography.bodySmall,
                    )
                    Slider(
                        value = prefs.topK.toFloat(),
                        onValueChange = { v ->
                            val snapped = (v.roundToInt()).coerceIn(0, 200)
                            viewModel.updatePreferences { it.copy(topK = snapped) }
                        },
                        valueRange = 0f..200f,
                    )

                    Text(
                        text = "Min-P: ${String.format(Locale.US, "%.2f", prefs.minP)}",
                        style = MaterialTheme.typography.bodySmall,
                    )
                    Slider(
                        value = prefs.minP,
                        onValueChange = { v ->
                            val snapped = ((v * 100f).roundToInt() / 100f).coerceIn(0f, 0.50f)
                            viewModel.updatePreferences { it.copy(minP = snapped) }
                        },
                        valueRange = 0f..0.50f,
                    )

                    Text(
                        text = "Repeat Penalty: ${String.format(Locale.US, "%.2f", prefs.repeatPenalty)}",
                        style = MaterialTheme.typography.bodySmall,
                    )
                    Slider(
                        value = prefs.repeatPenalty,
                        onValueChange = { v ->
                            val snapped = ((v * 20f).roundToInt() / 20f).coerceIn(1f, 1.50f)
                            viewModel.updatePreferences { it.copy(repeatPenalty = snapped) }
                        },
                        valueRange = 1f..1.50f,
                    )

                    Text(
                        text = "Frequency Penalty: ${String.format(Locale.US, "%.2f", prefs.frequencyPenalty)}",
                        style = MaterialTheme.typography.bodySmall,
                    )
                    Slider(
                        value = prefs.frequencyPenalty,
                        onValueChange = { v ->
                            val snapped = ((v * 20f).roundToInt() / 20f).coerceIn(0f, 2f)
                            viewModel.updatePreferences { it.copy(frequencyPenalty = snapped) }
                        },
                        valueRange = 0f..2f,
                    )

                    Text(
                        text = "Presence Penalty: ${String.format(Locale.US, "%.2f", prefs.presencePenalty)}",
                        style = MaterialTheme.typography.bodySmall,
                    )
                    Slider(
                        value = prefs.presencePenalty,
                        onValueChange = { v ->
                            val snapped = ((v * 20f).roundToInt() / 20f).coerceIn(0f, 2f)
                            viewModel.updatePreferences { it.copy(presencePenalty = snapped) }
                        },
                        valueRange = 0f..2f,
                    )

                    Text(
                        text = "Max Tokens: ${prefs.maxTokens}",
                        style = MaterialTheme.typography.bodySmall,
                    )
                    Slider(
                        value = prefs.maxTokens.toFloat(),
                        onValueChange = { v ->
                            val snapped = ((v / 64f).roundToInt() * 64).coerceIn(64, 4096)
                            viewModel.updatePreferences { it.copy(maxTokens = snapped) }
                        },
                        valueRange = 64f..4096f,
                    )

                    Spacer(Modifier.height(6.dp))
                    OutlinedTextField(
                        value = seedText,
                        onValueChange = { raw ->
                            seedText = raw
                            val parsed = raw.trim().toIntOrNull()
                            if (parsed != null) {
                                viewModel.updatePreferences { it.copy(seed = parsed) }
                            }
                        },
                        label = { Text("Seed (-1 = random)") },
                        singleLine = true,
                        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                        modifier = Modifier.fillMaxWidth(),
                    )

                    Spacer(Modifier.height(8.dp))
                    OutlinedTextField(
                        value = systemPromptText,
                        onValueChange = { txt ->
                            systemPromptText = txt
                            viewModel.updatePreferences { it.copy(defaultSystemPrompt = txt) }
                        },
                        label = { Text("Default System Prompt (optional)") },
                        minLines = 2,
                        maxLines = 4,
                        modifier = Modifier.fillMaxWidth(),
                    )
                }
            }
        }

        // Execution Mode & Backends
        item {
            Card(
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(modifier = Modifier.padding(14.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text("Scheduler & Accelerators", style = MaterialTheme.typography.titleMedium)
                        FilledTonalButton(onClick = { viewModel.applyOptimalConfig() }) {
                            Text("Optimal")
                        }
                    }
                    Text(
                        text = AppPreferences.OPTIMAL_PRESET_SUMMARY,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Spacer(Modifier.height(8.dp))
                    Text("Execution Mode", style = MaterialTheme.typography.bodySmall)
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        ExecutionMode.entries.forEach { m ->
                            FilterChip(
                                selected = prefs.mode == m,
                                onClick = { viewModel.updatePreferences { it.copy(mode = m) } },
                                label = { Text(m.name) },
                            )
                        }
                    }

                    Spacer(Modifier.height(8.dp))
                    Text("GPU Backend (Adreno 650)", style = MaterialTheme.typography.bodySmall)
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        GpuBackendType.entries.forEach { backend ->
                            FilterChip(
                                selected = prefs.gpuBackend == backend,
                                onClick = { viewModel.updatePreferences { it.copy(gpuBackend = backend) } },
                                label = { Text(backend.name) },
                            )
                        }
                    }

                    Spacer(Modifier.height(6.dp))
                    Text(
                        text = "GPU Layers (0 = Auto / Prefill Offload): ${prefs.nGpuLayers}",
                        style = MaterialTheme.typography.bodySmall,
                    )
                    Slider(
                        value = prefs.nGpuLayers.toFloat(),
                        onValueChange = { v ->
                            viewModel.updatePreferences { it.copy(nGpuLayers = v.roundToInt()) }
                        },
                        valueRange = 0f..80f,
                    )

                    Spacer(Modifier.height(8.dp))
                    Text("NPU Backend (Hexagon 698 v66)", style = MaterialTheme.typography.bodySmall)
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        NpuBackendType.entries.forEach { backend ->
                            FilterChip(
                                selected = prefs.npuBackend == backend,
                                onClick = { viewModel.updatePreferences { it.copy(npuBackend = backend) } },
                                label = { Text(backend.name) },
                            )
                        }
                    }

                    Spacer(Modifier.height(6.dp))
                    Text(
                        text = "NPU Prefill Share: ${(prefs.npuPrefillRatio * 100).roundToInt()}%",
                        style = MaterialTheme.typography.bodySmall,
                    )
                    Slider(
                        value = prefs.npuPrefillRatio,
                        onValueChange = { v ->
                            viewModel.updatePreferences { it.copy(npuPrefillRatio = v) }
                        },
                        valueRange = 0f..1f,
                    )
                }
            }
        }

        // Micro-Batching, CPU Affinity & KV Cache
        item {
            Card(
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(modifier = Modifier.padding(14.dp)) {
                    Text("SD865+ Tuning & Memory", style = MaterialTheme.typography.titleMedium)
                    Spacer(Modifier.height(8.dp))

                    Text(
                        text = "Causal Micro-Batch Size: ${prefs.microBatchSize}",
                        style = MaterialTheme.typography.bodySmall,
                    )
                    Slider(
                        value = prefs.microBatchSize.toFloat(),
                        onValueChange = { v ->
                            val snapped = ((v / 16f).roundToInt() * 16).coerceIn(16, 256)
                            viewModel.updatePreferences { it.copy(microBatchSize = snapped) }
                        },
                        valueRange = 16f..256f,
                    )

                    Text(
                        text = "CPU Threads: ${prefs.nThreads}",
                        style = MaterialTheme.typography.bodySmall,
                    )
                    Slider(
                        value = prefs.nThreads.toFloat(),
                        onValueChange = { v ->
                            viewModel.updatePreferences { it.copy(nThreads = v.roundToInt()) }
                        },
                        valueRange = 1f..8f,
                        steps = 6,
                    )

                    Text(
                        text = "Context Window: ${prefs.contextSize}",
                        style = MaterialTheme.typography.bodySmall,
                    )
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        listOf(1024, 2048, 4096, 8192, 16384).forEach { ctx ->
                            FilterChip(
                                selected = prefs.contextSize == ctx,
                                onClick = {
                                    viewModel.updatePreferences {
                                        it.copy(
                                            contextSize = ctx,
                                            autoCompactThresholdTokens = AppPreferences.clampAutoCompactThreshold(
                                                it.autoCompactThresholdTokens,
                                                ctx,
                                            ),
                                        )
                                    }
                                },
                                label = { Text("$ctx") },
                            )
                        }
                    }

                    Spacer(Modifier.height(8.dp))
                    val maxAutoCompact = AppPreferences.maxAutoCompactThreshold(prefs.contextSize)
                    val clampedAutoCompact = AppPreferences.clampAutoCompactThreshold(
                        prefs.autoCompactThresholdTokens,
                        prefs.contextSize,
                    )
                    Text(
                        text = if (clampedAutoCompact <= 0) {
                            "Auto-Compact: Off"
                        } else {
                            String.format(
                                Locale.US,
                                "Auto-Compact: %,d tok (max < %,d)",
                                clampedAutoCompact,
                                prefs.contextSize,
                            )
                        },
                        style = MaterialTheme.typography.bodySmall,
                    )
                    Slider(
                        value = clampedAutoCompact.toFloat(),
                        onValueChange = { v ->
                            val raw = if (v < 64f) 0 else ((v / 128f).roundToInt() * 128)
                            val clamped = AppPreferences.clampAutoCompactThreshold(raw, prefs.contextSize)
                            viewModel.updatePreferences { it.copy(autoCompactThresholdTokens = clamped) }
                        },
                        valueRange = 0f..maxAutoCompact.toFloat().coerceAtLeast(128f),
                    )

                    Spacer(Modifier.height(8.dp))
                    Text("KV Cache Quantization", style = MaterialTheme.typography.bodySmall)
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        KvCacheQuant.entries.forEach { q ->
                            FilterChip(
                                selected = prefs.kvQuant == q,
                                onClick = { viewModel.updatePreferences { it.copy(kvQuant = q) } },
                                label = { Text(q.name) },
                            )
                        }
                    }

                    val ceilingGb = (prefs.ramCeilingBytes / (1024.0 * 1024.0 * 1024.0)).toFloat()
                    Text(
                        text = "RAM Ceiling (lmkd guard): ${String.format(Locale.US, "%.1f GB", ceilingGb)}",
                        style = MaterialTheme.typography.bodySmall,
                    )
                    Slider(
                        value = ceilingGb,
                        onValueChange = { v ->
                            val bytes = (v * 1024.0 * 1024.0 * 1024.0).toLong()
                            viewModel.updatePreferences { it.copy(ramCeilingBytes = bytes) }
                        },
                        valueRange = 2f..10f,
                    )

                    ToggleRow(
                        title = "Lock 4x Cortex-A77 Big Cores (0xF0)",
                        subtitle = "Pins compute to Gold+Prime cores; reserves Silver (0x0F) for fast-sync polling",
                        checked = prefs.lockBigCores,
                        onCheckedChange = { c -> viewModel.updatePreferences { it.copy(lockBigCores = c) } },
                    )
                    ToggleRow(
                        title = "Flash Attention",
                        subtitle = "Reduces KV memory traffic during long prefill",
                        checked = prefs.flashAttention,
                        onCheckedChange = { c -> viewModel.updatePreferences { it.copy(flashAttention = c) } },
                    )
                    ToggleRow(
                        title = "mmap Weights",
                        subtitle = "Low-copy UFS 3.1 paging (off saves ~1.5 GB RAM with CPU_REPACK)",
                        checked = prefs.useMmap,
                        onCheckedChange = { c -> viewModel.updatePreferences { it.copy(useMmap = c) } },
                    )
                    ToggleRow(
                        title = "mlock Weights",
                        subtitle = "Pin pages in LPDDR5 (watch RAM ceiling)",
                        checked = prefs.useMlock,
                        onCheckedChange = { c -> viewModel.updatePreferences { it.copy(useMlock = c) } },
                    )
                    ToggleRow(
                        title = "Speculative Decoding",
                        subtitle = "Verify draft model tokens using selected Draft GGUF",
                        checked = prefs.speculativeDecoding,
                        onCheckedChange = { c ->
                            viewModel.updatePreferences { it.copy(speculativeDecoding = c) }
                        },
                    )
                    ToggleRow(
                        title = "Thermal Guard",
                        subtitle = "Derates micro-batching & threads on ADPF thermal status events",
                        checked = prefs.thermalGuard,
                        onCheckedChange = { c -> viewModel.updatePreferences { it.copy(thermalGuard = c) } },
                    )

                    Spacer(Modifier.height(10.dp))
                    Button(
                        onClick = { viewModel.applyConfigToActiveModel() },
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text("Apply to Active Model")
                    }
                }
            }
        }
    }
}

@Composable
private fun AccelMetricRow(label: String, available: Boolean, gops: Double, bwGbS: Double) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 2.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.bodySmall,
            color = if (available) {
                MaterialTheme.colorScheme.onSurface
            } else {
                MaterialTheme.colorScheme.onSurfaceVariant
            },
        )
        Text(
            text = if (available) {
                String.format(Locale.US, "%.0f GOPS • %.1f GB/s", gops, bwGbS)
            } else {
                "Unavailable"
            },
            style = MaterialTheme.typography.labelMedium,
            color = if (available) {
                MaterialTheme.colorScheme.primary
            } else {
                MaterialTheme.colorScheme.onSurfaceVariant
            },
        )
    }
}

@Composable
private fun ToggleRow(
    title: String,
    subtitle: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(title, style = MaterialTheme.typography.bodyMedium)
            Text(
                subtitle,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        Spacer(Modifier.width(8.dp))
        Switch(checked = checked, onCheckedChange = onCheckedChange)
    }
}
