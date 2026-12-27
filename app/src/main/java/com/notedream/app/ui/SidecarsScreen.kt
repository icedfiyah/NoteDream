package com.notedream.app.ui

import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ElevatedCard
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import com.notedream.engine.SidecarBackend
import com.notedream.engine.SidecarRole
import com.notedream.engine.SidecarStatusDto
import java.io.File
import kotlin.math.roundToInt

/**
 * Headless Sidecars console for Vulkan (Adreno 650) & Hexagon 698 (qti-dsp)
 * concurrent Embedding, Reranker, and Audio Encoder pipelines.
 */
@Composable
fun SidecarsScreen(
    viewModel: MainViewModel,
    onImportSidecarGguf: () -> Unit,
) {
    val sidecars by viewModel.sidecars.collectAsState()
    val availableModels by viewModel.availableSidecarModels.collectAsState()
    val isBusy by viewModel.isSidecarBusy.collectAsState()
    val testResult by viewModel.sidecarTestResult.collectAsState()
    val ceilingMb by viewModel.sidecarRamCeilingMb.collectAsState()

    val scroll = rememberScrollState()
    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(scroll)
            .padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        ElevatedCard(modifier = Modifier.fillMaxWidth()) {
            Column(
                modifier = Modifier.padding(12.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text("Sidecar Runtime", style = MaterialTheme.typography.titleMedium)
                    Text(
                        text = "RAM Ceiling: ${ceilingMb} MB",
                        style = MaterialTheme.typography.labelMedium,
                        fontFamily = FontFamily.Monospace,
                    )
                }
                Text(
                    text = "Runs under sidecarMutex concurrently with primary CPU LLM decode.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Slider(
                    value = ceilingMb.toFloat(),
                    onValueChange = { viewModel.setSidecarRamCeilingMb(it.roundToInt()) },
                    valueRange = 256f..2048f,
                    steps = 13,
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    OutlinedButton(
                        onClick = { viewModel.scanSidecarModels() },
                        enabled = !isBusy,
                        modifier = Modifier.weight(1f),
                    ) {
                        Text("Scan GGUFs")
                    }
                    OutlinedButton(
                        onClick = onImportSidecarGguf,
                        enabled = !isBusy,
                        modifier = Modifier.weight(1f),
                    ) {
                        Text("Import GGUF")
                    }
                }
                if (!testResult.isNullOrBlank()) {
                    HorizontalDivider()
                    Text(
                        text = testResult!!,
                        style = MaterialTheme.typography.bodySmall,
                        fontFamily = FontFamily.Monospace,
                    )
                }
            }
        }

        listOf(
            SidecarRole.EMBEDDING,
            SidecarRole.RERANKER,
            SidecarRole.AUDIO_ENCODER,
        ).forEach { role ->
            val status = sidecars.firstOrNull { it.role == role } ?: SidecarStatusDto(role = role)
            SidecarRoleCard(
                role = role,
                status = status,
                availableModels = availableModels,
                isBusy = isBusy,
                onLoad = { backend, path, ctxSize, gpuLayers, threads ->
                    viewModel.loadSidecar(
                        role = role,
                        backend = backend,
                        modelPath = path,
                        contextSize = ctxSize,
                        nThreads = threads,
                        nGpuLayers = gpuLayers,
                    )
                },
                onUnload = { viewModel.unloadSidecar(role) },
                onSelfTest = {
                    when (role) {
                        SidecarRole.EMBEDDING -> viewModel.testEmbeddingSidecar()
                        SidecarRole.RERANKER -> viewModel.testRerankerSidecar()
                        SidecarRole.AUDIO_ENCODER -> viewModel.testAudioSidecar()
                        SidecarRole.CUSTOM -> Unit
                    }
                },
            )
        }
        Spacer(Modifier.height(12.dp))
    }
}

@Composable
private fun SidecarRoleCard(
    role: SidecarRole,
    status: SidecarStatusDto,
    availableModels: List<String>,
    isBusy: Boolean,
    onLoad: (SidecarBackend, String, Int, Int, Int) -> Unit,
    onUnload: () -> Unit,
    onSelfTest: () -> Unit,
) {
    val defaultBackend = remember(role) {
        if (role == SidecarRole.AUDIO_ENCODER) SidecarBackend.NNAPI_HEXAGON else SidecarBackend.VULKAN
    }
    var selectedBackend by remember(role) { mutableStateOf(defaultBackend) }
    var modelPath by remember(role) { mutableStateOf(status.modelPath) }
    var ctxSize by remember(role) { mutableIntStateOf(512) }
    var nGpuLayers by remember(role) { mutableIntStateOf(99) }
    var nThreads by remember(role) { mutableIntStateOf(4) }
    var dropdownExpanded by remember { mutableStateOf(false) }

    val roleTitle = when (role) {
        SidecarRole.EMBEDDING -> "Embedding Sidecar"
        SidecarRole.RERANKER -> "Reranker Sidecar"
        SidecarRole.AUDIO_ENCODER -> "Audio Encoder Sidecar"
        SidecarRole.CUSTOM -> "Custom Sidecar"
    }

    ElevatedCard(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(roleTitle, style = MaterialTheme.typography.titleMedium)
                Text(
                    text = if (status.loaded) "LOADED" else "IDLE",
                    style = MaterialTheme.typography.labelMedium,
                    fontFamily = FontFamily.Monospace,
                    color = if (status.loaded) {
                        MaterialTheme.colorScheme.primary
                    } else {
                        MaterialTheme.colorScheme.onSurfaceVariant
                    },
                )
            }

            if (status.loaded) {
                val ramMb = status.estimatedRamBytes / (1024f * 1024f)
                Text(
                    text = "Active: ${status.backend.name} (${status.activeDevice}) • " +
                        "dim=${status.outputDim} • ${"%.1f".format(ramMb)}MB • last=${"%.1f".format(status.lastLatencyMs)}ms",
                    style = MaterialTheme.typography.bodySmall,
                    fontFamily = FontFamily.Monospace,
                )
            } else if (status.lastError.isNotBlank()) {
                Text(
                    text = "Last error: ${status.lastError}",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.error,
                )
            }

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                SidecarBackend.entries.forEach { backend ->
                    FilterChip(
                        selected = selectedBackend == backend,
                        onClick = { selectedBackend = backend },
                        label = { Text(backend.name) },
                    )
                }
            }

            if (selectedBackend == SidecarBackend.NNAPI_HEXAGON) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = if (role == SidecarRole.AUDIO_ENCODER) {
                            "Built-in Hexagon 698 INT8/FP16 mel encoder (or pick GGUF)"
                        } else {
                            "Built-in Hexagon 698 static MLP (or pick GGUF)"
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.weight(1f),
                    )
                    OutlinedButton(onClick = { modelPath = "" }) {
                        Text("Built-in")
                    }
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                OutlinedTextField(
                    value = modelPath,
                    onValueChange = { modelPath = it },
                    label = { Text("GGUF Path (empty for built-in Hexagon)") },
                    singleLine = true,
                    modifier = Modifier.weight(1f),
                )
                Box {
                    OutlinedButton(onClick = { dropdownExpanded = true }) {
                        Text("Pick")
                    }
                    DropdownMenu(
                        expanded = dropdownExpanded,
                        onDismissRequest = { dropdownExpanded = false },
                    ) {
                        if (availableModels.isEmpty()) {
                            DropdownMenuItem(
                                text = { Text("No GGUFs found in models/sidecars") },
                                onClick = { dropdownExpanded = false },
                            )
                        } else {
                            availableModels.forEach { path ->
                                DropdownMenuItem(
                                    text = { Text(File(path).name) },
                                    onClick = {
                                        modelPath = path
                                        dropdownExpanded = false
                                    },
                                )
                            }
                        }
                    }
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Text(
                    text = "ctx=$ctxSize • gpuLayers=$nGpuLayers • threads=$nThreads",
                    style = MaterialTheme.typography.labelSmall,
                    fontFamily = FontFamily.Monospace,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Button(
                    onClick = { onLoad(selectedBackend, modelPath.trim(), ctxSize, nGpuLayers, nThreads) },
                    enabled = !isBusy,
                    modifier = Modifier.weight(1f),
                ) {
                    Text("Load")
                }
                OutlinedButton(
                    onClick = onUnload,
                    enabled = !isBusy && status.loaded,
                    modifier = Modifier.weight(1f),
                ) {
                    Text("Unload")
                }
                OutlinedButton(
                    onClick = onSelfTest,
                    enabled = !isBusy && status.loaded,
                    modifier = Modifier.weight(1f),
                ) {
                    Text("Self-Test")
                }
            }
        }
    }
}
