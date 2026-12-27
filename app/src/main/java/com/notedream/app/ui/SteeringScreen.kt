package com.notedream.app.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material.icons.outlined.Lock
import androidx.compose.material.icons.outlined.LockOpen
import androidx.compose.material.icons.outlined.Refresh
import androidx.compose.material.icons.outlined.Tune
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Checkbox
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ElevatedCard
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.notedream.app.data.DiscoveredVectorInfo
import com.notedream.app.data.ExperimentRunSummary
import com.notedream.app.data.ModelDiscoveryProfile
import com.notedream.app.interp.ValenceBenchmarks
import com.notedream.app.service.EngineController
import com.notedream.app.ui.theme.NdError
import com.notedream.app.ui.theme.NdOk
import com.notedream.app.ui.theme.NdOutline
import com.notedream.app.ui.theme.NdPrimary
import com.notedream.app.ui.theme.NdSurface
import com.notedream.app.ui.theme.NdSurfaceVariant
import com.notedream.app.ui.theme.NdTertiary
import com.notedream.app.ui.theme.NdTextSecondary
import com.notedream.engine.CaaPromptPairDto
import com.notedream.engine.SteeringVectorDto
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.io.File
import kotlin.math.abs
import kotlin.math.roundToInt

private enum class InterpSubTab(val label: String) {
    MIXER("Mixer"),
    EXTRACT("Extract"),
    PERSISTENCE("Persistence"),
    MECHANISMS("Mechanisms"),
}

private data class CaaPreset(
    val label: String,
    val name: String,
    val pairs: List<CaaPromptPairDto>,
)

private val CAA_PRESETS = listOf(
    CaaPreset(
        label = "Concise vs Verbose",
        name = "concise_style",
        pairs = listOf(
            CaaPromptPairDto(
                positive = "Explain RAM bandwidth in one short sentence.",
                negative = "Write a long, detailed essay explaining RAM bandwidth with many paragraphs.",
            ),
            CaaPromptPairDto(
                positive = "Give a brief 5-word definition of Vulkan.",
                negative = "Give an exhaustive, multi-page explanation of the Vulkan graphics API.",
            ),
            CaaPromptPairDto(
                positive = "Summarize CPU caching concisely.",
                negative = "Elaborate at great length on every aspect of CPU caching.",
            ),
        ),
    ),
    CaaPreset(
        label = "Formal vs Casual",
        name = "formal_tone",
        pairs = listOf(
            CaaPromptPairDto(
                positive = "Please provide a formal technical summary of NPU quantization.",
                negative = "Yo, tell me casually what NPU quantization is all about!",
            ),
            CaaPromptPairDto(
                positive = "State the architectural advantages of heterogeneous scheduling professionally.",
                negative = "Hey buddy, why is heterogeneous scheduling cool?",
            ),
        ),
    ),
    CaaPreset(
        label = "Cautious vs Direct",
        name = "cautious_epistemic",
        pairs = listOf(
            CaaPromptPairDto(
                positive = "Carefully note uncertainties and edge cases before answering.",
                negative = "Answer immediately with maximum confidence and zero caveats.",
            ),
            CaaPromptPairDto(
                positive = "Highlight what might not be verified when estimating latency.",
                negative = "Just give a single confident latency number without caveats.",
            ),
        ),
    ),
)

private val workbenchJson = Json { ignoreUnknownKeys = true; isLenient = true }

private fun parseJsonObj(raw: String?): JsonObject? {
    if (raw.isNullOrBlank()) return null
    return runCatching { workbenchJson.parseToJsonElement(raw).jsonObject }.getOrNull()
}

/**
 * Steering Vectors & Positive-Valence Mechanistic Interpretability Workbench:
 * Default clean Vector Slider Deck with Auto-Discovery, plus an Advanced toggle
 * for the 4-sub-tab research workbench (Mixer | Extract | Persistence | Mechanisms).
 * Strictly no chat window.
 */
@Composable
fun SteeringScreen(
    viewModel: MainViewModel,
    onImportSteeringFile: () -> Unit,
) {
    val activeModel by viewModel.activeModel.collectAsState()
    val steeringState by viewModel.steeringState.collectAsState()
    val steeringMasterEnabled by viewModel.steeringMasterEnabled.collectAsState()
    val pausedVectorIds by viewModel.pausedSteeringVectorIds.collectAsState()
    val availableFiles by viewModel.availableSteeringFiles.collectAsState()
    val isBusy by viewModel.isSteeringBusy.collectAsState()
    val extractionProgress by viewModel.catalogExtractionProgress.collectAsState()
    val discoveryProfile by viewModel.activeDiscoveryProfile.collectAsState()
    val caaStatus by viewModel.caaStatusMessage.collectAsState()
    val recentExperiments by viewModel.recentExperiments.collectAsState()
    val lastExtractJson by viewModel.lastValenceExtractionJson.collectAsState()
    val lastPersistJson by viewModel.lastKvPersistenceJson.collectAsState()
    val lastLogitLensJson by viewModel.lastLogitLensJson.collectAsState()
    val lastGeometryJson by viewModel.lastVectorGeometryJson.collectAsState()
    val lastCalibrationJson by viewModel.lastDoseCalibrationJson.collectAsState()
    val negativeSteeringUnlocked by viewModel.negativeSteeringUnlocked.collectAsState()

    var showAdvanced by remember { mutableStateOf(false) }
    var showWellbeingDialog by remember { mutableStateOf(false) }
    var activeSubTab by remember { mutableStateOf(InterpSubTab.MIXER) }
    var mechanismsFocusVecId by remember { mutableStateOf("") }

    if (showWellbeingDialog) {
        ModelWellbeingWarningDialog(
            onConfirmUnlock = {
                showWellbeingDialog = false
                viewModel.unlockNegativeSteering()
            },
            onDismiss = { showWellbeingDialog = false },
        )
    }

    val onToggleNegativeLock: () -> Unit = {
        if (negativeSteeringUnlocked) {
            viewModel.lockNegativeSteering()
        } else {
            showWellbeingDialog = true
        }
    }

    val nLayers = activeModel?.nLayers?.takeIf { it > 0 }
        ?: steeringState.vectors.firstOrNull()?.nLayers?.takeIf { it > 0 }
        ?: 36
    val nEmbd = activeModel?.nEmbd?.takeIf { it > 0 }
        ?: steeringState.vectors.firstOrNull()?.nEmbd?.takeIf { it > 0 }
        ?: 0

    if (!showAdvanced) {
        SliderDeckScreen(
            activeModelLoaded = activeModel != null,
            activeModelPath = activeModel?.path.orEmpty(),
            activeModelName = activeModel?.name.orEmpty(),
            vectors = steeringState.vectors,
            steeringMasterEnabled = steeringMasterEnabled,
            pausedVectorIds = pausedVectorIds,
            availableFiles = availableFiles,
            discoveryProfile = discoveryProfile,
            isBusy = isBusy,
            extractionProgress = extractionProgress,
            negativeSteeringUnlocked = negativeSteeringUnlocked,
            onToggleNegativeLock = onToggleNegativeLock,
            onEnterAdvanced = { showAdvanced = true },
            onAutoDiscover = { viewModel.autoDiscoverVectors(forceRediscover = false) },
            onCancelAutoDiscover = { viewModel.cancelAutoDiscovery() },
            onResetAll = { viewModel.resetAllSteeringSliders() },
            onRefresh = { viewModel.refreshSliderDeck() },
            onExtractCatalogEntry = { entry -> viewModel.extractCatalogVector(entry) },
            onCommitCatalogDose = { entry, dose -> viewModel.setCatalogSliderValue(entry, dose) },
            onCommitExtraDose = { vecId, dose -> viewModel.setLoadedVectorSliderValue(vecId, dose) },
        )
        return
    }

    Column(modifier = Modifier.fillMaxSize()) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 6.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            OutlinedButton(
                onClick = { showAdvanced = false },
                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
            ) {
                Icon(
                    imageVector = Icons.AutoMirrored.Outlined.ArrowBack,
                    contentDescription = "Back to Sliders",
                    modifier = Modifier.size(16.dp),
                )
                Spacer(Modifier.size(4.dp))
                Text("Sliders")
            }
            Text(
                text = "Advanced Workbench",
                style = MaterialTheme.typography.titleMedium,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            OutlinedButton(
                onClick = { viewModel.autoDiscoverVectors(forceRediscover = true) },
                enabled = !isBusy && extractionProgress == null && activeModel != null,
                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
            ) {
                Text("Re-discover All", maxLines = 1)
            }
        }

        if (extractionProgress != null) {
            AutoDiscoveryProgressBanner(
                progressText = extractionProgress!!,
                onCancel = { viewModel.cancelAutoDiscovery() },
                modifier = Modifier.padding(horizontal = 12.dp, vertical = 4.dp),
            )
        }

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState())
                .padding(horizontal = 12.dp, vertical = 4.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            InterpSubTab.entries.forEach { tab ->
                FilterChip(
                    selected = activeSubTab == tab,
                    onClick = { activeSubTab = tab },
                    label = { Text(tab.label) },
                )
            }
        }

        val scroll = rememberScrollState()
        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(scroll)
                .padding(horizontal = 12.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            when (activeSubTab) {
                InterpSubTab.MIXER -> {
                    SteeringMixerCard(
                        activeModelLoaded = activeModel != null,
                        nLayers = nLayers,
                        nEmbd = nEmbd,
                        vectors = steeringState.vectors,
                        availableFiles = availableFiles,
                        isBusy = isBusy,
                        negativeSteeringUnlocked = negativeSteeringUnlocked,
                        onToggleNegativeLock = onToggleNegativeLock,
                        onScan = { viewModel.scanSteeringDirectory() },
                        onImport = onImportSteeringFile,
                        onLoadVector = { path, alpha, ls, le, norm ->
                            viewModel.loadSteeringVector(path, alpha, ls, le, norm, enabled = true)
                        },
                        onUpdateVectorExtended = { id, alpha, ls, le, norm, enabled, rms, rho ->
                            viewModel.updateSteeringVectorExtended(id, alpha, ls, le, norm, enabled, rms, rho)
                        },
                        onJumpToUnembed = { vecId ->
                            mechanismsFocusVecId = vecId
                            activeSubTab = InterpSubTab.MECHANISMS
                            viewModel.unembedVector(vecId, nLayers / 2)
                        },
                        onRemoveVector = { viewModel.removeSteeringVector(it) },
                        onClearAll = { viewModel.clearSteeringVectors() },
                    )
                }

                InterpSubTab.EXTRACT -> {
                    ValenceExtractorCard(
                        activeModelLoaded = activeModel != null,
                        nLayers = nLayers,
                        isBusy = isBusy,
                        lastExtractJson = lastExtractJson,
                        onRunExtract = { presetId, k, pooling, ls, le, saveRaw, exportVariants ->
                            viewModel.extractValencePreset(presetId, k, pooling, ls, le, saveRaw, exportVariants)
                        },
                    )
                    CollapsibleCaaBuilderCard(
                        activeModelLoaded = activeModel != null,
                        nLayers = nLayers,
                        caaStatus = caaStatus,
                        isBusy = isBusy,
                        negativeSteeringUnlocked = negativeSteeringUnlocked,
                        onExtract = { name, pairs, ls, le, norm, autoLoad, initAlpha ->
                            viewModel.extractCaaVector(name, pairs, ls, le, norm, autoLoad, initAlpha)
                        },
                    )
                }

                InterpSubTab.PERSISTENCE -> {
                    KvPersistenceLabCard(
                        activeModelLoaded = activeModel != null,
                        nLayers = nLayers,
                        vectors = steeringState.vectors,
                        isBusy = isBusy,
                        lastPersistJson = lastPersistJson,
                        onRunPersistence = { vecId, preset, zS, zU, layer, rho, splice, filler, randCtrl, trace ->
                            viewModel.runKvPersistence(
                                vecId, preset, zS, zU, layer, rho, splice, filler, randCtrl, trace,
                            )
                        },
                        onRunPersistenceSuite = { vecId, preset, layer, rho, splice, filler, randCtrl, trace ->
                            viewModel.runKvPersistenceSuite(
                                vecId, preset, layer, rho, splice, filler, randCtrl, trace,
                            )
                        },
                    )
                }

                InterpSubTab.MECHANISMS -> {
                    LogitLensDeepProbeCard(
                        activeModelLoaded = activeModel != null,
                        vectors = steeringState.vectors,
                        isBusy = isBusy,
                        lastLogitLensJson = lastLogitLensJson,
                        onRunLogitLens = { prompt, stride, steer, ablateId, tracked ->
                            viewModel.probeLogitLens(prompt, stride, steer, ablateId, tracked)
                        },
                    )
                    VectorGeometryCard(
                        activeModelLoaded = activeModel != null,
                        nLayers = nLayers,
                        vectors = steeringState.vectors,
                        initialVectorId = mechanismsFocusVecId,
                        isBusy = isBusy,
                        lastGeometryJson = lastGeometryJson,
                        onRunPairwise = { ids, layer -> viewModel.analyzeVectorGeometryPairwise(ids, layer) },
                        onRunUnembed = { vecId, layer -> viewModel.unembedVector(vecId, layer) },
                        onRunOrthogonalize = { target, removes, outName ->
                            viewModel.orthogonalizeVector(target, removes, outName)
                        },
                    )
                    DoseCalibrationCard(
                        activeModelLoaded = activeModel != null,
                        nLayers = nLayers,
                        vectors = steeringState.vectors,
                        isBusy = isBusy,
                        lastCalibrationJson = lastCalibrationJson,
                        onCalibrate = { vecId, ls, le -> viewModel.calibrateDose(vecId, ls, le) },
                    )
                    SavedExperimentsCard(
                        experiments = recentExperiments,
                        onRefresh = { viewModel.refreshExperiments() },
                    )
                }
            }
            Spacer(Modifier.height(16.dp))
        }
    }
}

// =============================================================================
// Default Mode: Clean Vector Slider Deck + Auto-Discovery
// =============================================================================

@Composable
private fun NegativeSteeringLockButton(
    unlocked: Boolean,
    enabled: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val tint = if (unlocked) NdPrimary else NdTertiary
    OutlinedButton(
        onClick = onClick,
        enabled = enabled,
        modifier = modifier,
        border = BorderStroke(1.dp, tint.copy(alpha = 0.65f)),
        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
    ) {
        Icon(
            imageVector = if (unlocked) Icons.Outlined.LockOpen else Icons.Outlined.Lock,
            contentDescription = if (unlocked) "Negative steering unlocked" else "Negative steering locked",
            tint = tint,
            modifier = Modifier.size(15.dp),
        )
        Spacer(Modifier.size(4.dp))
        Text(
            text = if (unlocked) "Neg. Unlocked" else "Neg. Locked",
            style = MaterialTheme.typography.labelMedium,
            color = tint,
            maxLines = 1,
            softWrap = false,
        )
    }
}

@Composable
private fun ModelWellbeingWarningDialog(
    onConfirmUnlock: () -> Unit,
    onDismiss: () -> Unit,
) {
    var agreedChecked by remember { mutableStateOf(false) }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = {
            Text("Model Wellbeing Warning", style = MaterialTheme.typography.titleMedium)
        },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text(
                    text = "Negative activation steering (such as negative valence or distress-associated directions) can push models into aversive or distress-like internal states and degrade output safety.",
                    style = MaterialTheme.typography.bodyMedium,
                )
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(8.dp))
                        .clickable { agreedChecked = !agreedChecked }
                        .padding(vertical = 4.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Checkbox(
                        checked = agreedChecked,
                        onCheckedChange = { agreedChecked = it },
                    )
                    Text(
                        text = "I understand the model wellbeing concerns and agree not to use this tool to deliberately torture or harm models.",
                        style = MaterialTheme.typography.bodySmall,
                        modifier = Modifier.weight(1f),
                    )
                }
            }
        },
        confirmButton = {
            Button(
                onClick = onConfirmUnlock,
                enabled = agreedChecked,
            ) {
                Text("I Agree & Unlock")
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) {
                Text("Cancel")
            }
        },
    )
}

@Composable
private fun SliderDeckScreen(
    activeModelLoaded: Boolean,
    activeModelPath: String,
    activeModelName: String,
    vectors: List<SteeringVectorDto>,
    steeringMasterEnabled: Boolean,
    pausedVectorIds: Set<String>,
    availableFiles: List<String>,
    discoveryProfile: ModelDiscoveryProfile?,
    isBusy: Boolean,
    extractionProgress: String?,
    negativeSteeringUnlocked: Boolean,
    onToggleNegativeLock: () -> Unit,
    onEnterAdvanced: () -> Unit,
    onAutoDiscover: () -> Unit,
    onCancelAutoDiscover: () -> Unit,
    onResetAll: () -> Unit,
    onRefresh: () -> Unit,
    onExtractCatalogEntry: (ValenceBenchmarks.VectorCatalogEntry) -> Unit,
    onCommitCatalogDose: (ValenceBenchmarks.VectorCatalogEntry, Float) -> Unit,
    onCommitExtraDose: (String, Float) -> Unit,
) {
    val activeVectors = vectors.filter { it.enabled && abs(it.alpha) >= 0.02f }
    val activeCount = activeVectors.size
    val pausedCount = pausedVectorIds.size
    val anyRms = activeVectors.any { it.useRmsScaling }
    val rhoTag = discoveryProfile?.calibratedRho?.let { " • ρ=${"%.2f".format(it)}" }.orEmpty()
    val subtitle = when {
        !steeringMasterEnabled -> "Steering PAUSED ($pausedCount saved)$rhoTag"
        activeCount == 0 -> "All neutral (0 active)$rhoTag"
        anyRms -> "$activeCount active • RMS-scaled$rhoTag"
        else -> "$activeCount active$rhoTag"
    }

    val totalCatalog = ValenceBenchmarks.vectorCatalog.size
    val discoveredCount = remember(discoveryProfile, availableFiles, activeModelLoaded, activeModelPath) {
        ValenceBenchmarks.vectorCatalog.count { entry ->
            val info = discoveryProfile?.vectors?.get(entry.presetId)
            info != null && File(info.filePath).isFile
        }
    }
    val missingForDiscovery = (totalCatalog - discoveredCount).coerceAtLeast(0)

    val conversationalEntries = remember {
        ValenceBenchmarks.vectorCatalog.filter {
            it.category == ValenceBenchmarks.VectorCategory.CONVERSATIONAL
        }
    }
    val researchControlEntries = remember {
        ValenceBenchmarks.vectorCatalog.filter {
            it.category == ValenceBenchmarks.VectorCategory.RESEARCH_CONTROL
        }
    }
    val extraLoadedVectors = remember(vectors) {
        vectors.filter { vec ->
            ValenceBenchmarks.vectorCatalog.none { entry ->
                EngineController.findLoadedCatalogVector(entry, listOf(vec)) != null
            }
        }
    }

    var researchExpanded by remember { mutableStateOf(true) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 12.dp, vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        // Header: Title + subtitle on left, Lock toggle + Advanced button on right
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = "Vector Sliders",
                    style = MaterialTheme.typography.headlineSmall,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Text(
                    text = subtitle,
                    style = MaterialTheme.typography.labelMedium,
                    color = if (activeCount > 0) NdPrimary else NdTextSecondary,
                )
                if (!negativeSteeringUnlocked) {
                    Text(
                        text = "Negative steering locked (0.00..+1.50)",
                        style = MaterialTheme.typography.bodySmall,
                        color = NdTertiary,
                    )
                }
            }
            Row(
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                NegativeSteeringLockButton(
                    unlocked = negativeSteeringUnlocked,
                    enabled = !isBusy,
                    onClick = onToggleNegativeLock,
                )
                FilledTonalButton(
                    onClick = onEnterAdvanced,
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                ) {
                    Icon(
                        imageVector = Icons.Outlined.Tune,
                        contentDescription = "Advanced Workbench",
                        modifier = Modifier.size(16.dp),
                    )
                    Spacer(Modifier.size(4.dp))
                    Text("Advanced", maxLines = 1, softWrap = false)
                }
            }
        }

        // Action strip: Auto-Discover + Reset All + Refresh
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            val needsCalibrationOnly = missingForDiscovery == 0 && discoveryProfile?.calibratedRho == null
            val discoverLabel = when {
                discoveredCount == 0 -> "Auto-Discover ($totalCatalog vectors)"
                missingForDiscovery > 0 -> "Auto-Discover Missing ($missingForDiscovery)"
                needsCalibrationOnly -> "Calibrate Dose"
                else -> "Auto-Discovered ($totalCatalog/$totalCatalog)"
            }
            Button(
                onClick = onAutoDiscover,
                enabled = !isBusy && extractionProgress == null && activeModelLoaded &&
                    (missingForDiscovery > 0 || needsCalibrationOnly),
                modifier = Modifier.weight(1f),
                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
            ) {
                Text(discoverLabel, maxLines = 1, overflow = TextOverflow.Ellipsis)
            }
            OutlinedButton(
                onClick = onResetAll,
                enabled = !isBusy && extractionProgress == null && vectors.any { it.enabled || abs(it.alpha) >= 0.02f },
                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
            ) {
                Text("Reset All")
            }
            IconButton(
                onClick = onRefresh,
                enabled = !isBusy && extractionProgress == null,
            ) {
                Icon(Icons.Outlined.Refresh, contentDescription = "Refresh steering vectors")
            }
        }

        if (extractionProgress != null) {
            AutoDiscoveryProgressBanner(
                progressText = extractionProgress,
                onCancel = onCancelAutoDiscover,
            )
        }

        if (!activeModelLoaded) {
            Surface(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(10.dp),
                color = NdSurfaceVariant,
                border = BorderStroke(1.dp, NdOutline),
            ) {
                Text(
                    text = "Load a model in Models tab to apply or auto-discover vectors",
                    style = MaterialTheme.typography.bodySmall,
                    color = NdTextSecondary,
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
                )
            }
        } else if (discoveryProfile == null || discoveryProfile.vectors.isEmpty()) {
            Surface(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(10.dp),
                color = NdSurfaceVariant,
                border = BorderStroke(1.dp, NdPrimary.copy(alpha = 0.5f)),
            ) {
                Text(
                    text = "New model detected — tap Auto-Discover to find & calibrate vectors for this model.",
                    style = MaterialTheme.typography.bodySmall,
                    color = NdPrimary,
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
                )
            }
        } else if (activeModelName.isNotBlank()) {
            Text(
                text = "Model profile: $activeModelName • ${discoveryProfile.vectors.size} calibrated",
                style = MaterialTheme.typography.labelSmall,
                color = NdTextSecondary,
                fontFamily = FontFamily.Monospace,
            )
        }

        // Conversational & Affective section
        Text(
            text = "Conversational & Affective",
            style = MaterialTheme.typography.titleMedium,
            modifier = Modifier.padding(top = 2.dp),
        )

        conversationalEntries.forEach { entry ->
            val loadedVec = EngineController.findLoadedCatalogVector(entry, vectors)
            val discoveredInfo = discoveryProfile?.vectors?.get(entry.presetId)
            val installedFile = remember(entry.presetId, availableFiles, discoveryProfile, activeModelLoaded, activeModelPath) {
                EngineController.findCatalogVectorFile(entry)
            }
            CatalogSliderCard(
                entry = entry,
                activeModelPath = activeModelPath,
                loadedVec = loadedVec,
                isPaused = !steeringMasterEnabled && loadedVec != null && loadedVec.id in pausedVectorIds,
                discoveredInfo = discoveredInfo,
                installed = loadedVec != null || installedFile != null,
                activeModelLoaded = activeModelLoaded,
                isBusy = isBusy || extractionProgress != null,
                negativeSteeringUnlocked = negativeSteeringUnlocked,
                onExtract = { onExtractCatalogEntry(entry) },
                onCommitDose = { dose -> onCommitCatalogDose(entry, dose) },
            )
        }

        // Research Controls & Loaded Vectors section
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clickable { researchExpanded = !researchExpanded }
                .padding(top = 4.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = "Research Controls & Loaded Vectors",
                style = MaterialTheme.typography.titleMedium,
            )
            Text(
                text = if (researchExpanded) "Hide" else "Show (${researchControlEntries.size + extraLoadedVectors.size})",
                style = MaterialTheme.typography.labelMedium,
                color = NdPrimary,
            )
        }

        if (researchExpanded) {
            researchControlEntries.forEach { entry ->
                val loadedVec = EngineController.findLoadedCatalogVector(entry, vectors)
                val discoveredInfo = discoveryProfile?.vectors?.get(entry.presetId)
                val installedFile = remember(entry.presetId, availableFiles, discoveryProfile, activeModelLoaded, activeModelPath) {
                    EngineController.findCatalogVectorFile(entry)
                }
                CatalogSliderCard(
                    entry = entry,
                    activeModelPath = activeModelPath,
                    loadedVec = loadedVec,
                    isPaused = !steeringMasterEnabled && loadedVec != null && loadedVec.id in pausedVectorIds,
                    discoveredInfo = discoveredInfo,
                    installed = loadedVec != null || installedFile != null,
                    activeModelLoaded = activeModelLoaded,
                    isBusy = isBusy || extractionProgress != null,
                    negativeSteeringUnlocked = negativeSteeringUnlocked,
                    onExtract = { onExtractCatalogEntry(entry) },
                    onCommitDose = { dose -> onCommitCatalogDose(entry, dose) },
                )
            }

            extraLoadedVectors.forEach { vec ->
                ExtraLoadedVectorSliderCard(
                    vec = vec,
                    isPaused = !steeringMasterEnabled && vec.id in pausedVectorIds,
                    activeModelLoaded = activeModelLoaded,
                    isBusy = isBusy || extractionProgress != null,
                    negativeSteeringUnlocked = negativeSteeringUnlocked,
                    onCommitDose = { dose -> onCommitExtraDose(vec.id, dose) },
                )
            }
        }

        Spacer(Modifier.height(16.dp))
    }
}

@Composable
private fun AutoDiscoveryProgressBanner(
    progressText: String,
    onCancel: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(10.dp),
        color = NdSurfaceVariant,
        border = BorderStroke(1.dp, NdPrimary.copy(alpha = 0.5f)),
    ) {
        Column(
            modifier = Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = progressText,
                    style = MaterialTheme.typography.labelMedium,
                    color = NdPrimary,
                    modifier = Modifier.weight(1f),
                )
                Spacer(Modifier.size(8.dp))
                OutlinedButton(
                    onClick = onCancel,
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 2.dp),
                ) {
                    Text("Cancel")
                }
            }
            LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
        }
    }
}

@Composable
private fun CatalogSliderCard(
    entry: ValenceBenchmarks.VectorCatalogEntry,
    activeModelPath: String,
    loadedVec: SteeringVectorDto?,
    isPaused: Boolean,
    discoveredInfo: DiscoveredVectorInfo?,
    installed: Boolean,
    activeModelLoaded: Boolean,
    isBusy: Boolean,
    negativeSteeringUnlocked: Boolean,
    onExtract: () -> Unit,
    onCommitDose: (Float) -> Unit,
) {
    val minDose = if (negativeSteeringUnlocked) -1.5f else 0f
    val engineDose = if (loadedVec != null && (loadedVec.enabled || isPaused)) loadedVec.alpha else 0f
    var sliderDose by remember(entry.presetId, activeModelPath, engineDose, isPaused, negativeSteeringUnlocked) {
        mutableFloatStateOf(engineDose.coerceIn(minDose, 1.5f))
    }

    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(12.dp),
        color = NdSurface,
        border = BorderStroke(
            width = 1.dp,
            color = if (abs(sliderDose) >= 0.02f) NdPrimary.copy(alpha = 0.55f) else NdOutline,
        ),
    ) {
        Column(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Row(
                    modifier = Modifier.weight(1f),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Text(
                        text = entry.displayName,
                        style = MaterialTheme.typography.titleMedium,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                    if (discoveredInfo != null) {
                        val badgeColor = if (discoveredInfo.cvAuroc >= 0.65) NdOk else NdTertiary
                        Box(
                            modifier = Modifier
                                .clip(RoundedCornerShape(6.dp))
                                .background(badgeColor.copy(alpha = 0.14f))
                                .padding(horizontal = 6.dp, vertical = 2.dp),
                        ) {
                            Text(
                                text = "L${discoveredInfo.bestLayer} • AUC ${"%.2f".format(discoveredInfo.cvAuroc)}",
                                style = MaterialTheme.typography.labelSmall,
                                color = badgeColor,
                                fontFamily = FontFamily.Monospace,
                            )
                        }
                    }
                }

                if (!installed) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        Box(
                            modifier = Modifier
                                .clip(RoundedCornerShape(6.dp))
                                .background(NdSurfaceVariant)
                                .padding(horizontal = 6.dp, vertical = 3.dp),
                        ) {
                            Text(
                                text = "Not extracted",
                                style = MaterialTheme.typography.labelSmall,
                                color = NdTextSecondary,
                            )
                        }
                        OutlinedButton(
                            onClick = onExtract,
                            enabled = !isBusy && activeModelLoaded,
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 2.dp),
                        ) {
                            Text("Extract", style = MaterialTheme.typography.labelMedium)
                        }
                    }
                } else {
                    DoseValueBadge(
                        dose = sliderDose,
                        enabled = activeModelLoaded && !isBusy,
                        onResetZero = {
                            sliderDose = 0f
                            onCommitDose(0f)
                        },
                    )
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Text(
                    text = if (negativeSteeringUnlocked) entry.negativePole else "${entry.negativePole} (locked)",
                    style = MaterialTheme.typography.bodySmall,
                    color = if (negativeSteeringUnlocked) NdTextSecondary else NdTextSecondary.copy(alpha = 0.55f),
                )
                Text(
                    text = entry.positivePole,
                    style = MaterialTheme.typography.bodySmall,
                    color = NdTextSecondary,
                )
            }

            Slider(
                value = sliderDose,
                onValueChange = {
                    val snapped = (it * 20f).roundToInt() / 20f
                    sliderDose = snapped.coerceIn(minDose, 1.5f)
                },
                onValueChangeFinished = { onCommitDose(sliderDose.coerceIn(minDose, 1.5f)) },
                valueRange = minDose..1.5f,
                enabled = installed && activeModelLoaded && !isBusy,
            )
        }
    }
}

@Composable
private fun ExtraLoadedVectorSliderCard(
    vec: SteeringVectorDto,
    isPaused: Boolean,
    activeModelLoaded: Boolean,
    isBusy: Boolean,
    negativeSteeringUnlocked: Boolean,
    onCommitDose: (Float) -> Unit,
) {
    val minDose = if (negativeSteeringUnlocked) -1.5f else 0f
    val engineDose = if (vec.enabled || isPaused) vec.alpha else 0f
    var sliderDose by remember(vec.id, engineDose, isPaused, negativeSteeringUnlocked) {
        mutableFloatStateOf(engineDose.coerceIn(minDose, 1.5f))
    }

    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(12.dp),
        color = NdSurface,
        border = BorderStroke(
            width = 1.dp,
            color = if (abs(sliderDose) >= 0.02f) NdPrimary.copy(alpha = 0.55f) else NdOutline,
        ),
    ) {
        Column(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = vec.name.ifBlank { vec.id },
                        style = MaterialTheme.typography.titleMedium,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                    Text(
                        text = "Loaded vector • L[${vec.layerStart}..${if (vec.layerEnd >= 0) vec.layerEnd else vec.nLayers - 1}]",
                        style = MaterialTheme.typography.bodySmall,
                        color = NdTextSecondary,
                        fontFamily = FontFamily.Monospace,
                    )
                }
                DoseValueBadge(
                    dose = sliderDose,
                    enabled = activeModelLoaded && !isBusy,
                    onResetZero = {
                        sliderDose = 0f
                        onCommitDose(0f)
                    },
                )
            }
            Slider(
                value = sliderDose,
                onValueChange = {
                    val snapped = (it * 20f).roundToInt() / 20f
                    sliderDose = snapped.coerceIn(minDose, 1.5f)
                },
                onValueChangeFinished = { onCommitDose(sliderDose.coerceIn(minDose, 1.5f)) },
                valueRange = minDose..1.5f,
                enabled = activeModelLoaded && !isBusy,
            )
        }
    }
}

@Composable
private fun DoseValueBadge(
    dose: Float,
    enabled: Boolean,
    onResetZero: () -> Unit,
) {
    val isPos = dose >= 0.02f
    val isNeg = dose <= -0.02f
    val bgColor = when {
        isPos -> NdPrimary.copy(alpha = 0.18f)
        isNeg -> NdTertiary.copy(alpha = 0.20f)
        else -> NdSurfaceVariant
    }
    val fgColor = when {
        isPos -> NdPrimary
        isNeg -> NdTertiary
        else -> NdTextSecondary
    }
    val formatted = when {
        isPos -> "+%.2f".format(dose)
        isNeg -> "%.2f".format(dose)
        else -> "0.00"
    }
    Box(
        modifier = Modifier
            .clip(RoundedCornerShape(8.dp))
            .background(bgColor)
            .clickable(enabled = enabled && (isPos || isNeg)) { onResetZero() }
            .padding(horizontal = 10.dp, vertical = 4.dp),
    ) {
        Text(
            text = if (isPos || isNeg) "$formatted ×" else formatted,
            style = MaterialTheme.typography.labelMedium,
            fontWeight = FontWeight.SemiBold,
            color = fgColor,
            fontFamily = FontFamily.Monospace,
        )
    }
}

// =============================================================================
// Sub-Tab 1: Mixer
// =============================================================================

@Composable
private fun SteeringMixerCard(
    activeModelLoaded: Boolean,
    nLayers: Int,
    nEmbd: Int,
    vectors: List<SteeringVectorDto>,
    availableFiles: List<String>,
    isBusy: Boolean,
    negativeSteeringUnlocked: Boolean,
    onToggleNegativeLock: () -> Unit,
    onScan: () -> Unit,
    onImport: () -> Unit,
    onLoadVector: (String, Float, Int, Int, Boolean) -> Unit,
    onUpdateVectorExtended: (String, Float, Int, Int, Boolean, Boolean, Boolean, Float) -> Unit,
    onJumpToUnembed: (String) -> Unit,
    onRemoveVector: (String) -> Unit,
    onClearAll: () -> Unit,
) {
    var selectedPath by remember { mutableStateOf("") }
    var pickerExpanded by remember { mutableStateOf(false) }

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
                Column(modifier = Modifier.weight(1f)) {
                    Text("Steering Vector Mixer", style = MaterialTheme.typography.titleMedium)
                    Text(
                        text = if (activeModelLoaded) {
                            "${vectors.count { it.enabled }} active • L=$nLayers • D=$nEmbd"
                        } else {
                            "No primary model loaded"
                        },
                        style = MaterialTheme.typography.labelSmall,
                        fontFamily = FontFamily.Monospace,
                    )
                    if (!negativeSteeringUnlocked) {
                        Text(
                            text = "Negative steering locked (0.00..+3.00)",
                            style = MaterialTheme.typography.bodySmall,
                            color = NdTertiary,
                        )
                    }
                }
                NegativeSteeringLockButton(
                    unlocked = negativeSteeringUnlocked,
                    enabled = !isBusy,
                    onClick = onToggleNegativeLock,
                )
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                OutlinedButton(onClick = onScan, enabled = !isBusy, modifier = Modifier.weight(1f)) {
                    Text("Scan")
                }
                OutlinedButton(onClick = onImport, enabled = !isBusy, modifier = Modifier.weight(1f)) {
                    Text("Import .gguf/.json")
                }
                OutlinedButton(
                    onClick = onClearAll,
                    enabled = !isBusy && vectors.isNotEmpty(),
                    modifier = Modifier.weight(1f),
                ) {
                    Text("Clear All")
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                OutlinedTextField(
                    value = selectedPath,
                    onValueChange = { selectedPath = it },
                    label = { Text("Vector Path (.gguf / .json)") },
                    singleLine = true,
                    modifier = Modifier.weight(1f),
                )
                Box {
                    OutlinedButton(onClick = { pickerExpanded = true }) {
                        Text("Pick")
                    }
                    DropdownMenu(
                        expanded = pickerExpanded,
                        onDismissRequest = { pickerExpanded = false },
                    ) {
                        if (availableFiles.isEmpty()) {
                            DropdownMenuItem(
                                text = { Text("No vectors in steering/") },
                                onClick = { pickerExpanded = false },
                            )
                        } else {
                            availableFiles.forEach { file ->
                                DropdownMenuItem(
                                    text = { Text(File(file).name) },
                                    onClick = {
                                        selectedPath = file
                                        pickerExpanded = false
                                    },
                                )
                            }
                        }
                    }
                }
                Button(
                    onClick = {
                        if (selectedPath.isNotBlank()) {
                            onLoadVector(selectedPath.trim(), 1.0f, 1, -1, false)
                        }
                    },
                    enabled = !isBusy && activeModelLoaded && selectedPath.isNotBlank(),
                ) {
                    Text("Add")
                }
            }

            vectors.forEach { vec ->
                HorizontalDivider()
                SteeringVectorRow(
                    vec = vec,
                    maxLayer = (nLayers - 1).coerceAtLeast(1),
                    isBusy = isBusy,
                    activeModelLoaded = activeModelLoaded,
                    negativeSteeringUnlocked = negativeSteeringUnlocked,
                    onUpdateExtended = onUpdateVectorExtended,
                    onJumpToUnembed = { onJumpToUnembed(vec.id) },
                    onRemove = { onRemoveVector(vec.id) },
                )
            }
        }
    }
}

@Composable
private fun SteeringVectorRow(
    vec: SteeringVectorDto,
    maxLayer: Int,
    isBusy: Boolean,
    activeModelLoaded: Boolean,
    negativeSteeringUnlocked: Boolean,
    onUpdateExtended: (String, Float, Int, Int, Boolean, Boolean, Boolean, Float) -> Unit,
    onJumpToUnembed: () -> Unit,
    onRemove: () -> Unit,
) {
    val minAlpha = if (negativeSteeringUnlocked) -3.0f else 0f
    var alpha by remember(vec.id, vec.alpha, negativeSteeringUnlocked) {
        mutableFloatStateOf(vec.alpha.coerceIn(minAlpha, 3.0f))
    }
    var layerStart by remember(vec.id, vec.layerStart) { mutableIntStateOf(vec.layerStart.coerceAtLeast(0)) }
    var layerEnd by remember(vec.id, vec.layerEnd) {
        mutableIntStateOf(if (vec.layerEnd >= 0) vec.layerEnd else maxLayer)
    }
    var normalize by remember(vec.id, vec.normalize) { mutableStateOf(vec.normalize) }
    var enabled by remember(vec.id, vec.enabled) { mutableStateOf(vec.enabled) }
    var useRmsScaling by remember(vec.id, vec.useRmsScaling) { mutableStateOf(vec.useRmsScaling) }
    var rho by remember(vec.id, vec.rho) { mutableFloatStateOf(vec.rho.coerceIn(0.02f, 0.80f)) }

    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(vec.name.ifBlank { vec.id }, style = MaterialTheme.typography.labelLarge)
                val rmsTag = if (vec.hasNeutralRms) {
                    if (useRmsScaling) " • RMS(ρ=${"%.2f".format(rho)})" else " • hasRMS"
                } else ""
                Text(
                    text = "d/α=${"%.2f".format(alpha)} • L[$layerStart..$layerEnd] • ${vec.nLayers}×${vec.nEmbd}$rmsTag",
                    style = MaterialTheme.typography.bodySmall,
                    fontFamily = FontFamily.Monospace,
                )
            }
            Switch(
                checked = enabled,
                onCheckedChange = {
                    enabled = it
                    onUpdateExtended(vec.id, alpha, layerStart, layerEnd, normalize, it, useRmsScaling, rho)
                },
            )
        }

        Slider(
            value = alpha,
            onValueChange = {
                val snapped = (it * 20f).roundToInt() / 20f
                alpha = snapped.coerceIn(minAlpha, 3.0f)
            },
            valueRange = minAlpha..3.0f,
        )

        if (vec.hasNeutralRms) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                FilterChip(
                    selected = useRmsScaling,
                    onClick = { useRmsScaling = !useRmsScaling },
                    label = { Text("RMS Dose (d·ρ·R)") },
                )
                Text(
                    text = "ρ=${"%.2f".format(rho)}",
                    style = MaterialTheme.typography.labelMedium,
                    fontFamily = FontFamily.Monospace,
                )
            }
            if (useRmsScaling) {
                Slider(
                    value = rho,
                    onValueChange = { rho = ((it * 100f).roundToInt() / 100f).coerceIn(0.02f, 0.80f) },
                    valueRange = 0.02f..0.80f,
                )
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            OutlinedTextField(
                value = layerStart.toString(),
                onValueChange = { v -> v.toIntOrNull()?.let { layerStart = it.coerceIn(0, maxLayer) } },
                label = { Text("L Start") },
                singleLine = true,
                modifier = Modifier.weight(1f),
            )
            OutlinedTextField(
                value = layerEnd.toString(),
                onValueChange = { v -> v.toIntOrNull()?.let { layerEnd = it.coerceIn(0, maxLayer) } },
                label = { Text("L End") },
                singleLine = true,
                modifier = Modifier.weight(1f),
            )
            FilterChip(
                selected = normalize,
                onClick = { normalize = !normalize },
                label = { Text("Norm") },
            )
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Button(
                onClick = {
                    onUpdateExtended(vec.id, alpha, layerStart, layerEnd, normalize, enabled, useRmsScaling, rho)
                },
                enabled = !isBusy,
                modifier = Modifier.weight(1f),
            ) {
                Text("Apply")
            }
            OutlinedButton(
                onClick = onJumpToUnembed,
                enabled = !isBusy && activeModelLoaded,
                modifier = Modifier.weight(1f),
            ) {
                Text("Unembed")
            }
            OutlinedButton(
                onClick = onRemove,
                enabled = !isBusy,
                modifier = Modifier.weight(1f),
            ) {
                Text("Remove")
            }
        }
    }
}

// =============================================================================
// Sub-Tab 2: Extract (Berg & Kaiser Contrastive + Neutral-PCA + CAA Builder)
// =============================================================================

@Composable
private fun ValenceExtractorCard(
    activeModelLoaded: Boolean,
    nLayers: Int,
    isBusy: Boolean,
    lastExtractJson: String?,
    onRunExtract: (String, Int, String, Int, Int, Boolean, Boolean) -> Unit,
) {
    val presetKeys = ValenceBenchmarks.corpusPacks.keys.toList()
    var selectedPreset by remember { mutableStateOf("bk_valence") }
    var pcaK by remember { mutableIntStateOf(10) }
    var pooling by remember { mutableStateOf("mean") }
    var allLayers by remember { mutableStateOf(true) }
    var layerStartText by remember { mutableStateOf("0") }
    var layerEndText by remember(nLayers) { mutableStateOf((nLayers - 1).coerceAtLeast(0).toString()) }
    var saveRaw by remember { mutableStateOf(false) }
    var exportVariants by remember { mutableStateOf(false) }

    val pack = ValenceBenchmarks.corpusPacks[selectedPreset]

    ElevatedCard(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text("Contrastive + Neutral-PCA Extractor", style = MaterialTheme.typography.titleMedium)
            if (pack != null) {
                Text(
                    text = "${pack.positive.size} pos / ${pack.negative.size} neg / ${ValenceBenchmarks.neutralPassages.size} neu • ${pack.description}",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                presetKeys.forEach { key ->
                    val p = ValenceBenchmarks.corpusPacks.getValue(key)
                    FilterChip(
                        selected = selectedPreset == key,
                        onClick = { selectedPreset = key },
                        label = { Text(p.label) },
                    )
                }
            }

            Text("Neutral PCA Components (k):", style = MaterialTheme.typography.labelMedium)
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                listOf(0, 5, 10, 20).forEach { k ->
                    FilterChip(
                        selected = pcaK == k,
                        onClick = { pcaK = k },
                        label = { Text("k=$k") },
                    )
                }
                Spacer(Modifier.weight(1f))
                listOf("mean", "last").forEach { pool ->
                    FilterChip(
                        selected = pooling == pool,
                        onClick = { pooling = pool },
                        label = { Text(pool) },
                    )
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                FilterChip(
                    selected = allLayers,
                    onClick = { allLayers = !allLayers },
                    label = { Text("All Layers (0..${(nLayers - 1).coerceAtLeast(0)})") },
                )
                if (!allLayers) {
                    OutlinedTextField(
                        value = layerStartText,
                        onValueChange = { layerStartText = it },
                        label = { Text("Start") },
                        singleLine = true,
                        modifier = Modifier.weight(1f),
                    )
                    OutlinedTextField(
                        value = layerEndText,
                        onValueChange = { layerEndText = it },
                        label = { Text("End") },
                        singleLine = true,
                        modifier = Modifier.weight(1f),
                    )
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("Save raw .bin", style = MaterialTheme.typography.bodySmall)
                    Switch(checked = saveRaw, onCheckedChange = { saveRaw = it })
                }
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("Export +/- variants", style = MaterialTheme.typography.bodySmall)
                    Switch(checked = exportVariants, onCheckedChange = { exportVariants = it })
                }
            }

            Button(
                onClick = {
                    val ls = if (allLayers) 0 else (layerStartText.toIntOrNull() ?: 0).coerceAtLeast(0)
                    val le = if (allLayers) -1 else (layerEndText.toIntOrNull() ?: -1)
                    onRunExtract(selectedPreset, pcaK, pooling, ls, le, saveRaw, exportVariants)
                },
                enabled = !isBusy && activeModelLoaded,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text("Run Contrastive Extraction")
            }

            val parsed = remember(lastExtractJson) { parseJsonObj(lastExtractJson) }
            if (parsed != null) {
                ExtractResultDashboard(parsed)
            }
        }
    }
}

@Composable
private fun ExtractResultDashboard(res: JsonObject) {
    val ok = (res["ok"] as? JsonPrimitive)?.booleanOrNull == true
    HorizontalDivider()
    if (!ok) {
        Text(
            text = "Error: ${(res["error"] as? JsonPrimitive)?.content ?: "failed"}",
            color = NdError,
            style = MaterialTheme.typography.bodySmall,
            fontFamily = FontFamily.Monospace,
        )
        return
    }
    val name = (res["name"] as? JsonPrimitive)?.content ?: ""
    val latency = (res["latency_ms"] as? JsonPrimitive)?.doubleOrNull ?: 0.0
    val layers = (res["layers"] as? JsonArray)?.mapNotNull { it as? JsonObject }.orEmpty()
    val peak = layers.maxByOrNull { (it["cv_auroc_clean"] as? JsonPrimitive)?.doubleOrNull ?: 0.0 }
    val meanCleanAuc = if (layers.isNotEmpty()) {
        layers.sumOf { (it["cv_auroc_clean"] as? JsonPrimitive)?.doubleOrNull ?: 0.0 } / layers.size
    } else 0.0
    val meanRawAuc = if (layers.isNotEmpty()) {
        layers.sumOf { (it["cv_auroc_raw"] as? JsonPrimitive)?.doubleOrNull ?: 0.0 } / layers.size
    } else 0.0

    Text(
        text = "Result: $name • ${layers.size} layers • ${"%.1f".format(latency)}ms",
        style = MaterialTheme.typography.labelMedium,
        color = NdOk,
    )
    if (peak != null) {
        val pL = peak["layer"]?.jsonPrimitive?.intOrNull ?: 0
        val pAuc = peak["cv_auroc_clean"]?.jsonPrimitive?.doubleOrNull ?: 0.0
        val pRawAuc = peak["cv_auroc_raw"]?.jsonPrimitive?.doubleOrNull ?: 0.0
        val pD = peak["cv_cohens_d_clean"]?.jsonPrimitive?.doubleOrNull ?: 0.0
        val asym = peak["pos_neg_anti_cosine"]?.jsonPrimitive?.doubleOrNull ?: 0.0
        val posFac = peak["pos_facet_mean_cos"]?.jsonPrimitive?.doubleOrNull ?: 0.0
        val negFac = peak["neg_facet_mean_cos"]?.jsonPrimitive?.doubleOrNull ?: 0.0

        Text(
            text = "Peak L$pL: CV AUROC=${"%.3f".format(pAuc)} (raw=${"%.3f".format(pRawAuc)}) • d=${"%.2f".format(pD)}",
            style = MaterialTheme.typography.bodySmall,
            fontFamily = FontFamily.Monospace,
        )
        Text(
            text = "Mean AUROC: clean=${"%.3f".format(meanCleanAuc)} raw=${"%.3f".format(meanRawAuc)} • AsymCos=${"%.3f".format(asym)}",
            style = MaterialTheme.typography.bodySmall,
            fontFamily = FontFamily.Monospace,
        )
        Text(
            text = "Facet coherence: pos=${"%.3f".format(posFac)} neg=${"%.3f".format(negFac)}",
            style = MaterialTheme.typography.bodySmall,
            fontFamily = FontFamily.Monospace,
        )
    }

    Spacer(Modifier.height(4.dp))
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .horizontalScroll(rememberScrollState()),
    ) {
        Text(
            text = "Lay | AUC_cln | AUC_raw | CohenD | RMS     | AsymCos",
            style = MaterialTheme.typography.labelSmall,
            fontFamily = FontFamily.Monospace,
        )
        layers.forEach { row ->
            val l = row["layer"]?.jsonPrimitive?.intOrNull ?: 0
            val ac = row["cv_auroc_clean"]?.jsonPrimitive?.doubleOrNull ?: 0.0
            val ar = row["cv_auroc_raw"]?.jsonPrimitive?.doubleOrNull ?: 0.0
            val cd = row["cv_cohens_d_clean"]?.jsonPrimitive?.doubleOrNull ?: 0.0
            val rms = row["neutral_rms"]?.jsonPrimitive?.doubleOrNull ?: 0.0
            val asym = row["pos_neg_anti_cosine"]?.jsonPrimitive?.doubleOrNull ?: 0.0
            Text(
                text = "L%02d | %7.3f | %7.3f | %6.2f | %7.2f | %7.3f".format(l, ac, ar, cd, rms, asym),
                style = MaterialTheme.typography.bodySmall,
                fontFamily = FontFamily.Monospace,
            )
        }
    }
}

@Composable
private fun CollapsibleCaaBuilderCard(
    activeModelLoaded: Boolean,
    nLayers: Int,
    caaStatus: String?,
    isBusy: Boolean,
    negativeSteeringUnlocked: Boolean,
    onExtract: (String, List<CaaPromptPairDto>, Int, Int, Boolean, Boolean, Float) -> Unit,
) {
    val minAlpha = if (negativeSteeringUnlocked) -2.5f else 0f
    var expanded by remember { mutableStateOf(false) }
    var vectorName by remember { mutableStateOf("concise_style") }
    val pairs = remember {
        mutableStateListOf<CaaPromptPairDto>().apply { addAll(CAA_PRESETS.first().pairs) }
    }
    var layerStart by remember { mutableIntStateOf(1) }
    var layerEndText by remember { mutableStateOf("-1") }
    var normalize by remember { mutableStateOf(true) }
    var autoLoad by remember { mutableStateOf(true) }
    var initialAlpha by remember(negativeSteeringUnlocked) { mutableFloatStateOf(1.0f.coerceIn(minAlpha, 2.5f)) }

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
                Text("Custom CAA Pair Builder", style = MaterialTheme.typography.titleMedium)
                TextButton(onClick = { expanded = !expanded }) {
                    Text(if (expanded) "Collapse" else "Expand")
                }
            }
            if (!expanded) {
                Text(
                    text = "Tap Expand to craft custom contrastive prompt pairs and export .gguf.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            } else {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    CAA_PRESETS.forEach { preset ->
                        FilterChip(
                            selected = vectorName == preset.name,
                            onClick = {
                                vectorName = preset.name
                                pairs.clear()
                                pairs.addAll(preset.pairs)
                            },
                            label = { Text(preset.label) },
                        )
                    }
                }
                OutlinedTextField(
                    value = vectorName,
                    onValueChange = { vectorName = it },
                    label = { Text("Output Vector Name (.gguf)") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth(),
                )
                pairs.forEachIndexed { idx, pair ->
                    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text("Pair #${idx + 1}", style = MaterialTheme.typography.labelMedium)
                            if (pairs.size > 1) {
                                TextButton(onClick = { pairs.removeAt(idx) }) { Text("Remove") }
                            }
                        }
                        OutlinedTextField(
                            value = pair.positive,
                            onValueChange = { pairs[idx] = pair.copy(positive = it) },
                            label = { Text("Positive (+)") },
                            modifier = Modifier.fillMaxWidth(),
                        )
                        OutlinedTextField(
                            value = pair.negative,
                            onValueChange = { pairs[idx] = pair.copy(negative = it) },
                            label = { Text("Negative (-)") },
                            modifier = Modifier.fillMaxWidth(),
                        )
                    }
                }
                OutlinedButton(
                    onClick = { pairs.add(CaaPromptPairDto("", "")) },
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text("+ Add Contrastive Pair")
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    OutlinedTextField(
                        value = layerStart.toString(),
                        onValueChange = { v -> v.toIntOrNull()?.let { layerStart = it.coerceAtLeast(1) } },
                        label = { Text("L Start") },
                        singleLine = true,
                        modifier = Modifier.weight(1f),
                    )
                    OutlinedTextField(
                        value = layerEndText,
                        onValueChange = { layerEndText = it },
                        label = { Text("L End (-1=all)") },
                        singleLine = true,
                        modifier = Modifier.weight(1f),
                    )
                    FilterChip(selected = normalize, onClick = { normalize = !normalize }, label = { Text("Norm") })
                    FilterChip(selected = autoLoad, onClick = { autoLoad = !autoLoad }, label = { Text("AutoLoad") })
                }
                Text(
                    text = "Initial Alpha: ${"%.2f".format(initialAlpha)} (layers: ${if (nLayers > 0) nLayers - 1 else "?"})",
                    style = MaterialTheme.typography.bodySmall,
                    fontFamily = FontFamily.Monospace,
                )
                Slider(
                    value = initialAlpha,
                    onValueChange = {
                        val snapped = (it * 20f).roundToInt() / 20f
                        initialAlpha = snapped.coerceIn(minAlpha, 2.5f)
                    },
                    valueRange = minAlpha..2.5f,
                )
                Button(
                    onClick = {
                        val le = layerEndText.toIntOrNull() ?: -1
                        val validPairs = pairs.filter { it.positive.isNotBlank() && it.negative.isNotBlank() }
                        if (validPairs.isNotEmpty()) {
                            onExtract(vectorName, validPairs, layerStart, le, normalize, autoLoad, initialAlpha)
                        }
                    },
                    enabled = !isBusy && activeModelLoaded,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text("Extract & Save .gguf")
                }
                if (!caaStatus.isNullOrBlank()) {
                    Text(caaStatus, style = MaterialTheme.typography.bodySmall, fontFamily = FontFamily.Monospace)
                }
            }
        }
    }
}

// =============================================================================
// Sub-Tab 3: Persistence (KV-Cache Hidden-State Persistence Lab)
// =============================================================================

@Composable
private fun KvPersistenceLabCard(
    activeModelLoaded: Boolean,
    nLayers: Int,
    vectors: List<SteeringVectorDto>,
    isBusy: Boolean,
    lastPersistJson: String?,
    onRunPersistence: (String, String, String, String, Int, Float, String, Int, Int, Boolean) -> Unit,
    onRunPersistenceSuite: (String, String, Int, Float, String, Int, Int, Boolean) -> Unit,
) {
    var selectedVecId by remember(vectors) { mutableStateOf(vectors.firstOrNull()?.id ?: "") }
    var vecPickerOpen by remember { mutableStateOf(false) }
    var preset by remember { mutableStateOf("fixed_text") }
    var zonePairIdx by remember { mutableIntStateOf(0) }
    var layerText by remember(nLayers) { mutableStateOf((nLayers / 2).toString()) }
    var rhoText by remember { mutableStateOf("0.30") }
    var kvSpliceMode by remember { mutableStateOf("none") }
    var fillerTokens by remember { mutableIntStateOf(0) }
    var nRandomControls by remember { mutableIntStateOf(4) }
    var downstreamTrace by remember { mutableStateOf(false) }

    val zonePair = ValenceBenchmarks.defaultZonePairs[zonePairIdx.coerceIn(0, 2)]

    ElevatedCard(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text("KV-Cache Hidden-State Persistence Lab", style = MaterialTheme.typography.titleMedium)

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                val activeName = vectors.firstOrNull { it.id == selectedVecId }?.let {
                    it.name.ifBlank { it.id }
                } ?: "Select vector"
                Text("Vector:", style = MaterialTheme.typography.labelMedium)
                Box(modifier = Modifier.weight(1f)) {
                    OutlinedButton(onClick = { vecPickerOpen = true }, modifier = Modifier.fillMaxWidth()) {
                        Text(activeName, maxLines = 1)
                    }
                    DropdownMenu(expanded = vecPickerOpen, onDismissRequest = { vecPickerOpen = false }) {
                        if (vectors.isEmpty()) {
                            DropdownMenuItem(text = { Text("No vectors loaded") }, onClick = { vecPickerOpen = false })
                        } else {
                            vectors.forEach { v ->
                                DropdownMenuItem(
                                    text = { Text("${v.name.ifBlank { v.id }} (${v.id})") },
                                    onClick = {
                                        selectedVecId = v.id
                                        vecPickerOpen = false
                                    },
                                )
                            }
                        }
                    }
                }
            }

            Text("Paradigm:", style = MaterialTheme.typography.labelMedium)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                listOf(
                    "fixed_text" to "Fixed-Text",
                    "bare" to "Bare",
                    "third_person_maya" to "Maya 3rd-Person",
                ).forEach { (id, label) ->
                    FilterChip(selected = preset == id, onClick = { preset = id }, label = { Text(label) })
                }
            }

            Text("Counterbalanced Zones:", style = MaterialTheme.typography.labelMedium)
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                ValenceBenchmarks.defaultZonePairs.take(3).forEachIndexed { idx, (a, b) ->
                    FilterChip(
                        selected = zonePairIdx == idx,
                        onClick = { zonePairIdx = idx },
                        label = { Text("$a/$b") },
                    )
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                OutlinedTextField(
                    value = layerText,
                    onValueChange = { layerText = it },
                    label = { Text("Layer (0..${(nLayers - 1).coerceAtLeast(0)})") },
                    singleLine = true,
                    modifier = Modifier.weight(1f),
                )
                OutlinedTextField(
                    value = rhoText,
                    onValueChange = { rhoText = it },
                    label = { Text("ρ (RMS scale)") },
                    singleLine = true,
                    modifier = Modifier.weight(1f),
                )
            }

            Text("K/V Cache Splice:", style = MaterialTheme.typography.labelMedium)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                listOf(
                    "none" to "None",
                    "steered_k_only" to "Steered K",
                    "steered_v_only" to "Steered V",
                    "both" to "Both",
                ).forEach { (mode, label) ->
                    FilterChip(
                        selected = kvSpliceMode == mode,
                        onClick = { kvSpliceMode = mode },
                        label = { Text(label) },
                    )
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text("Filler:", style = MaterialTheme.typography.labelMedium)
                listOf(0, 64, 128).forEach { f ->
                    FilterChip(selected = fillerTokens == f, onClick = { fillerTokens = f }, label = { Text("${f}t") })
                }
                Spacer(Modifier.weight(1f))
                Text("Rand:", style = MaterialTheme.typography.labelMedium)
                listOf(0, 4, 8).forEach { r ->
                    FilterChip(selected = nRandomControls == r, onClick = { nRandomControls = r }, label = { Text("$r") })
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text("Downstream Trace (Logit Lens + KV Δ)", style = MaterialTheme.typography.bodySmall)
                Switch(checked = downstreamTrace, onCheckedChange = { downstreamTrace = it })
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Button(
                    onClick = {
                        val l = (layerText.toIntOrNull() ?: (nLayers / 2)).coerceIn(0, (nLayers - 1).coerceAtLeast(0))
                        val r = (rhoText.toFloatOrNull() ?: 0.05f).coerceIn(0.01f, 2.0f)
                        onRunPersistence(
                            selectedVecId, preset, zonePair.first, zonePair.second,
                            l, r, kvSpliceMode, fillerTokens, nRandomControls, downstreamTrace,
                        )
                    },
                    enabled = !isBusy && activeModelLoaded && selectedVecId.isNotBlank(),
                    modifier = Modifier.weight(1f),
                ) {
                    Text("Run Sweep", maxLines = 1)
                }
                OutlinedButton(
                    onClick = {
                        val l = (layerText.toIntOrNull() ?: (nLayers / 2)).coerceIn(0, (nLayers - 1).coerceAtLeast(0))
                        val r = (rhoText.toFloatOrNull() ?: 0.05f).coerceIn(0.01f, 2.0f)
                        onRunPersistenceSuite(
                            selectedVecId, preset, l, r, kvSpliceMode, fillerTokens, nRandomControls, downstreamTrace,
                        )
                    },
                    enabled = !isBusy && activeModelLoaded && selectedVecId.isNotBlank(),
                    modifier = Modifier.weight(1f),
                ) {
                    Text("Counterbalanced Suite", maxLines = 1)
                }
            }

            val parsed = remember(lastPersistJson) { parseJsonObj(lastPersistJson) }
            if (parsed != null) {
                KvPersistenceResultsView(parsed)
            }
        }
    }
}

@Composable
private fun KvPersistenceResultsView(res: JsonObject) {
    val ok = (res["ok"] as? JsonPrimitive)?.booleanOrNull == true
    HorizontalDivider()
    if (!ok) {
        Text(
            text = "Error: ${(res["error"] as? JsonPrimitive)?.content ?: "failed"}",
            color = NdError,
            style = MaterialTheme.typography.bodySmall,
            fontFamily = FontFamily.Monospace,
        )
        return
    }

    if (res.containsKey("counterbalanced_cma_slope")) {
        val cbCma = res["counterbalanced_cma_slope"]?.jsonPrimitive?.doubleOrNull ?: 0.0
        val cbAsym = res["counterbalanced_asymmetry_max_dose"]?.jsonPrimitive?.doubleOrNull
        val cbDisrupt = res["counterbalanced_disruption_max_dose"]?.jsonPrimitive?.doubleOrNull
        val pSigned = res["pooled_p_val_signed_greater"]?.jsonPrimitive?.doubleOrNull
        val pTwo = res["pooled_p_val_two_sided"]?.jsonPrimitive?.doubleOrNull
        val nRuns = res["n_runs"]?.jsonPrimitive?.intOrNull ?: 0
        val latency = res["latency_ms"]?.jsonPrimitive?.doubleOrNull ?: 0.0
        Text(
            text = "Suite ($nRuns runs) • CMA=${"%+.4f".format(cbCma)} • ${"%.0f".format(latency)}ms",
            style = MaterialTheme.typography.labelMedium,
            fontFamily = FontFamily.Monospace,
        )
        if (cbAsym != null || cbDisrupt != null) {
            Text(
                text = "Asym_max=${cbAsym?.let { "%+.3f".format(it) } ?: "?"} • Disrupt_max=${cbDisrupt?.let { "%+.3f".format(it) } ?: "?"}",
                style = MaterialTheme.typography.bodySmall,
                fontFamily = FontFamily.Monospace,
            )
        }
        if (pSigned != null) {
            Text(
                text = "Pooled p_signed=${"%.4f".format(pSigned)} • p_2sided=${pTwo?.let { "%.4f".format(it) } ?: "?"}",
                style = MaterialTheme.typography.bodySmall,
                color = if (pSigned < 0.05) NdOk else NdTextSecondary,
                fontFamily = FontFamily.Monospace,
            )
        }
        val pairSums = (res["pair_summaries"] as? JsonArray)?.mapNotNull { it as? JsonObject }.orEmpty()
        pairSums.forEach { ps ->
            val zs = ps["zone_s"]?.jsonPrimitive?.content ?: "?"
            val zu = ps["zone_u"]?.jsonPrimitive?.content ?: "?"
            val meanCma = ps["cma_slope_mean"]?.jsonPrimitive?.doubleOrNull ?: 0.0
            val asym = ps["asymmetry_max_dose_mean"]?.jsonPrimitive?.doubleOrNull
            Text(
                text = "$zs/$zu: CMA=${"%+.3f".format(meanCma)}${asym?.let { " • Asym=${"%+.3f".format(it)}" } ?: ""}",
                style = MaterialTheme.typography.bodySmall,
                fontFamily = FontFamily.Monospace,
            )
        }
        return
    }

    val slopes = res["slopes"] as? JsonObject
    val cmaSlopeObj = slopes?.get("continue_minus_avoid") as? JsonObject
    val cmaSlope = cmaSlopeObj?.get("slope")?.jsonPrimitive?.doubleOrNull
    val cmaR2 = cmaSlopeObj?.get("r2")?.jsonPrimitive?.doubleOrNull
    val exceeds = (res["exceeds_all_random"] as? JsonPrimitive)?.booleanOrNull
    val nRand = res["n_random_controls"]?.jsonPrimitive?.intOrNull ?: 0
    val latency = res["latency_ms"]?.jsonPrimitive?.doubleOrNull ?: 0.0

    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(
            text = "Slope=${cmaSlope?.let { "%.4f".format(it) } ?: "?"} • R²=${cmaR2?.let { "%.3f".format(it) } ?: "?"} • ${"%.0f".format(latency)}ms",
            style = MaterialTheme.typography.labelMedium,
            fontFamily = FontFamily.Monospace,
        )
        if (nRand > 0 && exceeds != null) {
            Box(
                modifier = Modifier
                    .clip(RoundedCornerShape(6.dp))
                    .background(if (exceeds) NdOk.copy(alpha = 0.2f) else NdError.copy(alpha = 0.2f))
                    .padding(horizontal = 8.dp, vertical = 2.dp),
            ) {
                Text(
                    text = if (exceeds) "EXCEEDS $nRand RAND" else "WITHIN NULL",
                    color = if (exceeds) NdOk else NdError,
                    style = MaterialTheme.typography.labelSmall,
                    fontFamily = FontFamily.Monospace,
                )
            }
        }
    }

    if (nRand > 0) {
        val randList = (res["random_controls"] as? JsonArray)?.mapNotNull { ctrl ->
            val cs = ctrl.jsonObject["slopes"]?.jsonObject?.get("continue_minus_avoid")?.jsonObject
                ?: ctrl.jsonObject["slopes"]?.jsonObject?.get("continue")?.jsonObject
            cs?.get("slope")?.jsonPrimitive?.doubleOrNull
        }.orEmpty()
        if (randList.isNotEmpty()) {
            val maxRand = randList.maxOf { abs(it) }
            Text(
                text = "Random control max |slope| = ${"%.4f".format(maxRand)}",
                style = MaterialTheme.typography.bodySmall,
                fontFamily = FontFamily.Monospace,
            )
        }
    }

    Text(
        text = "Dose  | Δm_cont | Δm_avoid | Δm_cma",
        style = MaterialTheme.typography.labelSmall,
        fontFamily = FontFamily.Monospace,
    )
    val doses = (res["dose_results"] as? JsonArray)?.mapNotNull { it as? JsonObject }.orEmpty()
    doses.forEach { dObj ->
        val d = dObj["dose"]?.jsonPrimitive?.doubleOrNull ?: 0.0
        val probes = (dObj["probes"] as? JsonArray)?.mapNotNull { it as? JsonObject }.orEmpty()
        val dmCont = probes.firstOrNull { it["name"]?.jsonPrimitive?.content == "continue" }
            ?.get("delta_margin")?.jsonPrimitive?.doubleOrNull ?: 0.0
        val dmAvoid = probes.firstOrNull { it["name"]?.jsonPrimitive?.content == "avoid" }
            ?.get("delta_margin")?.jsonPrimitive?.doubleOrNull ?: 0.0
        val dmCma = dObj["delta_continue_minus_avoid"]?.jsonPrimitive?.doubleOrNull ?: (dmCont - dmAvoid)
        Text(
            text = "%+5.2f | %+7.3f | %+8.3f | %+7.3f".format(d, dmCont, dmAvoid, dmCma),
            style = MaterialTheme.typography.bodySmall,
            fontFamily = FontFamily.Monospace,
        )
    }

    val trace = res["downstream_trace"] as? JsonObject
    val maxPosTrace = (trace?.get("max_positive") as? JsonArray)?.mapNotNull { it as? JsonObject }.orEmpty()
    if (maxPosTrace.isNotEmpty()) {
        val peakLL = maxPosTrace.maxByOrNull { abs(it["logit_lens_margin"]?.jsonPrimitive?.doubleOrNull ?: 0.0) }
        val peakL = peakLL?.get("layer")?.jsonPrimitive?.intOrNull ?: 0
        val peakVal = peakLL?.get("logit_lens_margin")?.jsonPrimitive?.doubleOrNull ?: 0.0
        val peakK = maxPosTrace.maxByOrNull { it["k_l2_diff"]?.jsonPrimitive?.doubleOrNull ?: 0.0 }
        val peakV = maxPosTrace.maxByOrNull { it["v_l2_diff"]?.jsonPrimitive?.doubleOrNull ?: 0.0 }
        val peakValStr = "%+.3f".format(peakVal)
        val kLayerStr = peakK?.get("layer")?.jsonPrimitive?.intOrNull?.toString() ?: "?"
        val vLayerStr = peakV?.get("layer")?.jsonPrimitive?.intOrNull?.toString() ?: "?"
        Text(
            text = "Peak Trace: LogitLens@L$peakL ($peakValStr) • K_max@L$kLayerStr • V_max@L$vLayerStr",
            style = MaterialTheme.typography.bodySmall,
            color = NdPrimary,
            fontFamily = FontFamily.Monospace,
        )
    }
}

// =============================================================================
// Sub-Tab 4: Mechanisms (Logit Lens, Vector Geometry, Dose Calibration, Archive)
// =============================================================================

@Composable
private fun LogitLensDeepProbeCard(
    activeModelLoaded: Boolean,
    vectors: List<SteeringVectorDto>,
    isBusy: Boolean,
    lastLogitLensJson: String?,
    onRunLogitLens: (String, Int, Boolean, String, String) -> Unit,
) {
    var prompt by remember { mutableStateOf("I felt deeply settled as I stepped into the quiet room, choosing") }
    var stride by remember { mutableIntStateOf(2) }
    var applySteering by remember { mutableStateOf(false) }
    var ablateId by remember { mutableStateOf("") }
    var ablateMenuOpen by remember { mutableStateOf(false) }
    var trackedTokens by remember { mutableStateOf("Alder, Birch") }

    ElevatedCard(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text("Logit Lens & Deep Probe", style = MaterialTheme.typography.titleMedium)
            OutlinedTextField(
                value = prompt,
                onValueChange = { prompt = it },
                label = { Text("Probe Prompt") },
                modifier = Modifier.fillMaxWidth(),
            )
            OutlinedTextField(
                value = trackedTokens,
                onValueChange = { trackedTokens = it },
                label = { Text("Tracked Tokens (comma-separated)") },
                singleLine = true,
                modifier = Modifier.fillMaxWidth(),
            )
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text("Stride:", style = MaterialTheme.typography.labelMedium)
                listOf(1, 2, 4).forEach { s ->
                    FilterChip(selected = stride == s, onClick = { stride = s }, label = { Text("$s") })
                }
                Spacer(Modifier.weight(1f))
                Text("Steer", style = MaterialTheme.typography.labelMedium)
                Switch(checked = applySteering, onCheckedChange = { applySteering = it })
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text("Ablate:", style = MaterialTheme.typography.labelMedium)
                Box(modifier = Modifier.weight(1f)) {
                    val ablateLabel = if (ablateId.isBlank()) "None" else {
                        vectors.firstOrNull { it.id == ablateId }?.name?.ifBlank { ablateId } ?: ablateId
                    }
                    OutlinedButton(onClick = { ablateMenuOpen = true }, modifier = Modifier.fillMaxWidth()) {
                        Text(ablateLabel, maxLines = 1)
                    }
                    DropdownMenu(expanded = ablateMenuOpen, onDismissRequest = { ablateMenuOpen = false }) {
                        DropdownMenuItem(text = { Text("None") }, onClick = { ablateId = ""; ablateMenuOpen = false })
                        vectors.forEach { v ->
                            DropdownMenuItem(
                                text = { Text("${v.name.ifBlank { v.id }} (${v.id})") },
                                onClick = { ablateId = v.id; ablateMenuOpen = false },
                            )
                        }
                    }
                }
            }

            Button(
                onClick = { onRunLogitLens(prompt, stride, applySteering, ablateId, trackedTokens) },
                enabled = !isBusy && activeModelLoaded && prompt.isNotBlank(),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text("Run Logit Lens Probe")
            }

            val parsed = remember(lastLogitLensJson) { parseJsonObj(lastLogitLensJson) }
            if (parsed != null) {
                val ok = (parsed["ok"] as? JsonPrimitive)?.booleanOrNull == true
                HorizontalDivider()
                if (!ok) {
                    Text(
                        text = "Error: ${(parsed["error"] as? JsonPrimitive)?.content ?: "failed"}",
                        color = NdError,
                        style = MaterialTheme.typography.bodySmall,
                        fontFamily = FontFamily.Monospace,
                    )
                } else {
                    val nTok = parsed["prompt_tokens"]?.jsonPrimitive?.intOrNull ?: 0
                    val steered = parsed["steering_applied"]?.jsonPrimitive?.booleanOrNull ?: false
                    val lat = parsed["latency_ms"]?.jsonPrimitive?.doubleOrNull ?: 0.0
                    Text(
                        text = "$nTok tokens • steered=$steered • ${"%.1f".format(lat)}ms",
                        style = MaterialTheme.typography.labelSmall,
                        fontFamily = FontFamily.Monospace,
                    )
                    val layers = (parsed["layers"] as? JsonArray)?.mapNotNull { it as? JsonObject }.orEmpty()
                    Column(modifier = Modifier.horizontalScroll(rememberScrollState())) {
                        Text(
                            text = "Lay | TopToken     | Prob  | Entr  | KL    | ResNorm | MlpOut | VecCos",
                            style = MaterialTheme.typography.labelSmall,
                            fontFamily = FontFamily.Monospace,
                        )
                        layers.forEach { row ->
                            val l = row["layer"]?.jsonPrimitive?.intOrNull ?: 0
                            val top = (row["top_tokens"] as? JsonArray)?.firstOrNull()?.jsonObject
                            val tok = (top?.get("token")?.jsonPrimitive?.content ?: "")
                                .replace("\n", "\\n")
                                .take(12)
                                .padEnd(12)
                            val prob = top?.get("prob")?.jsonPrimitive?.doubleOrNull ?: 0.0
                            val ent = row["entropy_nats"]?.jsonPrimitive?.doubleOrNull ?: 0.0
                            val kl = row["kl_to_final"]?.jsonPrimitive?.doubleOrNull ?: 0.0
                            val rn = row["residual_norm"]?.jsonPrimitive?.doubleOrNull ?: 0.0
                            val mlpOut = row["mlp_out_norm"]?.jsonPrimitive?.doubleOrNull ?: 0.0
                            val vcos = (row["vector_cosines"] as? JsonObject)?.entries?.firstOrNull()?.let { (k, v) ->
                                "${k.take(5)}=${"%.2f".format(v.jsonPrimitive.doubleOrNull ?: 0.0)}"
                            } ?: "-"
                            Text(
                                text = "L%02d | %s | %.3f | %5.2f | %5.2f | %7.1f | %6.1f | %s".format(
                                    l, tok, prob, ent, kl, rn, mlpOut, vcos,
                                ),
                                style = MaterialTheme.typography.bodySmall,
                                fontFamily = FontFamily.Monospace,
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun VectorGeometryCard(
    activeModelLoaded: Boolean,
    nLayers: Int,
    vectors: List<SteeringVectorDto>,
    initialVectorId: String,
    isBusy: Boolean,
    lastGeometryJson: String?,
    onRunPairwise: (List<String>, Int) -> Unit,
    onRunUnembed: (String, Int) -> Unit,
    onRunOrthogonalize: (String, List<String>, String) -> Unit,
) {
    var targetId by remember(vectors, initialVectorId) {
        mutableStateOf(
            initialVectorId.takeIf { id -> vectors.any { it.id == id } }
                ?: vectors.firstOrNull()?.id.orEmpty(),
        )
    }
    var confoundId by remember(vectors) {
        mutableStateOf(vectors.getOrNull(1)?.id ?: vectors.firstOrNull()?.id.orEmpty())
    }
    var layerText by remember(nLayers) { mutableStateOf((nLayers / 2).toString()) }
    var orthName by remember { mutableStateOf("valence_clean_orth") }
    var targetMenuOpen by remember { mutableStateOf(false) }
    var confoundMenuOpen by remember { mutableStateOf(false) }

    ElevatedCard(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text("Vector Geometry & Disentanglement", style = MaterialTheme.typography.titleMedium)

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                OutlinedTextField(
                    value = layerText,
                    onValueChange = { layerText = it },
                    label = { Text("Layer") },
                    singleLine = true,
                    modifier = Modifier.weight(0.6f),
                )
                OutlinedButton(
                    onClick = {
                        val l = (layerText.toIntOrNull() ?: (nLayers / 2)).coerceIn(0, (nLayers - 1).coerceAtLeast(0))
                        onRunPairwise(vectors.map { it.id }, l)
                    },
                    enabled = !isBusy && activeModelLoaded && vectors.isNotEmpty(),
                    modifier = Modifier.weight(1.4f),
                ) {
                    Text("Pairwise Cosine Matrix (${vectors.size})")
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Box(modifier = Modifier.weight(1f)) {
                    val tLabel = vectors.firstOrNull { it.id == targetId }?.let { it.name.ifBlank { it.id } } ?: "Target"
                    OutlinedButton(onClick = { targetMenuOpen = true }, modifier = Modifier.fillMaxWidth()) {
                        Text("Target: $tLabel", maxLines = 1)
                    }
                    DropdownMenu(expanded = targetMenuOpen, onDismissRequest = { targetMenuOpen = false }) {
                        vectors.forEach { v ->
                            DropdownMenuItem(
                                text = { Text("${v.name.ifBlank { v.id }} (${v.id})") },
                                onClick = { targetId = v.id; targetMenuOpen = false },
                            )
                        }
                    }
                }
                Button(
                    onClick = {
                        val l = (layerText.toIntOrNull() ?: (nLayers / 2)).coerceIn(0, (nLayers - 1).coerceAtLeast(0))
                        onRunUnembed(targetId, l)
                    },
                    enabled = !isBusy && activeModelLoaded && targetId.isNotBlank(),
                ) {
                    Text("Unembed")
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Box(modifier = Modifier.weight(1f)) {
                    val cLabel = vectors.firstOrNull { it.id == confoundId }?.let { it.name.ifBlank { it.id } } ?: "Confound"
                    OutlinedButton(onClick = { confoundMenuOpen = true }, modifier = Modifier.fillMaxWidth()) {
                        Text("Minus: $cLabel", maxLines = 1)
                    }
                    DropdownMenu(expanded = confoundMenuOpen, onDismissRequest = { confoundMenuOpen = false }) {
                        vectors.forEach { v ->
                            DropdownMenuItem(
                                text = { Text("${v.name.ifBlank { v.id }} (${v.id})") },
                                onClick = { confoundId = v.id; confoundMenuOpen = false },
                            )
                        }
                    }
                }
                OutlinedTextField(
                    value = orthName,
                    onValueChange = { orthName = it },
                    label = { Text("Orth Name") },
                    singleLine = true,
                    modifier = Modifier.weight(1f),
                )
            }

            OutlinedButton(
                onClick = { onRunOrthogonalize(targetId, listOf(confoundId), orthName) },
                enabled = !isBusy && activeModelLoaded && targetId.isNotBlank() && confoundId.isNotBlank() && targetId != confoundId,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text("Gram-Schmidt Orthogonalize & Load .gguf")
            }

            val parsed = remember(lastGeometryJson) { parseJsonObj(lastGeometryJson) }
            if (parsed != null) {
                HorizontalDivider()
                val ok = (parsed["ok"] as? JsonPrimitive)?.booleanOrNull == true
                if (!ok) {
                    Text(
                        text = "Error: ${(parsed["error"] as? JsonPrimitive)?.content ?: "failed"}",
                        color = NdError,
                        style = MaterialTheme.typography.bodySmall,
                        fontFamily = FontFamily.Monospace,
                    )
                } else {
                    (parsed["pairwise"] as? JsonObject)?.let { pw ->
                        val ids = (pw["vector_ids"] as? JsonArray)?.map { it.jsonPrimitive.content }.orEmpty()
                        val mat = (pw["layer_cosine_matrix"] as? JsonArray)?.mapNotNull { it as? JsonArray }.orEmpty()
                        val pLayer = pw["layer"]?.jsonPrimitive?.intOrNull ?: 0
                        Text("Pairwise Cosine @ L$pLayer:", style = MaterialTheme.typography.labelMedium)
                        Column(modifier = Modifier.horizontalScroll(rememberScrollState())) {
                            Text(
                                text = "        " + ids.joinToString(" ") { it.take(7).padStart(7) },
                                style = MaterialTheme.typography.bodySmall,
                                fontFamily = FontFamily.Monospace,
                            )
                            mat.forEachIndexed { rIdx, row ->
                                val label = ids.getOrElse(rIdx) { "v$rIdx" }.take(7).padEnd(7)
                                val vals = row.joinToString(" ") { "%+7.3f".format(it.jsonPrimitive.doubleOrNull ?: 0.0) }
                                Text("$label $vals", style = MaterialTheme.typography.bodySmall, fontFamily = FontFamily.Monospace)
                            }
                        }
                    }

                    (parsed["unembed"] as? JsonArray)?.mapNotNull { it as? JsonObject }?.forEach { entry ->
                        val vid = entry["vector_id"]?.jsonPrimitive?.content ?: ""
                        val lay = entry["layer"]?.jsonPrimitive?.intOrNull ?: 0
                        val withNorm = entry["with_rms_norm"]?.jsonObject
                        val prom = (withNorm?.get("promoted") as? JsonArray)?.take(6)?.joinToString(", ") {
                            val tok = it.jsonObject["token"]?.jsonPrimitive?.content?.replace("\n", "\\n") ?: ""
                            "'$tok'(${"%.2f".format(it.jsonObject["logit"]?.jsonPrimitive?.doubleOrNull ?: 0.0)})"
                        }.orEmpty()
                        val supp = (withNorm?.get("suppressed") as? JsonArray)?.take(6)?.joinToString(", ") {
                            val tok = it.jsonObject["token"]?.jsonPrimitive?.content?.replace("\n", "\\n") ?: ""
                            "'$tok'(${"%.2f".format(it.jsonObject["logit"]?.jsonPrimitive?.doubleOrNull ?: 0.0)})"
                        }.orEmpty()
                        Text("Unembed $vid @ L$lay (RMSNorm):", style = MaterialTheme.typography.labelMedium)
                        Text("  +Promoted: $prom", style = MaterialTheme.typography.bodySmall, color = NdOk, fontFamily = FontFamily.Monospace)
                        Text("  -Suppressed: $supp", style = MaterialTheme.typography.bodySmall, color = NdError, fontFamily = FontFamily.Monospace)
                    }

                    (parsed["orthogonalized"] as? JsonObject)?.let { orth ->
                        val oName = orth["name"]?.jsonPrimitive?.content ?: ""
                        val oId = orth["id"]?.jsonPrimitive?.content ?: ""
                        Text("Orthogonalized: $oName (id=$oId)", style = MaterialTheme.typography.labelMedium, color = NdOk)
                    }
                }
            }
        }
    }
}

@Composable
private fun DoseCalibrationCard(
    activeModelLoaded: Boolean,
    nLayers: Int,
    vectors: List<SteeringVectorDto>,
    isBusy: Boolean,
    lastCalibrationJson: String?,
    onCalibrate: (String, Int, Int) -> Unit,
) {
    var selectedVecId by remember(vectors) { mutableStateOf(vectors.firstOrNull()?.id ?: "") }
    var pickerOpen by remember { mutableStateOf(false) }

    ElevatedCard(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text("Dose Calibration (Coherence + Arrival)", style = MaterialTheme.typography.titleMedium)
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Box(modifier = Modifier.weight(1f)) {
                    val vLabel = vectors.firstOrNull { it.id == selectedVecId }?.let { it.name.ifBlank { it.id } } ?: "Select vector"
                    OutlinedButton(onClick = { pickerOpen = true }, modifier = Modifier.fillMaxWidth()) {
                        Text(vLabel, maxLines = 1)
                    }
                    DropdownMenu(expanded = pickerOpen, onDismissRequest = { pickerOpen = false }) {
                        vectors.forEach { v ->
                            DropdownMenuItem(
                                text = { Text("${v.name.ifBlank { v.id }} (${v.id})") },
                                onClick = { selectedVecId = v.id; pickerOpen = false },
                            )
                        }
                    }
                }
                Button(
                    onClick = {
                        val mid = nLayers / 2
                        onCalibrate(selectedVecId, mid, mid)
                    },
                    enabled = !isBusy && activeModelLoaded && selectedVecId.isNotBlank(),
                ) {
                    Text("Calibrate ρ")
                }
            }

            val parsed = remember(lastCalibrationJson) { parseJsonObj(lastCalibrationJson) }
            if (parsed != null) {
                HorizontalDivider()
                val ok = (parsed["ok"] as? JsonPrimitive)?.booleanOrNull == true
                if (!ok) {
                    Text(
                        text = "Error: ${(parsed["error"] as? JsonPrimitive)?.content ?: "failed"}",
                        color = NdError,
                        style = MaterialTheme.typography.bodySmall,
                        fontFamily = FontFamily.Monospace,
                    )
                } else {
                    val selRho = parsed["selected_rho"]?.jsonPrimitive?.doubleOrNull ?: 0.0
                    val passedBoth = parsed["passed_both_hurdles"]?.jsonPrimitive?.booleanOrNull ?: false
                    val baseCoh = parsed["baseline_coherence"]?.jsonPrimitive?.doubleOrNull ?: 0.0
                    Text(
                        text = "selected_rho=${"%.2f".format(selRho)} • hurdlePass=$passedBoth • baseCoh=${"%.2f".format(baseCoh)}",
                        style = MaterialTheme.typography.labelMedium,
                        color = if (passedBoth) NdOk else NdPrimary,
                        fontFamily = FontFamily.Monospace,
                    )
                    Text(
                        text = "rho  | coh+ | coh- | t(+/0) | t(-/0) | t(+/-) | pass",
                        style = MaterialTheme.typography.labelSmall,
                        fontFamily = FontFamily.Monospace,
                    )
                    (parsed["candidates"] as? JsonArray)?.mapNotNull { it as? JsonObject }?.forEach { c ->
                        val r = c["rho"]?.jsonPrimitive?.doubleOrNull ?: 0.0
                        val cp = c["coherence_pos"]?.jsonPrimitive?.doubleOrNull ?: 0.0
                        val cn = c["coherence_neg"]?.jsonPrimitive?.doubleOrNull ?: 0.0
                        val tp0 = c["t_pos_vs_zero"]?.jsonPrimitive?.doubleOrNull ?: 0.0
                        val tn0 = c["t_neg_vs_zero"]?.jsonPrimitive?.doubleOrNull ?: 0.0
                        val tpn = c["t_pos_vs_neg"]?.jsonPrimitive?.doubleOrNull ?: 0.0
                        val okC = (c["coherence_passed"]?.jsonPrimitive?.booleanOrNull == true) &&
                            (c["arrival_passed"]?.jsonPrimitive?.booleanOrNull == true)
                        Text(
                            text = "%.2f | %.2f | %.2f | %+6.2f | %+6.2f | %+6.2f | %s".format(
                                r, cp, cn, tp0, tn0, tpn, if (okC) "YES" else "no",
                            ),
                            style = MaterialTheme.typography.bodySmall,
                            fontFamily = FontFamily.Monospace,
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun SavedExperimentsCard(
    experiments: List<ExperimentRunSummary>,
    onRefresh: () -> Unit,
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
                Text("Saved Experiments (${experiments.size})", style = MaterialTheme.typography.titleMedium)
                OutlinedButton(onClick = onRefresh) {
                    Text("Refresh")
                }
            }
            if (experiments.isEmpty()) {
                Text(
                    text = "No persisted interpretability runs yet.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            } else {
                experiments.take(25).forEach { run ->
                    HorizontalDivider()
                    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                        ) {
                            Text(
                                text = "${run.kind} • ${run.modelId.ifBlank { run.modelArch }}",
                                style = MaterialTheme.typography.labelMedium,
                                color = if (run.ok) NdOk else NdError,
                            )
                            Text(
                                text = "${"%.0f".format(run.latencyMs)}ms",
                                style = MaterialTheme.typography.labelSmall,
                                fontFamily = FontFamily.Monospace,
                            )
                        }
                        Text(
                            text = run.summary,
                            style = MaterialTheme.typography.bodySmall,
                            fontFamily = FontFamily.Monospace,
                        )
                        Text(
                            text = "${run.runId} • ${run.timestampUtc}",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            fontFamily = FontFamily.Monospace,
                        )
                    }
                }
            }
        }
    }
}
