package com.notedream.app.ui

import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.Settings
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Delete
import androidx.compose.material.icons.outlined.FileOpen
import androidx.compose.material.icons.outlined.FolderOpen
import androidx.compose.material.icons.outlined.Refresh
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.notedream.app.service.EngineController
import com.notedream.app.ui.theme.NdBackground
import com.notedream.app.ui.theme.NdError
import com.notedream.app.ui.theme.NdOk
import com.notedream.app.ui.theme.NdOutline
import com.notedream.app.ui.theme.NdSurfaceVariant
import com.notedream.app.ui.theme.NdTertiary
import com.notedream.engine.ModelMetadataDto
import java.io.File
import java.util.Locale

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ModelsScreen(
    viewModel: MainViewModel,
    onImportGguf: () -> Unit,
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val prefs by viewModel.preferences.collectAsState()
    val models by viewModel.models.collectAsState()
    val activeModel by viewModel.activeModel.collectAsState()
    val hardware by viewModel.hardware.collectAsState()
    val isScanning by viewModel.isScanning.collectAsState()
    val isLoading by viewModel.isLoadingModel.collectAsState()
    val engineError by viewModel.engineError.collectAsState()

    var hasAllFilesAccess by remember {
        mutableStateOf(
            Build.VERSION.SDK_INT < Build.VERSION_CODES.R || Environment.isExternalStorageManager(),
        )
    }

    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) {
                hasAllFilesAccess = Build.VERSION.SDK_INT < Build.VERSION_CODES.R ||
                    Environment.isExternalStorageManager()
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }

    val folderPickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocumentTree(),
    ) { treeUri: Uri? ->
        if (treeUri != null) {
            runCatching {
                context.contentResolver.takePersistableUriPermission(
                    treeUri,
                    Intent.FLAG_GRANT_READ_URI_PERMISSION,
                )
            }
            val resolved = MainViewModel.resolveDocumentTreePath(treeUri.toString())
            if (resolved != null) {
                viewModel.scanModels(resolved)
            } else {
                viewModel.setStatusMessage("Unsupported folder URI; pick a folder on device or SD storage")
            }
        }
    }

    val isExternalDir = !MainViewModel.isAppPrivateStoragePath(
        path = prefs.modelDirectoryPath,
        packageName = context.packageName,
        internalFilesPath = context.filesDir.absolutePath,
        externalFilesPath = context.getExternalFilesDir(null)?.absolutePath,
    )
    val needsStoragePermissionBanner = isExternalDir && !hasAllFilesAccess

    val freeRamBytes = hardware.ram.availableBytes
    val ceilingBytes = prefs.ramCeilingBytes
    var modelPendingDelete by remember { mutableStateOf<ModelMetadataDto?>(null) }

    modelPendingDelete?.let { pending ->
        val displayName = pending.name.ifBlank { File(pending.path).name }
        val sizeBytes = if (pending.fileSizeBytes > 0L) {
            pending.fileSizeBytes
        } else {
            File(pending.path).takeIf { it.exists() }?.length() ?: 0L
        }
        val isLoaded = activeModel?.path == pending.path
        AlertDialog(
            onDismissRequest = { modelPendingDelete = null },
            title = {
                Text("Delete Model?", style = MaterialTheme.typography.titleMedium)
            },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(
                        text = "$displayName (${MainViewModel.formatBytesCompact(sizeBytes)})",
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    Text(
                        text = pending.path,
                        style = MaterialTheme.typography.bodySmall,
                        fontFamily = FontFamily.Monospace,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    if (isLoaded) {
                        Text(
                            text = "This model is currently loaded and will be unloaded before deletion.",
                            style = MaterialTheme.typography.bodySmall,
                            color = NdTertiary,
                        )
                    }
                    Text(
                        text = "This permanently deletes the .gguf file from storage.",
                        style = MaterialTheme.typography.bodySmall,
                        color = NdError,
                    )
                }
            },
            confirmButton = {
                Button(
                    onClick = {
                        modelPendingDelete = null
                        viewModel.deleteModel(pending)
                    },
                    colors = ButtonDefaults.buttonColors(
                        containerColor = NdError,
                        contentColor = NdBackground,
                    ),
                ) {
                    Text("Delete")
                }
            },
            dismissButton = {
                TextButton(onClick = { modelPendingDelete = null }) {
                    Text("Cancel")
                }
            },
        )
    }

    LazyColumn(
        modifier = Modifier
            .fillMaxSize()
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        if (engineError != null) {
            item {
                Card(
                    colors = CardDefaults.cardColors(
                        containerColor = MaterialTheme.colorScheme.error.copy(alpha = 0.14f),
                    ),
                ) {
                    Text(
                        text = "Native engine notice: $engineError",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.error,
                        modifier = Modifier.padding(12.dp),
                    )
                }
            }
        }

        // Active Model & Memory Budget card
        item {
            Card(
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(modifier = Modifier.padding(14.dp)) {
                    Text("Active Model", style = MaterialTheme.typography.titleMedium)
                    Spacer(Modifier.height(4.dp))
                    Text(
                        text = activeModel?.let { "${it.name.ifBlank { File(it.path).name }} (${it.quantType})" }
                            ?: "No model loaded",
                        color = if (activeModel != null) NdOk else MaterialTheme.colorScheme.onSurfaceVariant,
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    Spacer(Modifier.height(6.dp))
                    Text(
                        text = "Note 20 Ultra Free RAM: ${formatGiB(freeRamBytes)} • Safe Ceiling: ${formatGiB(ceilingBytes)}",
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Spacer(Modifier.height(10.dp))
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(
                            onClick = { viewModel.loadSelectedModel() },
                            enabled = !isLoading && prefs.primaryModelPath.isNotBlank(),
                        ) {
                            if (isLoading) {
                                CircularProgressIndicator(
                                    modifier = Modifier.size(16.dp),
                                    strokeWidth = 2.dp,
                                )
                                Spacer(Modifier.width(8.dp))
                            }
                            Text("Load Selected")
                        }
                        OutlinedButton(
                            onClick = { viewModel.unloadModel() },
                            enabled = activeModel != null && !isLoading,
                        ) {
                            Text("Unload")
                        }
                    }
                }
            }
        }

        // Scanner & SAF Directory Picker card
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
                        Text("GGUF Directory", style = MaterialTheme.typography.titleMedium)
                        TextButton(
                            onClick = { viewModel.resetModelDirectoryToAppStorage() },
                            enabled = !isScanning,
                            contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp),
                        ) {
                            Text("Reset")
                        }
                    }
                    Spacer(Modifier.height(6.dp))
                    Surface(
                        shape = RoundedCornerShape(8.dp),
                        color = NdSurfaceVariant,
                        border = BorderStroke(1.dp, NdOutline),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text(
                            text = prefs.modelDirectoryPath.ifBlank { "No folder selected" },
                            style = MaterialTheme.typography.bodySmall,
                            fontFamily = FontFamily.Monospace,
                            color = MaterialTheme.colorScheme.onSurface,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 8.dp),
                        )
                    }
                    if (needsStoragePermissionBanner) {
                        Spacer(Modifier.height(8.dp))
                        Surface(
                            shape = RoundedCornerShape(8.dp),
                            color = NdTertiary.copy(alpha = 0.12f),
                            border = BorderStroke(1.dp, NdTertiary.copy(alpha = 0.55f)),
                            modifier = Modifier.fillMaxWidth(),
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 8.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.SpaceBetween,
                            ) {
                                Text(
                                    text = "All-files access required to read external folders.",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = NdTertiary,
                                    modifier = Modifier.weight(1f),
                                )
                                Spacer(Modifier.width(8.dp))
                                OutlinedButton(
                                    onClick = {
                                        val appIntent = Intent(
                                            Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION,
                                            Uri.parse("package:${context.packageName}"),
                                        )
                                        val launched = runCatching { context.startActivity(appIntent) }.isSuccess
                                        if (!launched) {
                                            runCatching {
                                                context.startActivity(
                                                    Intent(Settings.ACTION_MANAGE_ALL_FILES_ACCESS_PERMISSION),
                                                )
                                            }
                                        }
                                    },
                                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                                ) {
                                    Text("Grant Storage Access", maxLines = 1)
                                }
                            }
                        }
                    }
                    Spacer(Modifier.height(10.dp))
                    Button(
                        onClick = { folderPickerLauncher.launch(null) },
                        enabled = !isScanning,
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Icon(Icons.Outlined.FolderOpen, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(8.dp))
                        Text("Select Model Directory")
                    }
                    Spacer(Modifier.height(8.dp))
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedButton(
                            onClick = { viewModel.scanModels(prefs.modelDirectoryPath) },
                            enabled = !isScanning,
                            modifier = Modifier.weight(1f),
                        ) {
                            Icon(Icons.Outlined.Refresh, contentDescription = null, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(6.dp))
                            Text(if (isScanning) "Scanning..." else "Refresh")
                        }
                        OutlinedButton(
                            onClick = onImportGguf,
                            enabled = !isScanning,
                            modifier = Modifier.weight(1f),
                        ) {
                            Icon(Icons.Outlined.FileOpen, contentDescription = null, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(6.dp))
                            Text("Import GGUF")
                        }
                    }
                }
            }
        }

        // Discovered models header
        item {
            Text(
                text = "Discovered Models (${models.size})",
                style = MaterialTheme.typography.titleMedium,
            )
        }

        if (models.isEmpty()) {
            item {
                Text(
                    text = "Push .gguf files to ${prefs.modelDirectoryPath} or tap Import GGUF.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        } else {
            items(models, key = { it.path }) { model ->
                val estimatedRam = EngineController.estimateRamBytes(model, prefs.toEngineConfigDto())
                ModelCard(
                    model = model,
                    estimatedRamBytes = estimatedRam,
                    isPrimary = model.path == prefs.primaryModelPath,
                    isDraft = model.path == prefs.draftModelPath,
                    exceedsCeiling = ceilingBytes > 0L && estimatedRam > ceilingBytes,
                    deleteEnabled = !isScanning,
                    onSelectPrimary = { viewModel.selectPrimaryModel(model.path) },
                    onToggleDraft = {
                        val next = if (model.path == prefs.draftModelPath) "" else model.path
                        viewModel.selectDraftModel(next)
                    },
                    onRequestDelete = { modelPendingDelete = model },
                )
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ModelCard(
    model: ModelMetadataDto,
    estimatedRamBytes: Long,
    isPrimary: Boolean,
    isDraft: Boolean,
    exceedsCeiling: Boolean,
    deleteEnabled: Boolean,
    onSelectPrimary: () -> Unit,
    onToggleDraft: () -> Unit,
    onRequestDelete: () -> Unit,
) {
    Card(
        colors = CardDefaults.cardColors(
            containerColor = if (isPrimary) {
                MaterialTheme.colorScheme.surfaceVariant
            } else {
                MaterialTheme.colorScheme.surface
            },
        ),
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(modifier = Modifier.padding(12.dp)) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.fillMaxWidth(),
            ) {
                RadioButton(selected = isPrimary, onClick = onSelectPrimary)
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = model.name.ifBlank { File(model.path).name },
                        style = MaterialTheme.typography.titleMedium,
                    )
                    Text(
                        text = model.path,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }

            Spacer(Modifier.height(6.dp))
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                if (model.arch.isNotBlank()) AssistChip(onClick = {}, label = { Text(model.arch) })
                if (model.quantType.isNotBlank()) AssistChip(onClick = {}, label = { Text(model.quantType) })
                if (model.paramCount > 0L) {
                    AssistChip(onClick = {}, label = { Text(formatParams(model.paramCount)) })
                }
                if (model.contextLength > 0) {
                    AssistChip(onClick = {}, label = { Text("ctx ${model.contextLength}") })
                }
                AssistChip(
                    onClick = {},
                    label = {
                        Text(
                            text = "RAM ~${formatGiB(estimatedRamBytes)}",
                            color = if (exceedsCeiling) NdTertiary else MaterialTheme.colorScheme.onSurface,
                        )
                    },
                )
            }

            Spacer(Modifier.height(6.dp))
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                OutlinedButton(onClick = onSelectPrimary) {
                    Text(if (isPrimary) "Primary" else "Set Primary")
                }
                OutlinedButton(onClick = onToggleDraft) {
                    Text(if (isDraft) "Clear Draft" else "Use as Draft")
                }
                OutlinedButton(
                    onClick = onRequestDelete,
                    enabled = deleteEnabled,
                    border = BorderStroke(1.dp, NdError.copy(alpha = 0.75f)),
                    colors = ButtonDefaults.outlinedButtonColors(contentColor = NdError),
                ) {
                    Icon(
                        imageVector = Icons.Outlined.Delete,
                        contentDescription = null,
                        modifier = Modifier.size(16.dp),
                    )
                    Spacer(Modifier.width(4.dp))
                    Text("Delete")
                }
            }
        }
    }
}

private fun formatGiB(bytes: Long): String {
    if (bytes <= 0L) return "0.0 GB"
    return String.format(Locale.US, "%.2f GB", bytes.toDouble() / (1024.0 * 1024.0 * 1024.0))
}

private fun formatParams(count: Long): String = when {
    count >= 1_000_000_000L -> String.format(Locale.US, "%.1fB", count / 1e9)
    count >= 1_000_000L -> String.format(Locale.US, "%.0fM", count / 1e6)
    else -> count.toString()
}
