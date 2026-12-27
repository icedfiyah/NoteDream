package com.notedream.app.ui

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Stop
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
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
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.notedream.app.ui.theme.NdBackground
import com.notedream.app.ui.theme.NdError
import com.notedream.app.ui.theme.NdOk
import java.util.Locale

@Composable
fun ServerIpcScreen(
    viewModel: MainViewModel,
    onRequestBatteryExemption: () -> Unit,
) {
    val context = LocalContext.current
    val prefs by viewModel.preferences.collectAsState()
    val serverRunning by viewModel.serverRunning.collectAsState()
    val serverUrl by viewModel.serverUrl.collectAsState()
    val connectedClients by viewModel.connectedClients.collectAsState()
    val telemetry by viewModel.telemetry.collectAsState()
    val isBusy by viewModel.isBusy.collectAsState()
    val activeRequestId by viewModel.activeRequestId.collectAsState()

    var portText by remember(prefs.port) { mutableStateOf(prefs.port.toString()) }
    val displayUrl = serverUrl.ifBlank { "http://${prefs.bindHost}:${prefs.port}/v1" }
    val curlSnippet = buildString {
        append("curl -s ")
        if (prefs.apiKey.isNotBlank()) append("-H \"Authorization: Bearer ${prefs.apiKey}\" ")
        append("http://<NOTE20_IP>:${prefs.port}/v1/metrics")
    }

    LazyColumn(
        modifier = Modifier
            .fillMaxSize()
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        // Live Telemetry Strip
        item {
            Card(
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(modifier = Modifier.padding(14.dp)) {
                    Text("Live Telemetry", style = MaterialTheme.typography.titleMedium)
                    Spacer(Modifier.height(6.dp))
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                    ) {
                        TelemetryCell("Prefill", String.format(Locale.US, "%.1f t/s", telemetry.prefillTokPerSec))
                        TelemetryCell("Decode", String.format(Locale.US, "%.1f t/s", telemetry.decodeTokPerSec))
                        TelemetryCell("Thermal", telemetry.thermalLevel.name)
                    }
                    Spacer(Modifier.height(6.dp))
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                    ) {
                        TelemetryCell("CPU", String.format(Locale.US, "%.0f%%", telemetry.cpuUtilPct))
                        TelemetryCell("GPU", String.format(Locale.US, "%.0f%%", telemetry.gpuUtilPct))
                        TelemetryCell("NPU", String.format(Locale.US, "%.0f%%", telemetry.npuUtilPct))
                    }
                    Spacer(Modifier.height(6.dp))
                    Text(
                        text = String.format(
                            Locale.US,
                            "RAM: %.2f GB • Micro-batch: %d • Contention: %.2fx",
                            telemetry.ramUsedBytes / (1024.0 * 1024.0 * 1024.0),
                            telemetry.activeMicroBatchSize,
                            telemetry.contentionFactor,
                        ),
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }

        // Headless Service & LAN API card
        item {
            Card(
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(modifier = Modifier.padding(14.dp)) {
                    Text("Headless OpenAI-Compatible Server", style = MaterialTheme.typography.titleMedium)
                    Spacer(Modifier.height(4.dp))
                    Text(
                        text = if (serverRunning) "RUNNING • $displayUrl" else "STOPPED",
                        style = MaterialTheme.typography.labelMedium,
                        color = if (serverRunning) NdOk else MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Spacer(Modifier.height(10.dp))
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(
                            onClick = { if (serverRunning) viewModel.stopServer() else viewModel.startServer() },
                        ) {
                            Text(if (serverRunning) "Stop Server" else "Start Server")
                        }
                        OutlinedButton(onClick = onRequestBatteryExemption) {
                            Text("Disable Doze")
                        }
                    }
                    Spacer(Modifier.height(8.dp))
                    Button(
                        onClick = { viewModel.stopActiveGeneration() },
                        enabled = isBusy,
                        colors = ButtonDefaults.buttonColors(
                            containerColor = NdError,
                            contentColor = NdBackground,
                        ),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Icon(
                            imageVector = Icons.Outlined.Stop,
                            contentDescription = "Stop Generation",
                            modifier = Modifier.size(18.dp),
                        )
                        Spacer(Modifier.width(6.dp))
                        Text(
                            text = if (isBusy) {
                                "Stop Generation (${activeRequestId ?: "active"})"
                            } else {
                                "Stop Generation (Idle)"
                            },
                            maxLines = 1,
                        )
                    }

                    Spacer(Modifier.height(12.dp))
                    Text("Bind Interface", style = MaterialTheme.typography.bodySmall)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        FilterChip(
                            selected = prefs.bindHost == "0.0.0.0",
                            onClick = { viewModel.updatePreferences { it.copy(bindHost = "0.0.0.0") } },
                            label = { Text("LAN (0.0.0.0)") },
                        )
                        FilterChip(
                            selected = prefs.bindHost == "127.0.0.1",
                            onClick = { viewModel.updatePreferences { it.copy(bindHost = "127.0.0.1") } },
                            label = { Text("Loopback (127.0.0.1)") },
                        )
                    }

                    Spacer(Modifier.height(8.dp))
                    OutlinedTextField(
                        value = portText,
                        onValueChange = { raw ->
                            portText = raw.filter { it.isDigit() }
                            portText.toIntOrNull()?.takeIf { it in 1024..65535 }?.let { valid ->
                                viewModel.updatePreferences { it.copy(port = valid) }
                            }
                        },
                        label = { Text("Port (1024–65535)") },
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth(),
                    )

                    Spacer(Modifier.height(8.dp))
                    OutlinedTextField(
                        value = prefs.apiKey,
                        onValueChange = { k -> viewModel.updatePreferences { it.copy(apiKey = k) } },
                        label = { Text("Bearer API Key (protects /v1/admin/*)") },
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth(),
                    )
                    Spacer(Modifier.height(6.dp))
                    OutlinedButton(onClick = { viewModel.generateApiKey() }) {
                        Text("Generate Random API Key")
                    }

                    ServerSwitchRow(
                        label = "Require Bearer Auth on All Endpoints",
                        checked = prefs.requireAuth,
                        onCheckedChange = { c -> viewModel.updatePreferences { it.copy(requireAuth = c) } },
                    )
                    ServerSwitchRow(
                        label = "mDNS Discovery (_http._tcp)",
                        checked = prefs.enableMdns,
                        onCheckedChange = { c -> viewModel.updatePreferences { it.copy(enableMdns = c) } },
                    )
                    ServerSwitchRow(
                        label = "Start Headless Service on Boot",
                        checked = prefs.autoStartOnBoot,
                        onCheckedChange = { c -> viewModel.updatePreferences { it.copy(autoStartOnBoot = c) } },
                    )
                }
            }
        }

        // On-Device AIDL IPC card
        item {
            Card(
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(modifier = Modifier.padding(14.dp)) {
                    Text("On-Device AIDL IPC (:client-sdk)", style = MaterialTheme.typography.titleMedium)
                    Spacer(Modifier.height(4.dp))
                    Text(
                        text = "Action: com.notedream.ipc.BIND_SERVICE • Connected clients: $connectedClients",
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    ServerSwitchRow(
                        label = "Allow Separate On-Device Apps to Bind",
                        checked = prefs.allowExternalAidl,
                        onCheckedChange = { c ->
                            viewModel.updatePreferences { it.copy(allowExternalAidl = c) }
                        },
                    )
                    Text(
                        text = "Prompts > 64 KB use zero-copy android.os.SharedMemory transport.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }

        // Copyable curl test command
        item {
            Card(
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(modifier = Modifier.padding(14.dp)) {
                    Text("Quick Test Command", style = MaterialTheme.typography.titleMedium)
                    Spacer(Modifier.height(6.dp))
                    Text(
                        text = curlSnippet,
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.primary,
                    )
                    Spacer(Modifier.height(8.dp))
                    OutlinedButton(
                        onClick = { copyToClipboard(context, "NoteDream curl", curlSnippet) },
                    ) {
                        Text("Copy curl Command")
                    }
                }
            }
        }
    }
}

@Composable
private fun TelemetryCell(label: String, value: String) {
    Column(horizontalAlignment = Alignment.Start) {
        Text(label, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(value, style = MaterialTheme.typography.labelMedium)
    }
}

@Composable
private fun ServerSwitchRow(
    label: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(label, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.weight(1f))
        Spacer(Modifier.width(8.dp))
        Switch(checked = checked, onCheckedChange = onCheckedChange)
    }
}

private fun copyToClipboard(context: Context, label: String, text: String) {
    val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager ?: return
    cm.setPrimaryClip(ClipData.newPlainText(label, text))
}
