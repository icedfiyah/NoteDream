package com.notedream.app.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.Send
import androidx.compose.material.icons.outlined.AddComment
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.Compress
import androidx.compose.material.icons.outlined.Science
import androidx.compose.material.icons.outlined.Stop
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.notedream.app.ui.ChatUiMessage
import com.notedream.app.ui.CompactedContextInfo
import com.notedream.app.ui.MainViewModel
import com.notedream.app.ui.theme.NdBackground
import com.notedream.app.ui.theme.NdError
import com.notedream.app.ui.theme.NdOk
import com.notedream.app.ui.theme.NdOutline
import com.notedream.app.ui.theme.NdPrimary
import com.notedream.app.ui.theme.NdSecondary
import com.notedream.app.ui.theme.NdSurface
import com.notedream.app.ui.theme.NdSurfaceVariant
import com.notedream.app.ui.theme.NdTertiary
import com.notedream.app.ui.theme.NdTextPrimary
import com.notedream.app.ui.theme.NdTextSecondary
import kotlin.math.abs

/**
 * Plain-text-only local chat screen talking directly to NoteDream's in-app
 * OpenAI server (`http://127.0.0.1:<port>/v1/chat/completions`) with zero tools,
 * a master Steering ON/OFF toggle, Compact Context, and New Session controls.
 */
@Composable
fun ChatScreen(
    viewModel: MainViewModel,
    onNavigateToModels: () -> Unit,
) {
    val chatState by viewModel.chatState.collectAsState()
    val activeModel by viewModel.activeModel.collectAsState()
    val serverRunning by viewModel.serverRunning.collectAsState()
    val prefs by viewModel.preferences.collectAsState()
    val steeringState by viewModel.steeringState.collectAsState()
    val steeringMasterEnabled by viewModel.steeringMasterEnabled.collectAsState()
    val pausedVectorIds by viewModel.pausedSteeringVectorIds.collectAsState()
    val isSteeringBusy by viewModel.isSteeringBusy.collectAsState()

    var inputText by rememberSaveable { mutableStateOf("") }
    val listState = rememberLazyListState()

    val activeSteeringCount = steeringState.vectors.count { it.enabled && abs(it.alpha) >= 0.02f }
    val pausedCount = pausedVectorIds.size

    // Auto-scroll to latest token / message
    val lastContentLen = chatState.messages.lastOrNull()?.content?.length ?: 0
    LaunchedEffect(chatState.messages.size, lastContentLen, chatState.compactedContext != null) {
        val totalItems = chatState.messages.size + if (chatState.compactedContext != null) 1 else 0
        if (totalItems > 0) {
            listState.scrollToItem(totalItems - 1)
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(NdBackground)
            .imePadding(),
    ) {
        // --- Control Strip ---
        Surface(
            color = NdSurface,
            border = BorderStroke(1.dp, NdOutline),
            modifier = Modifier.fillMaxWidth(),
        ) {
            Column(
                modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                // Row 1: Server/Model status pill + Steering ON/OFF toggle chip
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    StatusPill(
                        serverRunning = serverRunning,
                        port = prefs.port,
                        modelName = activeModel?.name,
                        modifier = Modifier.weight(1f),
                    )
                    Spacer(Modifier.width(8.dp))
                    SteeringToggleChip(
                        masterEnabled = steeringMasterEnabled,
                        activeCount = activeSteeringCount,
                        pausedCount = pausedCount,
                        enabled = !isSteeringBusy,
                        onToggle = { viewModel.toggleSteeringMaster() },
                    )
                }

                // Row 2: Compact Context + New Session
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    OutlinedButton(
                        onClick = { viewModel.compactChatContext() },
                        enabled = chatState.messages.size >= 2 &&
                            !chatState.isStreaming &&
                            !chatState.isCompacting,
                        modifier = Modifier.weight(1f),
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                    ) {
                        if (chatState.isCompacting) {
                            CircularProgressIndicator(
                                modifier = Modifier.size(14.dp),
                                strokeWidth = 2.dp,
                            )
                            Spacer(Modifier.width(6.dp))
                            Text("Compacting…", maxLines = 1, softWrap = false)
                        } else {
                            Icon(
                                imageVector = Icons.Outlined.Compress,
                                contentDescription = "Compact Context",
                                modifier = Modifier.size(16.dp),
                            )
                            Spacer(Modifier.width(6.dp))
                            Text("Compact", maxLines = 1, softWrap = false)
                        }
                    }

                    OutlinedButton(
                        onClick = { viewModel.newChatSession() },
                        modifier = Modifier.weight(1f),
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                    ) {
                        Icon(
                            imageVector = Icons.Outlined.AddComment,
                            contentDescription = "New Session",
                            modifier = Modifier.size(16.dp),
                        )
                        Spacer(Modifier.width(6.dp))
                        Text("New Session", maxLines = 1, softWrap = false)
                    }
                }
            }
        }

        // --- Actionable Server / Model Banner ---
        if (!serverRunning || activeModel == null) {
            Surface(
                color = NdSurfaceVariant,
                border = BorderStroke(1.dp, NdTertiary.copy(alpha = 0.55f)),
                shape = RoundedCornerShape(10.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 12.dp, vertical = 6.dp),
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    val notice = when {
                        activeModel == null && !serverRunning -> "Load a model and start the local server."
                        activeModel == null -> "No model loaded for inference."
                        else -> "Local server is stopped (port ${prefs.port})."
                    }
                    Text(
                        text = notice,
                        style = MaterialTheme.typography.bodySmall,
                        color = NdTertiary,
                        modifier = Modifier.weight(1f),
                    )
                    Spacer(Modifier.width(8.dp))
                    if (activeModel == null) {
                        TextButton(
                            onClick = onNavigateToModels,
                            contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp),
                        ) {
                            Text("Models")
                        }
                    }
                    if (!serverRunning) {
                        Button(
                            onClick = { viewModel.startServer() },
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                        ) {
                            Text("Start Server", maxLines = 1)
                        }
                    }
                }
            }
        }

        // --- Error Banner ---
        chatState.errorMessage?.let { err ->
            Surface(
                color = NdError.copy(alpha = 0.14f),
                border = BorderStroke(1.dp, NdError.copy(alpha = 0.55f)),
                shape = RoundedCornerShape(10.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 12.dp, vertical = 4.dp),
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = err,
                        style = MaterialTheme.typography.bodySmall,
                        color = NdError,
                        modifier = Modifier.weight(1f),
                    )
                    Icon(
                        imageVector = Icons.Outlined.Close,
                        contentDescription = "Dismiss error",
                        tint = NdError,
                        modifier = Modifier
                            .size(18.dp)
                            .clickable { viewModel.dismissChatError() },
                    )
                }
            }
        }

        // --- Message Timeline ---
        if (chatState.messages.isEmpty() && chatState.compactedContext == null) {
            Box(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .padding(24.dp),
                contentAlignment = Alignment.Center,
            ) {
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Text(
                        text = "Local Chat",
                        style = MaterialTheme.typography.titleMedium,
                        color = NdTextPrimary,
                    )
                    Text(
                        text = "Text-only • No tools • Direct 127.0.0.1:${prefs.port} stream",
                        style = MaterialTheme.typography.labelMedium,
                        color = NdTextSecondary,
                    )
                }
            }
        } else {
            LazyColumn(
                state = listState,
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth(),
                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                chatState.compactedContext?.let { info ->
                    item(key = "compacted_context_card") {
                        CompactedContextCard(info = info)
                    }
                }
                items(
                    items = chatState.messages,
                    key = { it.id },
                ) { msg ->
                    ChatMessageBubble(msg = msg)
                }
            }
        }

        // --- Bottom Text-Only Input Bar ---
        Surface(
            color = NdSurface,
            border = BorderStroke(1.dp, NdOutline),
            modifier = Modifier.fillMaxWidth(),
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 10.dp, vertical = 8.dp),
                verticalAlignment = Alignment.Bottom,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                OutlinedTextField(
                    value = inputText,
                    onValueChange = { inputText = it },
                    placeholder = { Text("Message local model…") },
                    maxLines = 4,
                    enabled = !chatState.isCompacting,
                    modifier = Modifier.weight(1f),
                )

                if (chatState.isStreaming) {
                    FilledIconButton(
                        onClick = { viewModel.stopChatGeneration() },
                        colors = IconButtonDefaults.filledIconButtonColors(
                            containerColor = NdError,
                            contentColor = NdBackground,
                        ),
                        modifier = Modifier.size(48.dp),
                    ) {
                        Icon(
                            imageVector = Icons.Outlined.Stop,
                            contentDescription = "Stop",
                        )
                    }
                } else {
                    FilledIconButton(
                        onClick = {
                            val toSend = inputText
                            if (toSend.isNotBlank()) {
                                inputText = ""
                                viewModel.sendChatMessage(toSend)
                            }
                        },
                        enabled = inputText.isNotBlank() && !chatState.isCompacting,
                        colors = IconButtonDefaults.filledIconButtonColors(
                            containerColor = NdPrimary,
                            contentColor = NdBackground,
                            disabledContainerColor = NdSurfaceVariant,
                            disabledContentColor = NdTextSecondary,
                        ),
                        modifier = Modifier.size(48.dp),
                    ) {
                        Icon(
                            imageVector = Icons.AutoMirrored.Outlined.Send,
                            contentDescription = "Send",
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun StatusPill(
    serverRunning: Boolean,
    port: Int,
    modelName: String?,
    modifier: Modifier = Modifier,
) {
    val ready = serverRunning && !modelName.isNullOrBlank()
    val dotColor = when {
        ready -> NdOk
        serverRunning || !modelName.isNullOrBlank() -> NdTertiary
        else -> NdTextSecondary
    }
    val label = buildString {
        append(modelName?.takeIf { it.isNotBlank() } ?: "No model")
        append(" • ")
        append(if (serverRunning) ":$port" else "OFF")
    }
    Surface(
        shape = RoundedCornerShape(8.dp),
        color = NdSurfaceVariant,
        border = BorderStroke(1.dp, NdOutline),
        modifier = modifier,
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Box(
                modifier = Modifier
                    .size(8.dp)
                    .clip(CircleShape)
                    .background(dotColor),
            )
            Text(
                text = label,
                style = MaterialTheme.typography.labelMedium,
                color = NdTextPrimary,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
    }
}

@Composable
private fun SteeringToggleChip(
    masterEnabled: Boolean,
    activeCount: Int,
    pausedCount: Int,
    enabled: Boolean,
    onToggle: () -> Unit,
) {
    val tint = when {
        !masterEnabled -> NdTertiary
        activeCount > 0 -> NdPrimary
        else -> NdTextSecondary
    }
    val bg = when {
        !masterEnabled -> NdTertiary.copy(alpha = 0.14f)
        activeCount > 0 -> NdPrimary.copy(alpha = 0.16f)
        else -> NdSurfaceVariant
    }
    val text = if (masterEnabled) {
        "Steering ON ($activeCount)"
    } else {
        "Steering OFF ($pausedCount paused)"
    }
    Surface(
        shape = RoundedCornerShape(8.dp),
        color = bg,
        border = BorderStroke(1.dp, tint.copy(alpha = 0.6f)),
        modifier = Modifier
            .clip(RoundedCornerShape(8.dp))
            .clickable(enabled = enabled) { onToggle() },
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(5.dp),
        ) {
            Icon(
                imageVector = Icons.Outlined.Science,
                contentDescription = "Toggle Steering",
                tint = tint,
                modifier = Modifier.size(15.dp),
            )
            Text(
                text = text,
                style = MaterialTheme.typography.labelMedium,
                fontWeight = FontWeight.SemiBold,
                color = tint,
                maxLines = 1,
                softWrap = false,
            )
        }
    }
}

@Composable
private fun CompactedContextCard(info: CompactedContextInfo) {
    Surface(
        shape = RoundedCornerShape(10.dp),
        color = NdSurfaceVariant,
        border = BorderStroke(1.dp, NdSecondary.copy(alpha = 0.55f)),
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(
            modifier = Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = "Compacted Context",
                    style = MaterialTheme.typography.titleMedium,
                    color = NdSecondary,
                )
                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(6.dp))
                        .background(NdOk.copy(alpha = 0.14f))
                        .padding(horizontal = 7.dp, vertical = 2.dp),
                ) {
                    Text(
                        text = "~${info.beforeTokens} → ~${info.afterTokens} tok",
                        style = MaterialTheme.typography.labelMedium,
                        color = NdOk,
                        fontFamily = FontFamily.Monospace,
                    )
                }
            }
            SelectionContainer {
                Text(
                    text = info.summary,
                    style = MaterialTheme.typography.bodyMedium,
                    color = NdTextPrimary,
                )
            }
        }
    }
}

@Composable
private fun ChatMessageBubble(msg: ChatUiMessage) {
    val isUser = msg.role == "user"
    val align = if (isUser) Alignment.CenterEnd else Alignment.CenterStart
    val containerColor = if (isUser) NdPrimary.copy(alpha = 0.14f) else NdSurface
    val borderColor = when {
        isUser -> NdPrimary.copy(alpha = 0.45f)
        msg.isStreaming -> NdPrimary.copy(alpha = 0.65f)
        else -> NdOutline
    }

    Box(
        modifier = Modifier.fillMaxWidth(),
        contentAlignment = align,
    ) {
        Surface(
            shape = RoundedCornerShape(12.dp),
            color = containerColor,
            border = BorderStroke(1.dp, borderColor),
            modifier = Modifier.widthIn(max = 340.dp),
        ) {
            Column(
                modifier = Modifier.padding(horizontal = 12.dp, vertical = 9.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Text(
                        text = if (isUser) "You" else "Assistant",
                        style = MaterialTheme.typography.labelMedium,
                        color = if (isUser) NdPrimary else NdSecondary,
                        fontWeight = FontWeight.SemiBold,
                    )
                    if (msg.isStreaming) {
                        CircularProgressIndicator(
                            modifier = Modifier.size(11.dp),
                            strokeWidth = 1.5.dp,
                            color = NdPrimary,
                        )
                    }
                }
                SelectionContainer {
                    Text(
                        text = msg.content.ifEmpty { if (msg.isStreaming) "…" else "" },
                        style = MaterialTheme.typography.bodyMedium,
                        color = NdTextPrimary,
                    )
                }
            }
        }
    }
}
