package com.edgecloud.facelogin

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.selection.LocalTextSelectionColors
import androidx.compose.foundation.text.selection.TextSelectionColors
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Checkbox
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.camera.view.PreviewView
import kotlinx.coroutines.launch
import java.util.Locale

private val Neon = Color(0xFF00F58B)
private val NeonSoft = Color(0xFF9CFFD0)
// Keep the live face preview visible through HUD cards.
private val HudBackground = Color(0x990A100D)
private val HudLine = Color(0xFF0A9B61)
private val HudText = Color(0xFFE4FFF0)
private val Red = Color(0xFFFF4F5E)
private val Green = Color(0xFF00F58B)

class MainActivity : ComponentActivity() {
    private val viewModel by viewModels<FaceLoginViewModel>()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent { FaceLoginScreen(viewModel) }
    }
}

@Composable
private fun FaceLoginScreen(viewModel: FaceLoginViewModel) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val state by viewModel.state.collectAsStateWithLifecycle()
    val camera = remember { CameraController() }
    val discovery = remember { NodeDiscovery(context) { role, url -> viewModel.updateNodeUrl(role, url) } }
    var cameraGranted by remember { mutableStateOf(ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) }
    val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { cameraGranted = it }

    LaunchedEffect(Unit) { if (!cameraGranted) permission.launch(Manifest.permission.CAMERA) }
    DisposableEffect(Unit) {
        discovery.start()
        onDispose { camera.close(); discovery.stop() }
    }

    Box(Modifier.fillMaxSize().background(Color(0xFF020504))) {
        if (cameraGranted) {
            CameraPreview(camera, lifecycleOwner, viewModel::updateQuality)
        } else {
            Text("CAMERA PERMISSION REQUIRED", color = Red, modifier = Modifier.align(Alignment.Center))
        }
        FaceFrameOverlay(state.quality.faceBox)
        if (state.registerStep > 0 && !state.registerDialogOpen && !state.busy) {
            RegistrationGuide(state)
        }
        TopLeftTelemetry(state)
        RightControls(state, viewModel, camera, context)
        ResultPanel(state, Modifier.align(Alignment.BottomEnd).padding(12.dp).width(220.dp))
        AnimatedVisibility(
            visible = state.scenarioOpen,
            modifier = Modifier.align(Alignment.TopEnd),
            enter = slideInHorizontally(initialOffsetX = { it }) + fadeIn(),
            exit = slideOutHorizontally(targetOffsetX = { it }) + fadeOut(),
        ) {
            ScenarioDrawer(state, viewModel)
        }
        if (state.registerDialogOpen) {
            RegisterUserDialog(viewModel)
        }
        if (state.databaseOpen) {
            DatabaseManagerDialog(state, viewModel)
        }
        state.databaseConfirmUser?.let { userId -> ConfirmDatabaseDeleteDialog(userId, viewModel) }
        if (state.busy) BusyOverlay(state)
    }
}

@Composable
private fun CameraPreview(camera: CameraController, lifecycleOwner: androidx.lifecycle.LifecycleOwner, onQuality: (FaceQuality) -> Unit) {
    AndroidView(
        factory = { context ->
            PreviewView(context).also { view -> camera.bind(context, lifecycleOwner, view, onQuality) }
        },
        modifier = Modifier.fillMaxSize(),
    )
}

@Composable
private fun FaceFrameOverlay(faceBox: FaceBox?) {
    Canvas(Modifier.fillMaxSize().padding(22.dp)) {
        val box = faceBox ?: return@Canvas
        // The preview is mirrored for the user, while the analyzer reports the
        // camera-coordinate box. Mirror the horizontal coordinates here so the
        // four corner markers stay on the face shown on screen.
        val left = (1f - box.right.coerceIn(0f, 1f)) * size.width
        val top = box.top.coerceIn(0f, 1f) * size.height
        val right = (1f - box.left.coerceIn(0f, 1f)) * size.width
        val bottom = box.bottom.coerceIn(0f, 1f) * size.height
        drawCorner(left, top, right, bottom, Neon)
    }
}

private fun DrawScope.drawCorner(left: Float, top: Float, right: Float, bottom: Float, color: Color) {
    val length = 38f
    val stroke = 5f
    drawLine(color, androidx.compose.ui.geometry.Offset(left, top), androidx.compose.ui.geometry.Offset(left + length, top), stroke, StrokeCap.Square)
    drawLine(color, androidx.compose.ui.geometry.Offset(left, top), androidx.compose.ui.geometry.Offset(left, top + length), stroke, StrokeCap.Square)
    drawLine(color, androidx.compose.ui.geometry.Offset(right, top), androidx.compose.ui.geometry.Offset(right - length, top), stroke, StrokeCap.Square)
    drawLine(color, androidx.compose.ui.geometry.Offset(right, top), androidx.compose.ui.geometry.Offset(right, top + length), stroke, StrokeCap.Square)
    drawLine(color, androidx.compose.ui.geometry.Offset(left, bottom), androidx.compose.ui.geometry.Offset(left + length, bottom), stroke, StrokeCap.Square)
    drawLine(color, androidx.compose.ui.geometry.Offset(left, bottom), androidx.compose.ui.geometry.Offset(left, bottom - length), stroke, StrokeCap.Square)
    drawLine(color, androidx.compose.ui.geometry.Offset(right, bottom), androidx.compose.ui.geometry.Offset(right - length, bottom), stroke, StrokeCap.Square)
    drawLine(color, androidx.compose.ui.geometry.Offset(right, bottom), androidx.compose.ui.geometry.Offset(right, bottom - length), stroke, StrokeCap.Square)
}

@Composable
private fun TopLeftTelemetry(state: UiState) {
    var qualityExpanded by remember { mutableStateOf(true) }
    var nodesExpanded by remember { mutableStateOf(true) }
    HudPanel(Modifier.padding(12.dp).width(180.dp), contentPadding = 11.dp) {
        CollapsibleHeader("IMAGE CONFIDENCE", qualityExpanded) { qualityExpanded = !qualityExpanded }
        Text("${state.quality.confidence}", color = if (FaceLoginViewModel.confidencePasses(state.quality.confidence)) Neon else Red, fontSize = 32.sp, fontWeight = FontWeight.Bold)
        if (qualityExpanded) {
            Spacer(Modifier.height(8.dp))
            TelemetryRow("SHARPNESS", "${state.quality.sharpness}%")
            TelemetryRow("BRIGHTNESS", "${state.quality.brightness}")
            TelemetryRow("FACE SIZE", "${state.quality.faceSize}%")
            TelemetryRow("FRONTAL", "${state.quality.pose}%")
            TelemetryRow("ANALYSIS", "${state.quality.analysisFps} FPS")
        }
        Spacer(Modifier.height(10.dp))
        CollapsibleHeader("NODE / NETWORK", nodesExpanded) { nodesExpanded = !nodesExpanded }
        NodeTelemetry("LOCAL", state.local, nodesExpanded)
        NodeTelemetry("EDGE", state.edge, nodesExpanded)
        NodeTelemetry("CLOUD", state.cloud, nodesExpanded)
    }
}

@Composable
private fun CollapsibleHeader(title: String, expanded: Boolean, onClick: () -> Unit) {
    Row(
        Modifier.fillMaxWidth().clickable { onClick() },
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        HudLabel(title)
        Text(if (expanded) "⌃" else "⌄", color = Neon, fontSize = 16.sp, fontWeight = FontWeight.Bold)
    }
}

@Composable
private fun NodeRow(label: String, node: NodeState) {
    Row(Modifier.fillMaxWidth().padding(vertical = 2.dp), horizontalArrangement = Arrangement.SpaceBetween) {
        Text(label, color = HudText, fontSize = 11.sp)
        Text(if (node.online) "${node.cpuPercent.toInt()}%" else "OFFLINE", color = if (node.online) Neon else Red, fontSize = 11.sp)
    }
}

@Composable
private fun NodeTelemetry(label: String, node: NodeState, expanded: Boolean) {
    NodeRow(label, node)
    if (expanded) {
        TelemetryRow("  BW", "${node.bandwidthMbps.toInt()} Mbps")
        TelemetryRow("  RTT", "${node.rttMs.toInt()} ms")
        TelemetryRow("  LOSS", "${"%.1f".format(Locale.US, node.packetLossPercent)}%")
    }
}

@Composable
private fun BoxScope.RightControls(state: UiState, viewModel: FaceLoginViewModel, camera: CameraController, context: android.content.Context) {
    val scope = rememberCoroutineScope()
    var captureInFlight by remember { mutableStateOf(false) }
    val captureEnabled = FaceLoginViewModel.confidencePasses(state.quality.confidence) && !state.busy && !captureInFlight
    Column(
        Modifier.align(Alignment.TopEnd).padding(12.dp).width(220.dp),
        verticalArrangement = Arrangement.spacedBy(9.dp),
    ) {
        HudPanel(Modifier.fillMaxWidth()) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                HudLabel("CONTROL")
                Text("☷", color = Neon, fontSize = 24.sp, modifier = Modifier.clickable(enabled = !state.busy) { viewModel.toggleScenario() })
            }
            StrategyMenu(state.strategy, !state.busy, viewModel::setStrategy)
            Spacer(Modifier.height(12.dp))
            ActionButton(
                text = if (!FaceLoginViewModel.confidencePasses(state.quality.confidence)) "LOW_CONFIDENCE" else when {
                    state.registerStep > 0 -> "CAPTURE ${state.registerStep}/5"
                    else -> "REGISTER"
                },
                enabled = captureEnabled,
                onClick = {
                    if (!captureInFlight) {
                        captureInFlight = true
                        scope.launch {
                            try {
                                camera.captureJpeg(context)?.let(viewModel::register) ?: viewModel.captureFailed("REGISTER")
                            } finally {
                                captureInFlight = false
                            }
                        }
                    }
                },
            )
            Spacer(Modifier.height(4.dp))
            ActionButton(
                text = if (!FaceLoginViewModel.confidencePasses(state.quality.confidence)) "LOW_CONFIDENCE" else "LOGIN",
                enabled = captureEnabled,
                onClick = {
                    if (!captureInFlight) {
                        captureInFlight = true
                        scope.launch {
                            try {
                                camera.captureJpeg(context)?.let(viewModel::login) ?: viewModel.captureFailed("LOGIN")
                            } finally {
                                captureInFlight = false
                            }
                        }
                    }
                },
            )
        }
    }
}

@Composable
private fun BoxScope.RegistrationGuide(state: UiState) {
    HudPanel(
        Modifier.align(Alignment.TopCenter).padding(top = 22.dp).width(280.dp),
        borderColor = Neon,
    ) {
        Text("REGISTRATION", color = Neon, fontSize = 13.sp, fontWeight = FontWeight.Bold)
        Spacer(Modifier.height(4.dp))
        Text("CAPTURE ${state.registerStep}/5", color = NeonSoft, fontSize = 13.sp)
    }
}

@Composable
private fun StrategyMenu(value: Strategy, enabled: Boolean, onSelect: (Strategy) -> Unit) {
    var expanded by remember { mutableStateOf(false) }
    Box {
        Surface(
            modifier = Modifier.fillMaxWidth().clickable(enabled = enabled) { expanded = true },
            shape = RoundedCornerShape(7.dp),
            color = Color.Transparent,
            border = androidx.compose.foundation.BorderStroke(1.dp, HudLine),
        ) { Text(value.label, color = HudText, modifier = Modifier.padding(12.dp), fontSize = 14.sp) }
        DropdownMenu(
            expanded = expanded,
            onDismissRequest = { expanded = false },
            containerColor = HudBackground,
            tonalElevation = 0.dp,
            shape = RoundedCornerShape(7.dp),
        ) {
            Strategy.entries.forEach { option ->
                DropdownMenuItem(
                    text = { Text(option.label, color = if (option.loginEnabled) HudText else Color(0xFF68736D)) },
                    enabled = option.loginEnabled,
                    onClick = { onSelect(option); expanded = false },
                )
            }
        }
    }
}

private data class ScenarioOption(val id: String, val label: String)

private val scenarioOptions = listOf(
    ScenarioOption("none", "None"),
    ScenarioOption("normal", "Normal"),
    ScenarioOption("edge_congestion", "Edge Congestion"),
    ScenarioOption("cloud_congestion", "Cloud Congestion"),
    ScenarioOption("high_rtt", "High RTT"),
    ScenarioOption("packet_loss", "Packet Loss"),
    ScenarioOption("all_congested", "All Congested"),
)

@Composable
private fun ScenarioDropdown(
    value: String,
    enabled: Boolean,
    modifier: Modifier = Modifier,
    onSelect: (String) -> Unit,
) {
    var expanded by remember { mutableStateOf(false) }
    val option = scenarioOptions.firstOrNull { it.id == value } ?: scenarioOptions.first()
    Box(modifier) {
        Surface(
            modifier = Modifier.fillMaxSize().clickable(enabled = enabled) { expanded = true },
            shape = RoundedCornerShape(7.dp),
            color = Color.Transparent,
            border = androidx.compose.foundation.BorderStroke(1.dp, HudLine),
        ) {}
        Text(
            "SCENARIO",
            color = Neon,
            fontSize = 12.sp,
            fontWeight = FontWeight.Bold,
            modifier = Modifier.align(Alignment.TopStart)
                .offset(x = 8.dp, y = (-8).dp)
                .background(Color(0xFF0A100D))
                .padding(horizontal = 4.dp),
        )
        Row(
            Modifier.fillMaxWidth().align(Alignment.CenterStart).padding(horizontal = 10.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(option.label, color = HudText, fontSize = 12.sp, maxLines = 1)
            Text("⌄", color = Neon, fontSize = 17.sp)
        }
        DropdownMenu(
            expanded = expanded,
            onDismissRequest = { expanded = false },
            containerColor = HudBackground,
            tonalElevation = 0.dp,
            shape = RoundedCornerShape(7.dp),
        ) {
            scenarioOptions.forEach { item ->
                DropdownMenuItem(
                    text = { Text(item.label, color = HudText) },
                    onClick = { onSelect(item.id); expanded = false },
                )
            }
        }
    }
}

@Composable
private fun ActionButton(text: String, enabled: Boolean, onClick: () -> Unit) {
    Button(
        onClick = onClick,
        enabled = enabled,
        modifier = Modifier.fillMaxWidth().height(54.dp),
        shape = RoundedCornerShape(7.dp),
        colors = ButtonDefaults.buttonColors(containerColor = if (enabled) Neon else Color(0xFF3B4541), contentColor = Color.Black, disabledContainerColor = Color(0xFF333A37), disabledContentColor = Color(0xFF99A39E)),
    ) { Text(text, fontSize = 16.sp, fontWeight = FontWeight.Bold) }
}

@Composable
private fun ResultPanel(state: UiState, modifier: Modifier) {
    var detailsExpanded by remember { mutableStateOf(false) }
    val resultColor = when (state.resultSuccess) { true -> Green; false -> Red; null -> HudLine }
    HudPanel(modifier, resultColor) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
            Text(state.resultText ?: state.message, color = resultColor, fontSize = 20.sp, fontWeight = FontWeight.Bold)
            Text(if (detailsExpanded) "⌃" else "⌄", color = resultColor, fontSize = 16.sp, fontWeight = FontWeight.Bold, modifier = Modifier.clickable { detailsExpanded = !detailsExpanded })
        }
        if (state.resultSuccess == true && !state.identity.isNullOrBlank()) {
            Text("WELCOME! ${state.identity}", color = Green, fontSize = 14.sp, fontWeight = FontWeight.Bold)
        }
        Spacer(Modifier.height(6.dp))
        TelemetryRow("NODE", state.selectedNode)
        TelemetryRow("TOTAL", "${state.timing.totalMs} ms")
        if (detailsExpanded && state.resultText != null) {
            Spacer(Modifier.height(6.dp))
            TelemetryRow("DECISION", "${state.timing.decisionMs} ms")
            TelemetryRow("TRANSFER TO NODE", "${state.timing.transferMs} ms")
            TelemetryRow("NODE COMPUTATION", "${state.timing.computeMs} ms")
            TelemetryRow("RETURN FROM NODE", "${state.timing.returnMs} ms")
        }
    }
}

@Composable
private fun RegisterUserDialog(viewModel: FaceLoginViewModel) {
    var userId by remember { mutableStateOf("") }
    var invalid by remember { mutableStateOf(false) }
    AlertDialog(
        onDismissRequest = viewModel::cancelRegistration,
        title = { Text("USER ID") },
        text = {
            Column {
                Text("Five face frames are ready. Enter a user ID to finish registration.")
                Spacer(Modifier.height(8.dp))
                OutlinedTextField(
                    value = userId,
                    onValueChange = { userId = it.take(80); invalid = false },
                    singleLine = true,
                    isError = invalid,
                    supportingText = if (invalid) ({ Text("USER ID REQUIRED") }) else null,
                )
            }
        },
        confirmButton = {
            TextButton(onClick = { invalid = !viewModel.submitRegistration(userId) }) { Text("REGISTER") }
        },
        dismissButton = {
            TextButton(onClick = viewModel::cancelRegistration) { Text("CANCEL") }
        },
    )
}

@Composable
private fun ScenarioDrawer(state: UiState, viewModel: FaceLoginViewModel) {
    Column(
        Modifier.fillMaxHeight().width(500.dp).background(Color(0xFF0A100D)).padding(8.dp),
        verticalArrangement = Arrangement.spacedBy(2.dp),
    ) {
        Row(Modifier.fillMaxWidth().height(48.dp), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
            Spacer(Modifier.weight(1f))
            Text("×", color = HudText, fontSize = 28.sp, textAlign = TextAlign.Center, modifier = Modifier.size(48.dp).clickable { viewModel.toggleScenario() })
        }
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(5.dp)) {
            ScenarioDropdown(state.scenarioName, true, Modifier.weight(1f).height(52.dp)) { preset -> viewModel.applyScenarioPreset(preset) }
            HudUrlField(
                value = state.edgeUrl,
                label = "EDGE URL",
                onValueChange = { viewModel.setManualNodeUrl("edge", it) },
                modifier = Modifier.weight(1f).height(52.dp),
            )
            HudUrlField(
                value = state.cloudUrl,
                label = "CLOUD URL",
                onValueChange = { viewModel.setManualNodeUrl("cloud", it) },
                modifier = Modifier.weight(1f).height(52.dp),
            )
        }
        Column(
            Modifier.fillMaxWidth().weight(1f).verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            listOf("local", "edge", "cloud").forEach { node ->
                ScenarioNodeEditor(node, state.scenarios[node]!!, viewModel, Modifier.fillMaxWidth())
            }
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Button(
                    onClick = viewModel::saveScenario,
                    enabled = !state.scenarioSaved,
                    modifier = Modifier.weight(1f).height(32.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = Neon,
                        contentColor = Color.Black,
                        disabledContainerColor = Color(0xFF173C2B),
                        disabledContentColor = NeonSoft,
                    ),
                ) {
                    Text(if (state.scenarioSaved) "SAVED" else "SAVE", fontSize = 11.sp)
                }
                Button(
                    onClick = viewModel::openDatabase,
                    modifier = Modifier.weight(1f).height(32.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = Color(0xFF173C2B),
                        contentColor = Neon,
                    ),
                ) {
                    Text("DATABASE", fontSize = 11.sp)
                }
            }
        }
    }
}

@Composable
private fun DatabaseManagerDialog(state: UiState, viewModel: FaceLoginViewModel) {
    AlertDialog(
        onDismissRequest = viewModel::closeDatabase,
        title = { Text("REGISTERED FACES") },
        text = {
            Column(Modifier.width(390.dp)) {
                if (state.databaseLoading) {
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.Center) {
                        CircularProgressIndicator(color = Neon, modifier = Modifier.size(28.dp), strokeWidth = 3.dp)
                    }
                } else if (state.databaseUsers.isEmpty()) {
                    Text("NO REGISTERED USERS", color = Color.Black)
                } else {
                    LazyColumn(Modifier.heightIn(max = 360.dp)) {
                        items(state.databaseUsers, key = { it.userId }) { user ->
                            Row(
                                Modifier.fillMaxWidth().padding(vertical = 4.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Column(Modifier.weight(1f)) {
                                    Text(user.userId, color = Color.Black, fontWeight = FontWeight.Bold)
                                    Text(
                                        "L:${user.localCount}  E:${user.edgeCount}  C:${user.cloudCount}",
                                        color = Color.Black,
                                        fontSize = 11.sp,
                                    )
                                }
                                TextButton(
                                    onClick = { viewModel.requestDatabaseDelete(user.userId) },
                                    enabled = state.databaseDeletingUser == null,
                                ) {
                                    Text(
                                        if (state.databaseDeletingUser == user.userId) "..." else "DELETE",
                                        color = Red,
                                        fontWeight = FontWeight.Bold,
                                    )
                                }
                            }
                        }
                    }
                }
                state.databaseError?.let { error ->
                    Spacer(Modifier.height(8.dp))
                    Text(error, color = Red, fontSize = 12.sp, fontWeight = FontWeight.Bold)
                }
            }
        },
        confirmButton = { TextButton(onClick = viewModel::closeDatabase) { Text("CLOSE") } },
    )
}

@Composable
private fun ConfirmDatabaseDeleteDialog(userId: String, viewModel: FaceLoginViewModel) {
    AlertDialog(
        onDismissRequest = viewModel::cancelDatabaseDelete,
        title = { Text("DELETE USER?") },
        text = { Text("Delete $userId from Local, Edge, and Cloud?") },
        confirmButton = {
            TextButton(onClick = { viewModel.deleteDatabaseUser(userId) }) {
                Text("DELETE", color = Red, fontWeight = FontWeight.Bold)
            }
        },
        dismissButton = { TextButton(onClick = viewModel::cancelDatabaseDelete) { Text("CANCEL") } },
    )
}

@Composable
private fun HudUrlField(
    value: String,
    label: String,
    onValueChange: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    Box(modifier) {
        Surface(
            modifier = Modifier.fillMaxSize(),
            shape = RoundedCornerShape(7.dp),
            color = Color.Transparent,
            border = androidx.compose.foundation.BorderStroke(1.dp, HudLine),
        ) {}
        Text(
            label,
            color = Neon,
            fontSize = 12.sp,
            fontWeight = FontWeight.Bold,
            modifier = Modifier.align(Alignment.TopStart)
                .offset(x = 8.dp, y = (-8).dp)
                .background(Color(0xFF0A100D))
                .padding(horizontal = 4.dp),
        )
        BasicTextField(
            value = value,
            onValueChange = onValueChange,
            singleLine = true,
            textStyle = androidx.compose.ui.text.TextStyle(fontSize = 12.sp, color = HudText),
            cursorBrush = SolidColor(Neon),
            modifier = Modifier.fillMaxWidth().align(Alignment.CenterStart).padding(horizontal = 10.dp).height(20.dp),
        )
    }
}

@Composable
private fun ScenarioNodeEditor(node: String, value: ScenarioNode, viewModel: FaceLoginViewModel, modifier: Modifier = Modifier) {
    HudPanel(modifier.fillMaxWidth(), borderColor = Neon, contentPadding = 3.dp) {
        Text(
            node.uppercase(),
            color = Color.Black,
            fontWeight = FontWeight.Bold,
            fontSize = 14.sp,
            modifier = Modifier.fillMaxWidth()
                .background(Neon, RoundedCornerShape(4.dp))
                .padding(horizontal = 8.dp, vertical = 1.dp),
        )
        ScenarioSliderCompact("CPU", value.cpuPercent, 0f..99f) { set -> viewModel.setScenarioValue(node) { value.copy(cpuPercent = set) } }
        ScenarioMetricEditor("BW", "bandwidth", value.bandwidthMbps, value.bandwidthAuto, 0f..200f, node, viewModel) { value.copy(bandwidthMbps = it) }
        ScenarioMetricEditor("RTT", "rtt", value.rttMs, value.rttAuto, 0f..500f, node, viewModel) { value.copy(rttMs = it) }
        ScenarioMetricEditor("LOSS", "loss", value.packetLossPercent, value.lossAuto, 0f..10f, node, viewModel) { value.copy(packetLossPercent = it) }
    }
}

@Composable
private fun ScenarioSliderCompact(label: String, value: Float, range: ClosedFloatingPointRange<Float>, onChange: (Float) -> Unit) {
    Row(Modifier.fillMaxWidth().height(22.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(label, color = HudText, fontSize = 10.sp, modifier = Modifier.width(34.dp))
        Spacer(Modifier.width(5.dp))
        Slider(
            value = value.coerceIn(range.start, range.endInclusive),
            onValueChange = onChange,
            valueRange = range,
            modifier = Modifier.weight(1f).height(21.dp),
        )
        Text("${value.toInt()}%", color = HudText, fontSize = 10.sp, modifier = Modifier.width(29.dp), textAlign = TextAlign.End)
    }
}

@Composable
private fun ScenarioMetricEditor(
    label: String,
    field: String,
    value: Float,
    auto: Boolean,
    range: ClosedFloatingPointRange<Float>,
    node: String,
    viewModel: FaceLoginViewModel,
    update: ScenarioNode.(Float) -> ScenarioNode,
) {
    Row(Modifier.fillMaxWidth().height(24.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(label, color = if (auto) Color(0xFF6F7772) else HudText, fontSize = 10.sp, modifier = Modifier.width(46.dp))
        Spacer(Modifier.width(5.dp))
        ModeMenu(auto) { selectedAuto ->
            viewModel.setScenarioValue(node) {
                when (field) {
                    "bandwidth" -> it.copy(bandwidthAuto = selectedAuto)
                    "rtt" -> it.copy(rttAuto = selectedAuto)
                    else -> it.copy(lossAuto = selectedAuto)
                }
            }
        }
        Spacer(Modifier.width(6.dp))
        Slider(
            value = value.coerceIn(range.start, range.endInclusive),
            onValueChange = { newValue -> viewModel.setScenarioValue(node) { current -> update(current, newValue) } },
            valueRange = range,
            enabled = !auto,
            modifier = Modifier.weight(1f).height(21.dp),
        )
        NumericField(value, !auto, range, onValueChange = { viewModel.setScenarioNumber(node, field, it) })
    }
}

@Composable
private fun ModeMenu(auto: Boolean, onChange: (Boolean) -> Unit) {
    var expanded by remember { mutableStateOf(false) }
    Box {
        Surface(
            modifier = Modifier.width(54.dp).height(22.dp).clickable { expanded = true },
            shape = RoundedCornerShape(5.dp),
            color = Color.Transparent,
            border = androidx.compose.foundation.BorderStroke(1.dp, HudLine),
        ) { Text(if (auto) "AUTO" else "MANUAL", color = if (auto) NeonSoft else Neon, fontSize = 9.sp, modifier = Modifier.padding(horizontal = 4.dp, vertical = 3.dp)) }
        DropdownMenu(
            expanded = expanded,
            onDismissRequest = { expanded = false },
            containerColor = HudBackground,
            tonalElevation = 0.dp,
            shape = RoundedCornerShape(7.dp),
        ) {
            DropdownMenuItem(text = { Text("AUTO", color = HudText) }, onClick = { onChange(true); expanded = false })
            DropdownMenuItem(text = { Text("MANUAL", color = HudText) }, onClick = { onChange(false); expanded = false })
        }
    }
}

@Composable
private fun NumericField(value: Float, enabled: Boolean, range: ClosedFloatingPointRange<Float>, onValueChange: (Float) -> Unit) {
    var draft by remember(value) { mutableStateOf("%.1f".format(Locale.US, value)) }
    CompositionLocalProvider(
        LocalTextSelectionColors provides TextSelectionColors(
            handleColor = Neon,
            backgroundColor = Neon.copy(alpha = .35f),
        ),
    ) {
        BasicTextField(
            value = draft,
            onValueChange = { candidate ->
                if (candidate.matches(Regex("^\\d{0,3}(\\.\\d{0,1})?$"))) {
                    draft = candidate
                    candidate.toFloatOrNull()?.let { onValueChange(it.coerceIn(range.start, range.endInclusive)) }
                }
            },
            enabled = enabled,
            singleLine = true,
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
            modifier = Modifier.width(44.dp).height(22.dp)
                .border(1.dp, if (enabled) HudLine else Color(0xFF26312C), RoundedCornerShape(4.dp))
                .padding(horizontal = 3.dp, vertical = 2.dp),
            textStyle = androidx.compose.ui.text.TextStyle(fontSize = 10.sp, color = HudText),
            cursorBrush = SolidColor(Neon),
        )
    }
}

@Composable
private fun ToggleLine(label: String, value: Boolean, onChange: (Boolean) -> Unit) {
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
        Text(label, color = HudText, fontSize = 11.sp)
        Switch(checked = value, onCheckedChange = onChange)
    }
}

@Composable
private fun BusyOverlay(state: UiState) {
    Box(
        Modifier.fillMaxSize().background(Color.Black.copy(alpha = .58f)).pointerInput(Unit) { detectTapGestures { } },
        contentAlignment = Alignment.Center,
    ) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            CircularProgressIndicator(color = Neon, modifier = Modifier.size(64.dp), strokeWidth = 5.dp)
            Spacer(Modifier.height(14.dp))
            Text(
                if (state.message == "REGISTERING") "REGISTERING..." else "LOGGING IN...",
                color = Neon,
                fontSize = 18.sp,
                fontWeight = FontWeight.Bold,
            )
            Text("SCREEN LOCKED", color = NeonSoft, fontSize = 11.sp)
        }
    }
}

@Composable
private fun HudPanel(
    modifier: Modifier,
    borderColor: Color = HudLine,
    contentPadding: Dp = 15.dp,
    content: @Composable ColumnScope.() -> Unit,
) {
    Column(modifier.border(1.dp, borderColor, RoundedCornerShape(7.dp)).background(HudBackground, RoundedCornerShape(7.dp)).padding(contentPadding), content = content)
}

@Composable
private fun HudLabel(text: String) { Text(text, color = Neon, fontSize = 12.sp, fontWeight = FontWeight.Bold, letterSpacing = 1.sp) }

@Composable
private fun TelemetryRow(label: String, value: String) {
    Row(Modifier.fillMaxWidth().padding(vertical = 2.dp), horizontalArrangement = Arrangement.SpaceBetween) {
        Text(label, color = NeonSoft, fontSize = 11.sp)
        Text(value, color = HudText, fontSize = 11.sp, fontWeight = FontWeight.Bold, textAlign = TextAlign.End)
    }
}
