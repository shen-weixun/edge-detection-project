package com.edgecloud.facelogin

import android.app.Application
import android.util.Base64
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

class FaceLoginViewModel(application: Application) : AndroidViewModel(application) {
    companion object {
        const val MIN_CONFIDENCE = 70
        fun confidencePasses(value: Int): Boolean = value > MIN_CONFIDENCE
        const val LOGIN_TIMEOUT_MS = 120_000L
        val RETRYABLE_LOGIN_REASONS = setOf(
            "NO_TEMPLATE",
            "LOW_MATCH_SCORE",
            "NODE_UNAVAILABLE",
            "NETWORK_ERROR",
            "MODEL_UNAVAILABLE",
            "QUEUE_FULL",
        )
    }

    private data class LoginAttempt(
        val action: String,
        val success: Boolean,
        val reason: String,
        val identity: String?,
        val score: Float?,
        val timing: TimingBreakdown,
    )

    private val client = NodeClient()
    private val policy = PolicyEngine(application)
    private val localFace = LocalFaceEngine(application)
    private val _state = MutableStateFlow(UiState())
    val state: StateFlow<UiState> = _state.asStateFlow()
    private val registrationFrames = mutableListOf<String>()
    private val registrationBoxes = mutableListOf<FaceBox?>()

    init {
        viewModelScope.launch { pollNodes() }
    }

    fun updateQuality(value: FaceQuality) {
        _state.update { it.copy(quality = value, message = if (!confidencePasses(value.confidence)) "LOW_CONFIDENCE" else "READY") }
    }

    fun captureFailed(operation: String) {
        _state.update {
            it.copy(
                busy = false,
                resultText = "$operation FAILED: CAMERA_ERROR",
                resultSuccess = false,
                message = "FAILED",
            )
        }
    }

    fun setStrategy(value: Strategy) = _state.update { it.copy(strategy = value) }

    fun updateNodeUrl(node: String, url: String) = client.updateUrl(node, url)

    fun setManualNodeUrl(node: String, url: String) {
        client.updateUrl(node, url)
        _state.update { if (node == "edge") it.copy(edgeUrl = url) else it.copy(cloudUrl = url) }
    }

    fun toggleScenario() = _state.update { it.copy(scenarioOpen = !it.scenarioOpen) }

    fun setScenarioName(name: String) = _state.update { it.copy(scenarioName = name, scenarioSaved = false) }

    fun setScenarioValue(node: String, update: (ScenarioNode) -> ScenarioNode) {
        _state.update { current ->
            val updated = current.scenarios.toMutableMap()
            updated[node] = update(updated[node] ?: ScenarioNode(20f, 0f, 0f, 0f))
            current.copy(scenarios = updated, scenarioSaved = false)
        }
    }

    fun setScenarioNumber(node: String, field: String, raw: Float) {
        val value = when (field) {
            "cpu" -> raw.coerceIn(0f, 99f)
            "bandwidth" -> raw.coerceIn(0f, 200f)
            "rtt" -> raw.coerceIn(0f, 500f)
            "loss" -> raw.coerceIn(0f, 10f)
            else -> return
        }
        setScenarioValue(node) { current ->
            when (field) {
                "cpu" -> current.copy(cpuPercent = value)
                "bandwidth" -> current.copy(bandwidthMbps = value)
                "rtt" -> current.copy(rttMs = value)
                "loss" -> current.copy(packetLossPercent = value)
                else -> current
            }
        }
    }

    fun applyScenarioPreset(preset: String) {
        val normal = mapOf(
            "local" to ScenarioNode(20f, 0f, 0f, 0f),
            "edge" to ScenarioNode(20f, 30f, 5f, 0f),
            "cloud" to ScenarioNode(20f, 20f, 30f, .1f),
        )
        val values = when (preset) {
            "edge_congestion" -> normal + ("edge" to ScenarioNode(78f, 6f, 55f, 1.5f, false, false, false))
            "cloud_congestion" -> normal + ("cloud" to ScenarioNode(82f, 4f, 120f, 2f, false, false, false))
            "high_rtt" -> normal + mapOf(
                "edge" to ScenarioNode(25f, 30f, 120f, 0f, false, false, false),
                "cloud" to ScenarioNode(25f, 20f, 260f, .1f, false, false, false),
            )
            "packet_loss" -> normal + mapOf(
                "edge" to ScenarioNode(30f, 30f, 20f, 4f, false, false, false),
                "cloud" to ScenarioNode(30f, 20f, 60f, 6f, false, false, false),
            )
            "all_congested" -> mapOf(
                "local" to ScenarioNode(75f, 0f, 0f, 0f, false, true, true),
                "edge" to ScenarioNode(80f, 5f, 100f, 3f, false, false, false),
                "cloud" to ScenarioNode(85f, 3f, 220f, 5f, false, false, false),
            )
            else -> normal
        }
        _state.update { it.copy(scenarios = values, scenarioName = preset, scenarioSaved = false) }
    }

    fun saveScenario() {
        val snapshot = _state.value
        viewModelScope.launch {
            val results = listOf("edge", "cloud").map { node ->
                async { runCatching { client.updateResources(node, snapshot.scenarios[node]!!, snapshot.scenarioName) }.getOrDefault(false) }
            }.awaitAll()
            _state.update {
                it.copy(
                    local = it.local.copy(
                        configuredCpuPercent = snapshot.scenarios["local"]?.cpuPercent,
                        cpuMode = "manual",
                    ),
                    scenarioSaved = results.all { value -> value },
                )
            }
        }
    }

    fun openDatabase() {
        _state.update { it.copy(databaseOpen = true, databaseLoading = true, databaseError = null) }
        refreshDatabase()
    }

    fun closeDatabase() = _state.update { it.copy(databaseOpen = false, databaseConfirmUser = null, databaseError = null) }

    fun requestDatabaseDelete(userId: String) = _state.update { it.copy(databaseConfirmUser = userId) }

    fun cancelDatabaseDelete() = _state.update { it.copy(databaseConfirmUser = null) }

    private fun refreshDatabase(preserveError: Boolean = false) {
        viewModelScope.launch {
            try {
                val local = withContext(Dispatchers.IO) { localFace.listUsers() }.associateBy { it.userId }
                val remote = coroutineScope {
                    listOf("edge", "cloud").map { node ->
                        async(Dispatchers.IO) { node to client.listTemplates(node) }
                    }.awaitAll().toMap()
                }
                val users = (local.keys + remote.values.flatten().map { it.userId }).distinct()
                    .sortedWith(String.CASE_INSENSITIVE_ORDER)
                    .map { userId ->
                        DatabaseUser(
                            userId = userId,
                            localCount = local[userId]?.templateCount ?: 0,
                            edgeCount = remote["edge"].orEmpty().firstOrNull { it.userId == userId }?.templateCount ?: 0,
                            cloudCount = remote["cloud"].orEmpty().firstOrNull { it.userId == userId }?.templateCount ?: 0,
                        )
                    }
                _state.update {
                    it.copy(
                        databaseLoading = false,
                        databaseUsers = users,
                        databaseError = if (preserveError) it.databaseError else null,
                    )
                }
            } catch (error: Exception) {
                _state.update { it.copy(databaseLoading = false, databaseError = error.message ?: "DATABASE_UNAVAILABLE") }
            }
        }
    }

    fun deleteDatabaseUser(userId: String) {
        if (_state.value.databaseDeletingUser != null) return
        _state.update { it.copy(databaseConfirmUser = null, databaseDeletingUser = userId, databaseError = null) }
        viewModelScope.launch {
            try {
                val results = coroutineScope {
                    listOf(
                        async(Dispatchers.IO) { "LOCAL" to localFace.deleteUser(userId) },
                        async(Dispatchers.IO) { "EDGE" to client.deleteTemplateUser("edge", userId) },
                        async(Dispatchers.IO) { "CLOUD" to client.deleteTemplateUser("cloud", userId) },
                    ).awaitAll()
                }
                val failed = results.filterNot { it.second }.map { it.first }
                if (failed.isNotEmpty()) {
                    _state.update { it.copy(databaseError = "DELETE FAILED: ${failed.joinToString(", ")}") }
                } else {
                    _state.update { it.copy(databaseError = null) }
                }
            } catch (error: Exception) {
                _state.update { it.copy(databaseError = "DELETE FAILED: ${error.message ?: "NODE_UNAVAILABLE"}") }
            } finally {
                _state.update { it.copy(databaseDeletingUser = null) }
                refreshDatabase(preserveError = true)
            }
        }
    }

    fun login(jpeg: ByteArray) {
        if (_state.value.busy || !confidencePasses(_state.value.quality.confidence)) return
        val encoded = Base64.encodeToString(jpeg, Base64.NO_WRAP)
        viewModelScope.launch {
            val started = System.nanoTime()
            _state.update { it.copy(busy = true, resultText = null, resultSuccess = null, message = "PROCESSING") }
            try {
                val nodes = nodeMap(_state.value)
                val decisionStart = System.nanoTime()
                val (action, _) = withContext(Dispatchers.Default) { policy.choose(_state.value.strategy, nodes) }
                val decisionMs = ((System.nanoTime() - decisionStart) / 1_000_000L).coerceAtLeast(1L)
                val adaptive = _state.value.strategy in setOf(
                    Strategy.RULE_BASED,
                    Strategy.STATE_BASED,
                    Strategy.SMART_EDGE_OFFLOAD,
                    Strategy.DQN,
                    Strategy.DDQN,
                )
                val actions = if (adaptive) {
                    listOf(action) + listOf("local", "edge", "cloud").filter { it != action }
                } else {
                    listOf(action)
                }
                val attempts = withTimeout(LOGIN_TIMEOUT_MS) {
                    val values = mutableListOf<LoginAttempt>()
                    for (candidate in actions) {
                        val attempt = attemptLogin(candidate, jpeg, encoded)
                        values += attempt
                        if (attempt.success) break
                        if (!adaptive || attempt.reason !in RETRYABLE_LOGIN_REASONS) break
                    }
                    values
                }
                val selected = attempts.firstOrNull { it.success }
                    ?: attempts.maxByOrNull { it.score ?: -1f }
                    ?: error("NO_LOGIN_ATTEMPT")
                val totalMs = (System.nanoTime() - started) / 1_000_000L
                val timing = selected.timing.copy(decisionMs = decisionMs, totalMs = totalMs)
                _state.update {
                    it.copy(
                        busy = false,
                        resultText = if (selected.success) "LOGIN SUCCESS" else "LOGIN FAILED: ${selected.reason}",
                        resultSuccess = selected.success,
                        identity = selected.identity,
                        selectedNode = selected.action.uppercase(),
                        timing = timing,
                        message = if (selected.success) "AUTHENTICATED" else "FAILED",
                    )
                }
            } catch (_: TimeoutCancellationException) {
                failLogin("TIMEOUT", started)
            } catch (error: Exception) {
                failLogin(error.message?.uppercase()?.takeIf { it.matches(Regex("[A-Z0-9_]+")) } ?: "NETWORK_ERROR", started)
            }
        }
    }

    fun register(jpeg: ByteArray) {
        if (_state.value.busy || !confidencePasses(_state.value.quality.confidence)) return
        if (registrationFrames.isEmpty() && _state.value.registerStep == 0) {
            _state.update {
                it.copy(
                    registerStep = 1,
                    registerPose = null,
                    message = "CAPTURE 1/5",
                )
            }
            return
        }
        val encoded = Base64.encodeToString(jpeg, Base64.NO_WRAP)
        registrationFrames += encoded
        registrationBoxes += _state.value.quality.faceBox
        if (registrationFrames.size < 5) {
            _state.update {
                it.copy(
                    registerStep = registrationFrames.size + 1,
                    registerPose = null,
                    message = "CAPTURE ${registrationFrames.size + 1}/5",
                )
            }
            return
        }
        _state.update { it.copy(registerStep = 5, registerPose = null, registerDialogOpen = true, message = "USER_ID_REQUIRED") }
    }

    fun cancelRegistration() {
        registrationFrames.clear()
        registrationBoxes.clear()
        _state.update {
            it.copy(
                registerStep = 0,
                registerPose = null,
                registerDialogOpen = false,
                resultText = "REGISTER CANCELLED: USER_ID_REQUIRED",
                resultSuccess = false,
                message = "CANCELLED",
            )
        }
    }

    fun submitRegistration(rawUserId: String): Boolean {
        val userId = rawUserId.trim()
        if (userId.isEmpty() || registrationFrames.size != 5 || _state.value.busy) return false
        val frames = registrationFrames.map { Base64.decode(it, Base64.DEFAULT) }
        val boxes = registrationBoxes.toList()
        registrationFrames.clear()
        registrationBoxes.clear()
        _state.update { it.copy(registerDialogOpen = false, busy = true, resultText = null, resultSuccess = null, identity = null, message = "REGISTERING") }
        viewModelScope.launch {
            val started = System.nanoTime()
            try {
                withTimeout(LOGIN_TIMEOUT_MS) {
                    val localResult = localFace.register(userId, frames.zip(boxes))
                    if (!localResult.success) error(localResult.reason)
                    val remote = listOf("edge", "cloud").map { node ->
                        async { node to client.register(node, userId, registrationFramesForRequest(frames)) }
                    }.awaitAll()
                    remote.firstOrNull { !it.second.success }?.let { (_, result) -> error(result.reason) }
                }
                _state.update { it.copy(busy = false, registerStep = 0, registerPose = null, resultText = "REGISTER SUCCESS", resultSuccess = true, timing = TimingBreakdown(totalMs = (System.nanoTime() - started) / 1_000_000L), message = "REGISTERED") }
            } catch (_: TimeoutCancellationException) {
                _state.update {
                    it.copy(
                        busy = false,
                        registerStep = 0,
                        registerPose = null,
                        resultText = "REGISTER FAILED: TIMEOUT",
                        resultSuccess = false,
                        message = "FAILED",
                    )
                }
            } catch (error: Exception) {
                _state.update {
                    it.copy(
                        busy = false,
                        registerStep = 0,
                        registerPose = null,
                        resultText = "REGISTER FAILED: ${error.message?.uppercase() ?: "NODE_UNAVAILABLE"}",
                        resultSuccess = false,
                        message = "FAILED",
                    )
                }
            }
        }
        return true
    }

    private fun registrationFramesForRequest(frames: List<ByteArray>): List<String> = frames.map { Base64.encodeToString(it, Base64.NO_WRAP) }

    private suspend fun attemptLogin(action: String, jpeg: ByteArray, encoded: String): LoginAttempt {
        return try {
            if (action == "local") {
                val result = localFace.login(jpeg, _state.value.quality.faceBox)
                LoginAttempt(
                    action = action,
                    success = result.success,
                    reason = result.reason,
                    identity = result.identity,
                    score = result.score,
                    timing = TimingBreakdown(computeMs = result.computeMs),
                )
            } else {
                val result = client.login(action, encoded)
                LoginAttempt(action, result.success, result.reason, result.identity, result.score, result.timing)
            }
        } catch (error: Exception) {
            val reason = error.message?.uppercase()?.takeIf { it.matches(Regex("[A-Z0-9_]+")) } ?: "NODE_UNAVAILABLE"
            LoginAttempt(action, false, reason, null, null, TimingBreakdown())
        }
    }

    private fun failLogin(reason: String, started: Long) {
        _state.update {
            it.copy(
                busy = false,
                resultText = "LOGIN FAILED: $reason",
                resultSuccess = false,
                timing = TimingBreakdown(totalMs = (System.nanoTime() - started) / 1_000_000L),
                message = "FAILED",
            )
        }
    }

    private fun nodeMap(value: UiState): Map<String, NodeState> = mapOf(
        "local" to value.local,
        "edge" to value.edge,
        "cloud" to value.cloud,
    )

    private suspend fun pollNodes() = coroutineScope {
        while (isActive) {
            val results = listOf("edge", "cloud").map { node ->
                async(Dispatchers.IO) { node to runCatching { client.state(node) }.getOrElse { NodeState(node.uppercase(), false) } }
            }.awaitAll().toMap()
            val localCpu = withContext(Dispatchers.IO) { localFace.cpuUsagePercent() }
            _state.update {
                it.copy(
                    local = it.local.copy(cpuPercent = localCpu),
                    edge = results["edge"] ?: it.edge,
                    cloud = results["cloud"] ?: it.cloud,
                )
            }
            delay(1_000L)
        }
    }
}
