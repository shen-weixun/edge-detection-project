package com.edgecloud.facelogin

enum class Strategy(val label: String, val loginEnabled: Boolean = true) {
    LOCAL_ONLY("Local-only"),
    EDGE_ONLY("Edge-only"),
    CLOUD_ONLY("Cloud-only"),
    RULE_BASED("Rule-based"),
    STATE_BASED("State-based"),
    DQN("DQN"),
    DDQN("DDQN"),
    SMART_EDGE_OFFLOAD("Smart EdgeOffload"),
}

data class FaceBox(val left: Float, val top: Float, val right: Float, val bottom: Float)

data class FaceQuality(
    val detected: Boolean = false,
    val confidence: Int = 0,
    val brightness: Int = 0,
    val sharpness: Int = 0,
    val pose: Int = 0,
    val faceSize: Int = 0,
    val faceBox: FaceBox? = null,
    val analysisFps: Int = 0,
    val detectorRuns: Int = 0,
    val skippedFrames: Int = 0,
    val detectionMode: String = "IDLE",
)

data class NodeState(
    val role: String,
    val online: Boolean = false,
    val cpuPercent: Float = 0f,
    val bandwidthMbps: Float = 0f,
    val rttMs: Float = 0f,
    val packetLossPercent: Float = 0f,
    val queueLength: Int = 0,
    val estimatedWaitMs: Float = 0f,
    val capacityGcycles: Float = 0f,
    val modelPack: String = "",
    /** Real CPU reading used by the telemetry UI. */
    val configuredCpuPercent: Float? = null,
    /** `manual` means policies may use configuredCpuPercent for simulation. */
    val cpuMode: String = "auto",
)

data class TimingBreakdown(
    val decisionMs: Long = 0,
    val transferMs: Long = 0,
    val computeMs: Long = 0,
    val returnMs: Long = 0,
    val totalMs: Long = 0,
)

data class ScenarioNode(
    val cpuPercent: Float,
    val bandwidthMbps: Float,
    val rttMs: Float,
    val packetLossPercent: Float,
    val bandwidthAuto: Boolean = true,
    val rttAuto: Boolean = true,
    val lossAuto: Boolean = true,
)

data class DatabaseUser(
    val userId: String,
    val localCount: Int = 0,
    val edgeCount: Int = 0,
    val cloudCount: Int = 0,
)

data class UiState(
    val strategy: Strategy = Strategy.DDQN,
    val quality: FaceQuality = FaceQuality(),
    val local: NodeState = NodeState("LOCAL", true, 20f, 0f, 0f, 0f, 0, 0f, .32f, "buffalo_sc"),
    val edge: NodeState = NodeState("EDGE"),
    val cloud: NodeState = NodeState("CLOUD"),
    val busy: Boolean = false,
    val resultText: String? = null,
    val resultSuccess: Boolean? = null,
    val identity: String? = null,
    val selectedNode: String = "—",
    val timing: TimingBreakdown = TimingBreakdown(),
    val scenarioOpen: Boolean = false,
    val scenarioSaved: Boolean = true,
    val scenarioName: String = "none",
    // BlueStacks/Android Emulator maps the host computer to 10.0.2.2.
    // Physical phones can replace these in Scenario Control with the host LAN IP.
    val edgeUrl: String = "http://10.0.2.2:8001",
    val cloudUrl: String = "http://10.0.2.2:8002",
    val scenarios: Map<String, ScenarioNode> = mapOf(
        "local" to ScenarioNode(20f, 0f, 0f, 0f),
        "edge" to ScenarioNode(20f, 30f, 5f, 0f),
        "cloud" to ScenarioNode(20f, 20f, 30f, .1f),
    ),
    val registerStep: Int = 0,
    val registerPose: String? = null,
    val registerDialogOpen: Boolean = false,
    val databaseOpen: Boolean = false,
    val databaseLoading: Boolean = false,
    val databaseUsers: List<DatabaseUser> = emptyList(),
    val databaseError: String? = null,
    val databaseConfirmUser: String? = null,
    val databaseDeletingUser: String? = null,
    val message: String = "READY",
)
