package com.edgecloud.facelogin

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.util.concurrent.TimeUnit
import java.net.URLEncoder

data class RemoteLoginResult(
    val success: Boolean,
    val reason: String,
    val identity: String?,
    val score: Float?,
    val timing: TimingBreakdown,
)

data class RemoteRegisterResult(
    val success: Boolean,
    val reason: String,
    val duplicateUserId: String? = null,
)

data class RemoteTemplateUser(val userId: String, val templateCount: Int)

class NodeClient(
    edgeUrl: String = "http://10.0.2.2:8001",
    cloudUrl: String = "http://10.0.2.2:8002",
) {
    @Volatile private var edgeBaseUrl = edgeUrl
    @Volatile private var cloudBaseUrl = cloudUrl
    private val http = OkHttpClient.Builder()
        .connectTimeout(5, TimeUnit.SECONDS)
        .readTimeout(120, TimeUnit.SECONDS)
        .writeTimeout(120, TimeUnit.SECONDS)
        .build()

    fun urlFor(node: String): String = when (node.lowercase()) {
        "edge" -> edgeBaseUrl
        "cloud" -> cloudBaseUrl
        else -> ""
    }

    fun updateUrl(node: String, url: String) {
        when (node.lowercase()) {
            "edge" -> edgeBaseUrl = url.trimEnd('/')
            "cloud" -> cloudBaseUrl = url.trimEnd('/')
        }
    }

    suspend fun state(node: String): NodeState = withContext(Dispatchers.IO) {
        val role = node.lowercase()
        val request = Request.Builder().url("${urlFor(role)}/state").get().build()
        http.newCall(request).execute().use { response ->
            if (!response.isSuccessful) error("NODE_UNAVAILABLE")
            val json = JSONObject(response.body?.string().orEmpty())
            NodeState(
                role = role.uppercase(),
                online = json.optBoolean("online", true),
                cpuPercent = json.optDouble("cpu_usage_percent", 0.0).toFloat(),
                bandwidthMbps = json.optDouble("upload_mbps", 0.0).toFloat(),
                rttMs = json.optDouble("rtt_ms", 0.0).toFloat(),
                packetLossPercent = json.optDouble("packet_loss_percent", 0.0).toFloat(),
                queueLength = json.optInt("waiting_tasks", 0),
                estimatedWaitMs = json.optDouble("estimated_waiting_ms", 0.0).toFloat(),
                capacityGcycles = json.optDouble("target_capacity_gcycles_per_s", 0.0).toFloat(),
                modelPack = json.optString("model_pack", ""),
                configuredCpuPercent = if (json.has("configured_cpu_percent")) {
                    json.optDouble("configured_cpu_percent", 0.0).toFloat()
                } else {
                    null
                },
                cpuMode = json.optString("cpu_mode", "auto"),
            )
        }
    }

    suspend fun login(node: String, imageBase64: String): RemoteLoginResult = withContext(Dispatchers.IO) {
        val body = JSONObject().put("image_base64", imageBase64).put("threshold", 0.35).toString()
        val request = Request.Builder()
            .url("${urlFor(node)}/login")
            .post(body.toRequestBody("application/json".toMediaType()))
            .build()
        val started = System.nanoTime()
        http.newCall(request).execute().use { response ->
            if (!response.isSuccessful) {
                val detail = response.body?.string().orEmpty()
                error(if (detail.contains("QUEUE_FULL")) "QUEUE_FULL" else "NODE_UNAVAILABLE")
            }
            val json = JSONObject(response.body?.string().orEmpty())
            val timing = json.optJSONObject("timing")
            val upload = timing?.optDouble("upload_ms", 0.0)?.toLong() ?: 0L
            val returnMs = timing?.optDouble("return_ms", 0.0)?.toLong() ?: 0L
            val compute = timing?.optDouble("node_compute_ms", 0.0)?.toLong() ?: 0L
            val queue = timing?.optDouble("queue_ms", 0.0)?.toLong() ?: 0L
            val measured = (System.nanoTime() - started) / 1_000_000L
            RemoteLoginResult(
                success = json.optBoolean("success", false),
                reason = json.optString("reason", "UNKNOWN"),
                identity = if (json.isNull("identity")) null else json.optString("identity", ""),
                score = if (json.isNull("match_score")) null else json.optDouble("match_score", 0.0).toFloat(),
                timing = TimingBreakdown(
                    transferMs = upload,
                    computeMs = compute,
                    returnMs = returnMs,
                    totalMs = maxOf(measured, timing?.optDouble("node_total_ms", 0.0)?.toLong() ?: 0L),
                    decisionMs = 0L,
                ),
            )
        }
    }

    suspend fun register(node: String, userId: String, frames: List<String>): RemoteRegisterResult = withContext(Dispatchers.IO) {
        val images = org.json.JSONArray()
        frames.forEach(images::put)
        val body = JSONObject().put("user_id", userId).put("images_base64", images).toString()
        val request = Request.Builder()
            .url("${urlFor(node)}/register")
            .post(body.toRequestBody("application/json".toMediaType()))
            .build()
        http.newCall(request).execute().use { response ->
            val json = runCatching { JSONObject(response.body?.string().orEmpty()) }.getOrNull()
                ?: return@withContext RemoteRegisterResult(false, if (response.isSuccessful) "INVALID_RESPONSE" else "NODE_UNAVAILABLE")
            if (!response.isSuccessful) {
                return@withContext RemoteRegisterResult(false, json.optString("reason", "NODE_UNAVAILABLE"))
            }
            val roleAcknowledged = json.optString("role", "").equals(node, ignoreCase = true)
            val persistedTemplates = json.optInt("templates", 0) > 0
            RemoteRegisterResult(
                success = json.optBoolean("success", false) && roleAcknowledged && persistedTemplates,
                reason = json.optString("reason", if (json.optBoolean("success", false)) "REGISTERED" else "REGISTER_FAILED"),
                duplicateUserId = json.optString("duplicate_user_id", "").takeIf { it.isNotBlank() },
            )
        }
    }

    suspend fun listTemplates(node: String): List<RemoteTemplateUser> = withContext(Dispatchers.IO) {
        val request = Request.Builder().url("${urlFor(node)}/templates").get().build()
        http.newCall(request).execute().use { response ->
            if (!response.isSuccessful) error("NODE_UNAVAILABLE")
            val json = JSONObject(response.body?.string().orEmpty())
            val values = json.optJSONArray("templates") ?: org.json.JSONArray()
            buildList {
                for (index in 0 until values.length()) {
                    val item = values.optJSONObject(index) ?: continue
                    val userId = item.optString("user_id", "").trim()
                    if (userId.isNotEmpty()) add(RemoteTemplateUser(userId, item.optInt("template_count", 0)))
                }
            }
        }
    }

    suspend fun deleteTemplateUser(node: String, userId: String): Boolean = withContext(Dispatchers.IO) {
        val encoded = URLEncoder.encode(userId, Charsets.UTF_8.name())
        val request = Request.Builder().url("${urlFor(node)}/templates?user_id=$encoded").delete().build()
        http.newCall(request).execute().use { response ->
            if (!response.isSuccessful) return@withContext false
            JSONObject(response.body?.string().orEmpty()).optBoolean("success", false)
        }
    }

    suspend fun updateResources(node: String, scenario: ScenarioNode, name: String): Boolean = withContext(Dispatchers.IO) {
        val body = JSONObject()
            .put("scenario", name)
            .put("cpu_mode", "manual")
            .put("cpu_percent", scenario.cpuPercent)
            .put("bandwidth_mode", if (scenario.bandwidthAuto) "auto" else "manual")
            .put("bandwidth_mbps", scenario.bandwidthMbps)
            .put("rtt_mode", if (scenario.rttAuto) "auto" else "manual")
            .put("rtt_ms", scenario.rttMs)
            .put("packet_loss_mode", if (scenario.lossAuto) "auto" else "manual")
            .put("packet_loss_percent", scenario.packetLossPercent)
            .toString()
        val request = Request.Builder()
            .url("${urlFor(node)}/resources")
            .post(body.toRequestBody("application/json".toMediaType()))
            .build()
        http.newCall(request).execute().use { it.isSuccessful }
    }
}
