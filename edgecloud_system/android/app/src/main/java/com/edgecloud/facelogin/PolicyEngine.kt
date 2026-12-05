package com.edgecloud.facelogin

import android.content.Context
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import kotlin.math.min

class PolicyEngine(context: Context) {
    private val dqn = OnnxPolicy(context, "dqn.onnx")
    private val ddqn = OnnxPolicy(context, "ddqn.onnx")

    fun choose(strategy: Strategy, nodes: Map<String, NodeState>): Pair<String, Long> {
        val start = System.nanoTime()
        val action = when (strategy) {
            Strategy.LOCAL_ONLY -> "local"
            Strategy.EDGE_ONLY -> "edge"
            Strategy.CLOUD_ONLY -> "cloud"
            Strategy.RULE_BASED -> rule(nodes)
            Strategy.STATE_BASED, Strategy.SMART_EDGE_OFFLOAD -> state(nodes)
            Strategy.DQN -> dqn.choose(ObservationVector.from(nodes)) ?: state(nodes)
            Strategy.DDQN -> ddqn.choose(ObservationVector.from(nodes)) ?: state(nodes)
        }
        return action to ((System.nanoTime() - start) / 1_000_000L).coerceAtLeast(1L)
    }

    private fun rule(nodes: Map<String, NodeState>): String {
        val local = nodes["local"]
        val edge = nodes["edge"]
        val cloud = nodes["cloud"]
        if (local != null && local.decisionCpuPercent() <= 70f && local.queueLength <= 1) return "local"
        if (edge != null && edge.online && edge.decisionCpuPercent() <= 80f && edge.bandwidthMbps >= 10f && edge.rttMs <= 100f) return "edge"
        if (cloud != null && cloud.online && cloud.decisionCpuPercent() <= 90f && cloud.bandwidthMbps >= 5f && cloud.rttMs <= 250f) return "cloud"
        return state(nodes)
    }

    private fun state(nodes: Map<String, NodeState>): String {
        return listOf("local", "edge", "cloud")
            .filter { it == "local" || nodes[it]?.online == true }
            .minByOrNull { node ->
                val item = nodes[node] ?: NodeState(node)
                item.estimatedWaitMs + item.rttMs + item.decisionCpuPercent() * 2f
            } ?: "local"
    }
}

private fun NodeState.decisionCpuPercent(): Float =
    if (cpuMode == "manual" && configuredCpuPercent != null) configuredCpuPercent else cpuPercent

private object ObservationVector {
    fun from(nodes: Map<String, NodeState>): FloatArray {
        val local = nodes["local"] ?: NodeState("local")
        val edge = nodes["edge"] ?: NodeState("edge")
        val cloud = nodes["cloud"] ?: NodeState("cloud")
        val values = ArrayList<Float>(65)
        values += listOf(.12f, .002f, 1.0f, .425f, .333f)
        values += listOf(.32f, 1.0f, 1.0f, 1.0f, 1.6f, 1.0f)
        listOf(local, edge, cloud).forEach { node ->
            values += node.decisionCpuPercent() / 100f
            values += 0f
            values += node.queueLength / 10f
            values += 0f
            values += node.estimatedWaitMs / 1000f
            values += 0f
            values += node.bandwidthMbps / 100f
            values += 0f
            values += node.rttMs / 500f
            values += 0f
            values += (node.capacityGcycles * 1_000_000_000f) / 20_000_000_000f
            values += 0f
            values += 0f
            values += 0f
            values += 0f
            values += 0f
            values += node.packetLossPercent / 100f
            values += 0f
        }
        return values.take(65).toFloatArray()
    }
}

private class OnnxPolicy(private val context: Context, private val assetName: String) {
    private val environment = OrtEnvironment.getEnvironment()
    private var session: OrtSession? = null
    private var unavailable = false

    fun choose(vector: FloatArray): String? {
        if (unavailable) return null
        return try {
            if (session == null) {
                val bytes = context.assets.open(assetName).use { it.readBytes() }
                session = environment.createSession(bytes, OrtSession.SessionOptions())
            }
            val tensor = OnnxTensor.createTensor(environment, FloatBuffer.wrap(vector), longArrayOf(1, 65))
            val result = session!!.run(mapOf("observation" to tensor))
            val values = (result[0].value as Array<FloatArray>)[0]
            result.close()
            tensor.close()
            listOf("local", "edge", "cloud")[values.indices.maxByOrNull { values[it] } ?: 0]
        } catch (_: Exception) {
            unavailable = true
            null
        }
    }
}
