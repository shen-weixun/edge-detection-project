package com.edgecloud.facelogin

import android.content.Context
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo

class NodeDiscovery(
    context: Context,
    private val onFound: (role: String, url: String) -> Unit,
) {
    companion object { private const val SERVICE_TYPE = "_edgecloud._tcp" }

    private val manager = context.getSystemService(Context.NSD_SERVICE) as NsdManager
    private var listener: NsdManager.DiscoveryListener? = null

    fun start() {
        if (listener != null) return
        val value = object : NsdManager.DiscoveryListener {
            override fun onDiscoveryStarted(serviceType: String) = Unit
            override fun onDiscoveryStopped(serviceType: String) = Unit
            override fun onStartDiscoveryFailed(serviceType: String, errorCode: Int) { stop() }
            override fun onStopDiscoveryFailed(serviceType: String, errorCode: Int) { stop() }
            override fun onServiceLost(serviceInfo: NsdServiceInfo) = Unit
            override fun onServiceFound(serviceInfo: NsdServiceInfo) {
                manager.resolveService(serviceInfo, object : NsdManager.ResolveListener {
                    override fun onResolveFailed(info: NsdServiceInfo, errorCode: Int) = Unit
                    override fun onServiceResolved(info: NsdServiceInfo) {
                        val role = when {
                            info.serviceName.contains("edge", true) -> "edge"
                            info.serviceName.contains("cloud", true) -> "cloud"
                            else -> return
                        }
                        val host = info.host?.hostAddress ?: return
                        onFound(role, "http://$host:${info.port}")
                    }
                })
            }
        }
        listener = value
        manager.discoverServices(SERVICE_TYPE, NsdManager.PROTOCOL_DNS_SD, value)
    }

    fun stop() {
        listener?.let { runCatching { manager.stopServiceDiscovery(it) } }
        listener = null
    }
}
