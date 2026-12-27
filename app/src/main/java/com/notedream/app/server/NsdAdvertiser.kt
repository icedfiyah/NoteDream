package com.notedream.app.server

import android.content.Context
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import android.util.Log

/**
 * Wraps [android.net.nsd.NsdManager] to advertise the embedded NoteDream
 * HTTP/SSE server on the LAN as a `_http._tcp.` service.
 *
 * All NsdManager callbacks are non-fatal: registration/unregistration failures
 * are logged and swallowed so a flaky mDNS stack never takes the app down.
 */
class NsdAdvertiser(private val context: Context) {

    private companion object {
        const val TAG = "NsdAdvertiser"
        const val SERVICE_TYPE = "_http._tcp."
    }

    private val nsdManager: NsdManager?
        get() = context.getSystemService(Context.NSD_SERVICE) as? NsdManager

    /** Guards the mutable registration state below. */
    private val lock = Any()

    private var activeServiceName: String? = null
    private var activePort: Int = 0
    private var activeRegistrationListener: NsdManager.RegistrationListener? = null

    private val registrationListener = object : NsdManager.RegistrationListener {
        override fun onServiceRegistered(info: NsdServiceInfo) {
            Log.i(TAG, "NSD registered '${info.serviceName}' on port ${info.port}")
        }

        override fun onRegistrationFailed(info: NsdServiceInfo?, errorCode: Int) {
            Log.w(TAG, "NSD registration failed: code=$errorCode info=$info")
        }

        override fun onServiceUnregistered(info: NsdServiceInfo) {
            Log.i(TAG, "NSD unregistered '${info.serviceName}'")
        }

        override fun onUnregistrationFailed(info: NsdServiceInfo?, errorCode: Int) {
            Log.w(TAG, "NSD unregistration failed: code=$errorCode info=$info")
        }
    }

    /**
     * Registers (or re-registers) the HTTP service on [port].
     *
     * A previously active registration is unregistered first, so repeated calls
     * (e.g. after a port change) never leave a stale mDNS record behind.
     */
    fun register(port: Int, serviceName: String = "notedream-note20") {
        unregister()
        runCatching {
            val manager = nsdManager
            if (manager == null) {
                Log.w(TAG, "NSD_SERVICE unavailable; skipping registration")
                return
            }
            val info = NsdServiceInfo().apply {
                serviceType = SERVICE_TYPE
                this.serviceName = serviceName
                this.port = port
            }
            manager.registerService(info, NsdManager.PROTOCOL_DNS_SD, registrationListener)
            synchronized(lock) {
                activeServiceName = serviceName
                activePort = port
                activeRegistrationListener = registrationListener
            }
            Log.i(TAG, "NSD registering '$serviceName' ($SERVICE_TYPE) on port $port")
        }.onFailure { e ->
            Log.w(TAG, "NSD register ignored: ${e.message}", e)
        }
    }

    /**
     * Idempotently unregisters the active service. Safe to call when nothing is
     * registered, and safe to call more than once.
     */
    fun unregister() {
        runCatching {
            val manager = nsdManager ?: return
            val listener = synchronized(lock) {
                val previous = activeRegistrationListener
                activeRegistrationListener = null
                activeServiceName = null
                activePort = 0
                previous
            } ?: return
            manager.unregisterService(listener)
            Log.i(TAG, "NSD unregister requested")
        }.onFailure { e ->
            Log.w(TAG, "NSD unregister ignored: ${e.message}", e)
        }
    }
}