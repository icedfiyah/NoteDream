// InferenceForegroundService.kt — headless background serving for the
// Galaxy Note 20 Ultra. Keeps the OpenAI-compatible LAN API alive with a
// persistent notification, wake lock, high-perf Wi-Fi lock and thermal
// forwarding into EngineController.

package com.notedream.app.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.wifi.WifiManager
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import com.notedream.app.R
import com.notedream.app.data.ConfigRepository
import com.notedream.app.server.NsdAdvertiser
import com.notedream.app.server.OpenAiApiServer
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/**
 * Foreground service hosting [OpenAiApiServer] for headless LAN inference.
 *
 * Declared with `foregroundServiceType="dataSync"` in AndroidManifest.xml and
 * started with [ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC] on API >= 29.
 */
class InferenceForegroundService : Service() {

    companion object {
        const val ACTION_START = "com.notedream.app.service.START"
        const val ACTION_STOP = "com.notedream.app.service.STOP"

        const val EXTRA_BIND_HOST = "bind_host"
        const val EXTRA_PORT = "port"
        const val EXTRA_API_KEY = "api_key"
        const val EXTRA_ENABLE_MDNS = "enable_mdns"
        const val EXTRA_ENABLE_AUTH = "enable_auth"

        private const val CHANNEL_ID = "notedream_headless_channel"
        private const val NOTIFICATION_ID = 0x484D
        private const val WAKE_LOCK_TAG = "NoteDream::InferenceWakeLock"
        private const val REFRESH_INTERVAL_MS = 1000L

        const val DEFAULT_BIND_HOST = "0.0.0.0"
        const val DEFAULT_PORT = 8080
        const val DEFAULT_SERVICE_NAME = "notedream-note20"

        @JvmStatic
        fun start(
            context: Context,
            bindHost: String = DEFAULT_BIND_HOST,
            port: Int = DEFAULT_PORT,
            apiKey: String = "",
            requireAuth: Boolean = false,
            enableMdns: Boolean = true,
        ) {
            val intent = Intent(context, InferenceForegroundService::class.java).apply {
                action = ACTION_START
                putExtra(EXTRA_BIND_HOST, bindHost)
                putExtra(EXTRA_PORT, port)
                putExtra(EXTRA_API_KEY, apiKey)
                putExtra(EXTRA_ENABLE_AUTH, requireAuth)
                putExtra(EXTRA_ENABLE_MDNS, enableMdns)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                context.startForegroundService(intent)
            } else {
                context.startService(intent)
            }
        }

        @JvmStatic
        fun stop(context: Context) {
            val intent = Intent(context, InferenceForegroundService::class.java).apply {
                action = ACTION_STOP
            }
            context.startService(intent)
        }
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    private var apiServer: OpenAiApiServer? = null
    private var nsdAdvertiser: NsdAdvertiser? = null
    private var wakeLock: PowerManager.WakeLock? = null
    private var wifiLock: WifiManager.WifiLock? = null
    private var thermalListener: PowerManager.OnThermalStatusChangedListener? = null
    private var telemetryJob: Job? = null
    private var lastNotificationKey: String = ""
    private var boundPort: Int = DEFAULT_PORT

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopSelf()
            return START_NOT_STICKY
        }

        val bindHost = intent?.getStringExtra(EXTRA_BIND_HOST) ?: DEFAULT_BIND_HOST
        val port = intent?.getIntExtra(EXTRA_PORT, DEFAULT_PORT) ?: DEFAULT_PORT
        val apiKey = intent?.getStringExtra(EXTRA_API_KEY) ?: ""
        val enableAuth = intent?.getBooleanExtra(EXTRA_ENABLE_AUTH, false) ?: false
        val enableMdns = intent?.getBooleanExtra(EXTRA_ENABLE_MDNS, true) ?: true
        boundPort = port

        createNotificationChannel()
        EngineController.initStorage(applicationContext)
        scope.launch {
            runCatching { ConfigRepository(applicationContext).loadSnapshot() }
                .onSuccess { prefs -> EngineController.updateSamplingDefaults(prefs.toSamplingDefaults()) }
        }
        startForegroundCompat(buildNotification("Starting…", bindHost, port))
        acquireLocks()
        registerThermalListener()
        startServer(bindHost, port, apiKey, enableAuth, enableMdns)
        startTelemetryLoop()

        return START_STICKY
    }

    // --- Foreground / notification -------------------------------------------

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
        val manager = getSystemService(NotificationManager::class.java) ?: return
        val channel = NotificationChannel(
            CHANNEL_ID,
            "NoteDream headless serving",
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = "Keeps the local inference API reachable on the LAN."
            setShowBadge(false)
        }
        manager.createNotificationChannel(channel)
    }

    private fun startForegroundCompat(notification: Notification) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(
                NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC,
            )
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    private fun buildNotification(body: String, bindHost: String, port: Int): Notification =
        Notification.Builder(this, CHANNEL_ID)
            .setContentTitle("NoteDream serving")
            .setContentText(body)
            .setSmallIcon(R.drawable.ic_stat_notedream)
            .setContentIntent(activityPendingIntent())
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setVisibility(Notification.VISIBILITY_PUBLIC)
            .setShowWhen(false)
            .addAction(Notification.Action.Builder(null, "Stop", stopPendingIntent()).build())
            .setStyle(
                Notification.InboxStyle()
                    .addLine("http://$bindHost:$port/v1")
                    .addLine(body),
            )
            .build()

    private fun activityPendingIntent(): PendingIntent = PendingIntent.getActivity(
        this,
        0,
        packageManager.getLaunchIntentForPackage(packageName)
            ?: Intent(this, InferenceForegroundService::class.java),
        PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
    )

    private fun stopPendingIntent(): PendingIntent = PendingIntent.getService(
        this,
        1,
        Intent(this, InferenceForegroundService::class.java).apply { action = ACTION_STOP },
        PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
    )

    private fun updateNotification(
        modelName: String,
        url: String,
        prefillTokPerSec: Float,
        decodeTokPerSec: Float,
        thermal: String,
    ) {
        val manager = getSystemService(NotificationManager::class.java) ?: return
        val notification = Notification.Builder(this, CHANNEL_ID)
            .setContentTitle("NoteDream serving")
            .setContentText(modelName)
            .setSmallIcon(R.drawable.ic_stat_notedream)
            .setContentIntent(activityPendingIntent())
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setVisibility(Notification.VISIBILITY_PUBLIC)
            .setShowWhen(false)
            .addAction(Notification.Action.Builder(null, "Stop", stopPendingIntent()).build())
            .setStyle(
                Notification.InboxStyle()
                    .addLine(url)
                    .addLine(modelName)
                    .addLine("prefill %.1f tok/s · decode %.1f tok/s".format(prefillTokPerSec, decodeTokPerSec))
                    .addLine("thermal: $thermal"),
            )
            .build()
        manager.notify(NOTIFICATION_ID, notification)
    }

    // --- Locks / thermal ------------------------------------------------------

    private fun acquireLocks() {
        val power = getSystemService(PowerManager::class.java)
        if (power != null) {
            wakeLock = power.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, WAKE_LOCK_TAG).apply {
                setReferenceCounted(false)
                acquire()
            }
        }
        val wifi = applicationContext.getSystemService(WifiManager::class.java)
        if (wifi != null) {
            val wifiMode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                WifiManager.WIFI_MODE_FULL_LOW_LATENCY
            } else {
                @Suppress("DEPRECATION")
                WifiManager.WIFI_MODE_FULL_HIGH_PERF
            }
            wifiLock = wifi.createWifiLock(wifiMode, WAKE_LOCK_TAG).apply {
                setReferenceCounted(false)
                acquire()
            }
        }
    }

    private fun registerThermalListener() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return
        val power = getSystemService(PowerManager::class.java) ?: return
        val listener = PowerManager.OnThermalStatusChangedListener { status ->
            scope.launch { EngineController.onThermalStatusChanged(status) }
        }
        thermalListener = listener
        runCatching { power.addThermalStatusListener(mainExecutor, listener) }
    }

    private fun unregisterThermalListener() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return
        val listener = thermalListener ?: return
        val power = getSystemService(PowerManager::class.java) ?: return
        runCatching { power.removeThermalStatusListener(listener) }
        thermalListener = null
    }

    // --- Server / telemetry ---------------------------------------------------

    private fun startServer(
        bindHost: String,
        port: Int,
        apiKey: String,
        requireAuth: Boolean,
        enableMdns: Boolean,
    ) {
        val server = OpenAiApiServer(
            bindHost = bindHost,
            port = port,
            apiKey = apiKey,
            requireAuthForAdmin = apiKey.isNotBlank(),
            requireAuthForAll = requireAuth,
        )
        val started = runCatching {
            server.start()
            apiServer = server
            EngineController.setServerState(true, "http://$bindHost:$port/v1")
        }.isSuccess

        if (started && enableMdns) {
            val advertiser = NsdAdvertiser(applicationContext)
            nsdAdvertiser = advertiser
            runCatching { advertiser.register(port, DEFAULT_SERVICE_NAME) }
        } else if (!started) {
            EngineController.setServerState(false, "")
        }
    }

    /** 1 Hz loop refreshing engine telemetry and republishing the notification. */
    private fun startTelemetryLoop() {
        telemetryJob?.cancel()
        lastNotificationKey = ""
        telemetryJob = scope.launch {
            while (true) {
                val snapshot = EngineController.refreshTelemetry()
                val modelName = EngineController.activeModel.value?.name ?: "No model loaded"
                val url = EngineController.serverUrl.value.ifBlank { "http://0.0.0.0:$boundPort/v1" }
                val thermal = snapshot.thermalLevel.name
                val key = "$modelName|$url|${"%.1f".format(snapshot.prefillTokPerSec)}|${"%.1f".format(snapshot.decodeTokPerSec)}|$thermal"
                if (key != lastNotificationKey) {
                    lastNotificationKey = key
                    updateNotification(
                        modelName = modelName,
                        url = url,
                        prefillTokPerSec = snapshot.prefillTokPerSec,
                        decodeTokPerSec = snapshot.decodeTokPerSec,
                        thermal = thermal,
                    )
                }
                delay(REFRESH_INTERVAL_MS)
            }
        }
    }

    // --- Teardown -------------------------------------------------------------

    override fun onDestroy() {
        telemetryJob?.cancel()
        telemetryJob = null

        nsdAdvertiser?.let { advertiser -> runCatching { advertiser.unregister() } }
        nsdAdvertiser = null

        apiServer?.let { server -> runCatching { server.stop() } }
        apiServer = null

        EngineController.setServerState(false, "")

        unregisterThermalListener()

        wakeLock?.let { if (it.isHeld) runCatching { it.release() } }
        wakeLock = null

        wifiLock?.let { if (it.isHeld) runCatching { it.release() } }
        wifiLock = null

        scope.cancel()
        super.onDestroy()
    }
}