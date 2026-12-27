package com.notedream.app.service

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import com.notedream.app.data.ConfigRepository
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch

/**
 * Starts the inference foreground service on device boot when the user has
 * enabled auto-start. The receiver never crashes the boot process: all work
 * happens in [goAsync] and failures are swallowed by [kotlin.Result].
 */
class BootReceiver : BroadcastReceiver() {

    override fun onReceive(context: Context, intent: Intent) {
        if (intent.action != Intent.ACTION_BOOT_COMPLETED) return

        val pendingResult = goAsync()
        CoroutineScope(Dispatchers.IO).launch {
            try {
                val snapshot = ConfigRepository(context).loadSnapshot()
                if (snapshot.autoStartOnBoot) {
                    runCatching {
                        InferenceForegroundService.start(
                            context,
                            bindHost = snapshot.bindHost,
                            port = snapshot.port,
                            apiKey = snapshot.apiKey,
                            requireAuth = snapshot.requireAuth,
                            enableMdns = snapshot.enableMdns
                        )
                    }
                }
            } finally {
                pendingResult.finish()
            }
        }
    }
}