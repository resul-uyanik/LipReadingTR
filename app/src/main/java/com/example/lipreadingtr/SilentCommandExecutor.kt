package com.example.lipreadingtr

import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.os.Handler
import android.os.Looper
import java.util.Locale

/**
 * Silent Command Assistant: executes safe real-world actions when specific Turkish words
 * are silently read from lips (e.g. "yardım" -> SOS Morse flashlight + alert,
 * "kapat" / "dur" -> stop SOS/torch/speech).
 */
class SilentCommandExecutor(context: Context) {

    data class CommandResult(
        val handled: Boolean,
        val bannerMessage: String?,
        val speakOverride: String? = null,
        val shouldStopLive: Boolean = false,
        val isEmergency: Boolean = false
    )

    private val cameraManager = context.getSystemService(Context.CAMERA_SERVICE) as? CameraManager
    private val handler = Handler(Looper.getMainLooper())
    private var torchCameraId: String? = null
    private var sosRunning = false

    // SOS Morse timings (ms): dot=160, dash=480, gap=160
    private val sosPattern = longArrayOf(
        160, 160, 160, 160, 160, 360,   // S (...)
        480, 160, 480, 160, 480, 360,   // O (---)
        160, 160, 160, 160, 160, 800    // S (...)
    )

    init {
        torchCameraId = findTorchCameraId()
    }

    private fun findTorchCameraId(): String? {
        val mgr = cameraManager ?: return null
        return try {
            mgr.cameraIdList.firstOrNull { id ->
                val chars = mgr.getCameraCharacteristics(id)
                val hasFlash = chars.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true
                val facing = chars.get(CameraCharacteristics.LENS_FACING)
                hasFlash && facing == CameraCharacteristics.LENS_FACING_BACK
            }
        } catch (_: Exception) {
            null
        }
    }

    fun execute(word: String): CommandResult {
        return when (word.trim().lowercase(Locale.forLanguageTag("tr-TR"))) {
            "yardım", "yardim" -> {
                startSosFlash()
                CommandResult(
                    handled = true,
                    bannerMessage = "ACİL YARDIM MODU AKTİF — SOS Feneri Yanıyor",
                    speakOverride = "Acil yardım gerekiyor!",
                    isEmergency = true
                )
            }
            "kapat" -> {
                stopSosFlash()
                CommandResult(
                    handled = true,
                    bannerMessage = "Komut: Fener ve uyarılar kapatıldı",
                    speakOverride = "Kapatıldı"
                )
            }
            "dur" -> {
                stopSosFlash()
                CommandResult(
                    handled = true,
                    bannerMessage = "Komut: Dinleme durduruldu",
                    speakOverride = "Durduruldu",
                    shouldStopLive = true
                )
            }
            else -> CommandResult(handled = false, bannerMessage = null)
        }
    }

    fun startSosFlash() {
        if (sosRunning) return
        val id = torchCameraId ?: return
        sosRunning = true
        runSosStep(id, 0, true)
    }

    private fun runSosStep(cameraId: String, index: Int, turnOn: Boolean) {
        if (!sosRunning) return
        setTorch(cameraId, turnOn)
        val delay = sosPattern[index % sosPattern.size]
        handler.postDelayed({
            runSosStep(cameraId, (index + 1) % sosPattern.size, !turnOn)
        }, delay)
    }

    fun stopSosFlash() {
        sosRunning = false
        handler.removeCallbacksAndMessages(null)
        torchCameraId?.let { setTorch(it, false) }
    }

    private fun setTorch(cameraId: String, on: Boolean) {
        try {
            cameraManager?.setTorchMode(cameraId, on)
        } catch (_: Exception) {
            // Camera may be busy if back camera is active; fail silently
        }
    }

    fun release() {
        stopSosFlash()
    }
}
