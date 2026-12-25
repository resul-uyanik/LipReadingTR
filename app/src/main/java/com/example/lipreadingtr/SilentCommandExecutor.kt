package com.example.lipreadingtr

import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import java.util.Locale

/**
 * Silent Command & Patient Emergency Assistant:
 * Executes safe, 100% offline real-world actions when Turkish patient/command words
 * are read from lips:
 * - "yardım" / "nefes" -> Critical SOS Morse flashlight + loud repeating alarm tone + strong vibration
 * - "ağrı" / "doktor" / "ilaç" -> Urgent caregiver attention chime + double vibration + amber banner
 * - "kapat" / "dur" -> Immediately silence alarm, vibration, and SOS flashlight
 */
class SilentCommandExecutor(context: Context) {

    enum class AlertLevel { NONE, INFO, URGENT, CRITICAL }

    data class CommandResult(
        val handled: Boolean,
        val bannerMessage: String?,
        val speakOverride: String? = null,
        val shouldStopLive: Boolean = false,
        val isEmergency: Boolean = false,
        val alertLevel: AlertLevel = AlertLevel.NONE
    )

    private val cameraManager = context.getSystemService(Context.CAMERA_SERVICE) as? CameraManager
    private val vibrator: Vibrator? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        (context.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager)?.defaultVibrator
    } else {
        @Suppress("DEPRECATION")
        context.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
    }
    private val handler = Handler(Looper.getMainLooper())
    private var toneGenerator: ToneGenerator? = null
    private var torchCameraId: String? = null
    private var sosRunning = false
    private var alarmRunning = false

    // SOS Morse timings (ms): dot=160, dash=480, gap=160
    private val sosPattern = longArrayOf(
        160, 160, 160, 160, 160, 360,   // S (...)
        480, 160, 480, 160, 480, 360,   // O (---)
        160, 160, 160, 160, 160, 800    // S (...)
    )

    init {
        torchCameraId = findTorchCameraId()
        toneGenerator = runCatching { ToneGenerator(AudioManager.STREAM_ALARM, 100) }.getOrNull()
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
                startCriticalEmergency()
                CommandResult(
                    handled = true,
                    bannerMessage = "ACİL YARDIM — Alarm, Titreşim & SOS Feneri Aktif",
                    speakOverride = "Acil yardım gerekiyor!",
                    isEmergency = true,
                    alertLevel = AlertLevel.CRITICAL
                )
            }
            "nefes" -> {
                startCriticalEmergency()
                CommandResult(
                    handled = true,
                    bannerMessage = "ACİL NEFES UYARISI — Alarm & SOS Feneri Aktif",
                    speakOverride = "Nefes almakta zorlanıyorum, acil yardım!",
                    isEmergency = true,
                    alertLevel = AlertLevel.CRITICAL
                )
            }
            "ağrı", "agri" -> {
                triggerUrgentChime()
                CommandResult(
                    handled = true,
                    bannerMessage = "HASTA TALEBİ: Ağrı bildirildi",
                    speakOverride = "Ağrım var, yardım lütfen",
                    alertLevel = AlertLevel.URGENT
                )
            }
            "doktor" -> {
                triggerUrgentChime()
                CommandResult(
                    handled = true,
                    bannerMessage = "HASTA TALEBİ: Doktor çağrıldı",
                    speakOverride = "Doktor çağırır mısınız?",
                    alertLevel = AlertLevel.URGENT
                )
            }
            "ilaç", "ilac" -> {
                triggerUrgentChime()
                CommandResult(
                    handled = true,
                    bannerMessage = "HASTA TALEBİ: İlaç istendi",
                    speakOverride = "İlacıma ihtiyacım var",
                    alertLevel = AlertLevel.URGENT
                )
            }
            "kapat" -> {
                stopAllAlerts()
                CommandResult(
                    handled = true,
                    bannerMessage = "Komut: Alarm ve fener kapatıldı",
                    speakOverride = "Kapatıldı",
                    alertLevel = AlertLevel.INFO
                )
            }
            "dur" -> {
                stopAllAlerts()
                CommandResult(
                    handled = true,
                    bannerMessage = "Komut: Dinleme ve uyarılar durduruldu",
                    speakOverride = "Durduruldu",
                    shouldStopLive = true,
                    alertLevel = AlertLevel.INFO
                )
            }
            else -> CommandResult(handled = false, bannerMessage = null)
        }
    }

    private fun startCriticalEmergency() {
        startSosFlash()
        startAlarmLoop()
        vibratePattern(longArrayOf(0, 350, 150, 350, 150, 600), repeat = true)
    }

    private fun triggerUrgentChime() {
        vibratePattern(longArrayOf(0, 200, 120, 200), repeat = false)
        try {
            toneGenerator?.startTone(ToneGenerator.TONE_PROP_BEEP2, 320)
        } catch (_: Exception) {
        }
    }

    private fun startAlarmLoop() {
        if (alarmRunning) return
        alarmRunning = true
        runAlarmPulse()
    }

    private fun runAlarmPulse() {
        if (!alarmRunning) return
        try {
            toneGenerator?.startTone(ToneGenerator.TONE_CDMA_EMERGENCY_RINGBACK, 650)
        } catch (_: Exception) {
        }
        handler.postDelayed({ runAlarmPulse() }, 1400L)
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

    fun stopAllAlerts() {
        sosRunning = false
        alarmRunning = false
        handler.removeCallbacksAndMessages(null)
        torchCameraId?.let { setTorch(it, false) }
        try {
            toneGenerator?.stopTone()
        } catch (_: Exception) {
        }
        try {
            vibrator?.cancel()
        } catch (_: Exception) {
        }
    }

    fun stopSosFlash() {
        stopAllAlerts()
    }

    private fun vibratePattern(timings: LongArray, repeat: Boolean) {
        val v = vibrator ?: return
        if (!v.hasVibrator()) return
        try {
            val repeatIdx = if (repeat) 0 else -1
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                v.vibrate(VibrationEffect.createWaveform(timings, repeatIdx))
            } else {
                @Suppress("DEPRECATION")
                v.vibrate(timings, repeatIdx)
            }
        } catch (_: Exception) {
        }
    }

    private fun setTorch(cameraId: String, on: Boolean) {
        try {
            cameraManager?.setTorchMode(cameraId, on)
        } catch (_: Exception) {
            // Camera may be busy if back camera is active; fail silently
        }
    }

    fun release() {
        stopAllAlerts()
        try {
            toneGenerator?.release()
        } catch (_: Exception) {
        }
        toneGenerator = null
    }
}
