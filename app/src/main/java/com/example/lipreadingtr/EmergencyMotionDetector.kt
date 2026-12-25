package com.example.lipreadingtr

import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.sqrt

class EmergencyMotionDetector(
    private val shakeThresholdG: Float = 2.35f,
    private val shakeWindowMs: Long = 1800L,
    private val shakeMinGapMs: Long = 160L,
    private val requiredShakes: Int = 3,
    private val freeFallThresholdG: Float = 0.35f,
    private val fallImpactThresholdG: Float = 2.60f,
    private val fallMaxGapMs: Long = 700L,
    private val tremorMinNormalizedDelta: Float = 0.045f,
    private val tremorMaxNormalizedDelta: Float = 0.90f,
    private val tremorWindowMs: Long = 2400L,
    private val requiredTremorReversals: Int = 12,
    private val cooldownMs: Long = 8000L
) {

    enum class Trigger(val logWord: String, val countdownTitle: String, val spokenAlert: String) {
        SHAKE(
            "acil sarsıntı",
            "SARSINTI ALGILANDI",
            "Acil sarsıntı algılandı, yardım gerekiyor!"
        ),
        FALL(
            "acil düşme",
            "DÜŞME ALGILANDI",
            "Acil düşme algılandı, yardım gerekiyor!"
        ),
        TREMOR(
            "ani titreme",
            "ANİ TİTREME ALGILANDI",
            "Ani titreme algılandı, acil yardım gerekiyor!"
        )
    }

    private val shakeTimestamps = ArrayDeque<Long>()
    private var lastShakePeakMs: Long = 0L
    private var lastFreeFallMs: Long = 0L

    private var prevFaceX: Float = Float.NaN
    private var prevFaceY: Float = Float.NaN
    private var prevDx: Float = 0f
    private var prevDy: Float = 0f
    private val tremorReversalTimestamps = ArrayDeque<Long>()

    private var cooldownUntilMs: Long = 0L

    fun reset() {
        shakeTimestamps.clear()
        lastShakePeakMs = 0L
        lastFreeFallMs = 0L
        resetFaceTracking()
    }

    fun resetFaceTracking() {
        prevFaceX = Float.NaN
        prevFaceY = Float.NaN
        prevDx = 0f
        prevDy = 0f
        tremorReversalTimestamps.clear()
    }

    fun processAccelSample(ax: Float, ay: Float, az: Float, nowMs: Long): Trigger? {
        if (nowMs < cooldownUntilMs) return null

        val g = sqrt(ax * ax + ay * ay + az * az) / 9.80665f

        if (g < freeFallThresholdG) {
            lastFreeFallMs = nowMs
        } else if (lastFreeFallMs > 0L && nowMs - lastFreeFallMs <= fallMaxGapMs && g >= fallImpactThresholdG) {
            lastFreeFallMs = 0L
            shakeTimestamps.clear()
            cooldownUntilMs = nowMs + cooldownMs
            return Trigger.FALL
        } else if (lastFreeFallMs > 0L && nowMs - lastFreeFallMs > fallMaxGapMs) {
            lastFreeFallMs = 0L
        }

        if (g >= shakeThresholdG && nowMs - lastShakePeakMs >= shakeMinGapMs) {
            lastShakePeakMs = nowMs
            shakeTimestamps.addLast(nowMs)
            while (shakeTimestamps.isNotEmpty() && nowMs - shakeTimestamps.first() > shakeWindowMs) {
                shakeTimestamps.removeFirst()
            }
            if (shakeTimestamps.size >= requiredShakes) {
                shakeTimestamps.clear()
                cooldownUntilMs = nowMs + cooldownMs
                return Trigger.SHAKE
            }
        }

        return null
    }

    fun processFaceCenter(cx: Float, cy: Float, mouthWidthPx: Float, nowMs: Long): Trigger? {
        if (nowMs < cooldownUntilMs) return null
        val scale = mouthWidthPx.coerceAtLeast(16f)

        if (prevFaceX.isNaN() || prevFaceY.isNaN()) {
            prevFaceX = cx
            prevFaceY = cy
            prevDx = 0f
            prevDy = 0f
            return null
        }

        val dx = (cx - prevFaceX) / scale
        val dy = (cy - prevFaceY) / scale
        prevFaceX = cx
        prevFaceY = cy

        val step = hypot(dx.toDouble(), dy.toDouble()).toFloat()
        if (step in tremorMinNormalizedDelta..tremorMaxNormalizedDelta) {
            val dot = dx * prevDx + dy * prevDy
            val hadPrev = abs(prevDx) > 1e-4f || abs(prevDy) > 1e-4f
            if (hadPrev && dot < 0f) {
                tremorReversalTimestamps.addLast(nowMs)
            }
        }
        prevDx = dx
        prevDy = dy

        while (tremorReversalTimestamps.isNotEmpty() && nowMs - tremorReversalTimestamps.first() > tremorWindowMs) {
            tremorReversalTimestamps.removeFirst()
        }

        if (tremorReversalTimestamps.size >= requiredTremorReversals) {
            tremorReversalTimestamps.clear()
            cooldownUntilMs = nowMs + cooldownMs
            return Trigger.TREMOR
        }

        return null
    }
}
