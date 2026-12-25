package com.example.lipreadingtr

class BlinkCommandDetector(
    private val closeThreshold: Float = 0.62f,
    private val openThreshold: Float = 0.30f,
    private val minLongBlinkMs: Long = 220L,
    private val maxLongBlinkMs: Long = 1200L,
    private val sequenceGapMs: Long = 1100L,
    private val cooldownMs: Long = 3000L
) {

    enum class Action(val word: String) {
        YES("evet"),
        EMERGENCY("yardım")
    }

    private var eyesClosed = false
    private var closedSinceMs = 0L
    private var blinkCount = 0
    private var lastBlinkEndMs = 0L
    private var cooldownUntilMs = 0L

    fun reset() {
        eyesClosed = false
        closedSinceMs = 0L
        blinkCount = 0
        lastBlinkEndMs = 0L
    }

    fun processBlink(leftBlink: Float, rightBlink: Float, nowMs: Long): Action? {
        if (nowMs < cooldownUntilMs) {
            reset()
            return null
        }

        val avg = (leftBlink + rightBlink) * 0.5f

        if (!eyesClosed) {
            if (avg >= closeThreshold) {
                eyesClosed = true
                closedSinceMs = nowMs
            } else if (blinkCount > 0 && nowMs - lastBlinkEndMs >= sequenceGapMs) {
                val action = when {
                    blinkCount >= 3 -> Action.EMERGENCY
                    blinkCount == 2 -> Action.YES
                    else -> null
                }
                blinkCount = 0
                if (action != null) {
                    cooldownUntilMs = nowMs + cooldownMs
                    return action
                }
            }
        } else if (avg <= openThreshold) {
            eyesClosed = false
            val duration = nowMs - closedSinceMs
            if (duration in minLongBlinkMs..maxLongBlinkMs) {
                if (blinkCount == 0 || nowMs - lastBlinkEndMs <= sequenceGapMs + maxLongBlinkMs) {
                    blinkCount++
                } else {
                    blinkCount = 1
                }
                lastBlinkEndMs = nowMs
                if (blinkCount >= 3) {
                    blinkCount = 0
                    cooldownUntilMs = nowMs + cooldownMs
                    return Action.EMERGENCY
                }
            }
        }

        return null
    }
}
