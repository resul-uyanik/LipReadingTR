package com.example.lipreadingtr

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Time-based Visual Voice Activity Detector (VVAD) for hands-free continuous lip reading.
 * Uses wall-clock milliseconds (FPS-independent!), lip landmark velocity, AND MediaPipe
 * Blendshapes (jawOpen, mouthPucker, mouthFunnel, mouthPress) while filtering pure smiles.
 */
class LipActivityDetector(
    private val targetFrames: Int = DataRecorder.FRAMES,
    private val preRollMs: Long = 160L,
    private val endSilenceMs: Long = 260L,
    private val minUtteranceMs: Long = 340L,
    private val maxUtteranceMs: Long = 1550L,
    private val cooldownMs: Long = 650L
) {

    enum class State { WAITING, SPEAKING }

    data class Update(
        val state: State,
        val normalizedEnergy: Float,
        val capturedCount: Int,
        val completedUtterance: List<FloatArray>? = null
    )

    var state: State = State.WAITING
        private set

    private var prevFrame: FloatArray? = null
    private var prevOpenness: Float = 0f
    private var prevBlend: MouthBlendshapes = MouthBlendshapes()
    private var smoothedEnergy: Float = 0f
    private var baselineNoise: Float = 0.002f
    private var activeStreak: Int = 0
    private var silenceStartMs: Long = 0L
    private var speechStartMs: Long = 0L
    private var cooldownUntilMs: Long = 0L

    private val preBuffer = ArrayDeque<Pair<Long, FloatArray>>()
    private val utteranceTimedFrames = mutableListOf<Pair<Long, FloatArray>>()

    fun reset() {
        state = State.WAITING
        prevFrame = null
        prevOpenness = 0f
        prevBlend = MouthBlendshapes()
        smoothedEnergy = 0f
        baselineNoise = 0.002f
        activeStreak = 0
        silenceStartMs = 0L
        speechStartMs = 0L
        preBuffer.clear()
        utteranceTimedFrames.clear()
    }

    fun processFrame(
        normalizedFrame: FloatArray,
        openness: Float,
        nowMs: Long,
        blendshapes: MouthBlendshapes = MouthBlendshapes(),
        isPureSmile: Boolean = false
    ): Update {
        val prev = prevFrame
        val rawMotion = if (prev != null && prev.size == normalizedFrame.size) {
            var sumSq = 0.0
            for (i in normalizedFrame.indices) {
                val d = normalizedFrame[i] - prev[i]
                sumSq += d * d
            }
            val rms = sqrt(sumSq / normalizedFrame.size).toFloat()
            val openDelta = abs(openness - prevOpenness)
            val bsDelta = abs(blendshapes.jawOpen - prevBlend.jawOpen) +
                abs(blendshapes.mouthPucker - prevBlend.mouthPucker) +
                abs(blendshapes.mouthFunnel - prevBlend.mouthFunnel) +
                abs(blendshapes.pressAvg - prevBlend.pressAvg)
            rms * 1.35f + openDelta * 0.30f + bsDelta * 0.10f
        } else {
            0f
        }

        prevFrame = normalizedFrame
        prevOpenness = openness
        prevBlend = blendshapes
        smoothedEnergy = smoothedEnergy * 0.42f + rawMotion * 0.58f

        val startThreshold = max(0.009f, baselineNoise * 3.2f)
        val endThreshold = max(0.0045f, baselineNoise * 1.8f)
        val visualEnergy = ((smoothedEnergy - baselineNoise * 0.8f) / (startThreshold * 1.8f))
            .coerceIn(0f, 1f)

        if (state == State.WAITING) {
            preBuffer.addLast(nowMs to normalizedFrame)
            while (preBuffer.size > 2 && nowMs - preBuffer.first().first > preRollMs) {
                preBuffer.removeFirst()
            }

            if (smoothedEnergy < startThreshold) {
                baselineNoise = (baselineNoise * 0.94f + smoothedEnergy * 0.06f)
                    .coerceIn(0.0008f, 0.008f)
            }

            if (nowMs < cooldownUntilMs || isPureSmile) {
                activeStreak = 0
                return Update(State.WAITING, if (isPureSmile) 0f else visualEnergy, 0)
            }

            val phoneticTrigger = blendshapes.jawOpen > 0.14f ||
                blendshapes.mouthPucker > 0.24f ||
                blendshapes.mouthFunnel > 0.22f ||
                openness > 0.085f

            if (smoothedEnergy >= startThreshold || phoneticTrigger) {
                activeStreak++
                if (activeStreak >= 2) {
                    state = State.SPEAKING
                    speechStartMs = nowMs
                    silenceStartMs = 0L
                    utteranceTimedFrames.clear()
                    utteranceTimedFrames.addAll(preBuffer)
                    utteranceTimedFrames.add(nowMs to normalizedFrame)
                    return Update(State.SPEAKING, visualEnergy, utteranceTimedFrames.size)
                }
            } else {
                activeStreak = 0
            }
            return Update(State.WAITING, visualEnergy, 0)
        } else {
            utteranceTimedFrames.add(nowMs to normalizedFrame)

            // Motion-only quiet detection: never hangs on slightly-parted relaxed lips!
            val isQuiet = smoothedEnergy < endThreshold

            if (isQuiet) {
                if (silenceStartMs == 0L) silenceStartMs = nowMs
            } else {
                silenceStartMs = 0L
            }

            val elapsedMs = nowMs - speechStartMs
            val silenceDurationMs = if (silenceStartMs > 0L) nowMs - silenceStartMs else 0L
            val hitMax = elapsedMs >= maxUtteranceMs || utteranceTimedFrames.size >= 120
            val endedNaturally = silenceDurationMs >= endSilenceMs &&
                elapsedMs >= minUtteranceMs &&
                utteranceTimedFrames.size >= 8
            val falseTrigger = (silenceDurationMs >= endSilenceMs &&
                (elapsedMs < minUtteranceMs || utteranceTimedFrames.size < 8)) ||
                (hitMax && utteranceTimedFrames.size < 8)

            if (falseTrigger) {
                state = State.WAITING
                activeStreak = 0
                silenceStartMs = 0L
                utteranceTimedFrames.clear()
                return Update(State.WAITING, visualEnergy, 0)
            }

            if (endedNaturally || hitMax) {
                val resampled = DataRecorder.resampleByTimestamps(utteranceTimedFrames, targetFrames)
                state = State.WAITING
                activeStreak = 0
                silenceStartMs = 0L
                utteranceTimedFrames.clear()
                preBuffer.clear()
                cooldownUntilMs = nowMs + cooldownMs
                return Update(State.WAITING, visualEnergy, targetFrames, completedUtterance = resampled)
            }

            return Update(State.SPEAKING, visualEnergy, utteranceTimedFrames.size)
        }
    }

    companion object {
        fun resampleSequence(frames: List<FloatArray>, targetLen: Int): List<FloatArray> {
            require(frames.isNotEmpty()) { "Sequence cannot be empty" }
            if (frames.size == targetLen) return frames.map { it.copyOf() }
            if (frames.size == 1) return List(targetLen) { frames[0].copyOf() }

            val featDim = frames[0].size
            val maxSrc = (frames.size - 1).toFloat()
            return List(targetLen) { i ->
                val pos = i.toFloat() * maxSrc / (targetLen - 1).toFloat()
                val lo = pos.toInt().coerceIn(0, frames.size - 1)
                val hi = min(lo + 1, frames.size - 1)
                val alpha = pos - lo
                val out = FloatArray(featDim)
                val fLo = frames[lo]
                val fHi = frames[hi]
                for (j in 0 until featDim) {
                    out[j] = fLo[j] * (1f - alpha) + fHi[j] * alpha
                }
                out
            }
        }
    }
}
