package com.example.lipreadingtr

import android.content.Context
import java.io.File
import java.util.Locale
import kotlin.math.hypot

class DataRecorder(private val context: Context) {

    companion object {
        const val FRAMES = 30
        const val CAPTURE_WINDOW_MS = 1400L
        private const val FILE_NAME_V1 = "lip_data.csv"
        private const val FILE_NAME_V2 = "lip_data_v2.csv"

        /**
         * V1 normalization (80 floats): mouth-centered & width-scaled 2D (x, y).
         * 100% compatible with existing datasets and models.
         */
        fun normalize(result: LipResult): FloatArray {
            val pts = result.points.map { (x, y) ->
                x * result.imageWidth to y * result.imageHeight
            }
            val cx = pts.map { it.first }.average().toFloat()
            val cy = pts.map { it.second }.average().toFloat()

            val scale = hypot(
                (pts[0].first - pts[10].first).toDouble(),
                (pts[0].second - pts[10].second).toDouble()
            ).toFloat().coerceAtLeast(1f)

            val out = FloatArray(pts.size * 2)
            pts.forEachIndexed { i, (px, py) ->
                out[i * 2] = (px - cx) / scale
                out[i * 2 + 1] = (py - cy) / scale
            }
            return out
        }

        /**
         * V2 rich normalization (138 floats): 3D (x, y, z) mouth-normalized + 18 mouth Blendshapes.
         */
        fun normalizeV2(result: LipResult): FloatArray {
            val src3d = if (result.points3d.size == result.points.size) {
                result.points3d
            } else {
                result.points.map { (x, y) -> Triple(x, y, 0f) }
            }
            val pts = src3d.map { (x, y, z) ->
                Triple(x * result.imageWidth, y * result.imageHeight, z * result.imageWidth)
            }
            val cx = pts.map { it.first }.average().toFloat()
            val cy = pts.map { it.second }.average().toFloat()
            val cz = pts.map { it.third }.average().toFloat()

            val scale = hypot(
                (pts[0].first - pts[10].first).toDouble(),
                (pts[0].second - pts[10].second).toDouble()
            ).toFloat().coerceAtLeast(1f)

            val bs = result.blendshapes.toFloatArray()
            val out = FloatArray(pts.size * 3 + bs.size)
            pts.forEachIndexed { i, (px, py, pz) ->
                out[i * 3] = (px - cx) / scale
                out[i * 3 + 1] = (py - cy) / scale
                out[i * 3 + 2] = (pz - cz) / scale
            }
            System.arraycopy(bs, 0, out, pts.size * 3, bs.size)
            return out
        }

        /**
         * FPS-independent wall-clock resampling: maps timestamped frames onto [targetFrames]
         * uniformly spaced points in time so 15 FPS and 60 FPS cameras produce identical motion speed.
         */
        fun resampleByTimestamps(
            timedFrames: List<Pair<Long, FloatArray>>,
            targetFrames: Int = FRAMES
        ): List<FloatArray> {
            require(timedFrames.isNotEmpty()) { "Timed sequence cannot be empty" }
            if (timedFrames.size == 1) {
                return List(targetFrames) { timedFrames[0].second.copyOf() }
            }
            val tStart = timedFrames.first().first
            val tEnd = timedFrames.last().first
            if (tEnd <= tStart) {
                return LipActivityDetector.resampleSequence(timedFrames.map { it.second }, targetFrames)
            }

            val dim = timedFrames[0].second.size
            val span = (tEnd - tStart).toDouble()
            var cursor = 0
            return List(targetFrames) { k ->
                val targetT = tStart + span * k / (targetFrames - 1).toDouble()
                while (cursor < timedFrames.size - 2 && timedFrames[cursor + 1].first < targetT) {
                    cursor++
                }
                val (t0, f0) = timedFrames[cursor]
                val (t1, f1) = timedFrames[cursor + 1]
                val dt = (t1 - t0).toDouble()
                val alpha = if (dt > 0.0) ((targetT - t0) / dt).toFloat().coerceIn(0f, 1f) else 0f
                FloatArray(dim) { j -> f0[j] * (1f - alpha) + f1[j] * alpha }
            }
        }
    }

    private val timedV1 = mutableListOf<Pair<Long, FloatArray>>()
    private val timedV2 = mutableListOf<Pair<Long, FloatArray>>()
    private var startTimestampMs: Long = 0L

    var isRecording = false
        private set

    var currentLabel = ""
        private set

    val frameCount: Int
        get() = timedV1.size

    fun progress(nowMs: Long): Float {
        if (!isRecording || startTimestampMs == 0L) return 0f
        return ((nowMs - startTimestampMs).toFloat() / CAPTURE_WINDOW_MS.toFloat()).coerceIn(0f, 1f)
    }

    fun start(label: String) {
        timedV1.clear()
        timedV2.clear()
        startTimestampMs = 0L
        currentLabel = label
        isRecording = true
    }

    fun cancel() {
        timedV1.clear()
        timedV2.clear()
        startTimestampMs = 0L
        isRecording = false
    }

    /**
     * Captures wall-clock timestamped frames for [CAPTURE_WINDOW_MS] (1.40s) and resamples to 30 frames.
     * Saves BOTH V1 (80-dim) and V2 (138-dim 3D+Blendshapes) CSV files automatically!
     */
    fun addFrame(result: LipResult): Boolean {
        if (!isRecording) return false
        val ts = result.timestampMs
        if (startTimestampMs == 0L) startTimestampMs = ts

        timedV1.add(ts to normalize(result))
        timedV2.add(ts to normalizeV2(result))

        val elapsed = ts - startTimestampMs
        if (elapsed < CAPTURE_WINDOW_MS && timedV1.size < 120) return false
        if (timedV1.size < 10) return false

        isRecording = false
        val seqV1 = resampleByTimestamps(timedV1, FRAMES)
        val seqV2 = resampleByTimestamps(timedV2, FRAMES)
        saveRow(getCsvFile(), seqV1)
        saveRow(getV2CsvFile(), seqV2)
        timedV1.clear()
        timedV2.clear()
        startTimestampMs = 0L
        return true
    }

    fun getCsvFile(): File {
        val dir = context.getExternalFilesDir(null) ?: context.filesDir
        return File(dir, FILE_NAME_V1)
    }

    fun getV2CsvFile(): File {
        val dir = context.getExternalFilesDir(null) ?: context.filesDir
        return File(dir, FILE_NAME_V2)
    }

    private fun saveRow(file: File, seq: List<FloatArray>) {
        val values = seq.flatMap { it.asList() }
            .joinToString(",") { String.format(Locale.US, "%.4f", it) }
        file.appendText("$currentLabel,$values\n")
    }

    fun deleteLastSample(): String? {
        val removed = removeLastLine(getCsvFile())
        removeLastLine(getV2CsvFile())
        return removed
    }

    private fun removeLastLine(file: File): String? {
        if (!file.exists()) return null
        val lines = file.readLines().filter { it.isNotBlank() }.toMutableList()
        if (lines.isEmpty()) return null
        val removed = lines.removeAt(lines.lastIndex)
        val removedLabel = removed.substringBefore(",")
        val content = if (lines.isEmpty()) "" else lines.joinToString("\n") + "\n"
        file.writeText(content)
        return removedLabel
    }

    fun sampleCount(label: String): Int {
        val file = getCsvFile()
        if (!file.exists()) return 0
        return file.readLines().count { it.startsWith("$label,") }
    }

    fun allSampleCounts(): Map<String, Int> {
        val file = getCsvFile()
        if (!file.exists()) return emptyMap()
        val counts = mutableMapOf<String, Int>()
        file.forEachLine { line ->
            val comma = line.indexOf(',')
            if (comma > 0) {
                val label = line.substring(0, comma)
                counts[label] = (counts[label] ?: 0) + 1
            }
        }
        return counts
    }

    fun totalSampleCount(): Int = allSampleCounts().values.sum()
}
