package com.example.lipreadingtr

import android.content.Context
import java.io.File
import java.util.Locale
import kotlin.math.hypot


class DataRecorder(private val context: Context) {

    companion object {
        const val FRAMES = 30
        private const val FILE_NAME = "lip_data.csv"
    }

    private val frames = mutableListOf<FloatArray>()

    var isRecording = false
        private set

    var currentLabel = ""
        private set

    val frameCount: Int
        get() = frames.size

    fun start(label: String) {
        frames.clear()
        currentLabel = label
        isRecording = true
    }

    fun cancel() {
        frames.clear()
        isRecording = false
    }

    fun addFrame(result: LipResult): Boolean {
        if (!isRecording) return false
        frames.add(normalize(result))
        if (frames.size < FRAMES) return false

        isRecording = false
        save()
        return true
    }

    private fun normalize(result: LipResult): FloatArray {
        val pts = result.points.map { (x, y) ->
            x * result.imageWidth to y * result.imageHeight
        }
        val cx = pts.map { it.first }.average().toFloat()
        val cy = pts.map { it.second }.average().toFloat()

        // Dış dudağın sol ve sağ köşeleri (listedeki 0. ve 10. nokta)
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

    private fun csvFile(): File {
        val dir = context.getExternalFilesDir(null) ?: context.filesDir
        return File(dir, FILE_NAME)
    }

    private fun save() {
        val values = frames.flatMap { it.asList() }
            .joinToString(",") { String.format(Locale.US, "%.4f", it) }
        csvFile().appendText("$currentLabel,$values\n")
        frames.clear()
    }

    fun sampleCount(label: String): Int {
        val file = csvFile()
        if (!file.exists()) return 0
        return file.readLines().count { it.startsWith("$label,") }
    }
}