package com.example.lipreadingtr

import android.content.Context
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

data class Prediction(
    val label: String,
    val confidence: Float,
    val ranking: List<Pair<String, Float>>
)

class LipClassifier(context: Context) {

    companion object {
        private const val MODEL_FILE = "lip_model.tflite"
        private const val LABELS_FILE = "labels.txt"
        private const val FEATURES = 80
    }

    val labels: List<String> = context.assets.open(LABELS_FILE)
        .bufferedReader()
        .readLines()
        .map { it.trim() }
        .filter { it.isNotEmpty() }

    private val interpreter: Interpreter = Interpreter(loadModel(context))

    private fun loadModel(context: Context): MappedByteBuffer {
        val fd = context.assets.openFd(MODEL_FILE)
        FileInputStream(fd.fileDescriptor).use { stream ->
            return stream.channel.map(
                FileChannel.MapMode.READ_ONLY,
                fd.startOffset,
                fd.declaredLength
            )
        }
    }

    fun classify(frames: List<FloatArray>): Prediction {
        require(frames.size == DataRecorder.FRAMES) {
            "Tam ${DataRecorder.FRAMES} kare gerekli, ${frames.size} geldi"
        }
        require(frames.all { it.size == FEATURES }) { "Her kare $FEATURES sayı içermeli" }

        val input = Array(1) { Array(DataRecorder.FRAMES) { t -> frames[t] } }
        val output = Array(1) { FloatArray(labels.size) }
        interpreter.run(input, output)

        val ranking = labels.zip(output[0].toList())
            .sortedByDescending { it.second }

        return Prediction(
            label = ranking[0].first,
            confidence = ranking[0].second,
            ranking = ranking
        )
    }

    fun close() {
        interpreter.close()
    }
}