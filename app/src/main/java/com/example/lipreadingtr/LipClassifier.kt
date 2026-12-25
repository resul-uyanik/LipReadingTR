package com.example.lipreadingtr

import android.content.Context
import android.os.SystemClock
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

data class Prediction(
    val label: String,
    val confidence: Float,
    val margin: Float,
    val isConfident: Boolean,
    val inferenceTimeMs: Long,
    val ranking: List<Pair<String, Float>>,
    val embedding: FloatArray? = null,
    val usedPersonalization: Boolean = false
)

class LipClassifier(context: Context) {

    companion object {
        private const val MODEL_FILE = "lip_model.tflite"
        private const val LABELS_FILE = "labels.txt"
        private const val FEATURES = 80
        const val DEFAULT_MIN_CONFIDENCE = 0.50f
        const val DEFAULT_MIN_MARGIN = 0.14f
    }

    val labels: List<String> = context.assets.open(LABELS_FILE)
        .bufferedReader()
        .readLines()
        .map { it.trim() }
        .filter { it.isNotEmpty() }

    private val lock = Any()
    private val interpreter: Interpreter = Interpreter(
        loadModel(context),
        Interpreter.Options().apply {
            setNumThreads(2)
        }
    )

    private val probsOutputIndex: Int
    private val embeddingOutputIndex: Int

    val supportsEmbedding: Boolean
        get() = embeddingOutputIndex >= 0

    init {
        var pIdx = 0
        var eIdx = -1
        for (i in 0 until interpreter.outputTensorCount) {
            val shape = interpreter.getOutputTensor(i).shape()
            val lastDim = shape.lastOrNull() ?: 0
            if (lastDim == labels.size) {
                pIdx = i
            } else if (lastDim == PersonalCalibrator.EMBEDDING_DIM) {
                eIdx = i
            }
        }
        probsOutputIndex = pIdx
        embeddingOutputIndex = eIdx
    }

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

    fun extractEmbedding(frames: List<FloatArray>): FloatArray? {
        if (!supportsEmbedding) return null
        val (_, emb, _) = runRawInference(frames)
        return emb
    }

    fun classify(
        frames: List<FloatArray>,
        minConfidence: Float = DEFAULT_MIN_CONFIDENCE,
        minMargin: Float = DEFAULT_MIN_MARGIN,
        calibrator: PersonalCalibrator? = null
    ): Prediction {
        val (probs, embedding, elapsedMs) = runRawInference(frames)

        val baseRanking = labels.zip(probs.toList()).sortedByDescending { it.second }
        val usePersonal = calibrator != null && calibrator.hasPrototypes() && embedding != null
        val finalRanking = if (usePersonal) {
            calibrator!!.fusePredictions(baseRanking, embedding)
        } else {
            baseRanking
        }

        val top1 = finalRanking[0].second
        val top2 = if (finalRanking.size > 1) finalRanking[1].second else 0f
        val margin = top1 - top2
        val confident = top1 >= minConfidence && margin >= minMargin

        return Prediction(
            label = finalRanking[0].first,
            confidence = top1,
            margin = margin,
            isConfident = confident,
            inferenceTimeMs = elapsedMs,
            ranking = finalRanking,
            embedding = embedding,
            usedPersonalization = usePersonal
        )
    }

    private fun runRawInference(frames: List<FloatArray>): Triple<FloatArray, FloatArray?, Long> {
        require(frames.size == DataRecorder.FRAMES) {
            "Tam ${DataRecorder.FRAMES} kare gerekli, ${frames.size} geldi"
        }
        require(frames.all { it.size == FEATURES }) { "Her kare $FEATURES sayı içermeli" }

        val input = Array(1) { Array(DataRecorder.FRAMES) { t -> frames[t] } }
        val probsOut = Array(1) { FloatArray(labels.size) }
        val embOut = if (supportsEmbedding) Array(1) { FloatArray(PersonalCalibrator.EMBEDDING_DIM) } else null

        val outputs = mutableMapOf<Int, Any>(probsOutputIndex to probsOut)
        if (supportsEmbedding && embOut != null) {
            outputs[embeddingOutputIndex] = embOut
        }

        val t0 = SystemClock.elapsedRealtime()
        synchronized(lock) {
            interpreter.runForMultipleInputsOutputs(arrayOf(input), outputs)
        }
        val elapsedMs = (SystemClock.elapsedRealtime() - t0).coerceAtLeast(1L)

        return Triple(probsOut[0], embOut?.get(0), elapsedMs)
    }

    fun close() {
        synchronized(lock) {
            interpreter.close()
        }
    }
}
