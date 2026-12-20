package com.example.lipreadingtr

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.SystemClock
import androidx.camera.core.ImageProxy
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult
import kotlin.math.hypot

data class LipResult(

    val points: List<Pair<Float, Float>>,
    val openness: Float,
    val imageWidth: Int,
    val imageHeight: Int
)

class LipLandmarkerHelper(
    context: Context,
    private val onResult: (LipResult?) -> Unit,
    private val onError: (String) -> Unit
) {

    companion object {
        private const val MODEL_PATH = "face_landmarker.task"

        private val OUTER_LIP = intArrayOf(
            61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
            291, 409, 270, 269, 267, 0, 37, 39, 40, 185
        )

        private val INNER_LIP = intArrayOf(
            78, 95, 88, 178, 87, 14, 317, 402, 318, 324,
            308, 415, 310, 311, 312, 13, 82, 81, 80, 191
        )

        val LIP_INDICES: IntArray = OUTER_LIP + INNER_LIP

        private const val UPPER_INNER = 13
        private const val LOWER_INNER = 14
        private const val LEFT_CORNER = 78
        private const val RIGHT_CORNER = 308
    }

    private var faceLandmarker: FaceLandmarker? = null

    init {
        try {
            val baseOptions = BaseOptions.builder()
                .setModelAssetPath(MODEL_PATH)
                .build()

            val options = FaceLandmarker.FaceLandmarkerOptions.builder()
                .setBaseOptions(baseOptions)
                .setRunningMode(RunningMode.LIVE_STREAM)
                .setNumFaces(1)
                .setResultListener { result, input ->
                    handleResult(result, input.width, input.height)
                }
                .setErrorListener { e -> onError(e.message ?: "Bilinmeyen hata") }
                .build()

            faceLandmarker = FaceLandmarker.createFromOptions(context, options)
        } catch (e: UnsatisfiedLinkError) {
            onError("Bu cihaz MediaPipe'ı desteklemiyor (emülatör olabilir). Gerçek telefonda dene.")
        } catch (e: Throwable) {
            onError("Model yüklenemedi: ${e.message}")
        }
    }

    fun detectAsync(imageProxy: ImageProxy, isFrontCamera: Boolean) {
        val landmarker = faceLandmarker
        if (landmarker == null) {
            imageProxy.close()
            return
        }

        try {
            val bitmap = imageProxy.toBitmap()
            val matrix = Matrix().apply {
                postRotate(imageProxy.imageInfo.rotationDegrees.toFloat())
                if (isFrontCamera) {
                    postScale(-1f, 1f, bitmap.width / 2f, bitmap.height / 2f)
                }
            }
            val rotated = Bitmap.createBitmap(
                bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true
            )
            val mpImage = BitmapImageBuilder(rotated).build()
            landmarker.detectAsync(mpImage, SystemClock.uptimeMillis())
        } catch (e: Exception) {
            onError("Kare işlenemedi: ${e.message}")
        } finally {
            imageProxy.close()
        }
    }

    private fun handleResult(result: FaceLandmarkerResult, imageWidth: Int, imageHeight: Int) {
        if (result.faceLandmarks().isEmpty()) {
            onResult(null)
            return
        }

        val landmarks = result.faceLandmarks()[0]
        val points = LIP_INDICES.map { i -> landmarks[i].x() to landmarks[i].y() }

        val upper = landmarks[UPPER_INNER]
        val lower = landmarks[LOWER_INNER]
        val left = landmarks[LEFT_CORNER]
        val right = landmarks[RIGHT_CORNER]

        val height = hypot(
            (upper.x() - lower.x()).toDouble(),
            (upper.y() - lower.y()).toDouble()
        )
        val width = hypot(
            (left.x() - right.x()).toDouble(),
            (left.y() - right.y()).toDouble()
        )
        val openness = if (width > 0) (height / width).toFloat() else 0f

        onResult(LipResult(points, openness, imageWidth, imageHeight))
    }

    fun close() {
        faceLandmarker?.close()
        faceLandmarker = null
    }
}