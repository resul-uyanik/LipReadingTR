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

data class MouthBlendshapes(
    val jawOpen: Float = 0f,
    val mouthClose: Float = 0f,
    val mouthFunnel: Float = 0f,
    val mouthPucker: Float = 0f,
    val mouthLeft: Float = 0f,
    val mouthRight: Float = 0f,
    val mouthSmileLeft: Float = 0f,
    val mouthSmileRight: Float = 0f,
    val mouthFrownLeft: Float = 0f,
    val mouthFrownRight: Float = 0f,
    val mouthPressLeft: Float = 0f,
    val mouthPressRight: Float = 0f,
    val mouthLowerDownLeft: Float = 0f,
    val mouthLowerDownRight: Float = 0f,
    val mouthUpperUpLeft: Float = 0f,
    val mouthUpperUpRight: Float = 0f,
    val mouthRollLower: Float = 0f,
    val mouthRollUpper: Float = 0f,
    val eyeBlinkLeft: Float = 0f,
    val eyeBlinkRight: Float = 0f
) {
    val smileAvg: Float get() = (mouthSmileLeft + mouthSmileRight) * 0.5f
    val pressAvg: Float get() = (mouthPressLeft + mouthPressRight) * 0.5f

    fun toFloatArray(): FloatArray = floatArrayOf(
        jawOpen, mouthClose, mouthFunnel, mouthPucker,
        mouthLeft, mouthRight, mouthSmileLeft, mouthSmileRight,
        mouthFrownLeft, mouthFrownRight, mouthPressLeft, mouthPressRight,
        mouthLowerDownLeft, mouthLowerDownRight, mouthUpperUpLeft, mouthUpperUpRight,
        mouthRollLower, mouthRollUpper
    )

    companion object {
        const val DIM = 18

        fun fromMap(map: Map<String, Float>): MouthBlendshapes = MouthBlendshapes(
            jawOpen = map["jawOpen"] ?: 0f,
            mouthClose = map["mouthClose"] ?: 0f,
            mouthFunnel = map["mouthFunnel"] ?: 0f,
            mouthPucker = map["mouthPucker"] ?: 0f,
            mouthLeft = map["mouthLeft"] ?: 0f,
            mouthRight = map["mouthRight"] ?: 0f,
            mouthSmileLeft = map["mouthSmileLeft"] ?: 0f,
            mouthSmileRight = map["mouthSmileRight"] ?: 0f,
            mouthFrownLeft = map["mouthFrownLeft"] ?: 0f,
            mouthFrownRight = map["mouthFrownRight"] ?: 0f,
            mouthPressLeft = map["mouthPressLeft"] ?: 0f,
            mouthPressRight = map["mouthPressRight"] ?: 0f,
            mouthLowerDownLeft = map["mouthLowerDownLeft"] ?: 0f,
            mouthLowerDownRight = map["mouthLowerDownRight"] ?: 0f,
            mouthUpperUpLeft = map["mouthUpperUpLeft"] ?: 0f,
            mouthUpperUpRight = map["mouthUpperUpRight"] ?: 0f,
            mouthRollLower = map["mouthRollLower"] ?: 0f,
            mouthRollUpper = map["mouthRollUpper"] ?: 0f,
            eyeBlinkLeft = map["eyeBlinkLeft"] ?: 0f,
            eyeBlinkRight = map["eyeBlinkRight"] ?: 0f
        )
    }
}

data class LipResult(
    val points: List<Pair<Float, Float>>,
    val openness: Float,
    val imageWidth: Int,
    val imageHeight: Int,
    val mouthWidthPx: Float = 0f,
    val points3d: List<Triple<Float, Float, Float>> = emptyList(),
    val blendshapes: MouthBlendshapes = MouthBlendshapes(),
    val timestampMs: Long = 0L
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
    private var lastTimestampMs = 0L

    init {
        try {
            val baseOptions = BaseOptions.builder()
                .setModelAssetPath(MODEL_PATH)
                .build()

            val options = FaceLandmarker.FaceLandmarkerOptions.builder()
                .setBaseOptions(baseOptions)
                .setRunningMode(RunningMode.LIVE_STREAM)
                .setNumFaces(1)
                .setOutputFaceBlendshapes(true)
                .setMinFaceDetectionConfidence(0.5f)
                .setMinFacePresenceConfidence(0.5f)
                .setMinTrackingConfidence(0.5f)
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

        var rawBitmap: Bitmap? = null
        try {
            rawBitmap = imageProxy.toBitmap()
            val matrix = Matrix().apply {
                postRotate(imageProxy.imageInfo.rotationDegrees.toFloat())
                if (isFrontCamera) {
                    postScale(-1f, 1f, rawBitmap.width / 2f, rawBitmap.height / 2f)
                }
            }
            val rotated = Bitmap.createBitmap(
                rawBitmap, 0, 0, rawBitmap.width, rawBitmap.height, matrix, true
            )
            if (rotated !== rawBitmap) {
                rawBitmap.recycle()
                rawBitmap = null
            }

            val now = SystemClock.uptimeMillis()
            val ts = if (now <= lastTimestampMs) lastTimestampMs + 1L else now
            lastTimestampMs = ts

            val mpImage = BitmapImageBuilder(rotated).build()
            landmarker.detectAsync(mpImage, ts)
        } catch (e: Exception) {
            onError("Kare işlenemedi: ${e.message}")
        } finally {
            rawBitmap?.recycle()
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
        val points3d = LIP_INDICES.map { i ->
            Triple(landmarks[i].x(), landmarks[i].y(), landmarks[i].z())
        }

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

        val outerLeft = landmarks[OUTER_LIP[0]]
        val outerRight = landmarks[OUTER_LIP[10]]
        val mouthWidthPx = hypot(
            ((outerLeft.x() - outerRight.x()) * imageWidth).toDouble(),
            ((outerLeft.y() - outerRight.y()) * imageHeight).toDouble()
        ).toFloat()

        val bsOpt = result.faceBlendshapes()
        val blendshapes = if (bsOpt.isPresent && bsOpt.get().isNotEmpty()) {
            val map = HashMap<String, Float>(64)
            for (cat in bsOpt.get()[0]) {
                map[cat.categoryName()] = cat.score()
            }
            MouthBlendshapes.fromMap(map)
        } else {
            MouthBlendshapes()
        }

        onResult(
            LipResult(
                points = points,
                openness = openness,
                imageWidth = imageWidth,
                imageHeight = imageHeight,
                mouthWidthPx = mouthWidthPx,
                points3d = points3d,
                blendshapes = blendshapes,
                timestampMs = SystemClock.uptimeMillis()
            )
        )
    }

    fun close() {
        faceLandmarker?.close()
        faceLandmarker = null
    }
}
