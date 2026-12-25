package com.example.lipreadingtr

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import kotlin.math.max
import kotlin.math.min

class LipOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    enum class VisualState {
        IDLE,
        COUNTDOWN,
        LISTENING,
        RECORDING,
        DETECTED
    }

    private var visualState = VisualState.IDLE
    private var countdownNumber: Int = 0
    private var captureProgress: Float = 0f
    private var result: LipResult? = null
    private var useFillCenter: Boolean = true

    private val outerGlowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 11f
        strokeJoin = Paint.Join.ROUND
        strokeCap = Paint.Cap.ROUND
    }

    private val outerStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 3.5f
        strokeJoin = Paint.Join.ROUND
        strokeCap = Paint.Cap.ROUND
    }

    private val innerFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val innerStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.2f
        strokeJoin = Paint.Join.ROUND
    }

    private val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val bracketPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 3f
        strokeCap = Paint.Cap.ROUND
    }

    private val countdownBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(150, 10, 14, 23)
        style = Paint.Style.FILL
    }

    private val countdownRingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 8f
        strokeCap = Paint.Cap.ROUND
    }

    private val countdownTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 112f
        textAlign = Paint.Align.CENTER
        isFakeBoldText = true
    }

    private val outerPath = Path()
    private val innerPath = Path()
    private val ringRect = RectF()

    fun setResult(newResult: LipResult?) {
        result = newResult
        invalidate()
    }

    fun setVisualState(state: VisualState, progress: Float = 0f) {
        visualState = state
        captureProgress = progress.coerceIn(0f, 1f)
        if (state != VisualState.COUNTDOWN) {
            countdownNumber = 0
        }
        invalidate()
    }

    fun setCountdown(number: Int) {
        countdownNumber = number
        visualState = if (number > 0) VisualState.COUNTDOWN else VisualState.IDLE
        invalidate()
    }

    private fun accentColor(): Int = when (visualState) {
        VisualState.IDLE -> Color.rgb(0, 229, 255)        // Electric Cyan
        VisualState.COUNTDOWN -> Color.rgb(255, 179, 0)   // Warm Amber
        VisualState.LISTENING -> Color.rgb(0, 230, 118)   // Neon Emerald
        VisualState.RECORDING -> Color.rgb(255, 64, 129)  // Vivid Coral
        VisualState.DETECTED -> Color.rgb(105, 240, 174)  // Bright Mint
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        val accent = accentColor()
        val r = result
        if (r != null && r.imageWidth > 0 && r.imageHeight > 0 && r.points.size >= 40) {
            drawLipMesh(canvas, r, accent)
        }

        if (countdownNumber > 0) {
            drawCountdownOverlay(canvas, accent)
        }
    }

    private fun drawLipMesh(canvas: Canvas, r: LipResult, accent: Int) {
        val scale = if (useFillCenter) {
            max(width.toFloat() / r.imageWidth, height.toFloat() / r.imageHeight)
        } else {
            min(width.toFloat() / r.imageWidth, height.toFloat() / r.imageHeight)
        }
        val offsetX = (width - r.imageWidth * scale) / 2f
        val offsetY = (height - r.imageHeight * scale) / 2f

        val xs = FloatArray(40)
        val ys = FloatArray(40)
        var minX = Float.MAX_VALUE
        var maxX = -Float.MAX_VALUE
        var minY = Float.MAX_VALUE
        var maxY = -Float.MAX_VALUE

        for (i in 0 until 40) {
            val (nx, ny) = r.points[i]
            val sx = offsetX + nx * r.imageWidth * scale
            val sy = offsetY + ny * r.imageHeight * scale
            xs[i] = sx
            ys[i] = sy
            if (sx < minX) minX = sx
            if (sx > maxX) maxX = sx
            if (sy < minY) minY = sy
            if (sy > maxY) maxY = sy
        }

        // Outer lip polygon (0..19)
        outerPath.reset()
        outerPath.moveTo(xs[0], ys[0])
        for (i in 1 until 20) outerPath.lineTo(xs[i], ys[i])
        outerPath.close()

        // Inner lip polygon (20..39)
        innerPath.reset()
        innerPath.moveTo(xs[20], ys[20])
        for (i in 21 until 40) innerPath.lineTo(xs[i], ys[i])
        innerPath.close()

        val red = Color.red(accent)
        val green = Color.green(accent)
        val blue = Color.blue(accent)

        // Subtle mouth fill proportional to openness
        val fillAlpha = (32 + (r.openness * 260f).toInt()).coerceIn(28, 120)
        innerFillPaint.color = Color.argb(fillAlpha, red, green, blue)
        canvas.drawPath(innerPath, innerFillPaint)

        // Neon glow + crisp outer contour
        outerGlowPaint.color = Color.argb(70, red, green, blue)
        outerStrokePaint.color = accent
        canvas.drawPath(outerPath, outerGlowPaint)
        canvas.drawPath(outerPath, outerStrokePaint)

        // Crisp inner contour
        innerStrokePaint.color = Color.argb(215, 255, 255, 255)
        canvas.drawPath(innerPath, innerStrokePaint)

        // Landmark micro-nodes (key anchors slightly brighter)
        for (i in 0 until 40) {
            val isAnchor = i == 0 || i == 10 || i == 5 || i == 15 || i == 25 || i == 35
            dotPaint.color = if (isAnchor) Color.WHITE else Color.argb(210, red, green, blue)
            canvas.drawCircle(xs[i], ys[i], if (isAnchor) 4.5f else 2.6f, dotPaint)
        }

        // Sci-fi corner brackets framing the mouth region
        val padX = max(24f, (maxX - minX) * 0.28f)
        val padY = max(22f, (maxY - minY) * 0.55f)
        val l = minX - padX
        val t = minY - padY
        val ri = maxX + padX
        val b = maxY + padY
        val len = min(26f, (ri - l) * 0.22f)

        bracketPaint.color = Color.argb(170, red, green, blue)
        // Top-left
        canvas.drawLine(l, t + len, l, t, bracketPaint)
        canvas.drawLine(l, t, l + len, t, bracketPaint)
        // Top-right
        canvas.drawLine(ri - len, t, ri, t, bracketPaint)
        canvas.drawLine(ri, t, ri, t + len, bracketPaint)
        // Bottom-left
        canvas.drawLine(l, b - len, l, b, bracketPaint)
        canvas.drawLine(l, b, l + len, b, bracketPaint)
        // Bottom-right
        canvas.drawLine(ri - len, b, ri, b, bracketPaint)
        canvas.drawLine(ri, b, ri, b - len, bracketPaint)

        // Capture progress bar directly below mouth reticle when recording/listening
        if (captureProgress > 0f && (visualState == VisualState.RECORDING || visualState == VisualState.LISTENING)) {
            val barY = b + 14f
            outerGlowPaint.strokeWidth = 6f
            outerGlowPaint.color = Color.argb(80, 255, 255, 255)
            canvas.drawLine(l, barY, ri, barY, outerGlowPaint)
            outerGlowPaint.color = accent
            canvas.drawLine(l, barY, l + (ri - l) * captureProgress, barY, outerGlowPaint)
            outerGlowPaint.strokeWidth = 11f
        }
    }

    private fun drawCountdownOverlay(canvas: Canvas, accent: Int) {
        val cx = width / 2f
        val cy = height * 0.42f
        val radius = 84f
        canvas.drawCircle(cx, cy, radius, countdownBgPaint)
        countdownRingPaint.color = accent
        ringRect.set(cx - radius, cy - radius, cx + radius, cy + radius)
        canvas.drawArc(ringRect, -90f, 360f * (countdownNumber / 3f), false, countdownRingPaint)

        val textY = cy - (countdownTextPaint.descent() + countdownTextPaint.ascent()) / 2f
        canvas.drawText(countdownNumber.toString(), cx, textY, countdownTextPaint)
    }
}
