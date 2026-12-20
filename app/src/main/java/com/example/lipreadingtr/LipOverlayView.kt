package com.example.lipreadingtr

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View
import kotlin.math.min

class LipOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.GREEN
        style = Paint.Style.FILL
    }

    private var result: LipResult? = null

    fun setResult(newResult: LipResult?) {
        result = newResult
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val r = result ?: return
        if (r.imageWidth <= 0 || r.imageHeight <= 0) return

        val scale = min(
            width.toFloat() / r.imageWidth,
            height.toFloat() / r.imageHeight
        )
        val offsetX = (width - r.imageWidth * scale) / 2f
        val offsetY = (height - r.imageHeight * scale) / 2f

        for ((x, y) in r.points) {
            canvas.drawCircle(
                offsetX + x * r.imageWidth * scale,
                offsetY + y * r.imageHeight * scale,
                5f,
                paint
            )
        }
    }
}