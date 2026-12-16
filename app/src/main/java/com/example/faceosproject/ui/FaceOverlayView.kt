package com.example.faceosproject.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import com.example.faceosproject.ipc.IpcPipelineResult
import kotlin.math.max
import kotlin.math.min

/**
 * 人脸检测框 / 关键点 / 活体与识别结果的叠加层。
 *
 * 坐标映射：
 * - 服务端返回的框坐标基于“已转正”的图像（imageWidth x imageHeight）；
 * - PreviewView 使用 FIT_CENTER，与本层采用相同的等比缩放 + 居中偏移；
 * - 前摄预览是镜像的，因此 x 坐标需要在可视区域内做一次水平翻转。
 */
class FaceOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private var result: IpcPipelineResult? = null
    private var mirror = true

    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 4f
        color = Color.parseColor("#00E5FF")
    }
    private val landmarkPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.parseColor("#FFD54F")
    }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 34f
        typeface = android.graphics.Typeface.MONOSPACE
    }
    private val statusPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#B0BEC5")
        textSize = 28f
        typeface = android.graphics.Typeface.MONOSPACE
    }

    fun updateResult(newResult: IpcPipelineResult?) {
        result = newResult
        invalidate()
    }

    fun setMirrorEnabled(enabled: Boolean) {
        mirror = enabled
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val data = result ?: return
        if (!data.detection.hasFace || width == 0 || height == 0) return

        val imgW = data.imageWidth.coerceAtLeast(1).toFloat()
        val imgH = data.imageHeight.coerceAtLeast(1).toFloat()
        val scale = min(width / imgW, height / imgH)
        val offsetX = (width - imgW * scale) / 2f
        val offsetY = (height - imgH * scale) / 2f

        fun mapX(x: Float): Float =
            if (mirror) width - (offsetX + x * scale) else offsetX + x * scale

        fun mapY(y: Float): Float = offsetY + y * scale

        val det = data.detection
        val left = min(mapX(det.x1), mapX(det.x2))
        val right = max(mapX(det.x1), mapX(det.x2))
        val top = mapY(det.y1)
        val bottom = mapY(det.y2)

        boxPaint.color = when {
            !data.liveness.isLive -> Color.parseColor("#FF5252")
            data.recognition.isKnown -> Color.parseColor("#69F0AE")
            else -> Color.parseColor("#00E5FF")
        }
        canvas.drawRect(RectF(left, top, right, bottom), boxPaint)

        for (i in 0 until 5) {
            val x = mapX(det.landmarks[i * 2])
            val y = mapY(det.landmarks[i * 2 + 1])
            canvas.drawCircle(x, y, 5f, landmarkPaint)
        }

        val lines = mutableListOf<String>()
        lines.add("conf ${"%.2f".format(det.confidence)}  ${det.detectionLatency}ms")
        if (data.liveness.liveScore > 0f || data.liveness.attackScore > 0f) {
            val live = if (data.liveness.isLive) "LIVE" else "ATTACK"
            lines.add(
                "$live ${"%.2f".format(data.liveness.liveScore)}" +
                        if (data.liveness.attackType.isNotEmpty()) "  ${data.liveness.attackType}" else ""
            )
        }
        if (data.recognition.similarity > 0f) {
            val who = if (data.recognition.isKnown) data.recognition.name else "未知(拒识)"
            lines.add("$who  ${"%.2f".format(data.recognition.similarity)}")
        }
        if (data.faceCount > 1) {
            lines.add("仅处理置信度最高的 1 张（共 ${data.faceCount} 张）")
        }

        var textY = top - 12f
        for (i in lines.indices.reversed()) {
            if (textY < textPaint.textSize) break
            canvas.drawText(lines[i], left, textY, textPaint)
            textY -= textPaint.textSize + 6f
        }

        // 左上角时延（摄像头回调 -> 服务返回），用于现场演示 I/O 时间线
        canvas.drawText(
            "cap→exit ${data.serviceExitTime - data.captureTime}ms  pipeline ${data.pipelineLatency}ms",
            20f,
            40f,
            statusPaint
        )
    }
}
