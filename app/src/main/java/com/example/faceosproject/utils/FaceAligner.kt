package com.example.faceosproject.utils

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import com.example.faceosproject.data.Landmarks

/**
 * 基于 5 个关键点的相似变换（Umeyama 最小二乘）完成人脸对齐。
 * 输入为“已转正”的整帧图像及该坐标系下的关键点，输出固定尺寸的 112x112 对齐人脸。
 * 注意：必须使用 Canvas.drawBitmap(src, matrix, paint) 把源图按矩阵“画进”目标尺寸位图，
 * 不能对整帧调用 Bitmap.createBitmap(..., matrix, ...)，否则得到的是整帧变换后的裁剪，而不是标准人脸图。
 */
object FaceAligner {

    private val referencePoints = floatArrayOf(
        38.2946f, 51.6963f,
        73.5318f, 51.5014f,
        56.0252f, 71.7366f,
        41.5493f, 92.3655f,
        70.7299f, 92.2041f
    )

    private const val TEMPLATE_SIZE = 112

    fun alignFace(bitmap: Bitmap, landmarks: Landmarks, targetSize: Int = 112): Bitmap {
        val srcPoints = FloatArray(10)
        for (i in 0 until 5) {
            srcPoints[i * 2] = landmarks.points[i][0]
            srcPoints[i * 2 + 1] = landmarks.points[i][1]
        }

        val scale = targetSize / TEMPLATE_SIZE.toFloat()
        val dstPoints = FloatArray(10) { referencePoints[it] * scale }

        val matrix = estimateAffinePartial2D(srcPoints, dstPoints)

        val output = Bitmap.createBitmap(targetSize, targetSize, Bitmap.Config.ARGB_8888)
        output.eraseColor(Color.BLACK)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        Canvas(output).drawBitmap(bitmap, matrix, paint)
        return output
    }

    private fun estimateAffinePartial2D(src: FloatArray, dst: FloatArray): Matrix {
        val matrix = Matrix()

        val srcMeanX = (src[0] + src[2] + src[4] + src[6] + src[8]) / 5f
        val srcMeanY = (src[1] + src[3] + src[5] + src[7] + src[9]) / 5f
        val dstMeanX = (dst[0] + dst[2] + dst[4] + dst[6] + dst[8]) / 5f
        val dstMeanY = (dst[1] + dst[3] + dst[5] + dst[7] + dst[9]) / 5f

        var num = 0f
        var den = 0f
        var srcRadiusSq = 0f
        var dstRadiusSq = 0f

        for (i in 0 until 5) {
            val sx = src[i * 2] - srcMeanX
            val sy = src[i * 2 + 1] - srcMeanY
            val dx = dst[i * 2] - dstMeanX
            val dy = dst[i * 2 + 1] - dstMeanY

            num += sx * dy - sy * dx
            den += sx * dx + sy * dy
            srcRadiusSq += sx * sx + sy * sy
            dstRadiusSq += dx * dx + dy * dy
        }

        if (srcRadiusSq <= 1e-6f || dstRadiusSq <= 1e-6f) return matrix

        val cosA = den / Math.sqrt((den * den + num * num).toDouble()).toFloat()
        val sinA = num / Math.sqrt((den * den + num * num).toDouble()).toFloat()
        val s = Math.sqrt((dstRadiusSq / srcRadiusSq).toDouble()).toFloat()

        val tx = dstMeanX - s * (cosA * srcMeanX - sinA * srcMeanY)
        val ty = dstMeanY - s * (sinA * srcMeanX + cosA * srcMeanY)

        matrix.setValues(
            floatArrayOf(
                s * cosA, -s * sinA, tx,
                s * sinA, s * cosA, ty,
                0f, 0f, 1f
            )
        )
        return matrix
    }
}
