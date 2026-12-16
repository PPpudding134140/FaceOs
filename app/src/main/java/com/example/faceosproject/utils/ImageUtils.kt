package com.example.faceosproject.utils

import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.Rect
import androidx.camera.core.ImageProxy
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

object ImageUtils {

    fun imageProxyToBitmap(image: ImageProxy): Bitmap {
        val yuv = YuvUtils.yuv420ToNv21(
            image.planes,
            image.width,
            image.height
        )

        val bitmap = Bitmap.createBitmap(image.width, image.height, Bitmap.Config.ARGB_8888)
        YuvUtils.nv21ToBitmap(yuv, image.width, image.height, bitmap)
        return bitmap
    }

    /**
     * NV21 解码为 Bitmap 并按摄像头旋转角度转正。
     * 前摄在竖屏手机上通常输出 640x480（横向），rotationDegrees=90/270，
     * 必须先转正再送模型，检测框坐标才能与预览画面一致。
     */
    fun nv21ToUprightBitmap(nv21: ByteArray, width: Int, height: Int, rotation: Int): Bitmap {
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        YuvUtils.nv21ToBitmap(nv21, width, height, bitmap)
        if (rotation % 360 == 0) return bitmap
        val rotated = rotateBitmap(bitmap, rotation.toFloat())
        if (rotated !== bitmap) bitmap.recycle()
        return rotated
    }

    /**
     * 把 Bitmap 转换成 NCHW(或 NHWC) 的浮点输入缓冲。
     * mean/std 语义：needNormalize=true 时按 (v/255-mean)/std 归一化，
     * 否则按 (v-mean)/std 计算（SCRFD 使用 (v-127.5)/128 的原始像素缩放）。
     */
    fun bitmapToFloatBuffer(
        bitmap: Bitmap,
        targetWidth: Int,
        targetHeight: Int,
        mean: FloatArray = floatArrayOf(0f, 0f, 0f),
        std: FloatArray = floatArrayOf(1f, 1f, 1f),
        isNCHW: Boolean = true,
        needNormalize: Boolean = true,
        isBGR: Boolean = false
    ): FloatBuffer {
        val resized = Bitmap.createScaledBitmap(bitmap, targetWidth, targetHeight, true)
        val pixels = IntArray(targetWidth * targetHeight)
        resized.getPixels(pixels, 0, targetWidth, 0, 0, targetWidth, targetHeight)

        val planeSize = targetWidth * targetHeight

        // 关键：ONNX Runtime 的 OrtSession.run 会直接读取张量底层地址，
        // 只支持 DirectByteBuffer（堆内 FloatBuffer 的 direct 地址为 null，
        // 会触发 native SIGSEGV，fault addr 0x0）。因此必须直接分配堆外内存。
        // 同时直接写入堆外缓冲，避免额外 4.9MB/帧的 FloatArray 中间拷贝（减少 GC）。
        val direct = ByteBuffer.allocateDirect(planeSize * 3 * Float.SIZE_BYTES)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()

        for (i in pixels.indices) {
            val pixel = pixels[i]
            val rRaw = ((pixel shr 16) and 0xFF).toFloat()
            val gRaw = ((pixel shr 8) and 0xFF).toFloat()
            val bRaw = (pixel and 0xFF).toFloat()

            val r: Float
            val g: Float
            val b: Float
            if (needNormalize) {
                r = (rRaw / 255f - mean[0]) / std[0]
                g = (gRaw / 255f - mean[1]) / std[1]
                b = (bRaw / 255f - mean[2]) / std[2]
            } else {
                r = (rRaw - mean[0]) / std[0]
                g = (gRaw - mean[1]) / std[1]
                b = (bRaw - mean[2]) / std[2]
            }

            if (isNCHW) {
                direct.put(i, if (isBGR) b else r)
                direct.put(planeSize + i, g)
                direct.put(planeSize * 2 + i, if (isBGR) r else b)
            } else {
                val base = i * 3
                if (isBGR) {
                    direct.put(base, b)
                    direct.put(base + 1, g)
                    direct.put(base + 2, r)
                } else {
                    direct.put(base, r)
                    direct.put(base + 1, g)
                    direct.put(base + 2, b)
                }
            }
        }

        if (resized !== bitmap && !resized.isRecycled) {
            resized.recycle()
        }

        direct.rewind()
        return direct
    }

    fun rotateBitmap(bitmap: Bitmap, degrees: Float, isMirror: Boolean = false): Bitmap {
        if (degrees % 360f == 0f && !isMirror) return bitmap
        val matrix = Matrix()
        if (isMirror) {
            matrix.postScale(-1f, 1f)
        }
        matrix.postRotate(degrees)
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
    }

    fun cropBitmap(bitmap: Bitmap, rect: Rect, paddingRatio: Float = 0f): Bitmap {
        val padW = (rect.width() * paddingRatio).toInt()
        val padH = (rect.height() * paddingRatio).toInt()

        var left = rect.left - padW
        var top = rect.top - padH
        var right = rect.right + padW
        var bottom = rect.bottom + padH

        left = left.coerceAtLeast(0)
        top = top.coerceAtLeast(0)
        right = right.coerceAtMost(bitmap.width)
        bottom = bottom.coerceAtMost(bitmap.height)

        if (right <= left || bottom <= top) {
            return bitmap
        }

        return Bitmap.createBitmap(bitmap, left, top, right - left, bottom - top)
    }

    fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
        require(a.size == b.size) { "Vectors must have the same length" }
        var dot = 0f
        var normA = 0f
        var normB = 0f
        for (i in a.indices) {
            dot += a[i] * b[i]
            normA += a[i] * a[i]
            normB += b[i] * b[i]
        }
        val denom = Math.sqrt(normA.toDouble()).toFloat() * Math.sqrt(normB.toDouble()).toFloat()
        return if (denom > 0f) dot / denom else 0f
    }

    fun l2Normalize(vector: FloatArray): FloatArray {
        var norm = 0f
        for (v in vector) {
            norm += v * v
        }
        norm = Math.sqrt(norm.toDouble()).toFloat()
        if (norm == 0f) return vector.copyOf()
        return FloatArray(vector.size) { vector[it] / norm }
    }
}
