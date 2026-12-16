package com.example.faceosproject.utils

import android.graphics.Bitmap
import androidx.camera.core.ImageProxy
import java.io.ByteArrayOutputStream

object YuvUtils {

    /**
     * YUV_420_888 -> NV21。
     * 关键点：Camera2 的 Plane buffer 可能带有非零起始 position、行对齐 padding，
     * 且某些机型 UV 平面的 limit 比 row*stride 略小，直接 position(rowStart) 会抛
     * "newPosition > limit"。这里统一用 duplicate() + 绝对索引读取，并对越界做保护。
     */
    fun yuv420ToNv21(
        planes: Array<ImageProxy.PlaneProxy>,
        width: Int,
        height: Int
    ): ByteArray {
        val ySize = width * height
        val nv21 = ByteArray(ySize + ySize / 2)

        val yPlane = planes[0]
        val uPlane = planes[1]
        val vPlane = planes[2]

        val yBuf = yPlane.buffer.duplicate()
        val uBuf = uPlane.buffer.duplicate()
        val vBuf = vPlane.buffer.duplicate()

        val yBase = yBuf.position()
        val uBase = uBuf.position()
        val vBase = vBuf.position()

        val yRowStride = yPlane.rowStride
        val yLimit = yBuf.limit()

        var outIndex = 0
        for (row in 0 until height) {
            val rowStart = yBase + row * yRowStride
            val available = (yLimit - rowStart).coerceAtLeast(0)
            val copyLen = minOf(width, available)
            if (copyLen > 0) {
                yBuf.position(rowStart)
                yBuf.get(nv21, outIndex, copyLen)
            }
            outIndex += width
        }

        val uvRowStride = uPlane.rowStride
        val uvPixelStride = uPlane.pixelStride
        val uLimit = uBuf.limit()
        val vLimit = vBuf.limit()

        var uvIndex = ySize
        for (row in 0 until height / 2) {
            val uRowStart = uBase + row * uvRowStride
            val vRowStart = vBase + row * uvRowStride
            for (col in 0 until width / 2) {
                val uIdx = uRowStart + col * uvPixelStride
                val vIdx = vRowStart + col * uvPixelStride
                nv21[uvIndex++] = if (vIdx < vLimit) vBuf.get(vIdx) else 0
                nv21[uvIndex++] = if (uIdx < uLimit) uBuf.get(uIdx) else 0
            }
        }

        return nv21
    }

    fun nv21ToBitmap(nv21: ByteArray, width: Int, height: Int, bitmap: Bitmap) {
        val pixels = IntArray(width * height)

        var yIndex = 0
        var uvIndex = width * height

        for (j in 0 until height) {
            for (i in 0 until width) {
                val y = nv21[yIndex++].toInt() and 0xFF
                val uvRow = (j shr 1) * width
                val uvOffset = (i shr 1) * 2
                val v = nv21[uvIndex + uvRow + uvOffset].toInt() and 0xFF
                val u = nv21[uvIndex + uvRow + uvOffset + 1].toInt() and 0xFF

                val y1192 = 1192 * (y - 16)
                var r = y1192 + 1634 * (v - 128)
                var g = y1192 - 833 * (v - 128) - 400 * (u - 128)
                var b = y1192 + 2066 * (u - 128)

                r = r.coerceIn(0, 262143) shr 10
                g = g.coerceIn(0, 262143) shr 10
                b = b.coerceIn(0, 262143) shr 10

                pixels[j * width + i] = -0x1000000 or (r shl 16) or (g shl 8) or b
            }
        }

        bitmap.setPixels(pixels, 0, width, 0, 0, width, height)
    }

    fun bitmapToNv21(bitmap: Bitmap, width: Int, height: Int): ByteArray {
        val argb = IntArray(width * height)
        bitmap.getPixels(argb, 0, width, 0, 0, width, height)

        val ySize = width * height
        val nv21 = ByteArray(ySize + ySize / 2)

        var yIndex = 0
        var uvIndex = ySize

        for (j in 0 until height) {
            for (i in 0 until width) {
                val pixel = argb[j * width + i]
                val r = (pixel shr 16) and 0xFF
                val g = (pixel shr 8) and 0xFF
                val b = pixel and 0xFF

                val y = ((66 * r + 129 * g + 25 * b + 128) shr 8) + 16
                nv21[yIndex++] = y.toByte()
            }
        }

        for (j in 0 until height step 2) {
            for (i in 0 until width step 2) {
                val pixel = argb[j * width + i]
                val r = (pixel shr 16) and 0xFF
                val g = (pixel shr 8) and 0xFF
                val b = pixel and 0xFF

                val v = ((112 * r - 94 * g - 18 * b + 128) shr 8) + 128
                val u = ((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128

                nv21[uvIndex++] = v.toByte()
                nv21[uvIndex++] = u.toByte()
            }
        }

        return nv21
    }
}
