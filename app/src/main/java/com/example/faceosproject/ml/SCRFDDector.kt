package com.example.faceosproject.ml

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.util.Log
import ai.onnxruntime.OnnxTensor
import com.example.faceosproject.data.BoundingBox
import com.example.faceosproject.data.FaceDetectionResult
import com.example.faceosproject.data.Landmarks
import com.example.faceosproject.utils.ImageUtils
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * SCRFD-500M-KPS 人脸检测。
 *
 * 部署要点（均已在本实现中修正）：
 * 1. 预处理：官方为 (pixel - 127.5) / 128，通道顺序 BGR（等价于 swapRB 的 RGB 输入）。
 *    直接用 0~255 原始像素会导致 sigmoid 分数饱和，检测结果不可用。
 * 2. 保持长宽比缩放并居中 padding 到 640x640，解码时先减去 padding 再除以缩放比，
 *    避免直接拉伸造成框位置偏差。
 * 3. SCRFD 的 anchor 排布为 (h, w, anchor)，即 pos = (h*W + w)*A + a，
 *    索引换算错误会把框画到错误位置。
 */
class SCRFDDector(
    context: Context,
    modelFileName: String = "scrfd_500m.onnx",
    private val inputSize: Int = 640,
    private val confThreshold: Float = 0.5f,
    private val nmsThreshold: Float = 0.45f,
    private val maxFaces: Int = 5
) : BaseOnnxModel(context, modelFileName) {

    private val strides = intArrayOf(8, 16, 32)
    private val numAnchors = 2

    private var modelOutputCount = 0
    private var shapeLogged = false
    private var frameCounter = 0L

    private val scoreIndices = intArrayOf(0, 1, 2)
    private val bboxIndices = intArrayOf(3, 4, 5)
    private val kpsIndices = intArrayOf(6, 7, 8)

    override fun initialize() {
        super.initialize()
        if (isInitialized) {
            try {
                modelOutputCount = ortSession?.outputNames?.size ?: 0
                Log.i(TAG, "Model outputs: $modelOutputCount (${if (modelOutputCount >= 9) "with KPS" else "bbox only"})")
            } catch (e: Exception) {
                Log.e(TAG, "Error inspecting model outputs", e)
            }
        }
    }

    fun detect(bitmap: Bitmap): List<FaceDetectionResult> {
        if (!isInitialized || modelOutputCount == 0) return emptyList()

        val startTime = System.currentTimeMillis()

        // ---- 1. 等比缩放 + 居中 padding ----
        val scale = min(inputSize.toFloat() / bitmap.width, inputSize.toFloat() / bitmap.height)
        val newW = (bitmap.width * scale).roundToInt().coerceAtLeast(1)
        val newH = (bitmap.height * scale).roundToInt().coerceAtLeast(1)
        val padX = (inputSize - newW) / 2
        val padY = (inputSize - newH) / 2

        val letterboxed = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(letterboxed)
        canvas.drawColor(Color.BLACK)
        canvas.drawBitmap(
            bitmap,
            null,
            Rect(padX, padY, padX + newW, padY + newH),
            Paint(Paint.FILTER_BITMAP_FLAG)
        )

        val inputBuffer = ImageUtils.bitmapToFloatBuffer(
            bitmap = letterboxed,
            targetWidth = inputSize,
            targetHeight = inputSize,
            mean = floatArrayOf(127.5f, 127.5f, 127.5f),
            std = floatArrayOf(128f, 128f, 128f),
            isNCHW = true,
            needNormalize = false,
            isBGR = true
        )
        letterboxed.recycle()

        val shape = longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
        val result = runInference(inputBuffer, shape) ?: return emptyList()

        val boxes = mutableListOf<FloatArray>()
        val landmarksList = mutableListOf<Array<FloatArray>>()

        try {
            if (!shapeLogged) {
                shapeLogged = true
                for (i in 0 until result.size()) {
                    Log.i(TAG, "output[$i] = ${describe(result.get(i).value)}")
                }
            }

            val hasKps = modelOutputCount >= 9

            for (i in strides.indices) {
                val stride = strides[i]
                if (bboxIndices[i] >= modelOutputCount) break

                val featureMapW = inputSize / stride
                val featureMapH = inputSize / stride
                val anchorCount = featureMapW * featureMapH * numAnchors

                val scores = readFlat(result.get(scoreIndices[i]).value, anchorCount * 1)
                val bboxes = readFlat(result.get(bboxIndices[i]).value, anchorCount * 4)
                val kps = if (hasKps) readFlat(result.get(kpsIndices[i]).value, anchorCount * 10) else null

                if (scores == null || bboxes == null) {
                    Log.w(TAG, "Stride $stride output size mismatch")
                    continue
                }

                var maxScore = 0f
                for (pos in 0 until anchorCount) {
                    val score = scores[pos]
                    if (score > maxScore) maxScore = score
                    if (score < confThreshold) continue

                    // pos = (h * W + w) * numAnchors + a；同一位置的两个 anchor 共用中心点
                    val gridIndex = pos / numAnchors
                    val gx = gridIndex % featureMapW
                    val gy = gridIndex / featureMapW

                    val bOff = pos * 4
                    // bbox 预测值单位为 stride，需乘以 stride 才是特征图尺度下的距离
                    val x1 = (gx * stride - bboxes[bOff] * stride - padX) / scale
                    val y1 = (gy * stride - bboxes[bOff + 1] * stride - padY) / scale
                    val x2 = (gx * stride + bboxes[bOff + 2] * stride - padX) / scale
                    val y2 = (gy * stride + bboxes[bOff + 3] * stride - padY) / scale

                    boxes.add(floatArrayOf(x1, y1, x2, y2, score))

                    if (kps != null) {
                        val kOff = pos * 10
                        val points = Array(5) { k ->
                            floatArrayOf(
                                (gx * stride + kps[kOff + k * 2] * stride - padX) / scale,
                                (gy * stride + kps[kOff + k * 2 + 1] * stride - padY) / scale
                            )
                        }
                        landmarksList.add(points)
                    } else {
                        // 无关键点模型：用检测框比例给出近似 5 点，保证流程可运行
                        val w = x2 - x1
                        val h = y2 - y1
                        landmarksList.add(
                            Array(5) { k ->
                                val fx = floatArrayOf(0.32f, 0.68f, 0.5f, 0.38f, 0.62f)[k]
                                val fy = floatArrayOf(0.36f, 0.36f, 0.55f, 0.74f, 0.74f)[k]
                                floatArrayOf(x1 + fx * w, y1 + fy * h)
                            }
                        )
                    }
                }

                frameCounter++
                if (frameCounter % 120 == 0L) {
                    Log.i(TAG, "stride=$stride maxScore=${"%.3f".format(maxScore)} anchors=$anchorCount")
                }
            }

            if (boxes.isEmpty()) return emptyList()

            val keep = nms(boxes, nmsThreshold)
                .sortedByDescending { boxes[it][4] }
                .take(maxFaces)

            val latency = System.currentTimeMillis() - startTime
            Log.i(TAG, "Detection: ${keep.size} faces in ${latency}ms")

            return keep.map { idx ->
                val b = boxes[idx]
                FaceDetectionResult(
                    boundingBox = BoundingBox(
                        x1 = max(0f, b[0]),
                        y1 = max(0f, b[1]),
                        x2 = min(bitmap.width.toFloat(), b[2]),
                        y2 = min(bitmap.height.toFloat(), b[3])
                    ),
                    landmarks = Landmarks(landmarksList[idx]),
                    confidence = b[4]
                )
            }
        } catch (e: Exception) {
            Log.e(TAG, "Detection error", e)
            return emptyList()
        } finally {
            result.close()
        }
    }

    private fun describe(value: Any?): String = when (value) {
        is OnnxTensor -> "OnnxTensor shape=${value.info.shape.contentToString()}"
        is Array<*> -> "Array(${value.size})"
        is FloatArray -> "FloatArray(${value.size})"
        else -> value?.javaClass?.name ?: "null"
    }

    /** 将 ONNX 输出统一展开为一维 FloatArray，并校验元素数量 */
    private fun readFlat(value: Any?, expectedSize: Int): FloatArray? {
        val flat = when (value) {
            is OnnxTensor -> {
                val buf = value.floatBuffer ?: return null
                FloatArray(buf.remaining()).also { buf.get(it) }
            }
            is FloatArray -> value
            is Array<*> -> flattenArray(value)
            else -> return null
        }
        if (flat.size < expectedSize) {
            Log.w(TAG, "Expected $expectedSize elements, got ${flat.size}")
            return null
        }
        return flat
    }

    private fun flattenArray(arr: Array<*>): FloatArray {
        val result = ArrayList<Float>()
        fun flatten(a: Array<*>) {
            for (elem in a) {
                when (elem) {
                    is FloatArray -> for (v in elem) result.add(v)
                    is Array<*> -> flatten(elem)
                    is Float -> result.add(elem)
                }
            }
        }
        flatten(arr)
        val out = FloatArray(result.size)
        for (i in out.indices) out[i] = result[i]
        return out
    }

    private fun nms(boxes: MutableList<FloatArray>, threshold: Float): List<Int> {
        if (boxes.isEmpty()) return emptyList()

        val indices = boxes.indices.sortedByDescending { boxes[it][4] }.toMutableList()
        val result = mutableListOf<Int>()

        while (indices.isNotEmpty()) {
            val current = indices.removeAt(0)
            result.add(current)

            var i = 0
            while (i < indices.size) {
                val iou = calculateIoU(boxes[current], boxes[indices[i]])
                if (iou > threshold) {
                    indices.removeAt(i)
                } else {
                    i++
                }
            }
        }
        return result
    }

    private fun calculateIoU(boxA: FloatArray, boxB: FloatArray): Float {
        val x1 = max(boxA[0], boxB[0])
        val y1 = max(boxA[1], boxB[1])
        val x2 = min(boxA[2], boxB[2])
        val y2 = min(boxA[3], boxB[3])

        val intersection = max(0f, x2 - x1) * max(0f, y2 - y1)
        val areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        val areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        val union = areaA + areaB - intersection

        return if (union > 0f) intersection / union else 0f
    }

    companion object {
        private const val TAG = "SCRFDDector"
    }
}
