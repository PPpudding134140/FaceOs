package com.example.faceosproject.ml

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import ai.onnxruntime.OnnxTensor
import com.example.faceosproject.data.BoundingBox
import com.example.faceosproject.data.LivenessResult
import com.example.faceosproject.utils.ImageUtils
import kotlin.math.exp
import kotlin.math.max

/**
 * MiniFASNetV2 活体检测（2.7_80x80_MiniFASNetV2.onnx，官方预训练权重导出）。
 *
 * 官方实现（minivision-ai/Silent-Face-Anti-Spoofing, test.py）的判定方式：
 * 1. 输出 3 类 logits，类别顺序为 [打印照片攻击, 真人, 屏幕重放攻击]，
 *    其中 **索引 1 才是真人**（官方 test.py 中 label == 1 判为 RealFace）；
 *    之前把索引 0 当真人，导致真人被系统性地判成攻击。
 * 2. 输入值域是 **0~255**（官方 ToTensor 只做 HWC→CHW，不除以 255），
 *    也 **不做** ImageNet 归一化；通道顺序为 BGR（官方用 cv2 读取）。
 *    这三处都与常见分类模型不同，写错时模型输出会退化为近似常数。
 * 3. 裁剪按官方 `CropImage._get_new_box`：以检测框中心为基准放大 2.7 倍，
 *    但 scale 会被限制在图像范围内，且裁剪区域保持检测框的宽高比（非正方形），
 *    最后直接 resize 到 80x80。
 */
class MiniFASNet(
    context: Context,
    modelFileName: String = "2.7_80x80_MiniFASNetV2.onnx",
    private val inputSize: Int = 80,
    private val livenessThreshold: Float = 0.5f
) : BaseOnnxModel(context, modelFileName) {

    // 保存最近若干帧的三类概率，用于抑制单帧抖动
    private val scoreHistory = ArrayDeque<FloatArray>()
    private val windowSize = 5
    private val cropScale = 2.7f

    fun detect(frame: Bitmap, box: BoundingBox): LivenessResult {
        if (!isInitialized) {
            return LivenessResult(false, 0f, 1f, "模型未加载")
        }

        try {
            val patch = cropFace(frame, box)
            val inputBuffer = ImageUtils.bitmapToFloatBuffer(
                bitmap = patch,
                targetWidth = inputSize,
                targetHeight = inputSize,
                // 官方预处理：BGR + 原始 0~255 值域，不做均值方差归一化
                mean = floatArrayOf(0f, 0f, 0f),
                std = floatArrayOf(1f, 1f, 1f),
                isNCHW = true,
                needNormalize = false,
                isBGR = true
            )
            if (patch !== frame) patch.recycle()

            val shape = longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
            val result = runInference(inputBuffer, shape)
                ?: return LivenessResult(false, 0f, 1f, "推理失败")

            val scores = try {
                readScores(result.get(0).value)
            } finally {
                result.close()
            }

            if (scores == null || scores.size < 3 || scores.any { it.isNaN() }) {
                return LivenessResult(false, 0f, 1f, "输出维度异常")
            }

            val probs = softmax(scores)
            val smoothed = smoothScore(probs)

            // 索引 1 为真人；0 与 2 分别对应打印照片和屏幕重放
            val liveProb = smoothed[1]
            val live = liveProb >= livenessThreshold
            val attackType = when {
                live -> ""
                smoothed[0] >= smoothed[2] -> "打印照片攻击"
                else -> "屏幕重放攻击"
            }

            return LivenessResult(
                isLive = live,
                liveScore = liveProb,
                attackScore = 1f - liveProb,
                attackType = attackType
            )
        } catch (e: Exception) {
            Log.e(TAG, "Liveness detection error", e)
            return LivenessResult(false, 0f, 1f, "异常")
        }
    }

    /**
     * 官方 CropImage._get_new_box 的 Kotlin 实现：
     * 先按 2.7 倍放大检测框，若超出图像边界则整体平移回图像内，
     * 不做黑边填充，也保持原检测框的宽高比。
     */
    private fun cropFace(frame: Bitmap, box: BoundingBox): Bitmap {
        val srcW = frame.width
        val srcH = frame.height
        val boxW = max(box.width, 1f)
        val boxH = max(box.height, 1f)

        val scale = minOf((srcH - 1) / boxH, (srcW - 1) / boxW, cropScale)
        val newW = boxW * scale
        val newH = boxH * scale
        val cx = box.centerX
        val cy = box.centerY

        var left = cx - newW / 2f
        var top = cy - newH / 2f
        var right = cx + newW / 2f
        var bottom = cy + newH / 2f

        if (left < 0) {
            right -= left
            left = 0f
        }
        if (top < 0) {
            bottom -= top
            top = 0f
        }
        if (right > srcW - 1) {
            left -= right - (srcW - 1)
            right = (srcW - 1).toFloat()
        }
        if (bottom > srcH - 1) {
            top -= bottom - (srcH - 1)
            bottom = (srcH - 1).toFloat()
        }

        val x = left.toInt().coerceIn(0, srcW - 1)
        val y = top.toInt().coerceIn(0, srcH - 1)
        val w = (right.toInt() - x + 1).coerceIn(1, srcW - x)
        val h = (bottom.toInt() - y + 1).coerceIn(1, srcH - y)

        val region = Bitmap.createBitmap(frame, x, y, w, h)
        val scaled = Bitmap.createScaledBitmap(region, inputSize, inputSize, true)
        if (scaled !== region) region.recycle()
        return scaled
    }

    private fun readScores(value: Any?): FloatArray? {
        return when (value) {
            is Array<*> -> (value.getOrNull(0) as? FloatArray)
            is FloatArray -> value
            is OnnxTensor -> {
                val buf = value.floatBuffer ?: return null
                val arr = FloatArray(buf.remaining())
                buf.get(arr)
                arr
            }
            else -> null
        }
    }

    private fun softmax(logits: FloatArray): FloatArray {
        var maxLogit = logits[0]
        for (v in logits) if (v > maxLogit) maxLogit = v

        var sum = 0.0
        val exps = DoubleArray(logits.size)
        for (i in logits.indices) {
            exps[i] = exp((logits[i] - maxLogit).toDouble())
            sum += exps[i]
        }
        return FloatArray(logits.size) { (exps[it] / sum).toFloat() }
    }

    /** 对三类概率分别做滑动窗口平均 */
    @Synchronized
    private fun smoothScore(newProbs: FloatArray): FloatArray {
        scoreHistory.addLast(newProbs.copyOf())
        if (scoreHistory.size > windowSize) {
            scoreHistory.removeFirst()
        }

        val avg = FloatArray(newProbs.size)
        for (frameProbs in scoreHistory) {
            for (i in avg.indices) avg[i] += frameProbs[i]
        }
        for (i in avg.indices) avg[i] /= scoreHistory.size
        return avg
    }

    /** 人脸离开画面时调用，避免下一张人脸继承上一段的平滑值 */
    @Synchronized
    fun reset() {
        scoreHistory.clear()
    }

    companion object {
        private const val TAG = "MiniFASNet"
    }
}
