package com.example.faceosproject.ml

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.Matrix
import android.graphics.Paint
import android.os.SystemClock
import android.util.Log
import com.example.faceosproject.data.FaceDetectionResult
import com.example.faceosproject.data.FaceRecognitionResult
import com.example.faceosproject.data.Landmarks
import com.example.faceosproject.data.LivenessResult
import com.example.faceosproject.data.PipelineResult
import com.example.faceosproject.data.RegisteredFace
import com.example.faceosproject.utils.FaceAligner

/**
 * 三模型串行流水线：检测 -> 对齐 -> 活体 -> 识别。
 *
 * 设计依据：先活体后识别。攻击样本（照片/屏幕）不进入特征提取与模板比对，
 * 既减少一次 112x112 的推理开销，也避免攻击样本污染识别结果。
 * 传入的 bitmap 必须是已经按摄像头角度转正后的图。
 */
class FacePipeline(private val context: Context) {

    private var detector: SCRFDDector? = null
    private var encoder: EdgeFaceEncoder? = null
    private var livenessDetector: MiniFASNet? = null

    /** 检测模型可用即可跑主流程；isReady 表示三个模型全部加载成功 */
    var isInitialized = false
        private set

    val isReady: Boolean
        get() = isInitialized &&
                encoder?.isInitialized == true &&
                livenessDetector?.isInitialized == true

    val engineInfo: String
        get() = buildString {
            append("ONNX Runtime CPU")
            append(" | det=").append(if (detector?.isInitialized == true) "SCRFD-500M-KPS" else "FAIL")
            append(" | rec=").append(if (encoder?.isInitialized == true) "EdgeFace-XXS" else "FAIL")
            append(" | pad=").append(if (livenessDetector?.isInitialized == true) "MiniFASNetV2" else "FAIL")
        }

    fun initialize() {
        try {
            detector = SCRFDDector(context).also { it.initialize() }
            encoder = EdgeFaceEncoder(context).also { it.initialize() }
            livenessDetector = MiniFASNet(context).also { it.initialize() }

            isInitialized = detector?.isInitialized == true
            Log.i(TAG, "Pipeline initialized=$isInitialized, $engineInfo")
        } catch (e: Exception) {
            Log.e(TAG, "Pipeline init error", e)
            isInitialized = false
        }
    }

    fun processFrame(bitmap: Bitmap, enableRecognition: Boolean = true): PipelineResult {
        if (!isInitialized) {
            return PipelineResult(null, null, null, faceCount = 0)
        }

        var detection: FaceDetectionResult? = null
        var liveness: LivenessResult? = null
        var recognition: FaceRecognitionResult? = null
        var detectionLatency = 0L
        var alignmentLatency = 0L
        var livenessLatency = 0L
        var recognitionLatency = 0L

        val inferenceStart = SystemClock.elapsedRealtime()

        try {
            val detStart = SystemClock.elapsedRealtime()
            val detections = detector?.detect(bitmap) ?: emptyList()
            detectionLatency = SystemClock.elapsedRealtime() - detStart

            if (detections.isEmpty()) {
                livenessDetector?.reset()
                val end = SystemClock.elapsedRealtime()
                return PipelineResult(
                    detection = null,
                    liveness = null,
                    recognition = null,
                    faceCount = 0,
                    detectionLatency = detectionLatency,
                    totalLatency = end - inferenceStart,
                    inferenceStartTime = inferenceStart,
                    inferenceEndTime = end
                )
            }

            // 只对置信度最高的一张脸做活体与识别（多张人脸时在 UI 上提示）
            detection = detections.first()

            val alignStart = SystemClock.elapsedRealtime()
            val alignedFace = FaceAligner.alignFace(bitmap, detection.landmarks, 112)
            alignmentLatency = SystemClock.elapsedRealtime() - alignStart

            val liveStart = SystemClock.elapsedRealtime()
            liveness = livenessDetector?.detect(bitmap, detection.boundingBox)
            livenessLatency = SystemClock.elapsedRealtime() - liveStart

            if (enableRecognition && liveness?.isLive == true) {
                val recStart = SystemClock.elapsedRealtime()
                val feature = encoder?.extractFeature(alignedFace)
                if (feature != null) {
                    recognition = encoder?.recognize(feature)
                }
                recognitionLatency = SystemClock.elapsedRealtime() - recStart
            }

            alignedFace.recycle()

            val end = SystemClock.elapsedRealtime()
            return PipelineResult(
                detection = detection,
                liveness = liveness,
                recognition = recognition,
                faceCount = detections.size,
                detectionLatency = detectionLatency,
                alignmentLatency = alignmentLatency,
                livenessLatency = livenessLatency,
                recognitionLatency = recognitionLatency,
                totalLatency = end - inferenceStart,
                inferenceStartTime = inferenceStart,
                inferenceEndTime = end
            )
        } catch (e: Exception) {
            Log.e(TAG, "Pipeline error", e)
            val end = SystemClock.elapsedRealtime()
            return PipelineResult(
                detection = detection,
                liveness = liveness,
                recognition = recognition,
                faceCount = if (detection != null) 1 else 0,
                detectionLatency = detectionLatency,
                alignmentLatency = alignmentLatency,
                livenessLatency = livenessLatency,
                recognitionLatency = recognitionLatency,
                totalLatency = end - inferenceStart,
                inferenceStartTime = inferenceStart,
                inferenceEndTime = end
            )
        }
    }

    fun registerFace(name: String, bitmap: Bitmap, landmarks: Landmarks): Boolean {
        val encoder = encoder ?: return false
        if (!isInitialized) return false

        return try {
            val alignedFace = FaceAligner.alignFace(bitmap, landmarks, 112)
            // 注册时做轻量 TTA：原图 + 旋转 ±4° + 亮度 ±25，多特征取均值后注册。
            // 平均模板对姿态/光照抖动更鲁棒，显著提升已注册人脸的召回率（单帧易因抖动被拒识）。
            val variants = buildAugmentedFaces(alignedFace)
            val features = ArrayList<FloatArray>(variants.size)
            for (v in variants) {
                val f = encoder.extractFeature(v)
                if (f != null) features.add(f)
                if (v !== alignedFace) v.recycle()
            }
            alignedFace.recycle()
            if (features.isEmpty()) false else encoder.registerFaceAverage(name, features)
        } catch (e: Exception) {
            Log.e(TAG, "Register face error", e)
            false
        }
    }

    /** 生成注册增广样本：原图 + 轻微旋转 + 亮度变化，模拟不同采集条件。 */
    private fun buildAugmentedFaces(base: Bitmap): List<Bitmap> {
        val result = ArrayList<Bitmap>(5)
        result.add(base)
        val w = base.width
        val h = base.height
        // 绕中心旋转 ±4°
        for (deg in floatArrayOf(4f, -4f)) {
            val m = Matrix().apply { postRotate(deg, w / 2f, h / 2f) }
            val b = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            Canvas(b).drawBitmap(base, m, Paint(Paint.FILTER_BITMAP_FLAG))
            result.add(b)
        }
        // 亮度 ±25
        for (delta in floatArrayOf(25f, -25f)) {
            val cm = ColorMatrix(
                floatArrayOf(
                    1f, 0f, 0f, 0f, delta,
                    0f, 1f, 0f, 0f, delta,
                    0f, 0f, 1f, 0f, delta,
                    0f, 0f, 0f, 1f, 0f
                )
            )
            val paint = Paint(Paint.FILTER_BITMAP_FLAG).apply {
                colorFilter = ColorMatrixColorFilter(cm)
            }
            val b = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            Canvas(b).drawBitmap(base, Matrix(), paint)
            result.add(b)
        }
        return result
    }

    fun deleteFace(name: String): Boolean = encoder?.deleteFace(name) ?: false

    fun getRegisteredFaces(): List<RegisteredFace> = encoder?.getAllRegisteredFaces() ?: emptyList()

    fun getRegisteredFaceCount(): Int = encoder?.getRegisteredFaceCount() ?: 0

    fun release() {
        detector?.release()
        encoder?.release()
        livenessDetector?.release()
        detector = null
        encoder = null
        livenessDetector = null
        isInitialized = false
    }

    companion object {
        private const val TAG = "FacePipeline"
    }
}
