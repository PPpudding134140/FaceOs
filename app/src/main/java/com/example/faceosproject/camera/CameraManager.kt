package com.example.faceosproject.camera

import android.content.Context
import android.os.SystemClock
import android.util.Log
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.example.faceosproject.utils.YuvUtils
import java.util.concurrent.atomic.AtomicLong

/**
 * 前置摄像头采集。
 *
 * I/O 事件链（本类负责最上层三段）：
 * 摄像头驱动/HAL -> CameraX 内部采集线程 -> [CameraAnalysisThread] onFrameAvailable
 * -> 主进程推理调度（InferenceController）-> :ai 进程推理 -> UI。
 *
 * 回调中会记录帧到达时间戳，并通过 logcat 标签 IO-Trace 输出，
 * 可与服务的 IPC-Trace 日志、应用埋点一起还原完整时延。
 */
class CameraManager(
    private val context: Context,
    private val lifecycleOwner: LifecycleOwner,
    private val previewView: PreviewView,
    private val onFrameAvailable: (nv21: ByteArray, width: Int, height: Int, rotation: Int, captureTime: Long) -> Unit,
    private val onCameraError: (String) -> Unit = {}
) {
    private var cameraProvider: ProcessCameraProvider? = null
    private var imageAnalysis: ImageAnalysis? = null
    private var cameraExecutor: java.util.concurrent.ExecutorService? = null
    private var isRunning = false
    private val frameCounter = AtomicLong(0)

    fun start() {
        if (isRunning) return
        isRunning = true

        // 分析线程与 UI 线程、推理线程完全分离，禁止在 UI 线程做解码/推理
        cameraExecutor = java.util.concurrent.Executors.newSingleThreadExecutor { r ->
            Thread(r, "CameraAnalysisThread").apply {
                priority = Thread.MAX_PRIORITY
            }
        }

        // 预览与分析图使用同一比例，叠加层才能用同一套几何映射
        previewView.scaleType = PreviewView.ScaleType.FIT_CENTER

        val cameraProviderFuture = ProcessCameraProvider.getInstance(context)
        cameraProviderFuture.addListener({
            try {
                cameraProvider = cameraProviderFuture.get()
                bindCameraUseCases()
                Log.i(TAG, "Camera started")
            } catch (e: Exception) {
                Log.e(TAG, "Camera start error", e)
                isRunning = false
                onCameraError("摄像头启动失败: ${e.message}")
            }
        }, ContextCompat.getMainExecutor(context))
    }

    fun stop() {
        try {
            imageAnalysis?.clearAnalyzer()
            imageAnalysis = null
            cameraProvider?.unbindAll()
            cameraExecutor?.shutdown()
            cameraExecutor = null
            cameraProvider = null
            isRunning = false
            Log.i(TAG, "Camera stopped")
        } catch (e: Exception) {
            Log.e(TAG, "Camera stop error", e)
        }
    }

    fun isRunning(): Boolean = isRunning

    private fun bindCameraUseCases() {
        val cameraProvider = cameraProvider ?: return
        val executor = cameraExecutor ?: return

        val preview = Preview.Builder()
            .build()
            .also { it.setSurfaceProvider(previewView.surfaceProvider) }

        val analysis = ImageAnalysis.Builder()
            // 跟随屏幕方向，rotationDegrees 会随设备旋转变化，服务端据此转正
            .setTargetRotation(previewView.display.rotation)
            // 摄像头侧背压：只保留最新帧，避免排队导致的端到端延迟累积
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .build()
            .also { useCase ->
                useCase.setAnalyzer(executor) { imageProxy ->
                    handleFrame(imageProxy)
                }
            }
        imageAnalysis = analysis

        cameraProvider.unbindAll()
        try {
            cameraProvider.bindToLifecycle(
                lifecycleOwner,
                CameraSelector.DEFAULT_FRONT_CAMERA,
                preview,
                analysis
            )
            Log.i(TAG, "Camera use cases bound (front camera)")
        } catch (e: Exception) {
            Log.e(TAG, "Use case binding failed", e)
            onCameraError("前置摄像头绑定失败: ${e.message}")
        }
    }

    private fun handleFrame(imageProxy: ImageProxy) {
        val captureTime = SystemClock.elapsedRealtime()
        try {
            val nv21 = YuvUtils.yuv420ToNv21(imageProxy.planes, imageProxy.width, imageProxy.height)
            val rotation = imageProxy.imageInfo.rotationDegrees

            val index = frameCounter.incrementAndGet()
            if (index % 30 == 0L) {
                Log.i(
                    IO_TAG,
                    "frame=$index arrive=$captureTime size=${imageProxy.width}x${imageProxy.height} " +
                            "rotation=$rotation tid=${android.os.Process.myTid()}"
                )
            }

            onFrameAvailable(nv21, imageProxy.width, imageProxy.height, rotation, captureTime)
        } catch (e: Exception) {
            Log.e(TAG, "Frame analysis error", e)
        } finally {
            imageProxy.close()
        }
    }

    companion object {
        private const val TAG = "CameraManager"
        private const val IO_TAG = "IO-Trace"
    }
}
