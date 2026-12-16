package com.example.faceosproject.ipc

import android.app.Service
import android.content.Intent
import android.graphics.Bitmap
import android.os.IBinder
import android.os.Process
import android.os.SystemClock
import android.util.Log
import com.example.faceosproject.data.Landmarks
import com.example.faceosproject.ml.FacePipeline
import com.example.faceosproject.utils.ImageUtils
import java.util.concurrent.atomic.AtomicInteger

/**
 * 独立 AI 推理进程（AndroidManifest 中 android:process=":ai"）。
 *
 * 进程边界说明：
 * - 摄像头采集、UI 在主进程；
 * - 三个 ONNX 模型、模板库与本 Service 一起运行在 :ai 进程；
 * - 跨进程数据通过 AIDL/Binder 传递（NV21 帧入、Parcelable 结果出）。
 *
 * 每个请求都会记录 requestId、进入/退出时间、PID/TID 与状态，便于现场演示时展示 IPC 证据。
 */
class InferenceService : Service() {

    @Volatile
    private var facePipeline: FacePipeline? = null

    @Volatile
    private var pipelineReady = false

    private val requestCounter = AtomicInteger(0)

    private val binder = object : IRemoteInferenceService.Stub() {

        override fun processFrame(
            requestId: Int,
            nv21Data: ByteArray,
            width: Int,
            height: Int,
            rotation: Int,
            captureTime: Long,
            enableRecognition: Boolean
        ): IpcPipelineResult {
            val enter = SystemClock.elapsedRealtime()
            val pipeline = facePipeline

            if (pipeline == null || !pipeline.isInitialized) {
                val exit = SystemClock.elapsedRealtime()
                logRequest(requestId, enter, exit, 0, "SERVICE_NOT_READY")
                return IpcPipelineResult(
                    requestId = requestId,
                    captureTime = captureTime,
                    serviceEnterTime = enter,
                    serviceExitTime = exit
                )
            }

            var bitmap: Bitmap? = null
            return try {
                // 帧数据在这里解码并转正，之后所有坐标都基于转正后的图像
                bitmap = ImageUtils.nv21ToUprightBitmap(nv21Data, width, height, rotation)
                val result = pipeline.processFrame(bitmap, enableRecognition)
                val exit = SystemClock.elapsedRealtime()
                logRequest(requestId, enter, exit, result.inferenceStartTime, "OK")
                result.toIpcResult(
                    requestId = requestId,
                    captureTime = captureTime,
                    serviceEnterTime = enter,
                    serviceExitTime = exit,
                    imageWidth = bitmap.width,
                    imageHeight = bitmap.height
                )
            } catch (e: Exception) {
                val exit = SystemClock.elapsedRealtime()
                Log.e(TAG, "req=$requestId processFrame failed", e)
                logRequest(requestId, enter, exit, 0, "ERROR:${e.javaClass.simpleName}")
                IpcPipelineResult(
                    requestId = requestId,
                    captureTime = captureTime,
                    serviceEnterTime = enter,
                    serviceExitTime = exit
                )
            } finally {
                bitmap?.recycle()
            }
        }

        override fun registerFace(
            name: String,
            nv21Data: ByteArray,
            width: Int,
            height: Int,
            rotation: Int,
            landmarks: FloatArray
        ): Boolean {
            val pipeline = facePipeline ?: return false
            if (!pipeline.isInitialized || landmarks.size < 10) return false

            var bitmap: Bitmap? = null
            return try {
                bitmap = ImageUtils.nv21ToUprightBitmap(nv21Data, width, height, rotation)
                val points = Array(5) { i -> floatArrayOf(landmarks[i * 2], landmarks[i * 2 + 1]) }
                pipeline.registerFace(name, bitmap, Landmarks(points))
            } catch (e: Exception) {
                Log.e(TAG, "registerFace failed", e)
                false
            } finally {
                bitmap?.recycle()
            }
        }

        override fun deleteFace(name: String): Boolean = facePipeline?.deleteFace(name) ?: false

        override fun getRegisteredFaceNames(): Array<String> =
            facePipeline?.getRegisteredFaces()?.map { it.name }?.toTypedArray() ?: emptyArray()

        override fun getRegisteredFaceCount(): Int = facePipeline?.getRegisteredFaceCount() ?: 0

        override fun getAiProcessPid(): Int = Process.myPid()

        override fun isPipelineReady(): Boolean = pipelineReady

        override fun getEngineInfo(): String =
            (facePipeline?.engineInfo ?: "not initialized") + " | pid=${Process.myPid()}"
    }

    override fun onCreate() {
        super.onCreate()
        Log.i(TAG, "onCreate pid=${Process.myPid()}")

        Thread({
            try {
                val pipeline = FacePipeline(this)
                pipeline.initialize()
                facePipeline = pipeline
                pipelineReady = pipeline.isReady
                Log.i(TAG, "Pipeline ready=$pipelineReady, ${pipeline.engineInfo}")
            } catch (e: Exception) {
                Log.e(TAG, "Model init failed", e)
                pipelineReady = false
            }
        }, "AI-ModelLoader").start()
    }

    override fun onBind(intent: Intent?): IBinder {
        Log.i(TAG, "onBind pid=${Process.myPid()}")
        return binder
    }

    override fun onDestroy() {
        super.onDestroy()
        facePipeline?.release()
        facePipeline = null
        pipelineReady = false
        Log.i(TAG, "onDestroy pid=${Process.myPid()}")
    }

    private fun logRequest(requestId: Int, enter: Long, exit: Long, inferenceStart: Long, status: String) {
        val count = requestCounter.incrementAndGet()
        // 常规请求每 5 次记录一条，异常/未就绪全部记录，避免日志刷屏同时保留可核查证据
        if (count % 5 == 0 || status != "OK") {
            val prep = if (inferenceStart > 0) inferenceStart - enter else -1
            Log.i(
                IPC_TAG,
                "req=$requestId recv=$enter exit=$exit prep=${prep}ms pid=${Process.myPid()} " +
                        "tid=${Process.myTid()} status=$status"
            )
        }
    }

    companion object {
        private const val TAG = "InferenceService"
        private const val IPC_TAG = "IPC-Trace"
    }
}
