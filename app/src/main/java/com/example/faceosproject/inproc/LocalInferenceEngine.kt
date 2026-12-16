package com.example.faceosproject.inproc

import android.content.Context
import android.graphics.Bitmap
import android.os.Process
import android.os.SystemClock
import android.util.Log
import com.example.faceosproject.data.Landmarks
import com.example.faceosproject.ipc.EngineState
import com.example.faceosproject.ipc.InferenceEngine
import com.example.faceosproject.ipc.IpcPipelineResult
import com.example.faceosproject.ipc.IpcStats
import com.example.faceosproject.ipc.toIpcResult
import com.example.faceosproject.ml.FacePipeline
import com.example.faceosproject.utils.ImageUtils
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow

/**
 * 单进程推理引擎：三个模型直接加载在主应用进程内，
 * 由 InferenceController 的工作线程调用 FacePipeline，不经过 Binder。
 *
 * 用于与双进程方案做对照：模型体积/内存、端到端延迟、故障隔离与复杂度。
 */
class LocalInferenceEngine(context: Context) : InferenceEngine {

    private val appContext = context.applicationContext
    private var pipeline: FacePipeline? = null

    private val _connectionState = MutableStateFlow(EngineState.DISCONNECTED)
    override val connectionState: StateFlow<EngineState> = _connectionState

    private val _ipcStats = MutableStateFlow(IpcStats())
    override val ipcStats: StateFlow<IpcStats> = _ipcStats

    private val _ready = MutableStateFlow(false)
    override val ready: StateFlow<Boolean> = _ready

    private val _lastError = MutableStateFlow<String?>(null)
    override val lastError: StateFlow<String?> = _lastError

    override val engineInfo: String
        get() = "InProcess/ONNX-CPU"

    @Volatile
    private var requestCount = 0

    override fun start() {
        if (pipeline != null) return
        _connectionState.value = EngineState.CONNECTING
        Thread({
            try {
                val p = FacePipeline(appContext)
                p.initialize()
                pipeline = p
                _ready.value = p.isReady
                _connectionState.value = if (p.isInitialized) EngineState.CONNECTED else EngineState.ERROR
                if (!p.isReady) _lastError.value = "部分模型加载失败"
                Log.i(TAG, "local pipeline ready=${p.isReady}")
            } catch (e: Exception) {
                Log.e(TAG, "local pipeline init failed", e)
                _connectionState.value = EngineState.ERROR
                _lastError.value = "模型初始化异常: ${e.message}"
            }
        }, "AI-ModelLoader-Local").start()
    }

    override fun stop() {
        pipeline?.release()
        pipeline = null
        _ready.value = false
        _connectionState.value = EngineState.DISCONNECTED
    }

    override fun processFrame(
        requestId: Int,
        nv21Data: ByteArray,
        width: Int,
        height: Int,
        rotation: Int,
        captureTime: Long,
        enableRecognition: Boolean
    ): IpcPipelineResult? {
        val p = pipeline
        if (p == null || !p.isInitialized) {
            _lastError.value = "模型尚未就绪"
            return null
        }

        val enter = SystemClock.elapsedRealtime()
        var bitmap: Bitmap? = null
        try {
            bitmap = ImageUtils.nv21ToUprightBitmap(nv21Data, width, height, rotation)
            val result = p.processFrame(bitmap, enableRecognition)
            val exit = SystemClock.elapsedRealtime()
            requestCount++
            if (requestCount % 60 == 0) {
                Log.i(
                    TAG,
                    "req=$requestId enter=$enter exit=$exit pid=${Process.myPid()} " +
                            "tid=${Process.myTid()} mode=single"
                )
            }
            // 单进程没有 Binder 往返，IPC 时延固定记为 0，对照实验中据此区分差异来源
            val stats = _ipcStats.value
            _ipcStats.value = stats.copy(totalRequests = stats.totalRequests + 1, avgLatencyUs = 0)
            return result.toIpcResult(
                requestId = requestId,
                captureTime = captureTime,
                serviceEnterTime = enter,
                serviceExitTime = exit,
                imageWidth = bitmap.width,
                imageHeight = bitmap.height
            )
        } catch (e: Exception) {
            Log.e(TAG, "local processFrame error", e)
            _lastError.value = "单进程推理异常: ${e.message}"
            val stats = _ipcStats.value
            _ipcStats.value = stats.copy(errorCount = stats.errorCount + 1)
            return null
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
        val p = pipeline ?: return false
        if (!p.isInitialized || landmarks.size < 10) return false

        var bitmap: Bitmap? = null
        return try {
            bitmap = ImageUtils.nv21ToUprightBitmap(nv21Data, width, height, rotation)
            val points = Array(5) { i -> floatArrayOf(landmarks[i * 2], landmarks[i * 2 + 1]) }
            p.registerFace(name, bitmap, Landmarks(points))
        } catch (e: Exception) {
            Log.e(TAG, "local registerFace error", e)
            false
        } finally {
            bitmap?.recycle()
        }
    }

    override fun deleteFace(name: String): Boolean = pipeline?.deleteFace(name) ?: false

    override fun getRegisteredFaceNames(): Array<String> =
        pipeline?.getRegisteredFaces()?.map { it.name }?.toTypedArray() ?: emptyArray()

    override fun getRegisteredFaceCount(): Int = pipeline?.getRegisteredFaceCount() ?: 0

    override fun getEngineProcessPid(): Int = Process.myPid()

    companion object {
        private const val TAG = "LocalInferenceEngine"
    }
}
