package com.example.faceosproject.ipc

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.Process
import android.os.RemoteException
import android.os.SystemClock
import android.util.Log
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow

/**
 * 双进程推理引擎：主进程通过 AIDL/Binder 连接 :ai 进程中的 InferenceService。
 *
 * 故障处理：
 * - onServiceDisconnected / onBindingDied / onNullBinding 都会触发自动重连（最多 5 次）；
 * - Binder 调用抛出 DeadObjectException 时立即重置连接并重连；
 * - 所有异常都会累计到 ipcStats.errorCount，UI 上展示“断连/重连中”。
 */
class InferenceServiceConnector(private val context: Context) : InferenceEngine {

    private var service: IRemoteInferenceService? = null
    private var isBound = false
    private var shouldRun = false
    private var retryCount = 0
    private val handler = Handler(Looper.getMainLooper())

    private val _connectionState = MutableStateFlow(EngineState.DISCONNECTED)
    override val connectionState: StateFlow<EngineState> = _connectionState

    private val _ipcStats = MutableStateFlow(IpcStats())
    override val ipcStats: StateFlow<IpcStats> = _ipcStats

    private val _ready = MutableStateFlow(false)
    override val ready: StateFlow<Boolean> = _ready

    private val _lastError = MutableStateFlow<String?>(null)
    override val lastError: StateFlow<String?> = _lastError

    override val engineInfo: String
        get() = "Binder/ONNX-CPU"

    private val readyPoller = object : Runnable {
        override fun run() {
            val s = service
            if (isBound && s != null) {
                try {
                    _ready.value = s.isPipelineReady()
                } catch (e: RemoteException) {
                    handleBinderFailure(e)
                }
            }
            if (shouldRun) handler.postDelayed(this, 1000)
        }
    }

    private val connection = object : ServiceConnection {
        override fun onServiceConnected(className: ComponentName, binder: IBinder) {
            service = IRemoteInferenceService.Stub.asInterface(binder)
            isBound = true
            retryCount = 0
            _connectionState.value = EngineState.CONNECTED
            _lastError.value = null
            Log.i(TAG, "connected, aiPid=${safeAiPid()}")
            handler.removeCallbacks(readyPoller)
            handler.post(readyPoller)
        }

        override fun onServiceDisconnected(className: ComponentName) {
            Log.w(TAG, "service disconnected")
            service = null
            isBound = false
            _ready.value = false
            _connectionState.value = EngineState.DISCONNECTED
            _lastError.value = "推理服务进程断开"
            scheduleReconnect()
        }

        override fun onBindingDied(name: ComponentName) {
            Log.w(TAG, "binding died")
            handleBinderFailure(null)
        }

        override fun onNullBinding(name: ComponentName) {
            Log.w(TAG, "null binding")
            isBound = false
            service = null
            _ready.value = false
            _connectionState.value = EngineState.ERROR
            _lastError.value = "推理服务绑定失败（onNullBinding）"
            scheduleReconnect()
        }
    }

    override fun start() {
        if (shouldRun && isBound) return
        shouldRun = true
        bind()
    }

    override fun stop() {
        shouldRun = false
        handler.removeCallbacksAndMessages(null)
        if (isBound) {
            try {
                context.unbindService(connection)
            } catch (e: Exception) {
                Log.w(TAG, "unbind failed", e)
            }
        }
        isBound = false
        service = null
        _ready.value = false
        _connectionState.value = EngineState.DISCONNECTED
    }

    private fun bind() {
        if (isBound) return
        _connectionState.value = EngineState.CONNECTING
        try {
            val intent = Intent(context, InferenceService::class.java)
            val bound = context.bindService(intent, connection, Context.BIND_AUTO_CREATE)
            if (!bound) {
                _connectionState.value = EngineState.ERROR
                _lastError.value = "bindService 返回 false"
                scheduleReconnect()
            }
        } catch (e: Exception) {
            _connectionState.value = EngineState.ERROR
            _lastError.value = "绑定异常: ${e.message}"
            scheduleReconnect()
        }
    }

    private fun scheduleReconnect() {
        if (!shouldRun) return
        if (retryCount >= MAX_RETRY) {
            _connectionState.value = EngineState.ERROR
            _lastError.value = "推理服务多次重连失败，请手动重连"
            return
        }
        retryCount++
        val delay = 500L * retryCount
        Log.i(TAG, "reconnect #$retryCount in ${delay}ms")
        handler.removeCallbacksAndMessages(null)
        handler.postDelayed({
            if (shouldRun) {
                isBound = false
                bind()
            }
        }, delay)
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
        val s = service
        if (!isBound || s == null) {
            recordError("服务未连接")
            return null
        }

        val startNs = SystemClock.elapsedRealtimeNanos()
        return try {
            val result = s.processFrame(
                requestId, nv21Data, width, height, rotation, captureTime, enableRecognition
            )
            updateIpcStats((SystemClock.elapsedRealtimeNanos() - startNs) / 1000)
            if (result.serviceEnterTime > 0) _ready.value = true
            result
        } catch (e: RemoteException) {
            handleBinderFailure(e)
            null
        } catch (e: Exception) {
            recordError("IPC 调用异常: ${e.javaClass.simpleName}")
            null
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
        val s = service
        if (!isBound || s == null) {
            recordError("服务未连接")
            return false
        }
        return try {
            s.registerFace(name, nv21Data, width, height, rotation, landmarks)
        } catch (e: Exception) {
            handleBinderFailure(e)
            false
        }
    }

    override fun deleteFace(name: String): Boolean {
        val s = service ?: return false
        return try {
            s.deleteFace(name)
        } catch (e: Exception) {
            handleBinderFailure(e)
            false
        }
    }

    override fun getRegisteredFaceNames(): Array<String> {
        val s = service ?: return emptyArray()
        return try {
            s.registeredFaceNames ?: emptyArray()
        } catch (e: Exception) {
            handleBinderFailure(e)
            emptyArray()
        }
    }

    override fun getRegisteredFaceCount(): Int {
        val s = service ?: return 0
        return try {
            s.registeredFaceCount
        } catch (e: Exception) {
            handleBinderFailure(e)
            0
        }
    }

    override fun getEngineProcessPid(): Int {
        val s = service ?: return -1
        return try {
            s.aiProcessPid
        } catch (e: Exception) {
            -1
        }
    }

    private fun safeAiPid(): Int = try {
        service?.aiProcessPid ?: -1
    } catch (e: Exception) {
        -1
    }

    private fun recordError(message: String) {
        val current = _ipcStats.value
        _ipcStats.value = current.copy(errorCount = current.errorCount + 1)
        _lastError.value = message
    }

    private fun handleBinderFailure(e: Exception?) {
        Log.e(TAG, "binder failure: ${e?.message}")
        recordError("Binder 异常: ${e?.javaClass?.simpleName ?: "unknown"}")
        _ready.value = false
        service = null
        if (isBound) {
            try {
                context.unbindService(connection)
            } catch (ignored: Exception) {
            }
        }
        isBound = false
        _connectionState.value = EngineState.DISCONNECTED
        scheduleReconnect()
    }

    private fun updateIpcStats(latencyUs: Long) {
        val current = _ipcStats.value
        val newTotal = current.totalRequests + 1
        val newAvg = (current.avgLatencyUs * current.totalRequests + latencyUs) / newTotal
        _ipcStats.value = current.copy(
            totalRequests = newTotal,
            avgLatencyUs = newAvg,
            lastLatencyUs = latencyUs
        )
    }

    companion object {
        private const val TAG = "InferenceConnector"
        private const val MAX_RETRY = 5
    }
}
