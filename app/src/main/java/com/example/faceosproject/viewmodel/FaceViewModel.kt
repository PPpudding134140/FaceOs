package com.example.faceosproject.viewmodel

import android.app.Application
import android.content.Context
import android.os.Process
import android.os.SystemClock
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.faceosproject.concurrency.InferenceController
import com.example.faceosproject.data.EngineConfig
import com.example.faceosproject.data.InferenceMode
import com.example.faceosproject.data.PerformanceStats
import com.example.faceosproject.inproc.LocalInferenceEngine
import com.example.faceosproject.ipc.EngineState
import com.example.faceosproject.ipc.InferenceEngine
import com.example.faceosproject.ipc.InferenceServiceConnector
import com.example.faceosproject.ipc.IpcPipelineResult
import com.example.faceosproject.ipc.IpcStats
import com.example.faceosproject.performance.PerformanceTracker
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.receiveAsFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.util.concurrent.atomic.AtomicInteger

/**
 * 主进程侧的编排者：
 * - 持有摄像头帧 -> 有界提交 -> 推理引擎（本地或 Binder）-> 结果发布 的完整链路；
 * - 维护单/双进程、线程数、在途任务额度等实验配置；
 * - 计算四段式时延并保存最近一帧，供注册/删除使用。
 */
class FaceViewModel(application: Application) : AndroidViewModel(application) {

    private val context: Context = application.applicationContext
    private val tracker = PerformanceTracker()

    private var engine: InferenceEngine = createEngine(EngineConfig.load(context).mode)
    private var controller = InferenceController()
    private var collectorJobs = mutableListOf<Job>()
    private var initialized = false

    private val _config = MutableStateFlow(EngineConfig.load(context))
    val config: StateFlow<EngineConfig> = _config.asStateFlow()

    private val _pipelineResult = MutableStateFlow<IpcPipelineResult?>(null)
    val pipelineResult: StateFlow<IpcPipelineResult?> = _pipelineResult.asStateFlow()

    private val _performanceStats = MutableStateFlow(PerformanceStats())
    val performanceStats: StateFlow<PerformanceStats> = _performanceStats.asStateFlow()

    private val _connectionState = MutableStateFlow(EngineState.DISCONNECTED)
    val connectionState: StateFlow<EngineState> = _connectionState.asStateFlow()

    private val _ipcStats = MutableStateFlow(IpcStats())
    val ipcStats: StateFlow<IpcStats> = _ipcStats.asStateFlow()

    private val _engineReady = MutableStateFlow(false)
    val engineReady: StateFlow<Boolean> = _engineReady.asStateFlow()

    private val _lastError = MutableStateFlow<String?>(null)
    val lastError: StateFlow<String?> = _lastError.asStateFlow()

    private val _registeredNames = MutableStateFlow<List<String>>(emptyList())
    val registeredNames: StateFlow<List<String>> = _registeredNames.asStateFlow()

    private val _engineInfo = MutableStateFlow("")
    val engineInfo: StateFlow<String> = _engineInfo.asStateFlow()

    private val messages = Channel<String>(Channel.BUFFERED)
    val messageFlow = messages.receiveAsFlow()

    private val requestIdCounter = AtomicInteger(0)

    @Volatile
    private var isProcessing = false

    /** 最近一帧（含检测关键点），用于“注册当前人脸” */
    private data class FrameSnapshot(
        val nv21: ByteArray,
        val width: Int,
        val height: Int,
        val rotation: Int,
        val landmarks: FloatArray,
        val isLive: Boolean
    )

    @Volatile
    private var lastFrame: FrameSnapshot? = null

    fun initialize() {
        if (initialized) return
        initialized = true

        startEngine(_config.value)
        startStatsLoop()
        refreshRegisteredNames()
    }

    // ------------------------------------------------------------------
    // 配置与引擎生命周期
    // ------------------------------------------------------------------

    private fun createEngine(mode: InferenceMode): InferenceEngine =
        if (mode == InferenceMode.DUAL_PROCESS) {
            InferenceServiceConnector(context)
        } else {
            LocalInferenceEngine(context)
        }

    private fun startEngine(config: EngineConfig) {
        // 切换配置时先停止旧引擎与线程池，避免新旧会话交叉
        val wasProcessing = isProcessing
        isProcessing = false

        collectorJobs.forEach { it.cancel() }
        collectorJobs.clear()
        engine.stop()
        controller.stop()

        engine = createEngine(config.mode)
        controller = InferenceController(
            threadCount = config.threadCount,
            maxInFlight = config.maxInFlight
        )
        controller.start()

        // 一次实验配置对应一轮干净统计
        tracker.reset()
        lastFrame = null
        _pipelineResult.value = null
        _registeredNames.value = emptyList()

        collectorJobs += viewModelScope.launch {
            engine.connectionState.collect {
                _connectionState.value = it
                if (it == EngineState.CONNECTED) {
                    updateProcessInfo()
                    refreshRegisteredNames()
                }
            }
        }
        collectorJobs += viewModelScope.launch {
            engine.ipcStats.collect { _ipcStats.value = it }
        }
        collectorJobs += viewModelScope.launch {
            engine.ready.collect { _engineReady.value = it }
        }
        collectorJobs += viewModelScope.launch {
            engine.lastError.collect { _lastError.value = it }
        }

        _engineInfo.value = engine.engineInfo
        engine.start()
        isProcessing = wasProcessing
        Log.i(TAG, "engine restarted: ${config.mode} threads=${config.threadCount} inFlight=${config.maxInFlight}")
    }

    fun updateMode(mode: InferenceMode) {
        applyConfig(_config.value.copy(mode = mode))
    }

    fun updateThreadCount(threads: Int) {
        applyConfig(_config.value.copy(threadCount = threads))
    }

    fun updateMaxInFlight(limit: Int) {
        applyConfig(_config.value.copy(maxInFlight = limit))
    }

    private fun applyConfig(newConfig: EngineConfig) {
        EngineConfig.save(context, newConfig)
        _config.value = newConfig
        startEngine(newConfig)
        sendMessage("已切换为${newConfig.mode.label} / 线程${newConfig.threadCount} / 在途${newConfig.maxInFlight}")
    }

    fun reconnect() {
        startEngine(_config.value)
    }

    // ------------------------------------------------------------------
    // 帧处理
    // ------------------------------------------------------------------

    fun processFrame(nv21: ByteArray, width: Int, height: Int, rotation: Int, captureTime: Long) {
        // 服务未连接或模型未就绪时不投递任务，避免无效 Binder 调用刷满错误计数
        if (!isProcessing || _connectionState.value != EngineState.CONNECTED || !_engineReady.value) return

        val submitted = controller.submitTask {
            val submitTime = SystemClock.elapsedRealtime()
            val requestId = requestIdCounter.incrementAndGet()
            val result = engine.processFrame(
                requestId = requestId,
                nv21Data = nv21,
                width = width,
                height = height,
                rotation = rotation,
                captureTime = captureTime,
                enableRecognition = true
            )
            val receiveTime = SystemClock.elapsedRealtime()
            if (result != null) {
                publishResult(result, submitTime, receiveTime, nv21, width, height, rotation)
            }
        }

        if (!submitted) {
            tracker.recordFrameDropped()
        }
    }

    private fun publishResult(
        result: IpcPipelineResult,
        submitTime: Long,
        receiveTime: Long,
        nv21: ByteArray,
        sourceWidth: Int,
        sourceHeight: Int,
        rotation: Int
    ) {
        _pipelineResult.value = result
        tracker.recordFrameProcessed()

        if (result.detection.hasFace) {
            tracker.recordDetection(result.detection.detectionLatency)
            tracker.recordLiveness(result.liveness.livenessLatency)
            if (result.recognition.recognitionLatency > 0) {
                tracker.recordRecognition(result.recognition.recognitionLatency)
            }
            tracker.recordOutcome(
                isLive = result.liveness.isLive,
                known = result.recognition.isKnown,
                faceCount = result.faceCount
            )
            tracker.recordTotal(result.pipelineLatency)

            // 保存“产生该结果的那一帧”的原始数据（未旋转），注册时服务端按同一 rotation 重新转正
            lastFrame = FrameSnapshot(
                nv21 = nv21,
                width = sourceWidth,
                height = sourceHeight,
                rotation = rotation,
                landmarks = result.detection.landmarks.copyOf(),
                isLive = result.liveness.isLive
            )
        }

        // 四段式时间线：队列等待 -> IPC 去程 -> 推理 -> IPC 回程 -> UI 显示
        val queueWait = (submitTime - result.captureTime).coerceAtLeast(0)
        val ipcIn = (result.serviceEnterTime - submitTime).coerceAtLeast(0)
        val pipeline = (result.inferenceEndTime - result.inferenceStartTime).coerceAtLeast(0)
        val ipcOut = (receiveTime - result.inferenceEndTime).coerceAtLeast(0)
        val uiLatency = (SystemClock.elapsedRealtime() - receiveTime).coerceAtLeast(0)
        val e2e = (receiveTime - result.captureTime).coerceAtLeast(0)
        tracker.updateTimeline(queueWait, ipcIn, pipeline, ipcOut, uiLatency, e2e)

        if (result.requestId % 30 == 0) {
            Log.i(
                IO_TAG,
                "req=${result.requestId} capture=${result.captureTime} submit=$submitTime " +
                        "serviceEnter=${result.serviceEnterTime} inferStart=${result.inferenceStartTime} " +
                        "inferEnd=${result.inferenceEndTime} serviceExit=${result.serviceExitTime} " +
                        "receive=$receiveTime pid=${Process.myPid()} face=${result.faceCount}"
            )
        }
    }

    // ------------------------------------------------------------------
    // 注册 / 删除
    // ------------------------------------------------------------------

    fun registerCurrentFace(name: String) {
        val trimmed = name.trim()
        if (trimmed.isEmpty()) {
            sendMessage("姓名不能为空")
            return
        }
        val snapshot = lastFrame
        if (snapshot == null) {
            sendMessage("未检测到人脸，请正对摄像头后再注册")
            return
        }
        if (!snapshot.isLive) {
            sendMessage("活体校验未通过，拒绝注册（防止照片/屏幕攻击）")
            return
        }
        if (_registeredNames.value.contains(trimmed)) {
            sendMessage("姓名已存在，请换一个名字")
            return
        }

        viewModelScope.launch(Dispatchers.Default) {
            val ok = engine.registerFace(
                name = trimmed,
                nv21Data = snapshot.nv21,
                width = snapshot.width,
                height = snapshot.height,
                rotation = snapshot.rotation,
                landmarks = snapshot.landmarks
            )
            if (ok) {
                refreshRegisteredNames()
                sendMessage("注册成功：$trimmed")
            } else {
                sendMessage("注册失败：该人脸可能已注册（重复注册被拒绝）")
            }
        }
    }

    fun deleteFace(name: String) {
        viewModelScope.launch(Dispatchers.Default) {
            val ok = engine.deleteFace(name)
            refreshRegisteredNames()
            sendMessage(if (ok) "已删除用户：$name" else "删除失败：$name")
        }
    }

    fun refreshRegisteredNames() {
        viewModelScope.launch(Dispatchers.Default) {
            _registeredNames.value = engine.getRegisteredFaceNames().toList().sorted()
        }
    }

    // ------------------------------------------------------------------
    // 统计轮询
    // ------------------------------------------------------------------

    private fun startStatsLoop() {
        viewModelScope.launch(Dispatchers.Default) {
            var tick = 0
            while (isActive) {
                tracker.updateRuntime(
                    availablePermits = controller.getAvailablePermits(),
                    queuedTasks = controller.getQueuedTaskCount(),
                    inFlightTasks = controller.getInFlightTasks()
                )
                val ipc = _ipcStats.value
                tracker.updateIpcStats(ipc.totalRequests, ipc.avgLatencyUs, ipc.errorCount)
                _performanceStats.value = tracker.stats.value

                // 每秒刷新一次进程信息，避免过于频繁的 Binder 查询
                if (tick % 4 == 0) {
                    updateProcessInfo()
                }
                tick++
                delay(250)
            }
        }
    }

    private fun updateProcessInfo() {
        val mainPid = Process.myPid()
        val aiPid = engine.getEngineProcessPid()
        tracker.updateProcessInfo(mainPid, aiPid)
    }

    // ------------------------------------------------------------------
    // 生命周期
    // ------------------------------------------------------------------

    fun startProcessing() {
        isProcessing = true
    }

    fun stopProcessing() {
        isProcessing = false
    }

    private fun sendMessage(text: String) {
        messages.trySend(text)
    }

    override fun onCleared() {
        super.onCleared()
        collectorJobs.forEach { it.cancel() }
        controller.stop()
        engine.stop()
        messages.close()
    }

    companion object {
        private const val TAG = "FaceViewModel"
        private const val IO_TAG = "IO-Trace"
    }
}
