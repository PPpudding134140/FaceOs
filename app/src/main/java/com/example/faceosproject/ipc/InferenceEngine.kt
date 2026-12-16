package com.example.faceosproject.ipc

import kotlinx.coroutines.flow.StateFlow

/** 推理引擎连接状态（单进程模式下表示模型加载状态） */
enum class EngineState {
    DISCONNECTED,
    CONNECTING,
    CONNECTED,
    ERROR
}

/** IPC 统计，用于调试面板展示请求次数与往返时延（微秒精度，便于观察 Binder 开销） */
data class IpcStats(
    val totalRequests: Int = 0,
    val avgLatencyUs: Long = 0,
    val lastLatencyUs: Long = 0,
    val errorCount: Int = 0
)

/**
 * 推理引擎抽象：双进程实现走 Binder（InferenceServiceConnector），
 * 单进程实现直接在本进程工作线程中调用 FacePipeline（LocalInferenceEngine）。
 * 两者返回完全相同的 IpcPipelineResult，便于做单/双进程对照实验。
 */
interface InferenceEngine {
    val connectionState: StateFlow<EngineState>
    val ipcStats: StateFlow<IpcStats>
    val ready: StateFlow<Boolean>
    val lastError: StateFlow<String?>

    /** 引擎描述，如 "Binder/ONNX-CPU" */
    val engineInfo: String

    fun start()
    fun stop()

    fun processFrame(
        requestId: Int,
        nv21Data: ByteArray,
        width: Int,
        height: Int,
        rotation: Int,
        captureTime: Long,
        enableRecognition: Boolean
    ): IpcPipelineResult?

    fun registerFace(
        name: String,
        nv21Data: ByteArray,
        width: Int,
        height: Int,
        rotation: Int,
        landmarks: FloatArray
    ): Boolean

    fun deleteFace(name: String): Boolean

    fun getRegisteredFaceNames(): Array<String>

    fun getRegisteredFaceCount(): Int

    fun getEngineProcessPid(): Int
}
