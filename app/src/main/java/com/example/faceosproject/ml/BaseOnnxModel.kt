package com.example.faceosproject.ml

import android.content.Context
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer

abstract class BaseOnnxModel(
    protected val context: Context,
    protected val modelFileName: String
) {
    protected var ortEnvironment: OrtEnvironment? = null
    protected var ortSession: OrtSession? = null
    protected var inputName: String = ""
    var isInitialized = false
        protected set

    open fun initialize() {
        try {
            ortEnvironment = OrtEnvironment.getEnvironment()
            val sessionOptions = OrtSession.SessionOptions()
            sessionOptions.setIntraOpNumThreads(4)
            sessionOptions.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)

            val modelBytes = context.assets.open(modelFileName).readBytes()
            ortSession = ortEnvironment?.createSession(modelBytes, sessionOptions)

            inputName = ortSession?.inputNames?.firstOrNull() ?: ""
            isInitialized = true
            Log.i(TAG, "$modelFileName initialized successfully")
        } catch (e: Exception) {
            Log.e(TAG, "Failed to initialize $modelFileName", e)
            isInitialized = false
        }
    }

    open fun release() {
        try {
            ortSession?.close()
            ortSession = null
            ortEnvironment = null
            isInitialized = false
        } catch (e: Exception) {
            Log.e(TAG, "Error releasing model", e)
        }
    }

    protected fun runInference(inputBuffer: FloatBuffer, shape: LongArray): OrtSession.Result? {
        if (!isInitialized || ortSession == null) return null

        var inputTensor: OnnxTensor? = null
        return try {
            inputTensor = OnnxTensor.createTensor(ortEnvironment, inputBuffer, shape)
            val inputs = mapOf(inputName to inputTensor!!)
            ortSession?.run(inputs)
        } catch (e: Exception) {
            Log.e(TAG, "Inference error", e)
            null
        } finally {
            // 输入 Tensor 持有 native 内存，每帧必须显式释放，否则长时间运行会内存泄漏
            try {
                inputTensor?.close()
            } catch (e: Exception) {
                Log.w(TAG, "Close input tensor failed", e)
            }
        }
    }

    companion object {
        private const val TAG = "BaseOnnxModel"
    }
}
