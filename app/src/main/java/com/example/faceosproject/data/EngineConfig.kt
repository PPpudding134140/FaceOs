package com.example.faceosproject.data

import android.content.Context

/** 推理部署模式：单进程（主进程内线程）/ 双进程（独立 :ai 服务进程 + Binder） */
enum class InferenceMode(val label: String) {
    SINGLE_PROCESS("单进程"),
    DUAL_PROCESS("双进程")
}

/**
 * 可比较的实验配置。
 * 通过系统设置页实时修改，用于完成“单/双进程”“线程数”“在途任务上限”的对照实验。
 */
data class EngineConfig(
    val mode: InferenceMode = InferenceMode.DUAL_PROCESS,
    val threadCount: Int = 2,
    val maxInFlight: Int = 2
) {
    companion object {
        private const val PREFS = "engine_config"
        private const val KEY_MODE = "mode"
        private const val KEY_THREADS = "threads"
        private const val KEY_INFLIGHT = "max_inflight"

        private val allowedThreads = intArrayOf(1, 2, 4)
        private val allowedInFlight = intArrayOf(1, 2, 3, 4)

        /**
         * 读取持久化配置。SharedPreferences 属于应用沙箱内的文件 I/O，
         * 主进程与 :ai 进程都可以读到同一份配置。
         */
        fun load(context: Context): EngineConfig {
            val sp = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            val mode = if (sp.getString(KEY_MODE, InferenceMode.DUAL_PROCESS.name) ==
                InferenceMode.SINGLE_PROCESS.name
            ) InferenceMode.SINGLE_PROCESS else InferenceMode.DUAL_PROCESS
            val threads = sp.getInt(KEY_THREADS, 2).let { if (it in allowedThreads) it else 2 }
            val inFlight = sp.getInt(KEY_INFLIGHT, 2).let { if (it in allowedInFlight) it else 2 }
            return EngineConfig(mode, threads, inFlight)
        }

        fun save(context: Context, config: EngineConfig) {
            context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .edit()
                .putString(KEY_MODE, config.mode.name)
                .putInt(KEY_THREADS, config.threadCount)
                .putInt(KEY_INFLIGHT, config.maxInFlight)
                .apply()
        }
    }
}
