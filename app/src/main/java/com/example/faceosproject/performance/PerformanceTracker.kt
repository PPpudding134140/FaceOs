package com.example.faceosproject.performance

import com.example.faceosproject.data.PerformanceStats
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlin.math.ceil

/**
 * 性能埋点与统计。
 * - 所有更新都通过 copy() 生成新快照，保证 StateFlow 能正确触发 UI 刷新；
 * - 延迟保留最近 120 个样本，实时计算 P50/P95，满足实验报告中位数/尾部延迟的要求。
 */
class PerformanceTracker {

    private val _stats = MutableStateFlow(PerformanceStats())
    val stats: StateFlow<PerformanceStats> = _stats

    private val totalLatencies = ArrayDeque<Long>()
    private val detectionLatencies = ArrayDeque<Long>()
    private val livenessLatencies = ArrayDeque<Long>()
    private val recognitionLatencies = ArrayDeque<Long>()

    private var lastFpsTime = System.currentTimeMillis()
    private var frameCount = 0

    private fun update(block: (PerformanceStats) -> Unit) {
        val next = _stats.value.copy()
        block(next)
        _stats.value = next
    }

    fun recordDetection(latency: Long) {
        push(detectionLatencies, latency)
        update { it.detectionCount++; it.totalDetectionLatency += latency }
    }

    fun recordLiveness(latency: Long) {
        push(livenessLatencies, latency)
        update { it.livenessCount++; it.totalLivenessLatency += latency }
    }

    fun recordRecognition(latency: Long) {
        push(recognitionLatencies, latency)
        update { it.recognitionCount++; it.totalRecognitionLatency += latency }
    }

    fun recordTotal(latency: Long) {
        push(totalLatencies, latency)
        update {
            it.p50Total = percentile(totalLatencies, 50)
            it.p95Total = percentile(totalLatencies, 95)
            it.p50Detection = percentile(detectionLatencies, 50)
            it.p95Detection = percentile(detectionLatencies, 95)
            it.p50Liveness = percentile(livenessLatencies, 50)
            it.p95Liveness = percentile(livenessLatencies, 95)
            it.p50Recognition = percentile(recognitionLatencies, 50)
            it.p95Recognition = percentile(recognitionLatencies, 95)
        }
    }

    fun recordFrameProcessed() {
        val next = _stats.value.copy()
        next.processedFrames++

        val now = System.currentTimeMillis()
        val elapsed = now - lastFpsTime
        frameCount++
        if (elapsed >= 1000) {
            next.fps = frameCount * 1000f / elapsed
            frameCount = 0
            lastFpsTime = now
        }
        _stats.value = next
    }

    fun recordFrameDropped() {
        update { it.droppedFrames++ }
    }

    /** 记录活体/识别结果分布，便于统计误接受/误拒绝的原始数据 */
    fun recordOutcome(isLive: Boolean, known: Boolean, faceCount: Int) {
        update {
            if (isLive) it.liveCount++ else it.attackCount++
            if (known) it.knownCount++ else it.unknownCount++
            if (faceCount > 1) it.multiFaceCount++
        }
    }

    fun updateRuntime(availablePermits: Int, queuedTasks: Int, inFlightTasks: Int) {
        update {
            it.semaphoreAvailablePermits = availablePermits
            it.semaphoreQueuedTasks = queuedTasks
            it.inFlightTasks = inFlightTasks
        }
    }

    fun updateProcessInfo(mainPid: Int, aiPid: Int) {
        update {
            it.mainProcessPid = mainPid
            it.aiProcessPid = aiPid
        }
    }

    fun updateIpcStats(requestCount: Int, avgLatencyUs: Long, errors: Int) {
        update {
            it.ipcRequestCount = requestCount
            it.avgIpcLatency = avgLatencyUs
            it.ipcErrorCount = errors
        }
    }

    /** 四段式 I/O 时间线（单位 ms） */
    fun updateTimeline(
        queueWaitMs: Long,
        ipcInMs: Long,
        pipelineMs: Long,
        ipcOutMs: Long,
        uiLatencyMs: Long,
        e2eMs: Long
    ) {
        update {
            it.queueWaitMs = queueWaitMs
            it.ipcInMs = ipcInMs
            it.pipelineMs = pipelineMs
            it.ipcOutMs = ipcOutMs
            it.uiLatencyMs = uiLatencyMs
            it.e2eMs = e2eMs
        }
    }

    fun getAvgDetectionLatency(): Long {
        val s = _stats.value
        return if (s.detectionCount > 0) s.totalDetectionLatency / s.detectionCount else 0
    }

    fun getAvgLivenessLatency(): Long {
        val s = _stats.value
        return if (s.livenessCount > 0) s.totalLivenessLatency / s.livenessCount else 0
    }

    fun getAvgRecognitionLatency(): Long {
        val s = _stats.value
        return if (s.recognitionCount > 0) s.totalRecognitionLatency / s.recognitionCount else 0
    }

    fun reset() {
        totalLatencies.clear()
        detectionLatencies.clear()
        livenessLatencies.clear()
        recognitionLatencies.clear()
        _stats.value = PerformanceStats()
        frameCount = 0
        lastFpsTime = System.currentTimeMillis()
    }

    private fun push(queue: ArrayDeque<Long>, value: Long) {
        queue.addLast(value)
        if (queue.size > MAX_SAMPLES) queue.removeFirst()
    }

    private fun percentile(queue: ArrayDeque<Long>, p: Int): Long {
        if (queue.isEmpty()) return 0
        val sorted = queue.sorted()
        val index = (ceil(p / 100.0 * sorted.size).toInt() - 1).coerceIn(0, sorted.size - 1)
        return sorted[index]
    }

    companion object {
        private const val MAX_SAMPLES = 120
    }
}
