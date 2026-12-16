package com.example.faceosproject.concurrency

import android.util.Log
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.Semaphore
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

/**
 * 生产者（摄像头分析线程）—消费者（推理线程池）调度器。
 *
 * 同步策略：
 * - 用 [Semaphore] 做“在途任务额度”限流，额度 = maxInFlight；
 * - 额度获取失败立即丢帧（配合 CameraX STRATEGY_KEEP_ONLY_LATEST），避免排队延迟无限增长；
 * - 任务无论正常结束、异常、还是线程池拒绝，都会在 finally 中 release 许可，保证不会泄漏。
 *
 * 注意：这里的 Semaphore 是进程内线程级同步设施，不是跨进程共享信号量；
 * 主进程与 :ai 进程之间的跨进程协调由 Binder 调用（同步 RPC）完成。
 */
class InferenceController(
    val threadCount: Int = 2,
    val maxInFlight: Int = 2,
    private val queueCapacity: Int = 8
) {
    private val semaphore = Semaphore(maxInFlight.coerceAtLeast(1))
    private var executor: ThreadPoolExecutor? = null

    private val droppedFrameCounter = AtomicInteger(0)
    private val processedFrameCounter = AtomicInteger(0)
    private val inFlightCounter = AtomicInteger(0)
    private var threadIndex = 0

    fun start() {
        executor = ThreadPoolExecutor(
            threadCount,
            threadCount,
            30L,
            TimeUnit.SECONDS,
            ArrayBlockingQueue(queueCapacity),
            { r ->
                Thread(r, "AI-Infer-${threadIndex++}").apply {
                    priority = Thread.NORM_PRIORITY + 2
                }
            },
            ThreadPoolExecutor.AbortPolicy()
        )
        Log.i(TAG, "started threads=$threadCount maxInFlight=$maxInFlight queue=$queueCapacity")
    }

    /**
     * 提交一个推理任务。
     * @return false 表示本帧被丢弃（额度已满或线程池拒绝），调用方据此累计丢帧。
     */
    fun submitTask(timeoutMs: Long = 0, task: () -> Unit): Boolean {
        val pool = executor
        if (pool == null || pool.isShutdown) return false

        val acquired = if (timeoutMs > 0) {
            semaphore.tryAcquire(timeoutMs, TimeUnit.MILLISECONDS)
        } else {
            semaphore.tryAcquire()
        }
        if (!acquired) {
            droppedFrameCounter.incrementAndGet()
            return false
        }

        inFlightCounter.incrementAndGet()
        return try {
            pool.execute {
                try {
                    task()
                } finally {
                    inFlightCounter.decrementAndGet()
                    semaphore.release()
                    processedFrameCounter.incrementAndGet()
                }
            }
            true
        } catch (e: RejectedExecutionException) {
            // 线程池队列已满：必须回滚额度，否则许可会被永久占用
            inFlightCounter.decrementAndGet()
            semaphore.release()
            droppedFrameCounter.incrementAndGet()
            Log.w(TAG, "Task rejected, frame dropped")
            false
        }
    }

    fun getAvailablePermits(): Int = semaphore.availablePermits()

    fun getInFlightTasks(): Int = inFlightCounter.get()

    fun getQueuedTaskCount(): Int = executor?.queue?.size ?: 0

    fun getActiveThreadCount(): Int = executor?.activeCount ?: 0

    fun getDroppedFrames(): Int = droppedFrameCounter.get()

    fun getProcessedFrames(): Int = processedFrameCounter.get()

    fun resetCounters() {
        droppedFrameCounter.set(0)
        processedFrameCounter.set(0)
    }

    fun stop() {
        val pool = executor
        executor = null
        if (pool == null) return

        val pending = pool.queue.toList()
        pool.queue.clear()
        pool.shutdownNow()

        // 队列中被丢弃的任务从未执行，需要为它们归还许可
        for (i in pending.indices) {
            semaphore.release()
            droppedFrameCounter.incrementAndGet()
        }
        inFlightCounter.set(0)
        Log.i(TAG, "stopped, discarded ${pending.size} queued tasks")
    }

    companion object {
        private const val TAG = "InferenceController"
    }
}
