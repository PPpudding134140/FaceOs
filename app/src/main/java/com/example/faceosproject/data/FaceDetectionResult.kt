package com.example.faceosproject.data

data class FaceDetectionResult(
    val boundingBox: BoundingBox,
    val landmarks: Landmarks,
    val confidence: Float
)

data class BoundingBox(
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float
) {
    val width: Float get() = x2 - x1
    val height: Float get() = y2 - y1
    val centerX: Float get() = (x1 + x2) / 2f
    val centerY: Float get() = (y1 + y2) / 2f
}

data class Landmarks(
    val points: Array<FloatArray>
) {
    val leftEye: FloatArray get() = points[0]
    val rightEye: FloatArray get() = points[1]
    val nose: FloatArray get() = points[2]
    val leftMouth: FloatArray get() = points[3]
    val rightMouth: FloatArray get() = points[4]

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (javaClass != other?.javaClass) return false
        other as Landmarks
        return points.contentDeepEquals(other.points)
    }

    override fun hashCode(): Int {
        return points.contentDeepHashCode()
    }
}

data class FaceRecognitionResult(
    val name: String,
    val similarity: Float,
    val isKnown: Boolean,
    val feature: FloatArray? = null
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (javaClass != other?.javaClass) return false
        other as FaceRecognitionResult
        if (name != other.name) return false
        if (similarity != other.similarity) return false
        if (isKnown != other.isKnown) return false
        if (feature != null) {
            if (other.feature == null) return false
            if (!feature.contentEquals(other.feature)) return false
        } else if (other.feature != null) return false
        return true
    }

    override fun hashCode(): Int {
        var result = name.hashCode()
        result = 31 * result + similarity.hashCode()
        result = 31 * result + isKnown.hashCode()
        result = 31 * result + (feature?.contentHashCode() ?: 0)
        return result
    }
}

/**
 * 活体检测结果。
 * attackType 由 MiniFASNetV2 的三分类输出得到：0=真人，1=打印照片攻击，2=屏幕重放攻击。
 */
data class LivenessResult(
    val isLive: Boolean,
    val liveScore: Float,
    val attackScore: Float,
    val attackType: String = ""
)

data class PipelineResult(
    val detection: FaceDetectionResult?,
    val liveness: LivenessResult?,
    val recognition: FaceRecognitionResult?,
    val faceCount: Int = 0,
    val detectionLatency: Long = 0,
    val alignmentLatency: Long = 0,
    val livenessLatency: Long = 0,
    val recognitionLatency: Long = 0,
    val totalLatency: Long = 0,
    val inferenceStartTime: Long = 0,
    val inferenceEndTime: Long = 0
)

data class RegisteredFace(
    val id: Long = 0,
    val name: String,
    val feature: FloatArray,
    val createTime: Long = System.currentTimeMillis()
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (javaClass != other?.javaClass) return false
        other as RegisteredFace
        if (id != other.id) return false
        if (name != other.name) return false
        if (!feature.contentEquals(other.feature)) return false
        if (createTime != other.createTime) return false
        return true
    }

    override fun hashCode(): Int {
        var result = id.hashCode()
        result = 31 * result + name.hashCode()
        result = 31 * result + feature.contentHashCode()
        result = 31 * result + createTime.hashCode()
        return result
    }
}

/**
 * 调试面板展示用的运行指标快照。
 * 说明：这里使用 var + copy 的方式发布，避免直接修改 StateFlow 中的同一实例导致 UI 不刷新。
 */
data class PerformanceStats(
    var detectionCount: Int = 0,
    var totalDetectionLatency: Long = 0,
    var livenessCount: Int = 0,
    var totalLivenessLatency: Long = 0,
    var recognitionCount: Int = 0,
    var totalRecognitionLatency: Long = 0,
    var droppedFrames: Int = 0,
    var processedFrames: Int = 0,
    var fps: Float = 0f,
    var semaphoreAvailablePermits: Int = 0,
    var semaphoreQueuedTasks: Int = 0,
    var inFlightTasks: Int = 0,
    var mainProcessPid: Int = 0,
    var aiProcessPid: Int = 0,
    var ipcRequestCount: Int = 0,
    var avgIpcLatency: Long = 0,
    var ipcErrorCount: Int = 0,
    var p50Total: Long = 0,
    var p95Total: Long = 0,
    var p50Detection: Long = 0,
    var p95Detection: Long = 0,
    var p50Liveness: Long = 0,
    var p95Liveness: Long = 0,
    var p50Recognition: Long = 0,
    var p95Recognition: Long = 0,
    var liveCount: Int = 0,
    var attackCount: Int = 0,
    var knownCount: Int = 0,
    var unknownCount: Int = 0,
    var multiFaceCount: Int = 0,
    var queueWaitMs: Long = 0,
    var ipcInMs: Long = 0,
    var pipelineMs: Long = 0,
    var ipcOutMs: Long = 0,
    var uiLatencyMs: Long = 0,
    var e2eMs: Long = 0
)
