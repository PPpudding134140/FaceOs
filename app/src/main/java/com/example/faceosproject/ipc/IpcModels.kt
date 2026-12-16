package com.example.faceosproject.ipc

import android.os.Parcel
import android.os.Parcelable
import com.example.faceosproject.data.PipelineResult

/**
 * 跨进程传输的结果模型（Parcelable）。
 * 除业务结果外还携带四段式时间戳，用于在调试面板还原 I/O 事件链：
 * captureTime(摄像头回调) -> serviceEnterTime(Binder 进入服务) -> inferenceStartTime
 * -> inferenceEndTime -> serviceExitTime(Binder 返回)。
 */
data class IpcDetectionResult(
    val hasFace: Boolean = false,
    val x1: Float = 0f,
    val y1: Float = 0f,
    val x2: Float = 0f,
    val y2: Float = 0f,
    val confidence: Float = 0f,
    val landmarks: FloatArray = FloatArray(10),
    val detectionLatency: Long = 0
) : Parcelable {
    constructor(parcel: Parcel) : this(
        parcel.readByte() != 0.toByte(),
        parcel.readFloat(),
        parcel.readFloat(),
        parcel.readFloat(),
        parcel.readFloat(),
        parcel.readFloat(),
        parcel.createFloatArray() ?: FloatArray(10),
        parcel.readLong()
    )

    override fun writeToParcel(parcel: Parcel, flags: Int) {
        parcel.writeByte(if (hasFace) 1 else 0)
        parcel.writeFloat(x1)
        parcel.writeFloat(y1)
        parcel.writeFloat(x2)
        parcel.writeFloat(y2)
        parcel.writeFloat(confidence)
        parcel.writeFloatArray(landmarks)
        parcel.writeLong(detectionLatency)
    }

    override fun describeContents(): Int = 0

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (javaClass != other?.javaClass) return false
        other as IpcDetectionResult
        if (hasFace != other.hasFace) return false
        if (x1 != other.x1) return false
        if (y1 != other.y1) return false
        if (x2 != other.x2) return false
        if (y2 != other.y2) return false
        if (confidence != other.confidence) return false
        if (!landmarks.contentEquals(other.landmarks)) return false
        if (detectionLatency != other.detectionLatency) return false
        return true
    }

    override fun hashCode(): Int {
        var result = hasFace.hashCode()
        result = 31 * result + x1.hashCode()
        result = 31 * result + y1.hashCode()
        result = 31 * result + x2.hashCode()
        result = 31 * result + y2.hashCode()
        result = 31 * result + confidence.hashCode()
        result = 31 * result + landmarks.contentHashCode()
        result = 31 * result + detectionLatency.hashCode()
        return result
    }

    companion object CREATOR : Parcelable.Creator<IpcDetectionResult> {
        override fun createFromParcel(parcel: Parcel): IpcDetectionResult = IpcDetectionResult(parcel)
        override fun newArray(size: Int): Array<IpcDetectionResult?> = arrayOfNulls(size)
    }
}

data class IpcRecognitionResult(
    val name: String = "",
    val similarity: Float = 0f,
    val isKnown: Boolean = false,
    val recognitionLatency: Long = 0
) : Parcelable {
    constructor(parcel: Parcel) : this(
        parcel.readString() ?: "",
        parcel.readFloat(),
        parcel.readByte() != 0.toByte(),
        parcel.readLong()
    )

    override fun writeToParcel(parcel: Parcel, flags: Int) {
        parcel.writeString(name)
        parcel.writeFloat(similarity)
        parcel.writeByte(if (isKnown) 1 else 0)
        parcel.writeLong(recognitionLatency)
    }

    override fun describeContents(): Int = 0

    companion object CREATOR : Parcelable.Creator<IpcRecognitionResult> {
        override fun createFromParcel(parcel: Parcel): IpcRecognitionResult = IpcRecognitionResult(parcel)
        override fun newArray(size: Int): Array<IpcRecognitionResult?> = arrayOfNulls(size)
    }
}

data class IpcLivenessResult(
    val isLive: Boolean = false,
    val liveScore: Float = 0f,
    val attackScore: Float = 0f,
    val attackType: String = "",
    val livenessLatency: Long = 0
) : Parcelable {
    constructor(parcel: Parcel) : this(
        parcel.readByte() != 0.toByte(),
        parcel.readFloat(),
        parcel.readFloat(),
        parcel.readString() ?: "",
        parcel.readLong()
    )

    override fun writeToParcel(parcel: Parcel, flags: Int) {
        parcel.writeByte(if (isLive) 1 else 0)
        parcel.writeFloat(liveScore)
        parcel.writeFloat(attackScore)
        parcel.writeString(attackType)
        parcel.writeLong(livenessLatency)
    }

    override fun describeContents(): Int = 0

    companion object CREATOR : Parcelable.Creator<IpcLivenessResult> {
        override fun createFromParcel(parcel: Parcel): IpcLivenessResult = IpcLivenessResult(parcel)
        override fun newArray(size: Int): Array<IpcLivenessResult?> = arrayOfNulls(size)
    }
}

data class IpcPipelineResult(
    val requestId: Int = 0,
    val detection: IpcDetectionResult = IpcDetectionResult(),
    val liveness: IpcLivenessResult = IpcLivenessResult(),
    val recognition: IpcRecognitionResult = IpcRecognitionResult(),
    val faceCount: Int = 0,
    /** 旋转（转正）后送入模型的图像尺寸，UI 用于把检测框映射回预览坐标 */
    val imageWidth: Int = 0,
    val imageHeight: Int = 0,
    val captureTime: Long = 0,
    val serviceEnterTime: Long = 0,
    val inferenceStartTime: Long = 0,
    val inferenceEndTime: Long = 0,
    val serviceExitTime: Long = 0,
    val pipelineLatency: Long = 0
) : Parcelable {
    constructor(parcel: Parcel) : this(
        parcel.readInt(),
        parcel.readParcelable(IpcDetectionResult::class.java.classLoader) ?: IpcDetectionResult(),
        parcel.readParcelable(IpcLivenessResult::class.java.classLoader) ?: IpcLivenessResult(),
        parcel.readParcelable(IpcRecognitionResult::class.java.classLoader) ?: IpcRecognitionResult(),
        parcel.readInt(),
        parcel.readInt(),
        parcel.readInt(),
        parcel.readLong(),
        parcel.readLong(),
        parcel.readLong(),
        parcel.readLong(),
        parcel.readLong(),
        parcel.readLong()
    )

    override fun writeToParcel(parcel: Parcel, flags: Int) {
        parcel.writeInt(requestId)
        parcel.writeParcelable(detection, flags)
        parcel.writeParcelable(liveness, flags)
        parcel.writeParcelable(recognition, flags)
        parcel.writeInt(faceCount)
        parcel.writeInt(imageWidth)
        parcel.writeInt(imageHeight)
        parcel.writeLong(captureTime)
        parcel.writeLong(serviceEnterTime)
        parcel.writeLong(inferenceStartTime)
        parcel.writeLong(inferenceEndTime)
        parcel.writeLong(serviceExitTime)
        parcel.writeLong(pipelineLatency)
    }

    override fun describeContents(): Int = 0

    companion object CREATOR : Parcelable.Creator<IpcPipelineResult> {
        override fun createFromParcel(parcel: Parcel): IpcPipelineResult = IpcPipelineResult(parcel)
        override fun newArray(size: Int): Array<IpcPipelineResult?> = arrayOfNulls(size)
    }
}

/** 把进程内流水线结果转换为可跨进程传输的结果对象 */
fun PipelineResult.toIpcResult(
    requestId: Int,
    captureTime: Long,
    serviceEnterTime: Long,
    serviceExitTime: Long,
    imageWidth: Int,
    imageHeight: Int
): IpcPipelineResult {
    val det = detection
    val ipcDetection = if (det != null) {
        val lm = FloatArray(10)
        for (i in 0 until 5) {
            lm[i * 2] = det.landmarks.points[i][0]
            lm[i * 2 + 1] = det.landmarks.points[i][1]
        }
        IpcDetectionResult(
            hasFace = true,
            x1 = det.boundingBox.x1,
            y1 = det.boundingBox.y1,
            x2 = det.boundingBox.x2,
            y2 = det.boundingBox.y2,
            confidence = det.confidence,
            landmarks = lm,
            detectionLatency = detectionLatency
        )
    } else {
        IpcDetectionResult()
    }

    val live = liveness
    val ipcLiveness = if (live != null) {
        IpcLivenessResult(
            isLive = live.isLive,
            liveScore = live.liveScore,
            attackScore = live.attackScore,
            attackType = live.attackType,
            livenessLatency = livenessLatency
        )
    } else {
        IpcLivenessResult()
    }

    val rec = recognition
    val ipcRecognition = if (rec != null) {
        IpcRecognitionResult(
            name = rec.name,
            similarity = rec.similarity,
            isKnown = rec.isKnown,
            recognitionLatency = recognitionLatency
        )
    } else {
        IpcRecognitionResult()
    }

    return IpcPipelineResult(
        requestId = requestId,
        detection = ipcDetection,
        liveness = ipcLiveness,
        recognition = ipcRecognition,
        faceCount = faceCount,
        imageWidth = imageWidth,
        imageHeight = imageHeight,
        captureTime = captureTime,
        serviceEnterTime = serviceEnterTime,
        inferenceStartTime = inferenceStartTime,
        inferenceEndTime = inferenceEndTime,
        serviceExitTime = serviceExitTime,
        pipelineLatency = totalLatency
    )
}
