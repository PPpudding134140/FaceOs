package com.example.faceosproject.ipc;

import com.example.faceosproject.ipc.IpcDetectionResult;
import com.example.faceosproject.ipc.IpcLivenessResult;
import com.example.faceosproject.ipc.IpcRecognitionResult;
import com.example.faceosproject.ipc.IpcPipelineResult;

/**
 * 主进程（UI / 摄像头）与 :ai 推理进程之间的 Binder 接口。
 * 说明：所有时间戳均使用 SystemClock.elapsedRealtime()，两个进程共享同一开机基准，
 * 因此可以直接相减得到跨进程的端到端时延，无需做时钟校正。
 */
interface IRemoteInferenceService {
    /**
     * 提交一帧 NV21 数据完成 检测 -> 对齐 -> 活体 -> 识别 流水线。
     * @param requestId 客户端自增请求编号，用于日志与结果关联
     * @param captureTime 客户端摄像头回调时间戳（elapsedRealtime）
     */
    IpcPipelineResult processFrame(int requestId, in byte[] nv21Data, int width, int height,
            int rotation, long captureTime, boolean enableRecognition);

    /** 用当前帧 + 检测关键点注册一张人脸模板 */
    boolean registerFace(String name, in byte[] nv21Data, int width, int height,
            int rotation, in float[] landmarks);

    boolean deleteFace(String name);

    String[] getRegisteredFaceNames();

    int getRegisteredFaceCount();

    int getAiProcessPid();

    /** 三个 ONNX 模型是否全部加载成功 */
    boolean isPipelineReady();

    /** 推理引擎描述（用于调试面板展示） */
    String getEngineInfo();
}
