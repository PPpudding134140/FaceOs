# 前置摄像头人脸检测、识别与活体检测（Android + 操作系统综合实验）

离线 Android App：前置摄像头实时采集，端侧部署三个 ONNX 深度学习模型，完成
**SCRFD-500M-KPS 人脸检测 → 关键点对齐 → MiniFASNetV2 活体检测 → EdgeFace-XXS 身份识别**，
并围绕进程、IPC、线程、同步与 I/O 事件做了可观测、可对照的系统实验。

## 1. 环境与编译

| 项目 | 版本 |
| --- | --- |
| Android Studio / AGP | 9.5.1 |
| Gradle Wrapper | 9.6.0 |
| JDK | 17 |
| Kotlin | 2.2.10 |
| compileSdk / targetSdk / minSdk | 37 / 37 / 26 |
| CameraX | 1.4.1 |
| ONNX Runtime Android | 1.20.0（CPU EP） |

### 技术选型与交付环境（对应实验要求的环境表）

| 类别 | 本工程实际方案 | 说明 |
| --- | --- | --- |
| 开发工具 | Android Studio Iguana+ / AGP 9.5.1 / Gradle Wrapper 9.6.0 / ADB 35.x | 版本以本机为准，已记录于上表 |
| 开发语言 | Kotlin 2.2.10 + Jetpack Compose | App 主体为原生 Android 应用，无 Flutter/React Native |
| 摄像头 | CameraX 1.4.1 | 强制使用前置摄像头（`DEFAULT_FRONT_CAMERA`） |
| 检测模型 | SCRFD-500M-KPS（ONNX） | 端侧真实 DNN，含 bbox+5 关键点解码与 NMS |
| 识别模型 | EdgeFace-XXS（ONNX，512 维特征） | DNN 特征提取 + 本地余弦相似度匹配，阈值 0.4 |
| 活体模型 | MiniFASNetV2（ONNX，3 分类） | 真实 PAD 深度学习模型，5 帧滑动平均稳定 |
| 模型推理 | ONNX Runtime Mobile 1.20.0，CPU EP，FP32 | 图优化 `ALL_OPT`；模型转换/算子见 `MODELS_README.md` 与 `tools/` 脚本 |
| 系统机制 | Android `Service` + `:ai` 进程 + AIDL/Binder + `ExecutorService` + `Semaphore` | 真实进程/线程与同步代码，非模拟 |
| 性能测量 | 应用埋点（`PerformanceTracker` P50/P95、FPS、IPC 时延）+ ADB logcat + Android Studio Profiler / Perfetto | 原始数据保留于 logcat，图表用 Profiler/Perfetto 截屏 |
| 测试设备 | vivo 真机（OriginOS，1440×3200，设备号 10ADBY01AX000KZ） | 模拟器不替代最终真机验收 |

```bash
# 1) 将三个模型放进 app/src/main/assets/（命名见该目录 MODELS_README.md）
# 2) 编译调试包
./gradlew :app:assembleDebug          # Windows: gradlew.bat :app:assembleDebug
# 3) 安装（真机，需 USB 调试）
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

模型来源、输入输出与转换脚本见 [MODELS_README.md](app/src/main/assets/MODELS_README.md)。
模型文件随仓库分发于 `app/src/main/assets/`（SCRFD / EdgeFace / MiniFASNet 三个 ONNX）
及 `tools/` 下的官方预训练权重，clone 后即可直接编译运行；单文件均远低于 GitHub 100MB 限制。

## 2. 功能

- 前摄实时预览、检测框 / 5 关键点 / 置信度 / 阶段延迟叠加显示
- 活体检测：真人 / 打印照片 / 屏幕重放分类，连续 5 帧滑动平均抑制抖动，显示攻击类型
- 人脸注册（姓名 + 特征）、重复注册拒识、未知身份拒识、模板删除与持久化
- 单进程 / 双进程推理切换，线程数与在途任务上限可调
- 系统状态页：进程 PID、Binder 请求数与时延、线程池、Semaphore 许可、队列、丢帧、P50/P95、四段 I/O 时间线

## 3. 系统架构与数据流

```
CameraX(前摄) --NV21+rotation--> CameraAnalysisThread
        └─> InferenceController(Semaphore 限流, 1/2/4 线程)
              ├─ 双进程: AIDL/Binder ──> :ai 进程 InferenceService ──> FacePipeline
              └─ 单进程: LocalInferenceEngine ──> FacePipeline（主进程）
FacePipeline: NV21→Bitmap→按 rotation 转正→SCRFD→对齐 112×112→MiniFASNet→(活体通过)EdgeFace→余弦匹配
        └─> IpcPipelineResult(含时间戳) ──> UI 叠加层 / 状态页
```

先活体后识别：攻击样本不进入特征提取，既省一次推理，也避免攻击样本污染识别结果。

## 4. 操作系统机制的代码位置

| 机制 | 实现位置 | 说明 |
| --- | --- | --- |
| 多进程 | `AndroidManifest.xml` 中 `InferenceService` 的 `android:process=":ai"` | UI/摄像头与模型推理分属两个 Linux 进程 |
| Binder IPC | `app/src/main/aidl/.../IRemoteInferenceService.aidl`、`InferenceService`、`InferenceServiceConnector` | 请求 ID、NV21 帧、结果 Parcelable；服务端记录 PID/TID、进入/退出时间与状态 |
| 断连恢复 | `InferenceServiceConnector.onServiceDisconnected / onBindingDied / onNullBinding` | 自动重连（最多 5 次，指数退避），`DeadObjectException` 立即重建连接 |
| 线程划分 | `CameraAnalysisThread`（采集）、`AI-Infer-N`（推理）、Compose 主线程（UI） | 推理绝不在 UI 线程执行 |
| 生产者—消费者 | `concurrency/InferenceController.kt` | `Semaphore` 控制“在途任务额度”，额度耗尽立即丢帧；异常/拒绝/关闭路径均归还许可 |
| 摄像头背压 | `CameraManager` 的 `STRATEGY_KEEP_ONLY_LATEST` | 摄像头侧只保留最新帧，避免排队时延累积 |
| I/O 事件时间戳 | `CameraManager`(IO-Trace)、`InferenceService`(IPC-Trace)、`FaceViewModel`(IO-Trace) | 采集→投递→服务进入→推理开始/结束→返回→UI 六点时间戳 |
| 生命周期 | `MainActivity.onPause/onResume` | 切后台停止采集与推理，回前台重启 |
| 旋转 | `imageProxy.imageInfo.rotationDegrees` + 服务端转正 | 检测框坐标始终与预览一致 |
| 本地数据 | `EdgeFaceEncoder` 写 `filesDir/face_templates.json` | 模板持久化，支持删除 |
| 状态展示 | `MainActivity` 的“系统状态”弹窗 | 数字/表格形式展示上述指标 |

## 5. 对照实验操作

打开 **系统状态** 弹窗：

1. `单进程 / 双进程` 开关 → 重启推理会话，统计清零；
2. 推理线程数 `1 / 2 / 4`；
3. 在途任务上限（Semaphore）`1 / 2 / 3 / 4`。

切换后自动清零统计，便于“优化前 / 优化后”对比。指标包括三模型各自延迟与 P50/P95、
端到端 P50/P95、有效 FPS、丢帧率、IPC 平均/最近时延、内存（可用 Profiler 采集）、UI 卡顿。

原始数据采集：

```bash
adb logcat -s IO-Trace IPC-Trace CameraManager FacePipeline SCRFDDector EdgeFaceEncoder MiniFASNet
```

- `IO-Trace`：帧到达、提交、服务进入/推理起止/返回/接收六点时间戳；
- `IPC-Trace`：`req / recv / exit / prep / pid / tid / status`，用于证明 Binder 请求与异常状态；
- 诊断日志统一使用 `Log.i`：部分国产 ROM（如 vivo/OriginOS）会过滤第三方应用的 `Log.d/Log.v`，
  用 `Log.d` 会导致实验原始数据在 logcat 中不可见；
- 故障演练（无 root 时 `adb shell kill` 会报 `Operation not permitted`，需以应用身份执行）：

  ```bash
  adb shell run-as com.example.faceosproject kill -9 <:ai 进程 PID>
  ```

  状态页可见 AI PID；杀掉后应立即出现“推理服务进程断开”，并在退避重连 #1~#4 后恢复
  （实测日志：`service disconnected` → `reconnect #1..4` → `connected, aiPid=...` →
  `Pipeline ready=true`）。

I/O 事件链分层理解：

```
摄像头传感器/驱动 (硬件中断) → Camera HAL/系统相机服务 → CameraX 内部线程
→ 应用 CameraAnalysisThread 回调 → 推理任务投递 → AI-Infer 线程/推理进程 → UI 渲染
```

普通 App 无法编写摄像头硬件中断服务程序，也无法保证读取 IRQ 轨迹；本实验观测的是
中断驱动 I/O 在应用层可见的回调、唤醒与排队路径，并用系统 Trace/Profiler 佐证线程状态。

## 6. 测试建议

- 固定机型、系统版本、模型与输入尺寸、光照与距离；
- 每种配置至少重复 3 轮、每轮 ≥ 60 帧，记录平均值与 P50/P95；
- 活体：真人、打印照片、另一屏幕播放的人脸照片/视频（均需本人同意）；
- 识别：注册本人 + 未注册者若干，记录误接受（冒认）与误拒绝（本人被拒）；
- 样本有限，结论仅适用于本教学数据集。

## 7. 已知限制

- 仅单人处理：多张人脸时取置信度最高的一张，界面提示张数；
- 活体对翻拍屏幕摩尔纹、强反光较敏感，阈值 0.5 为教学默认值，未做大规模标定；
- 活体模型必须由官方预训练权重导出（`tools/export_minifasnet.py`）；随机初始化的 ONNX
  会对任意输入输出近似相同结果，界面会恒判攻击，这类“模型文件错误”需优先排查；
- 识别阈值 0.4 为余弦相似度经验值（离线标定：同人不同帧≈0.42、不同人<0.05），建议按自建测试集校准；
- 模型为 FP32 CPU 推理，未做 INT8 量化与 NNAPI 适配（设备算子兼容性不可控）；
- 时间戳精度为毫秒（`elapsedRealtime`），亚毫秒级 Binder 开销请用 IPC 统计中的微秒值；
