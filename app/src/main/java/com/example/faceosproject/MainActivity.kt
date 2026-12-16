package com.example.faceosproject

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import android.provider.Settings
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.core.content.ContextCompat
import com.example.faceosproject.camera.CameraManager
import com.example.faceosproject.data.EngineConfig
import com.example.faceosproject.data.InferenceMode
import com.example.faceosproject.data.PerformanceStats
import com.example.faceosproject.ipc.EngineState
import com.example.faceosproject.ui.FaceOverlayView
import com.example.faceosproject.ui.theme.FaceOSProjectTheme
import com.example.faceosproject.viewmodel.FaceViewModel
import kotlinx.coroutines.flow.collect
import kotlin.math.max

class MainActivity : ComponentActivity() {

    private val faceViewModel: FaceViewModel by viewModels()

    /** 由 Compose 组合创建，Activity 生命周期回调控制启停 */
    internal var cameraManager: CameraManager? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            FaceOSProjectTheme {
                FaceApp(faceViewModel, this)
            }
        }
    }

    override fun onResume() {
        super.onResume()
        cameraManager?.start()
        faceViewModel.startProcessing()
    }

    override fun onPause() {
        // 切到后台立即停止采集与推理，避免占用摄像头与 CPU
        cameraManager?.stop()
        faceViewModel.stopProcessing()
        super.onPause()
    }
}

private val ACCENT = Color(0xFF00E5FF)
private val BG_DARK = Color(0xFF05080F)
private val CARD_BG = Color(0xCC0B1220)
private val TEXT_DIM = Color(0xFF90A4AE)

@Composable
private fun FaceApp(viewModel: FaceViewModel, activity: MainActivity) {
    val context = LocalContext.current

    var hasPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                    PackageManager.PERMISSION_GRANTED
        )
    }
    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasPermission = granted
        if (!granted) {
            Toast.makeText(context, "未授予相机权限，无法进行人脸检测", Toast.LENGTH_LONG).show()
        }
    }

    val config by viewModel.config.collectAsState()
    val result by viewModel.pipelineResult.collectAsState()
    val stats by viewModel.performanceStats.collectAsState()
    val engineState by viewModel.connectionState.collectAsState()
    val ipcStats by viewModel.ipcStats.collectAsState()
    val registeredNames by viewModel.registeredNames.collectAsState()
    val engineReady by viewModel.engineReady.collectAsState()
    val lastError by viewModel.lastError.collectAsState()
    val engineInfo by viewModel.engineInfo.collectAsState()

    var showRegisterDialog by remember { mutableStateOf(false) }
    var showDeleteDialog by remember { mutableStateOf(false) }
    var showDebugPanel by remember { mutableStateOf(false) }

    LaunchedEffect(Unit) {
        viewModel.initialize()
        if (!hasPermission) permissionLauncher.launch(Manifest.permission.CAMERA)
    }

    LaunchedEffect(Unit) {
        viewModel.messageFlow.collect { message ->
            Toast.makeText(context, message, Toast.LENGTH_SHORT).show()
        }
    }

    val previewView = remember {
        PreviewView(context).apply {
            scaleType = PreviewView.ScaleType.FIT_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
    }

    DisposableEffect(hasPermission) {
        val manager = if (hasPermission) {
            CameraManager(
                context = context,
                lifecycleOwner = activity,
                previewView = previewView,
                onFrameAvailable = { nv21, width, height, rotation, captureTime ->
                    viewModel.processFrame(nv21, width, height, rotation, captureTime)
                },
                onCameraError = { message ->
                    activity.runOnUiThread {
                        Toast.makeText(context, message, Toast.LENGTH_LONG).show()
                    }
                }
            )
        } else {
            null
        }
        activity.cameraManager = manager
        manager?.start()
        if (manager != null) viewModel.startProcessing()

        onDispose {
            manager?.stop()
            if (activity.cameraManager === manager) activity.cameraManager = null
            viewModel.stopProcessing()
        }
    }

    Box(modifier = Modifier.fillMaxSize().background(BG_DARK)) {
        AndroidView(
            factory = { previewView },
            modifier = Modifier.fillMaxSize()
        )

        AndroidView(
            factory = { FaceOverlayView(it) },
            modifier = Modifier.fillMaxSize(),
            update = { it.updateResult(result) }
        )

        if (!hasPermission) {
            PermissionPanel(
                modifier = Modifier.align(Alignment.Center),
                onRequest = { permissionLauncher.launch(Manifest.permission.CAMERA) },
                onOpenSettings = {
                    val intent = Intent(
                        Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                        Uri.fromParts("package", context.packageName, null)
                    )
                    context.startActivity(intent)
                }
            )
        }

        StatusHeader(
            config = config,
            engineState = engineState,
            engineReady = engineReady,
            stats = stats,
            modifier = Modifier.align(Alignment.TopCenter).systemBarsPadding().padding(12.dp)
        )

        BottomControls(
            result = result,
            registeredCount = registeredNames.size,
            onRegister = {
                viewModel.refreshRegisteredNames()
                showRegisterDialog = true
            },
            onDelete = {
                viewModel.refreshRegisteredNames()
                showDeleteDialog = true
            },
            onDebug = { showDebugPanel = true },
            modifier = Modifier.align(Alignment.BottomCenter).systemBarsPadding().padding(16.dp)
        )

        if (!engineReady && engineState == EngineState.CONNECTED) {
            Banner(
                text = "模型加载中或加载失败，请查看系统状态页（${lastError ?: "加载中"}）",
                modifier = Modifier.align(Alignment.Center)
            )
        }
        if (engineState == EngineState.ERROR) {
            Banner(
                text = "推理服务异常：${lastError ?: "未知错误"}",
                color = Color(0xFFFF5252),
                modifier = Modifier.align(Alignment.Center)
            )
        }
    }

    if (showRegisterDialog) {
        val liveOk = result?.liveness?.isLive == true
        val hasFace = result?.detection?.hasFace == true
        RegisterDialog(
            canRegister = hasFace && liveOk,
            onDismiss = { showRegisterDialog = false },
            onConfirm = {
                viewModel.registerCurrentFace(it)
                showRegisterDialog = false
            }
        )
    }

    if (showDeleteDialog) {
        DeleteDialog(
            names = registeredNames,
            onDismiss = { showDeleteDialog = false },
            onDelete = { viewModel.deleteFace(it) }
        )
    }

    if (showDebugPanel) {
        SystemStatusDialog(
            config = config,
            stats = stats,
            engineState = engineState,
            ipcStats = ipcStats,
            engineInfo = engineInfo,
            engineReady = engineReady,
            lastError = lastError,
            registeredCount = registeredNames.size,
            onModeChange = { mode ->
                viewModel.updateMode(
                    if (mode == InferenceMode.DUAL_PROCESS) InferenceMode.DUAL_PROCESS
                    else InferenceMode.SINGLE_PROCESS
                )
            },
            onThreadsChange = { viewModel.updateThreadCount(it) },
            onInFlightChange = { viewModel.updateMaxInFlight(it) },
            onReconnect = { viewModel.reconnect() },
            onDismiss = { showDebugPanel = false }
        )
    }
}

// ---------------------------------------------------------------------------
// UI 组件
// ---------------------------------------------------------------------------

@Composable
private fun PermissionPanel(
    modifier: Modifier = Modifier,
    onRequest: () -> Unit,
    onOpenSettings: () -> Unit
) {
    Card(
        colors = CardDefaults.cardColors(containerColor = CARD_BG),
        modifier = modifier
            .padding(24.dp)
            .border(1.dp, ACCENT.copy(alpha = 0.4f), RoundedCornerShape(12.dp))
    ) {
        Column(modifier = Modifier.padding(20.dp)) {
            Text("需要相机权限", color = ACCENT, fontSize = 18.sp, fontWeight = FontWeight.Bold)
            Spacer(Modifier.height(8.dp))
            Text(
                "本应用使用前置摄像头完成离线人脸检测、识别与活体检测，" +
                        "画面与特征均保存在本机，不会上传。",
                color = TEXT_DIM,
                fontSize = 13.sp
            )
            Spacer(Modifier.height(16.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(onClick = onRequest) { Text("授予权限") }
                TextButton(onClick = onOpenSettings) { Text("打开系统设置") }
            }
        }
    }
}

@Composable
private fun StatusHeader(
    config: EngineConfig,
    engineState: EngineState,
    engineReady: Boolean,
    stats: PerformanceStats,
    modifier: Modifier = Modifier
) {
    val stateText = when (engineState) {
        EngineState.CONNECTED -> if (engineReady) "就绪" else "加载中"
        EngineState.CONNECTING -> "连接中"
        EngineState.DISCONNECTED -> "未连接"
        EngineState.ERROR -> "异常"
    }
    val stateColor = when {
        engineState == EngineState.CONNECTED && engineReady -> Color(0xFF69F0AE)
        engineState == EngineState.ERROR -> Color(0xFFFF5252)
        else -> Color(0xFFFFD54F)
    }

    Card(
        colors = CardDefaults.cardColors(containerColor = CARD_BG),
        modifier = modifier.fillMaxWidth()
    ) {
        Column(modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(config.mode.label, color = ACCENT, fontSize = 13.sp, fontFamily = FontFamily.Monospace)
                Spacer(Modifier.width(12.dp))
                Text(stateText, color = stateColor, fontSize = 13.sp, fontFamily = FontFamily.Monospace)
                Spacer(Modifier.weight(1f))
                Text(
                    "PID ${stats.mainProcessPid}/${if (stats.aiProcessPid > 0) stats.aiProcessPid else "-"}",
                    color = TEXT_DIM, fontSize = 12.sp, fontFamily = FontFamily.Monospace
                )
            }
            Spacer(Modifier.height(4.dp))
            Row {
                Text(
                    "FPS ${"%.1f".format(stats.fps)}  E2E ${stats.e2eMs}ms  " +
                            "P50 ${stats.p50Total}ms  P95 ${stats.p95Total}ms",
                    color = TEXT_DIM, fontSize = 12.sp, fontFamily = FontFamily.Monospace
                )
            }
        }
    }
}

@Composable
private fun BottomControls(
    result: com.example.faceosproject.ipc.IpcPipelineResult?,
    registeredCount: Int,
    onRegister: () -> Unit,
    onDelete: () -> Unit,
    onDebug: () -> Unit,
    modifier: Modifier = Modifier
) {
    val canRegister = result?.detection?.hasFace == true && result?.liveness?.isLive == true
    Card(
        colors = CardDefaults.cardColors(containerColor = CARD_BG),
        modifier = modifier.fillMaxWidth()
    ) {
        Row(
            modifier = Modifier.padding(10.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Button(
                onClick = onRegister,
                enabled = canRegister,
                colors = ButtonDefaults.buttonColors(containerColor = ACCENT),
                modifier = Modifier.weight(1f)
            ) {
                Text(if (canRegister) "注册当前人脸" else "请正对摄像头", fontSize = 12.sp, color = Color.Black)
            }
            Button(
                onClick = onDelete,
                colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF263238)),
                modifier = Modifier.weight(1f)
            ) {
                Text("用户管理($registeredCount)", fontSize = 12.sp)
            }
            Button(
                onClick = onDebug,
                colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF263238)),
                modifier = Modifier.weight(1f)
            ) {
                Text("系统状态", fontSize = 12.sp)
            }
        }
    }
}

@Composable
private fun RegisterDialog(
    canRegister: Boolean,
    onDismiss: () -> Unit,
    onConfirm: (String) -> Unit
) {
    var name by remember { mutableStateOf("") }

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("注册当前人脸") },
        text = {
            Column {
                Text(
                    if (canRegister) "活体已通过，可注册。特征仅保存在本机。"
                    else "需要检测到人脸且活体通过后才能注册。",
                    color = if (canRegister) Color(0xFF69F0AE) else Color(0xFFFF5252),
                    fontSize = 13.sp
                )
                Spacer(Modifier.height(12.dp))
                OutlinedTextField(
                    value = name,
                    onValueChange = { name = it },
                    label = { Text("姓名 / 编号") },
                    singleLine = true
                )
            }
        },
        confirmButton = {
            TextButton(
                onClick = { onConfirm(name) },
                enabled = canRegister && name.isNotBlank()
            ) { Text("注册") }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) { Text("取消") }
        }
    )
}

@Composable
private fun DeleteDialog(
    names: List<String>,
    onDismiss: () -> Unit,
    onDelete: (String) -> Unit
) {
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("用户管理") },
        text = {
            Column(modifier = Modifier.verticalScroll(rememberScrollState())) {
                if (names.isEmpty()) {
                    Text("暂无已注册用户", color = TEXT_DIM)
                } else {
                    names.forEach { name ->
                        Row(
                            modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(name, modifier = Modifier.weight(1f))
                            TextButton(onClick = { onDelete(name) }) {
                                Text("删除", color = Color(0xFFFF5252))
                            }
                        }
                        HorizontalDivider(color = Color(0xFF1E2A38))
                    }
                }
            }
        },
        confirmButton = {
            TextButton(onClick = onDismiss) { Text("关闭") }
        }
    )
}

@Composable
private fun SystemStatusDialog(
    config: EngineConfig,
    stats: PerformanceStats,
    engineState: EngineState,
    ipcStats: com.example.faceosproject.ipc.IpcStats,
    engineInfo: String,
    engineReady: Boolean,
    lastError: String?,
    registeredCount: Int,
    onModeChange: (InferenceMode) -> Unit,
    onThreadsChange: (Int) -> Unit,
    onInFlightChange: (Int) -> Unit,
    onReconnect: () -> Unit,
    onDismiss: () -> Unit
) {
    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(usePlatformDefaultWidth = false)
    ) {
        Card(
            colors = CardDefaults.cardColors(containerColor = BG_DARK),
            modifier = Modifier
                .fillMaxWidth(0.94f)
                .fillMaxHeight(0.88f)
                .border(1.dp, ACCENT.copy(alpha = 0.5f), RoundedCornerShape(14.dp))
        ) {
            Column(modifier = Modifier.padding(16.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("系统运行状态 / 调试", color = ACCENT, fontSize = 17.sp, fontWeight = FontWeight.Bold)
                    Spacer(Modifier.weight(1f))
                    TextButton(onClick = onDismiss) { Text("关闭") }
                }
                HorizontalDivider(color = Color(0xFF1E2A38))
                Column(
                    modifier = Modifier
                        .weight(1f)
                        .verticalScroll(rememberScrollState())
                ) {
                    SectionTitle("进程与 IPC")
                    InfoRow("运行配置", "${config.mode.label}（${if (config.mode == InferenceMode.DUAL_PROCESS) "Binder" else "同进程调用"}）")
                    InfoRow("主进程 PID", stats.mainProcessPid.toString())
                    InfoRow("推理进程 PID", if (stats.aiProcessPid > 0) stats.aiProcessPid.toString() else "同主进程")
                    InfoRow("连接状态", engineState.name + if (engineReady) " / 模型就绪" else " / 模型未就绪")
                    InfoRow("IPC 请求次数", ipcStats.totalRequests.toString())
                    // 该时延为 Binder 往返总耗时（服务端解码 + 三模型推理 + 序列化），
                    // 纯传输开销需结合 IPC-Trace 中的 submit/receive 时间戳计算
                    InfoRow("IPC 往返(含推理) 平均", if (ipcStats.totalRequests > 0) "${"%.2f".format(ipcStats.avgLatencyUs / 1000f)} ms" else "—")
                    InfoRow("IPC 往返(含推理) 最近", if (ipcStats.lastLatencyUs > 0) "${"%.2f".format(ipcStats.lastLatencyUs / 1000f)} ms" else "—")
                    InfoRow("IPC 错误次数", ipcStats.errorCount.toString(), if (ipcStats.errorCount > 0) Color(0xFFFF5252) else null)
                    if (lastError != null) InfoRow("最近错误", lastError, Color(0xFFFFD54F))
                    InfoRow("引擎", engineInfo)

                    SectionTitle("线程与同步（Semaphore）")
                    InfoRow("推理线程数", "${config.threadCount}（活跃 ${stats.inFlightTasks}）")
                    InfoRow("在途任务上限", config.maxInFlight.toString())
                    InfoRow("Semaphore 可用许可", stats.semaphoreAvailablePermits.toString())
                    InfoRow("队列长度", stats.semaphoreQueuedTasks.toString())
                    InfoRow("已处理帧", stats.processedFrames.toString())
                    InfoRow(
                        "丢弃帧",
                        "${stats.droppedFrames}（${"%.1f".format(dropRate(stats))}%）",
                        if (stats.droppedFrames > 0) Color(0xFFFFD54F) else null
                    )
                    InfoRow("分析 FPS", "%.1f".format(stats.fps))

                    SectionTitle("阶段延迟")
                    InfoRow("检测 SCRFD 平均", "${avg(stats.totalDetectionLatency, stats.detectionCount)} ms")
                    InfoRow("检测 P50 / P95", "${stats.p50Detection} / ${stats.p95Detection} ms")
                    InfoRow("活体 MiniFASNet 平均", "${avg(stats.totalLivenessLatency, stats.livenessCount)} ms")
                    InfoRow("活体 P50 / P95", "${stats.p50Liveness} / ${stats.p95Liveness} ms")
                    InfoRow("识别 EdgeFace 平均", "${avg(stats.totalRecognitionLatency, stats.recognitionCount)} ms")
                    InfoRow("识别 P50 / P95", "${stats.p50Recognition} / ${stats.p95Recognition} ms")
                    InfoRow("端到端 P50 / P95", "${stats.p50Total} / ${stats.p95Total} ms")

                    SectionTitle("I/O 事件时间线（最近一帧）")
                    InfoRow("摄像头回调 → 任务执行", "${stats.queueWaitMs} ms（含生产者排队）")
                    InfoRow("调度 → 服务进入", "${stats.ipcInMs} ms（Binder 去程）")
                    InfoRow("模型推理", "${stats.pipelineMs} ms")
                    InfoRow("推理结束 → 客户端收到", "${stats.ipcOutMs} ms（Binder 回程）")
                    InfoRow("结果 → UI 处理", "${stats.uiLatencyMs} ms")
                    InfoRow("帧捕获 → 结果可用", "${stats.e2eMs} ms")

                    SectionTitle("识别与活体样本计数")
                    InfoRow("已注册用户", registeredCount.toString())
                    InfoRow("真人 / 攻击判定", "${stats.liveCount} / ${stats.attackCount}")
                    InfoRow("已知 / 未知（拒识）", "${stats.knownCount} / ${stats.unknownCount}")
                    InfoRow("多张人脸帧", stats.multiFaceCount.toString())

                    SectionTitle("实验配置（切换后统计清零）")
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text("单进程", color = TEXT_DIM, fontSize = 12.sp)
                        Spacer(Modifier.width(8.dp))
                        Switch(
                            checked = config.mode == InferenceMode.DUAL_PROCESS,
                            onCheckedChange = {
                                onModeChange(if (it) InferenceMode.DUAL_PROCESS else InferenceMode.SINGLE_PROCESS)
                            }
                        )
                        Spacer(Modifier.width(8.dp))
                        Text("双进程", color = TEXT_DIM, fontSize = 12.sp)
                    }
                    Spacer(Modifier.height(6.dp))
                    Text("推理线程数", color = TEXT_DIM, fontSize = 12.sp)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        listOf(1, 2, 4).forEach { item ->
                            FilterChip(
                                selected = config.threadCount == item,
                                onClick = { onThreadsChange(item) },
                                label = { Text("$item") }
                            )
                        }
                    }
                    Spacer(Modifier.height(6.dp))
                    Text("在途任务上限（Semaphore）", color = TEXT_DIM, fontSize = 12.sp)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        listOf(1, 2, 3, 4).forEach { item ->
                            FilterChip(
                                selected = config.maxInFlight == item,
                                onClick = { onInFlightChange(item) },
                                label = { Text("$item") }
                            )
                        }
                    }
                    Spacer(Modifier.height(12.dp))
                    Button(
                        onClick = onReconnect,
                        colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF263238))
                    ) { Text("重启推理会话") }
                    Spacer(Modifier.height(8.dp))
                    Text(
                        "提示：修改配置会重启推理引擎并清零统计，便于“优化前/优化后”对照实验；" +
                                "原始数据请配合 logcat 的 IO-Trace / IPC-Trace 日志保存。",
                        color = TEXT_DIM,
                        fontSize = 11.sp
                    )
                    Spacer(Modifier.height(12.dp))
                }
            }
        }
    }
}

@Composable
private fun SectionTitle(title: String) {
    Spacer(Modifier.height(12.dp))
    Text(title, color = ACCENT, fontSize = 13.sp, fontWeight = FontWeight.Bold)
    Spacer(Modifier.height(4.dp))
}

@Composable
private fun InfoRow(label: String, value: String, valueColor: Color? = null) {
    Row(modifier = Modifier.fillMaxWidth().padding(vertical = 2.dp)) {
        Text(label, color = TEXT_DIM, fontSize = 12.sp, modifier = Modifier.weight(1f))
        Text(
            value,
            color = valueColor ?: Color(0xFFECEFF1),
            fontSize = 12.sp,
            fontFamily = FontFamily.Monospace
        )
    }
}

@Composable
private fun Banner(text: String, color: Color = Color(0xFFFFD54F), modifier: Modifier = Modifier) {
    Card(
        colors = CardDefaults.cardColors(containerColor = CARD_BG),
        modifier = modifier.padding(24.dp)
    ) {
        Text(
            text,
            color = color,
            fontSize = 14.sp,
            modifier = Modifier.padding(horizontal = 16.dp, vertical = 10.dp)
        )
    }
}

private fun dropRate(stats: PerformanceStats): Float {
    val total = stats.processedFrames + stats.droppedFrames
    return if (total == 0) 0f else stats.droppedFrames * 100f / total
}

private fun avg(total: Long, count: Int): Long = if (count > 0) total / count else 0L
