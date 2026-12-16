package com.example.faceosproject.ml

import android.content.Context
import android.graphics.Bitmap
import android.util.Base64
import android.util.Log
import ai.onnxruntime.OnnxTensor
import com.example.faceosproject.data.FaceRecognitionResult
import com.example.faceosproject.data.RegisteredFace
import com.example.faceosproject.utils.ImageUtils
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.CopyOnWriteArrayList

/**
 * EdgeFace-XXS 人脸特征提取 + 本地模板库。
 * - 输入：112x112 对齐人脸，RGB，(x/255-0.5)/0.5
 * - 输出：512 维特征，做 L2 归一化后用余弦相似度匹配
 * - 模板持久化到应用私有目录 filesDir/face_templates.json（Base64 存储 float 数组），
 *   重启 App 后仍可识别，支持删除，避免“内存模板”被进程回收后丢失。
 */
class EdgeFaceEncoder(
    context: Context,
    modelFileName: String = "edgeface_xxs.onnx",
    private val inputSize: Int = 112,
    // 离线标定：同人不同帧≈0.42，不同人<0.05。取 0.4 在保证低误识的前提下最大化召回。
    private val similarityThreshold: Float = 0.4f
) : BaseOnnxModel(context, modelFileName) {

    // CopyOnWriteArrayList：多推理线程并发读取模板时无需加锁，注册/删除时写时复制
    private val registeredFaces = CopyOnWriteArrayList<RegisteredFace>()
    private var nextId = 1L
    private val storeFile: File by lazy { File(context.filesDir, "face_templates.json") }

    override fun initialize() {
        super.initialize()
        if (isInitialized) {
            loadTemplates()
        }
    }

    fun extractFeature(alignedFace: Bitmap): FloatArray? {
        if (!isInitialized) return null

        try {
            val inputBuffer = ImageUtils.bitmapToFloatBuffer(
                bitmap = alignedFace,
                targetWidth = inputSize,
                targetHeight = inputSize,
                mean = floatArrayOf(0.5f, 0.5f, 0.5f),
                std = floatArrayOf(0.5f, 0.5f, 0.5f),
                isNCHW = true,
                needNormalize = true,
                isBGR = false
            )

            val shape = longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
            val result = runInference(inputBuffer, shape) ?: return null

            val feature = try {
                when (val value = result.get(0).value) {
                    is Array<*> -> (value.getOrNull(0) as? FloatArray)
                    is FloatArray -> value
                    is OnnxTensor -> {
                        val buf = value.floatBuffer
                        if (buf == null) null else FloatArray(buf.remaining()).also { buf.get(it) }
                    }
                    else -> null
                }
            } finally {
                result.close()
            }

            return feature?.let { ImageUtils.l2Normalize(it) }
        } catch (e: Exception) {
            Log.e(TAG, "Feature extraction error", e)
            return null
        }
    }

    /**
     * 注册模板（单帧特征）。
     * @return false 表示：名字重复、同一张脸已注册（防重复注册），或特征提取失败
     */
    @Synchronized
    fun registerFace(name: String, feature: FloatArray): Boolean =
        registerFaceInternal(name, listOf(feature))

    /**
     * 注册模板（多帧特征取均值）。相比单帧，平均模板对姿态/光照抖动更鲁棒，
     * 能显著提升已注册人脸的召回率。调用方应传入同一人的多张对齐脸特征。
     */
    @Synchronized
    fun registerFaceAverage(name: String, features: List<FloatArray>): Boolean =
        registerFaceInternal(name, features)

    @Synchronized
    private fun registerFaceInternal(name: String, features: List<FloatArray>): Boolean {
        val trimmed = name.trim()
        if (trimmed.isBlank()) return false

        if (registeredFaces.any { it.name == trimmed }) {
            Log.w(TAG, "Duplicate name rejected: $trimmed")
            return false
        }

        // 多帧各自 L2 归一化后取均值，再整体 L2 归一化，避免某帧幅值主导模板方向
        val template = averageAndNormalize(features) ?: return false

        for (face in registeredFaces) {
            val similarity = ImageUtils.cosineSimilarity(face.feature, template)
            if (similarity > similarityThreshold) {
                Log.w(TAG, "Duplicate face rejected, similar to: ${face.name} ($similarity)")
                return false
            }
        }

        registeredFaces.add(
            RegisteredFace(
                id = nextId++,
                name = trimmed,
                feature = template
            )
        )
        persistTemplates()
        Log.i(TAG, "Registered face: $trimmed (${features.size} frames averaged), total: ${registeredFaces.size}")
        return true
    }

    /** 把多帧特征逐帧归一化后求均值，再 L2 归一化得到最终模板；全部无效时返回 null。 */
    private fun averageAndNormalize(features: List<FloatArray>): FloatArray? {
        if (features.isEmpty()) return null
        val dim = features[0].size
        val sum = FloatArray(dim)
        var count = 0
        for (f in features) {
            if (f.size != dim) continue
            val n = ImageUtils.l2Normalize(f)
            for (i in 0 until dim) sum[i] += n[i]
            count++
        }
        if (count == 0) return null
        return ImageUtils.l2Normalize(sum)
    }

    fun recognize(feature: FloatArray): FaceRecognitionResult {
        if (registeredFaces.isEmpty()) {
            return FaceRecognitionResult("未知", 0f, false)
        }

        val normalizedFeature = ImageUtils.l2Normalize(feature)

        var bestSimilarity = -1f
        var bestName = "未知"

        for (face in registeredFaces) {
            val similarity = ImageUtils.cosineSimilarity(face.feature, normalizedFeature)
            if (similarity > bestSimilarity) {
                bestSimilarity = similarity
                bestName = face.name
            }
        }

        val isKnown = bestSimilarity >= similarityThreshold
        return FaceRecognitionResult(
            name = if (isKnown) bestName else "未知",
            similarity = bestSimilarity,
            isKnown = isKnown
        )
    }

    @Synchronized
    fun deleteFace(name: String): Boolean {
        val iterator = registeredFaces.iterator()
        while (iterator.hasNext()) {
            val face = iterator.next()
            if (face.name == name) {
                iterator.remove()
                persistTemplates()
                Log.i(TAG, "Deleted face: $name")
                return true
            }
        }
        return false
    }

    @Synchronized
    fun getAllRegisteredFaces(): List<RegisteredFace> = registeredFaces.toList()

    @Synchronized
    fun getRegisteredFaceCount(): Int = registeredFaces.size

    @Synchronized
    fun hasFace(name: String): Boolean = registeredFaces.any { it.name == name }

    private fun persistTemplates() {
        try {
            val array = JSONArray()
            for (face in registeredFaces) {
                val bytes = java.nio.ByteBuffer.allocate(face.feature.size * 4)
                bytes.asFloatBuffer().put(face.feature)
                val obj = JSONObject()
                obj.put("id", face.id)
                obj.put("name", face.name)
                obj.put("createTime", face.createTime)
                obj.put("feature", Base64.encodeToString(bytes.array(), Base64.NO_WRAP))
                array.put(obj)
            }
            storeFile.writeText(array.toString())
        } catch (e: Exception) {
            Log.e(TAG, "Persist templates failed", e)
        }
    }

    private fun loadTemplates() {
        if (!storeFile.exists()) return
        try {
            val array = JSONArray(storeFile.readText())
            var maxId = 0L
            for (i in 0 until array.length()) {
                val obj = array.getJSONObject(i)
                val bytes = Base64.decode(obj.getString("feature"), Base64.NO_WRAP)
                val buffer = java.nio.ByteBuffer.wrap(bytes).asFloatBuffer()
                val feature = FloatArray(buffer.remaining())
                buffer.get(feature)
                val id = obj.optLong("id", (i + 1).toLong())
                maxId = maxOf(maxId, id)
                registeredFaces.add(
                    RegisteredFace(
                        id = id,
                        name = obj.getString("name"),
                        feature = feature,
                        createTime = obj.optLong("createTime", System.currentTimeMillis())
                    )
                )
            }
            nextId = maxId + 1
            Log.i(TAG, "Loaded ${registeredFaces.size} templates from disk")
        } catch (e: Exception) {
            Log.e(TAG, "Load templates failed", e)
        }
    }

    companion object {
        private const val TAG = "EdgeFaceEncoder"
    }
}
