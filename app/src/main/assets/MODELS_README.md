# 模型文件说明

本目录放置 App 运行时从 `assets` 加载的三个 ONNX 模型（当前命名与代码一致）：

| 文件 | 大小 | 用途 |
| --- | --- | --- |
| `scrfd_500m.onnx` | ~2.4 MB | SCRFD-500M-KPS 人脸检测（含 5 关键点） |
| `edgeface_xxs.onnx` | ~4.9 MB | EdgeFace-XXS 人脸特征提取（512 维） |
| `2.7_80x80_MiniFASNetV2.onnx` | ~1.7 MB | MiniFASNetV2 活体检测（2.7 倍裁剪、80×80） |

## 1. SCRFD-500M-KPS

- 来源：InsightFace 模型库（`scrfd_500m_bnkps_shape640x640.onnx` 或等价 500M-KPS 导出）
- 输入：`input.1`，1×3×640×640，BGR 通道，预处理 `(pixel - 127.5) / 128`
- 输出：9 个输出，按 stride(8/16/32) 分组，每组依次为 score[N,1]、bbox[N,4]、kps[N,10]，
  N = (640/stride)² × 2；坐标解码前需乘以 stride
- 尺寸处理：保持长宽比缩放后居中 padding 到 640×640，解码时扣除 padding 偏移

## 2. EdgeFace-XXS

- 来源：https://github.com/otroshi/edgeface
- 输入：`input`，1×3×112×112，RGB，预处理 `(x/255 - 0.5) / 0.5`
- 输出：`embedding`，1×512，L2 归一化后用余弦相似度匹配（默认阈值 0.4）
- 输入必须来自 `FaceAligner` 的 112×112 对齐人脸
- **必须使用官方预训练权重导出**：`python tools/download_edgeface.py` 拉取官方
  `backbones` 定义与 `edgeface_xxs.pt`，再 `python tools/export_edgeface.py` 导出。
  注意：① 导出依赖 **timm==0.9.16**（更新版本的 `edgenext_xx_small` 结构与训练时不兼容，
  会让模型对不同人脸输出近乎相同的特征，表现为已注册脸也被拒识）；
  ② 导出脚本会给 state_dict 的 key 补 `model.` 前缀后加载，`missing/unexpected` 必须为 0；
  ③ 导出后务必离线自检：同人不同帧相似度应明显高于不同人（标定见下）。
- 离线标定（对齐 + RGB `(x/255-0.5)/0.5`）：同人不同帧 ≈ 0.42，不同人 < 0.05，
  故阈值取 0.4（保证低误接受的前提下最大化召回）。

## 3. MiniFASNetV2

- 来源：https://github.com/minivision-ai/Silent-Face-Anti-Spoofing
- 必须使用官方预训练权重导出：`python tools/export_minifasnet.py <仓库根目录> <输出路径>`
  （若使用随机初始化权重导出，模型会对任何输入都输出近似相同结果，活体判定失效）
- 输入：1×3×80×80，**BGR**，值域 **0~255**（官方 ToTensor 不除以 255，也不做 ImageNet 归一化）
- 输出：1×3 logits，类别顺序为 **[打印照片攻击, 真人, 屏幕重放攻击]**，
  **索引 1 才是真人**（官方 test.py 中 `label == 1` 判为 RealFace），需在 3 类上做 softmax
- 裁剪：按官方 `CropImage._get_new_box`，以检测框中心放大 2.7 倍，
  但 scale 受图像边界限制，裁剪区域保持检测框宽高比（非正方形），再 resize 到 80×80

## 模型转换示例（PyTorch → ONNX）

```python
import torch

# ⚠️ 不要直接对未加载预训练权重的随机模型做 export —— 得到的是随机权重 ONNX，
#    会对任意输入输出近似相同的特征（EdgeFace 识别失效、MiniFASNet 活体恒判攻击）。
#    两个模型都必须先 load_state_dict(官方权重) 再导出。

# EdgeFace（用 tools/export_edgeface.py，需 timm==0.9.16）
torch.onnx.export(model, torch.randn(1, 3, 112, 112), "edgeface_xxs.onnx",
                  input_names=["input"], output_names=["embedding"],
                  opset_version=12, dynamo=False)
```

> EdgeFace 必须用 `tools/export_edgeface.py`（先 `tools/download_edgeface.py` 拉取官方
> `backbones` 与 `edgeface_xxs.pt`），且锁定 `timm==0.9.16`；新版 timm 的
> `edgenext_xx_small` 结构与训练权重不兼容，会静默退化。
> MiniFASNetV2 用 `tools/export_minifasnet.py` 从官方 `.pth` 导出，脚本会剥离
> DataParallel 的 `module.` 前缀并做导出后自检。

SCRFD 可直接使用 InsightFace 官方 ONNX 导出脚本。

## 注意

- 模型文件较大，**不要提交到 Git**（建议 `.gitignore` 中排除 `*.onnx`）
- 模型缺失时 App 仍可安装，但调试面板会显示模型 `FAIL`，推理结果为“未就绪”
- 不同设备对算子支持不同：本项目固定使用 ONNX Runtime CPU 后端，不依赖 NNAPI
