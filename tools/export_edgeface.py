# -*- coding: utf-8 -*-
"""从官方 edgeface_xxs.pt 导出 ONNX 到 assets，并验证区分度。

背景：原先 assets/edgeface_xxs.onnx 疑似随机权重（同人平移10px 相似度仅 0.41，
白图与人脸却 0.66），导致 App 识别已注册人脸准确率低。本脚本用官方预训练
权重重新导出并验证：同人应 >0.5、不同人/白图/噪声应明显更低。
"""
import os, sys
import numpy as np
import torch
import cv2
import onnx
import onnxruntime as ort
from PIL import Image

REPO = r"d:\Programs\os\tools\edgeface_repo"
sys.path.insert(0, REPO)
from backbones import get_model  # noqa: E402

PT = os.path.join(REPO, "checkpoints", "edgeface_xxs.pt")
OUT = r"d:\Programs\os\app\src\main\assets\edgeface_xxs.onnx"

# ---------- 1. 构建模型 + 加载官方权重 ----------
model = get_model("edgeface_xxs")
sd = torch.load(PT, map_location="cpu")
if isinstance(sd, dict) and "state_dict" in sd:
    sd = sd["state_dict"]
# 官方 pt 的 key 是裸的（stem.0.weight ...），而 TimmFRWrapperV2 把模型包在 self.model 下，
# 所以要给 key 补上 "model." 前缀；若有 "module."（DataParallel）前缀则先去掉。
clean = {}
for k, v in sd.items():
    nk = k
    if nk.startswith("module."):
        nk = nk[len("module."):]
    if not nk.startswith("model."):
        nk = "model." + nk
    clean[nk] = v
missing, unexpected = model.load_state_dict(clean, strict=False)
print("missing:", len(missing), "unexpected:", len(unexpected))
if missing:
    print("  missing[:5]:", missing[:5])
if unexpected:
    print("  unexpected[:5]:", unexpected[:5])
model.eval()

# ---------- 2. 导出 ONNX ----------
dummy = torch.randn(1, 3, 112, 112)
with torch.no_grad():
    torch.onnx.export(
        model, dummy, OUT,
        input_names=["input"], output_names=["embedding"],
        dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=12,
        dynamo=False,  # 走经典 exporter，避免依赖 onnxscript
    )
m = onnx.load(OUT)
onnx.checker.check_model(m)
tot = sum(int(np.prod(i.dims)) for i in m.graph.initializer)
print(f"exported: {OUT}  params={tot}  nodes={len(m.graph.node)}")

# ---------- 3. 用 onnxruntime 验证区分度 ----------
enc = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
iname = enc.get_inputs()[0].name
print("input:", iname, enc.get_inputs()[0].shape, "| output:", enc.get_outputs()[0].name)

def feat(rgb):
    # 官方预处理：RGB, (x/255-0.5)/0.5, NCHW（与当前 App 一致）
    x = (rgb.astype(np.float32) / 255.0 - 0.5) / 0.5
    inp = x.transpose(2, 0, 1)[None].astype(np.float32)
    f = enc.run(None, {iname: inp})[0][0]
    return f / (np.linalg.norm(f) + 1e-8)

def load_center(path):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    return np.asarray(img.crop((int(w*0.22), int(h*0.31), int(w*0.78), int(h*0.63))).resize((112, 112)), np.uint8)

rng = np.random.default_rng(1)
faces = []
_tmp = os.environ.get("TEMP", "/tmp")
faces.append(("face3", load_center(os.path.join(_tmp, "faceos3.png"))))
faces.append(("face4", load_center(os.path.join(_tmp, "faceos4.png"))))
t1 = Image.open(os.path.join(_tmp, "sfs", "Silent-Face-Anti-Spoofing-master", "images", "sample", "image_T1.jpg")).convert("RGB")
w, h = t1.size
faces.append(("T1", np.asarray(t1.crop((int(w*0.1), int(h*0.15), int(w*0.9), int(h*0.85))).resize((112,112)), np.uint8)))
faces.append(("black", np.zeros((112,112,3), np.uint8)))
faces.append(("white", np.full((112,112,3), 255, np.uint8)))
faces.append(("noise", rng.integers(0,256,(112,112,3),dtype=np.uint8)))
M = np.float32([[1,0,10],[0,1,5]])
faces.append(("face4_shift", cv2.warpAffine(faces[1][1], M, (112,112))))

feats = [(n, feat(a)) for n, a in faces]
print("\n两两余弦（官方权重）:")
names = [n for n,_ in feats]
F = np.stack([f for _,f in feats])
S = F @ F.T
for i in range(len(names)):
    row = "  ".join(f"{S[i,j]:+.3f}" for j in range(len(names)))
    print(f"  {names[i]:12s} {row}")
print("\n期望：face3-face4 > 0.5（同人）；face-T1 明显更低（不同人）；白/黑/噪声 < face-face。")
