# -*- coding: utf-8 -*-
"""
将官方 Silent-Face-Anti-Spoofing 的 2.7_80x80_MiniFASNetV2.pth 导出为 ONNX。

用途：App 端 assets/2.7_80x80_MiniFASNetV2.onnx 必须由官方预训练权重导出，
      否则容易得到未训练/随机的 ONNX（输出对任何输入都几乎相同，无法用于活体判定）。

数据来源（MIT 许可）:
    https://github.com/minivision-ai/Silent-Face-Anti-Spoofing
    resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.pth

用法:
    python tools/export_minifasnet.py <Silent-Face-Anti-Spoofing 仓库根目录> <输出 onnx 路径>
"""
import os
import sys

import numpy as np
import torch


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return
    repo, out_path = sys.argv[1], sys.argv[2]
    sys.path.insert(0, repo)

    # 官方仓库中的模型定义与按文件名解析输入尺寸/kernel 的工具函数
    from src.model_lib.MiniFASNet import MiniFASNetV2
    from src.utility import get_kernel, parse_model_name

    pth = os.path.join(repo, "resources", "anti_spoof_models", "2.7_80x80_MiniFASNetV2.pth")
    h, w, model_type, _ = parse_model_name(os.path.basename(pth))
    assert model_type == "MiniFASNetV2"
    model = MiniFASNetV2(conv6_kernel=get_kernel(h, w))

    state = torch.load(pth, map_location="cpu")
    # 训练时用 DataParallel 保存，键名带 module. 前缀，需要剥离
    if any(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()

    dummy = torch.randn(1, 3, h, w)
    with torch.no_grad():
        torch.onnx.export(
            model, dummy, out_path,
            input_names=["input"], output_names=["output"],
            opset_version=12, do_constant_folding=True,
        )
    print("exported:", out_path, os.path.getsize(out_path), "bytes")

    # 导出后立即用 onnxruntime 自检：真实人脸与攻击样本的输出必须有明显差异
    import onnxruntime as ort
    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    sample_dir = os.path.join(repo, "images", "sample")
    for name in ("image_T1.jpg", "image_F1.jpg", "image_F2.jpg"):
        path = os.path.join(sample_dir, name)
        if not os.path.exists(path):
            continue
        from PIL import Image
        img = Image.open(path).convert("RGB")
        W, H = img.size
        crop = img.crop((int(W * 0.15), int(H * 0.1), int(W * 0.85), int(H * 0.95))).resize((w, h), Image.BILINEAR)
        arr = np.asarray(crop, dtype=np.float32) / 255.0
        for tag, x in (("RGB", arr), ("BGR", arr[:, :, ::-1])):
            logits = sess.run(None, {"input": x.transpose(2, 0, 1)[None, ...]})[0][0]
            e = np.exp(logits - logits.max())
            print(f"{name} {tag}: {np.round(e / e.sum(), 4)}")


if __name__ == "__main__":
    main()
