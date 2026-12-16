# -*- coding: utf-8 -*-
"""下载 EdgeFace 官方样例真人图作不同人测试样本。"""
import os, urllib.request
BASE = "https://raw.githubusercontent.com/otroshi/edgeface/main/face_alignment/mtcnn_pytorch/images"
OUT = os.path.join(os.environ.get("TEMP", "/tmp"), "edgeface_samples")
os.makedirs(OUT, exist_ok=True)
for f in ["office1.jpg","office2.jpg","office3.jpg","office4.jpg","office5.jpg","face0.jpg","jf.jpg"]:
    dst = os.path.join(OUT, f)
    if os.path.exists(dst) and os.path.getsize(dst) > 1000:
        print("skip", f); continue
    print("get", f)
    req = urllib.request.Request(f"{BASE}/{f}", headers={"User-Agent":"Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(dst,"wb") as o:
        o.write(r.read())
print("done ->", OUT)
