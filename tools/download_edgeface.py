# -*- coding: utf-8 -*-
"""下载 EdgeFace 官方模型定义 + 预训练权重到 tools/edgeface_repo/。"""
import os, sys, urllib.request

BASE = "https://raw.githubusercontent.com/otroshi/edgeface/main"
FILES = [
    ("backbones/__init__.py", "tools/edgeface_repo/backbones/__init__.py"),
    ("backbones/timmfr.py",   "tools/edgeface_repo/backbones/timmfr.py"),
    ("checkpoints/edgeface_xxs.pt", "tools/edgeface_repo/checkpoints/edgeface_xxs.pt"),
]
ROOT = r"d:\Programs\os"

def dl(url, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        print(f"[skip] {dst} ({os.path.getsize(dst)} bytes)"); return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    print(f"[get ] {url} -> {dst}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        got = 0
        while True:
            chunk = r.read(65536)
            if not chunk: break
            f.write(chunk); got += len(chunk)
            if total:
                print(f"\r  {got}/{total} ({got*100//total}%)", end="", flush=True)
        print()

for src, rel in FILES:
    dl(f"{BASE}/{src}", os.path.join(ROOT, rel))
print("done")
