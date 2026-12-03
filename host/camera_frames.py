"""把 MVTec 图片转成固件要的 192x192 灰度字节流。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
import os
DATA = Path(os.environ.get("MVTEC_DATA",
                           "D:/求职资料/default-workspace/mvtec-defect-detection/data/mvtec"))


def to_frame192(path: Path) -> bytes:
    img = Image.open(path).convert("L").resize((192, 192), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8).tobytes()


def sample_frames(cat: str = "bottle", per_kind: int = 2, data: Path | None = None):
    """返回 [(name, label, path)]：label=0 良品，1 缺陷。"""
    root = (data or DATA) / cat
    items = []
    for p in sorted((root / "test" / "good").glob("*.png"))[:per_kind]:
        items.append((f"good/{p.name}", 0, p))
    for sub in sorted(d for d in (root / "test").iterdir() if d.is_dir() and d.name != "good"):
        for p in sorted(sub.glob("*.png"))[:per_kind]:
            items.append((f"{sub.name}/{p.name}", 1, p))
    return items
