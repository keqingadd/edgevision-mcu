"""跑一组真实图片：把 192x192 灰度帧喂给 Renode 里的固件，打印分数与判定。

    python -m host.run_demo --cat bottle --per-kind 3
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from host.camera_frames import sample_frames, to_frame192
from host.renode_runner import REPO, RenodeSession


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cat", default="bottle")
    ap.add_argument("--per-kind", type=int, default=2)
    ap.add_argument("--out", default="reports/renode_demo.json")
    args = ap.parse_args()

    rows = []
    with RenodeSession() as s:
        for seq, (name, label, path) in enumerate(sample_frames(args.cat, args.per_kind), start=1):
            t0 = time.time()
            s.send_frame(seq, to_frame192(path))
            res = s.read_result()
            res.update({"name": name, "label": label, "wall_s": round(time.time() - t0, 2)})
            rows.append(res)
            print(f"{name:28s} label={label} score={res['score']:4d} v={res['v']} "
                  f"grid_max={max(res['grid']):3d} wall={res['wall_s']}s", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    good = [r["score"] for r in rows if r["label"] == 0]
    bad = [r["score"] for r in rows if r["label"] == 1]
    if good and bad:
        print(f"良品均值 {sum(good)/len(good):.1f} / 缺陷均值 {sum(bad)/len(bad):.1f}")
    print("saved", out)


if __name__ == "__main__":
    main()
