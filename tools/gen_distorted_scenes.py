#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gen_distorted_scenes · 生成「可重建」的合成多视角数据集（宽视场 + 径向畸变 + GT）

★ 背景
  v0.36 证明此前那批「真实图」不可重建（车内视角、近景静止、窗外换地方）。
  在拿到真正合格的真实数据前，唯一能推进的是**把数据前提做对**：
  真基线、真深度、真畸变、真值齐全。

★ 产物（每场景一个目录）
```
scenes/s07/
  cam0/f0000.png …            渲染图（含畸变）
  manifest.json               {schema, seed, f, k1, k2, size, views[{camera}], quads, gt_pairs}
```
★ 纪律
  · 同 seed 必须同字节（确定性）；`--check` 会重跑两次比对 sha256；
  · 真值来自构造参数，不来自被测系统；
  · 资产默认写到仓外（`assets/`），不进 git。

用法：
    python3 tools/gen_distorted_scenes.py --out /tmp/dsc --scenes 3 --seed 7 --scatter 12
    python3 tools/gen_distorted_scenes.py --out /tmp/dsc --scenes 1 --check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from lingshu.world.recon import distort_render as DR  # noqa: E402


def _sha(path: str) -> str:
    """流式 sha256（与 tools/verify_manifest.py 同口径：不带 sha256: 前缀）。"""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_scene(out_dir: str, *, seed: int, scatter: int, size=(640, 360),
                f_rel=0.60, k1=0.10, k2=-0.02, views=3) -> dict:
    from PIL import Image
    sc = DR.make_distorted_scene(seed=seed, size=size, f_rel=f_rel, k1=k1, k2=k2,
                                 views=views, scatter=scatter)
    os.makedirs(out_dir, exist_ok=True)
    images = []
    for k in range(views):
        view_dir = os.path.join(out_dir, "cam%d" % k)
        os.makedirs(view_dir, exist_ok=True)
        im = (DR.render_scene(sc, k) * 255.0).astype(np.uint8)
        p = os.path.join(view_dir, "f0000.png")
        Image.fromarray(im).save(p)
        images.append({"path": os.path.relpath(p, out_dir), "sha256": _sha(p),
                       "width": int(size[0]), "height": int(size[1])})
    gt_pairs = {}
    for i in range(views):
        for j in range(i + 1, views):
            p1, p2, names = DR.gt_correspondences(sc, i, j)
            gt_pairs["%d%d" % (i, j)] = {"pts1": p1.round(4).tolist(),
                                      "pts2": p2.round(4).tolist(), "names": names}
    manifest = {"schema": "distorted_scene/1", "seed": int(seed),
                "size": [int(size[0]), int(size[1])], "f": float(sc["f"]),
                "f_rel": float(f_rel), "k1": float(k1), "k2": float(k2),
                "views": sc["views"], "quads": sc["quads"],
                "images": images, "gt_pairs": gt_pairs}
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)
    return manifest


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--scatter", type=int, default=12)
    ap.add_argument("--views", type=int, default=3)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv[1:])
    for s in range(a.scenes):
        seed = a.seed + s
        out = os.path.join(a.out, "s%02d" % seed)
        m = write_scene(out, seed=seed, scatter=a.scatter, views=a.views)
        print("生成 %s：%d 视角，%d 面，f=%.1f，sha=%s…"
              % (out, len(m["views"]), len(m["quads"]), m["f"],
                 m["images"][0]["sha256"][:12]))
        if a.check:
            out2 = out + "_recheck"
            m2 = write_scene(out2, seed=seed, scatter=a.scatter, views=a.views)
            same = ([x["sha256"] for x in m["images"]]
                    == [x["sha256"] for x in m2["images"]])
            print("  确定性：%s" % ("同字节" if same else "**不一致**"))
            if not same:
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
