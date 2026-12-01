#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dataset_audit · 用之前先审数据集：它到底能不能支撑三维重建？（E2 前置门）

★ 为什么需要这个门（v0.36 的教训）
  v0.7 到 v0.35 的**全部真实域读数**都跑在同一批图上：`赛博朋克2077/caliburn/refs/raw/cnint`。
  这一轮把图打开看了一眼：那是**车内第一人称驾驶舱视角**——
  · 车内（仪表台/方向盘/手）在三帧里位置几乎不变（刚性近景）；
  · 窗外是**完全不同的街道**（不同时间/地点）。
  也就是说：这批图**不是**「同一静态场景的多视角」，近景近似纯旋转、远景非静态。
  在这种数据上，任何 SfM/E 估计都只有退化解——而此前我们一直在调算法。

★ 本门禁输出什么（全部是可不依赖真值算出来的量）
  1. 两两匹配数 + F 内点率（对应点有没有结构）；
  2. 单应内点率（结构是否被一个单应解释 ⇒ 纯旋转/平面）；
  3. **分区一致性**：图像下 45%（近景）与上 45%（远景）分开量；
     近景远高于远景 ⇒ 静态近景 + 变化远景 ⇒ 不是多视角场景；
  4. 结论 `verdict` 与 `reasons`（不可重建时 exit 1，可当 CI 门）。

用法：
    python3 bench/dataset_audit.py --images '<glob>' [--limit 6] [--json out.json]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from lingshu.world.recon import features as F, two_view as TV  # noqa: E402

#: 判据阈值（都是启发式，写在报告里，不藏）
MIN_MATCHES = 20
F_INLIER_OK = 0.50
H_INLIER_FLAT = 0.85
NEAR_FAR_GAP = 0.20


def _load(paths):
    from PIL import Image
    return [np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8) for p in paths]


def _region_stats(p1, p2, h, y_lo, y_hi):
    """在两个纵向带里分别量 F / H 内点率。"""
    out = {}
    for name, sel in (("near", p1[:, 1] > y_lo), ("far", p1[:, 1] < y_hi)):
        n = int(sel.sum())
        if n < 12:
            out[name] = {"n": n, "f_inlier": None, "h_inlier": None}
            continue
        try:
            r = TV.ransac_fundamental(p1[sel], p2[sel], threshold_px=2.0,
                                      iters=1200, seed=0)
        except (ValueError, np.linalg.LinAlgError):
            out[name] = {"n": n, "f_inlier": None, "h_inlier": None}
            continue
        fin = r["inlier_mask"]
        f_rate = float(fin.mean())
        h_rate = None
        if int(fin.sum()) >= 8:
            hom = TV._homography_ransac(p1[sel][fin], p2[sel][fin],
                                        threshold_px=3.0, iters=800, seed=0)
            h_rate = float(hom["inlier_ratio"])
        out[name] = {"n": n, "f_inlier": round(f_rate, 3),
                     "h_inlier": None if h_rate is None else round(h_rate, 3)}
    return out


def audit(paths, *, limit=6, max_features=1200):
    imgs = _load(paths[:limit])
    if len(imgs) < 2:
        return {"ok": False, "reason": "图像不足 2 张", "n_images": len(imgs)}
    h, w = imgs[0].shape[:2]
    pairs = []
    for i in range(len(imgs)):
        for j in range(i + 1, len(imgs)):
            m = F.match_images(imgs[i], imgs[j], max_features=max_features,
                               ratio=0.85, descriptor="hog", radius=8,
                               blur_sigma=0.0)
            n = int(m["n_matches"])
            rec = {"pair": [i, j], "n_matches": n}
            if n < MIN_MATCHES:
                rec["reason"] = "匹配不足"
                pairs.append(rec)
                continue
            p1, p2 = m["pts1"], m["pts2"]
            try:
                r = TV.ransac_fundamental(p1, p2, threshold_px=2.0,
                                          iters=1200, seed=0)
            except (ValueError, np.linalg.LinAlgError):
                rec["reason"] = "F 估计失败"
                pairs.append(rec)
                continue
            fin = r["inlier_mask"]
            h_rate = None
            if int(fin.sum()) >= 8:
                hom = TV._homography_ransac(p1[fin], p2[fin], threshold_px=3.0,
                                            iters=800, seed=0)
                h_rate = float(hom["inlier_ratio"])
            rec.update({"f_inlier": round(float(fin.mean()), 3),
                        "h_inlier": None if h_rate is None else round(h_rate, 3),
                        "median_disparity_px": round(float(np.median(
                            np.linalg.norm(p2 - p1, axis=1))), 2),
                        "regions": _region_stats(p1, p2, h, 0.55 * h, 0.45 * h)})
            pairs.append(rec)

    ok_pairs = [p for p in pairs if p.get("f_inlier") is not None]
    reasons = []
    if not ok_pairs:
        reasons.append("没有一对能估出 F")
    else:
        f_med = float(np.median([p["f_inlier"] for p in ok_pairs]))
        h_med = float(np.median([p["h_inlier"] for p in ok_pairs
                                if p.get("h_inlier") is not None] or [0.0]))
        near = [p["regions"]["near"]["f_inlier"] for p in ok_pairs
                if p["regions"]["near"]["f_inlier"] is not None]
        far = [p["regions"]["far"]["f_inlier"] for p in ok_pairs
               if p["regions"]["far"]["f_inlier"] is not None]
        near_med = float(np.median(near)) if near else None
        far_med = float(np.median(far)) if far else None
        if h_med >= H_INLIER_FLAT:
            reasons.append("单应内点率中位 %.2f ≥ %.2f ⇒ 纯旋转或平面，视差无三维信息"
                           % (h_med, H_INLIER_FLAT))
        if f_med < F_INLIER_OK:
            reasons.append("F 内点率中位 %.2f < %.2f ⇒ 对应点结构弱" % (f_med, F_INLIER_OK))
        if near_med is not None and far_med is not None and near_med - far_med >= NEAR_FAR_GAP:
            reasons.append("近景 F 内点 %.2f 远高于远景 %.2f（差 ≥ %.2f）⇒ "
                           "近景静止、远景变化：这不是多视角场景"
                           % (near_med, far_med, NEAR_FAR_GAP))
    verdict = "reconstructible" if not reasons else "not_reconstructible"
    return {"ok": True, "n_images": len(imgs), "image_size": [w, h],
            "pairs": pairs, "verdict": verdict, "reasons": reasons,
            "thresholds": {"min_matches": MIN_MATCHES, "f_inlier_ok": F_INLIER_OK,
                            "h_inlier_flat": H_INLIER_FLAT,
                            "near_far_gap": NEAR_FAR_GAP}}


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="图片 glob")
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv[1:])
    paths = sorted(glob.glob(a.images))
    if not paths:
        print("找不到图片：%s" % a.images)
        return 2
    rep = audit(paths, limit=a.limit)
    if not rep.get("ok"):
        print("审计失败：%s" % rep.get("reason"))
        return 2
    print("=" * 84)
    print("数据集审计：%d 张 / %dx%d" % (rep["n_images"], *rep["image_size"]))
    print("=" * 84)
    print("  %-7s %-8s %-8s %-8s %-9s %s"
          % ("图对", "匹配", "F 内点", "H 内点", "中位视差", "近景/远景 F 内点"))
    for p in rep["pairs"]:
        if p.get("f_inlier") is None:
            print("  %-7s %-8d %s" % ("%d-%d" % tuple(p["pair"]), p["n_matches"],
                                     p.get("reason", "-")))
            continue
        rg = p["regions"]
        nf = "%s/%s" % (rg["near"]["f_inlier"], rg["far"]["f_inlier"])
        print("  %-7s %-8d %-8.3f %-8s %-9.2f %s"
              % ("%d-%d" % tuple(p["pair"]), p["n_matches"], p["f_inlier"],
                 p.get("h_inlier"), p.get("median_disparity_px", -1), nf))
    print()
    print("判决：%s" % rep["verdict"])
    for r in rep["reasons"]:
        print("  · %s" % r)
    print()
    print("  阈值（启发式，写在这里不藏）：%r" % rep["thresholds"])
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, ensure_ascii=False, indent=2)
        print("  已写入 %s" % a.json)
    return 0 if rep["verdict"] == "reconstructible" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
