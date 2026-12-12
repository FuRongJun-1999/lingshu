# -*- coding: utf-8 -*-
"""eval_recon · 重建评测指标（W5-1 · P8 `recon_eval/1`）。

纪律（架构 v2.1 §8 / §11 R8）：
  1. 每项指标必须 mean / p90 / max 三件套（只报均值不可用于验收）；
  2. 无样本返回 `None`，不得用 0 或 1 代替；
  3. 真值必须外部（本模块只消费 `scene.json` 的解析真值，不采信被测系统自产）；
  4. 失败场景必须单列在 `failures`。

指标口径：
  · pose_rot_deg / pose_trans_cm ：相机位姿误差（估计 vs 真值）
  · reproj_rmse_px               ：世界点按**估计**相机投影，与真值像素的 RMSE
  · depth_absrel                 ：深度相对误差 |z_hat - z_gt| / z_gt
  · point_err_m                  ：3D 点欧氏误差
  · silhouette_iou               ：渲染掩码与真值 bbox 的 IoU（可选）
  · traj_ade_m / fde_m           ：轨迹平均/终点误差（多帧时）
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

EVAL_SCHEMA = "recon_eval/1"


# --------------------------------------------------------------------------
# 统计工具
# --------------------------------------------------------------------------


def _finite_float(v: Any, name: str = "value") -> float:
    """将标量转为有限 float；拒绝 bool（含 numpy.bool_）、字符串等非数值及 NaN / Inf。"""
    if isinstance(v, (bool, str, bytes)) or (
        hasattr(v, "dtype") and getattr(getattr(v, "dtype", None), "kind", None) == "b"
    ):
        raise ValueError(f"{name}: 非数值或 bool 输入 ({v!r})")
    try:
        fv = float(v)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: 非法数值 ({v!r})") from exc
    if not math.isfinite(fv):
        raise ValueError(f"{name}: 非有限数值 ({v!r})")
    return fv


def _has_python_bool(obj: Any) -> bool:
    if isinstance(obj, bool):
        return True
    if isinstance(obj, (list, tuple)):
        return any(_has_python_bool(x) for x in obj)
    return False


def summarize(values: Sequence[float]) -> Optional[Dict[str, float]]:
    """mean / p90 / max / n；空样本返回 None（不是 0）；跳过 None，拒绝 bool 与非有限数。"""
    vals = [_finite_float(v, "summarize") for v in values if v is not None]
    if not vals:
        return None
    vals.sort()
    n = len(vals)
    p90 = vals[min(n - 1, int(math.ceil(0.9 * n)) - 1)]
    return {"mean": round(sum(vals) / n, 6), "p90": round(p90, 6),
            "max": round(vals[-1], 6), "n": n}


def _angle_diff_deg(a: float, b: float) -> float:
    d = (a - b + 180.0) % 360.0 - 180.0
    return abs(d)


# --------------------------------------------------------------------------
# 位姿误差
# --------------------------------------------------------------------------


def pose_error(est: Dict[str, Any], gt: Dict[str, Any]) -> Dict[str, float]:
    """相机位姿误差：旋转按 yaw/pitch/roll 分量差取最大，平移按米。"""
    e_ext, g_ext = est.get("extrinsics") or {}, gt.get("extrinsics") or {}
    if est.get("basis") is not None or gt.get("basis") is not None:
        raise ValueError("pose_error: 暂只支持 extrinsics（yaw/pitch/roll）表示的位姿")
    eye_e = [_finite_float(v, "pose_error.est.eye") for v in e_ext.get("eye", [0, 0, 0])]
    eye_g = [_finite_float(v, "pose_error.gt.eye") for v in g_ext.get("eye", [0, 0, 0])]
    if len(eye_e) != len(eye_g):
        raise ValueError(f"pose_error: eye 维度不一致 ({len(eye_e)} != {len(eye_g)})")
    trans = math.dist(eye_e, eye_g) * 100.0
    rot = max(
        _angle_diff_deg(
            _finite_float(e_ext.get(k, 0.0), f"pose_error.est.{k}"),
            _finite_float(g_ext.get(k, 0.0), f"pose_error.gt.{k}"),
        )
        for k in ("yaw_deg", "pitch_deg", "roll_deg")
    )
    return {"rot_deg": rot, "trans_cm": trans}


# --------------------------------------------------------------------------
# 重投影 / 深度 / 点误差
# --------------------------------------------------------------------------


def reprojection_rmse(cam: Dict[str, Any], world_pts: Iterable[Sequence[float]],
                      gt_px: Iterable[Sequence[float]]) -> Optional[float]:
    """世界点按给定相机投影 → 与真值像素的 RMSE（像素）。

    投影实现**独立于被测系统**（复用 scenes.project 的解析式），
    但**使用被测相机参数**——这才是"重建出来的相机准不准"的度量。
    """
    from .scenes import project
    intr = cam["intrinsics"]
    w = intr.get("image_size", [800, 600])[0]
    h = intr.get("image_size", [800, 600])[1]
    sq = []
    for p, g in zip(world_pts, gt_px):
        p_f = tuple(_finite_float(v, "reprojection_rmse.world_pts") for v in p)
        g0 = _finite_float(g[0], "reprojection_rmse.gt_px")
        g1 = _finite_float(g[1], "reprojection_rmse.gt_px")
        r = project(cam, p_f, w, h)
        if r is None:
            continue
        du = r[0] - g0
        dv = r[1] - g1
        sq.append(du * du + dv * dv)
    if not sq:
        return None
    return round(math.sqrt(sum(sq) / len(sq)), 6)


def depth_absrel(pred_z: Sequence[float], gt_z: Sequence[float]) -> Optional[float]:
    pred_vals = [_finite_float(p, "depth_absrel.pred_z") for p in pred_z]
    gt_vals = [_finite_float(g, "depth_absrel.gt_z") for g in gt_z]
    if len(pred_vals) != len(gt_vals):
        raise ValueError(
            f"depth_absrel: pred_z 与 gt_z 长度不一致 ({len(pred_vals)} != {len(gt_vals)})"
        )
    rel = []
    for p, g in zip(pred_vals, gt_vals):
        if g <= 0:
            continue
        rel.append(abs(p - g) / g)
    if not rel:
        return None
    return round(sum(rel) / len(rel), 6)


def point_error_m(pred: Iterable[Sequence[float]],
                  gt: Iterable[Sequence[float]]) -> List[float]:
    return [
        math.dist(
            [_finite_float(v, "point_error_m.pred") for v in p],
            [_finite_float(v, "point_error_m.gt") for v in g],
        )
        for p, g in zip(pred, gt)
    ]


# --------------------------------------------------------------------------
# 2D 掩码 / bbox IoU
# --------------------------------------------------------------------------


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    a_vals = [_finite_float(v, "bbox_iou.a") for v in a]
    b_vals = [_finite_float(v, "bbox_iou.b") for v in b]
    if len(a_vals) != 4 or len(b_vals) != 4:
        raise ValueError(
            f"bbox_iou: 需要 4 元框 [x1,y1,x2,y2] (got {len(a_vals)}, {len(b_vals)})"
        )
    ax1, ay1, ax2, ay2 = a_vals
    bx1, by1, bx2, by2 = b_vals
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    if ua <= 0:
        return 0.0
    return round(inter / ua, 6)


# --------------------------------------------------------------------------
# 轨迹
# --------------------------------------------------------------------------


def trajectory_errors(pred: Sequence[Sequence[float]],
                      gt: Sequence[Sequence[float]]) -> Dict[str, Optional[float]]:
    """ADE（平均位移误差）/ FDE（终点误差）。"""
    if not pred or not gt:
        return {"ade_m": None, "fde_m": None}
    n = min(len(pred), len(gt))
    ds = [
        math.dist(
            [_finite_float(v, "trajectory_errors.pred") for v in pred[i]],
            [_finite_float(v, "trajectory_errors.gt") for v in gt[i]],
        )
        for i in range(n)
    ]
    return {"ade_m": round(sum(ds) / n, 6), "fde_m": round(ds[-1], 6)}


# --------------------------------------------------------------------------
# 报告组装（P8）
# --------------------------------------------------------------------------


class EvalReport:
    """逐场景累积指标 → P8 `recon_eval/1` 报告。

    用法::

        rep = EvalReport(bench="recon3d", baseline_commit="c3f9178")
        rep.add_scene("basic", {"pose_rot_deg": 0.12, ...})
        rep.to_doc()
    """

    FIELDS = ("pose_rot_deg", "pose_trans_cm", "reproj_rmse_px", "depth_absrel",
              "point_err_m", "point_err_scaled_m", "silhouette_iou",
              "traj_ade_m", "traj_fde_m",
              # ★ 对齐后口径（跨坐标系比对必须区分"形状误差"与"绝对位置误差"）
              "align_mean_m", "align_rmse_m", "align_max_m",
              "scale_abs_rel_err")

    def __init__(self, bench: str = "recon3d", baseline_commit: str = "unknown",
                 metric_version: int = 1):
        self.bench = bench
        self.baseline_commit = baseline_commit
        self.metric_version = metric_version
        self._vals: Dict[str, List[float]] = {k: [] for k in self.FIELDS}
        self._scenes: List[str] = []
        self.failures: List[Dict[str, Any]] = []
        self.notes = ""

    def add_scene(self, scene: str, metrics: Dict[str, Any],
                  failure: Optional[str] = None) -> None:
        if failure:
            self.failures.append({"scene": scene, "reason": failure})
            return
        self._scenes.append(scene)
        for k in self.FIELDS:
            v = metrics.get(k)
            if v is None:
                continue
            if isinstance(v, (list, tuple)):
                self._vals[k].extend(_finite_float(x, f"EvalReport.{k}") for x in v if x is not None)
            else:
                self._vals[k].append(_finite_float(v, f"EvalReport.{k}"))

    def to_doc(self) -> Dict[str, Any]:
        doc: Dict[str, Any] = {
            "schema": EVAL_SCHEMA, "metric_version": self.metric_version,
            "bench": self.bench, "baseline_commit": self.baseline_commit,
            "n_scenes": len(self._scenes),
            "scenes": list(self._scenes),
        }
        for k in self.FIELDS:
            doc[k] = summarize(self._vals[k])
        doc["failures"] = list(self.failures)
        doc["notes"] = self.notes
        return doc

    def check(self, thresholds: Dict[str, float]) -> Dict[str, Any]:
        """按阈值判定；返回 {field: {value, threshold, ok}} 与总判定。

        字段缺失（None）视为**未验证**，不算通过（对齐 metric v2 的 None 语义）。
        """
        doc = self.to_doc()
        rows, ok_all = {}, True
        for k, th in thresholds.items():
            s = doc.get(k)
            if s is None:
                rows[k] = {"value": None, "threshold": th, "ok": False,
                           "reason": "无有效读数"}
                ok_all = False
                continue
            # 用 mean 判定（p90/max 同时给出，报告可见离散度）
            ok = s["mean"] <= th
            rows[k] = {"value": s["mean"], "p90": s["p90"], "max": s["max"],
                       "threshold": th, "ok": ok}
            ok_all = ok_all and ok
        return {"ok": ok_all, "rows": rows, "report": doc}


# --------------------------------------------------------------------------
# Sim(3) / Sim(E) 对齐（跨坐标系比对的必要步骤）
# --------------------------------------------------------------------------


def umeyama(src: "np.ndarray", dst: "np.ndarray", *,
            with_scale: bool = True, fixed_scale: Optional[float] = None):
    """Umeyama 对齐：求 s,R,t 使 s·R·src + t ≈ dst。

    `with_scale=False` 或给 `fixed_scale` 时**不估尺度**——用于"外部已给尺度源"的场景，
    这样算出的误差才是"有尺度源时的真实精度"，而不是"事后用真值对齐出来的漂亮数字"。

    返回 (s, R, t, aligned_src)；点数 < 3 或退化时返回 (None, None, None, None)。
    """
    import numpy as np

    if _has_python_bool(src) or _has_python_bool(dst):
        raise ValueError("umeyama: src/dst 不允许 bool 类型")
    src_raw = np.asarray(src)
    dst_raw = np.asarray(dst)
    if src_raw.dtype.kind == "b" or dst_raw.dtype.kind == "b":
        raise ValueError("umeyama: src/dst 不允许 bool 类型")
    try:
        src = np.asarray(src_raw, dtype=np.float64)
        dst = np.asarray(dst_raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("umeyama: src/dst 必须为数值矩阵") from exc
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError("umeyama: src/dst 必须同形状 (N,3)")
    if not (np.isfinite(src).all() and np.isfinite(dst).all()):
        raise ValueError("umeyama: src/dst 必须全部为有限数值")
    s_fixed: Optional[float] = None
    if fixed_scale is not None:
        s_fixed = _finite_float(fixed_scale, "umeyama.fixed_scale")
        if s_fixed <= 0.0:
            raise ValueError(f"umeyama: fixed_scale 必须 > 0 (got {fixed_scale!r})")
    n = src.shape[0]
    if n < 3:
        return None, None, None, None

    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    S = src - mu_s
    D = dst - mu_d
    cov = D.T @ S / n
    U, sv, Vt = np.linalg.svd(cov)
    d = np.ones(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        d[-1] = -1.0
    R = U @ np.diag(d) @ Vt
    var_s = float((S ** 2).sum() / n)
    if var_s < 1e-18:
        return None, None, None, None

    if s_fixed is not None:
        s = s_fixed
    elif not with_scale:
        s = 1.0
    else:
        s = float((sv * d).sum() / var_s)
    t = mu_d - s * (R @ mu_s)
    aligned = (s * (R @ src.T)).T + t
    return s, R, t, aligned


def alignment_report(points_est, points_gt, *, fixed_scale: Optional[float] = None,
                     with_scale: bool = True) -> Dict[str, Any]:
    """对齐并给出误差三件套。

    返回 {s_used, rmse_m, mean_m, max_m, n, scale_estimated}；
    无有效输入时各项为 None。
    """
    import numpy as np

    n_pts = len(list(points_est)) if hasattr(points_est, "__len__") else 0
    s, R, t, aligned = umeyama(points_est, points_gt, with_scale=with_scale,
                               fixed_scale=fixed_scale)
    if aligned is None:
        # 显式给出原因：Umeyama 需 ≥3 点才能定 Sim(3)（3 点定 7 自由度已临界）
        reason = ("点数不足（%d < 3）：Sim(3) 需 ≥3 个对应点" % n_pts
                  if n_pts < 3 else "协方差退化（点共线/重合）")
        return {"s_used": None, "rmse_m": None, "mean_m": None,
                "max_m": None, "n": n_pts, "scale_estimated": None,
                "reason": reason}
    d = np.linalg.norm(aligned - np.asarray(points_gt, dtype=np.float64), axis=1)
    return {"s_used": s, "rmse_m": float(np.sqrt((d ** 2).mean())),
            "mean_m": float(d.mean()), "max_m": float(d.max()),
            "n": int(len(d)), "scale_estimated": with_scale and fixed_scale is None}
