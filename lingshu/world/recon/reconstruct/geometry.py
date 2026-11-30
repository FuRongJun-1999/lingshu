# -*- coding: utf-8 -*-
"""geometry · 白箱多视图几何（W3-1/W3-2）。

为什么自己写：本机无 GPU / 无 torch / 无 cv2；D-005 要求 `world/` 零重依赖。
numpy 是 `.[world]` 既有 extras，属"带 2"，允许。

实现范围（**只做能验证的那部分**）：
  · PinholeCamera           ：P2 camera/1 ↔ 3x4 投影矩阵
  · eight_point             ：归一化 8 点法求本质矩阵（Hartley 归一化）
  · decompose_essential     ：SVD 分解 → 4 组 (R,t) 候选
  · recover_pose_from_essential ：用三角化正深度挑选唯一解
  · ransac_essential        ：RANSAC 包裹（外点鲁棒）
  · triangulate_rays        ：多视图最小二乘三角化 + 残差
  · reprojection_residual   ：重投影残差（验收指标）

诚实边界：
  · 不做 BA / 稠密 MVS / 畸变（W3-3 之后）
  · 退化运动（纯旋转、零基线）不保证，函数会显式报错或返回 None
  · 8 点法在近平面点集上不稳（Hartley 归一化只能缓解）
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

Array = np.ndarray


# --------------------------------------------------------------------------
# 相机
# --------------------------------------------------------------------------


@dataclass
class PinholeCamera:
    """针孔相机：K (3x3) + R (3x3) + t (3,)（世界→相机：Xc = R·Xw + t）。"""
    K: Array
    R: Array
    t: Array
    image_size: Tuple[float, float] = (800.0, 600.0)

    @property
    def P(self) -> Array:
        """3x4 投影矩阵。"""
        return self.K @ np.hstack([self.R, self.t.reshape(3, 1)])

    @property
    def center(self) -> Array:
        """相机光心（世界坐标）= -R^T t。"""
        return -self.R.T @ self.t

    @staticmethod
    def from_p2(doc: Dict[str, Any]) -> "PinholeCamera":
        """由 P2 `camera/1`（extrinsics 形式）构造。"""
        intr = doc["intrinsics"]
        # ★ 坐标系纪律（本模块正确性的前提）：
        #   PinholeCamera 内部一律用**标准数学相机系**：x 右、y **下**、z 前，
        #   K = [[fx,0,cx],[0,fy,cy],[0,0,1]]（fy > 0）。
        #   而世界与 world3d 是 y **上** ⇒ 在 from_p2 的世界→相机旋转后，
        #   再乘 diag(1,-1,1) 把 y 翻成向下。
        #   （曾用 "-fy" 混进 K：投影看着对，但本质矩阵/分解在混合坐标系里
        #     做，必然选错解——实测 R 偏 8.9°、t 反号、正深度点全 0。）
        K = np.array([[intr["fx"], 0.0, intr["cx"]],
                      [0.0, intr["fy"], intr["cy"]],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
        ext = doc["extrinsics"]
        eye = np.array(ext["eye"], dtype=np.float64)
        if doc.get("basis") is not None:
            # basis 已是"世界→相机"的 3x3（行主序，与 P2 同义）⇒ 直接采用
            R = np.asarray(doc["basis"], dtype=np.float64)
            t = -R @ eye
            size = intr.get("image_size", [800.0, 600.0])
            return PinholeCamera(K=np.array([[intr["fx"], 0.0, intr["cx"]],
                                             [0.0, intr["fy"], intr["cy"]],
                                             [0.0, 0.0, 1.0]]),
                                  R=R, t=t,
                                  image_size=(float(size[0]), float(size[1])))
        yaw = math.radians(ext.get("yaw_deg", 0.0))
        pitch = math.radians(ext.get("pitch_deg", 0.0))
        roll = math.radians(ext.get("roll_deg", 0.0))
        # world3d.to_camera 的逆：先 yaw 绕 Y、再 pitch 绕 X（再可选 roll）
        cy, sy = math.cos(yaw), math.sin(yaw)
        Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        cp, sp = math.cos(pitch), math.sin(pitch)
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
        R = Rx @ Ry
        if roll:
            cr, sr = math.cos(roll), math.sin(roll)
            R = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]]) @ R
        # ★ 相机系约定（全包唯一）：**x 右 / y 上 / z 前，右手系**。
        #   与 world3d.Camera3D 完全一致（其投影为 v = cy − fy·y/z）。
        #   曾改成 "y 向下"（乘 diag(1,−1,1)）：那是**反射不是旋转**（det=−1），
        #   会让 8 点法/分解/三角化全部失去几何意义（实测 R 恢复错 8.9°、t 反号）。
        t = -R @ eye
        size = intr.get("image_size", [800.0, 600.0])
        return PinholeCamera(K=K, R=R, t=t,
                             image_size=(float(size[0]), float(size[1])))

    def project(self, X: Sequence[float]) -> Optional[Tuple[float, float, float]]:
        """世界点 → (u, v, depth)。depth<=0 返回 None。"""
        Xc = self.R @ np.asarray(X, dtype=np.float64) + self.t
        if Xc[2] <= 1e-9:
            return None
        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]
        # y 轴向上 ⇒ 图像 v 轴向下，取负号（与 world3d / scenes.project 同式）
        return (float(fx * Xc[0] / Xc[2] + cx),
                float(cy - fy * Xc[1] / Xc[2]), float(Xc[2]))

    def to_dict(self) -> Dict[str, Any]:
        return {"K": self.K.tolist(), "R": self.R.tolist(),
                "t": self.t.tolist(), "image_size": list(self.image_size)}


def _normalize_pts(pts: Array) -> Tuple[Array, Array]:
    """Hartley 归一化：重心移到原点、平均距离 √2。返回 (归一化点, 3x3 T)。"""
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    if d < 1e-12:
        raise ValueError("_normalize_pts: 点集退化（平均距离为 0）")
    s = math.sqrt(2.0) / d
    T = np.array([[s, 0.0, -s * c[0]], [0.0, s, -s * c[1]], [0.0, 0.0, 1.0]])
    h = np.hstack([pts, np.ones((pts.shape[0], 1))]) @ T.T
    return h[:, :2], T


# --------------------------------------------------------------------------
# 8 点法求本质矩阵
# --------------------------------------------------------------------------


def eight_point(pts1: Array, pts2: Array) -> Array:
    """归一化 8 点法：像素坐标 → 本质矩阵 E（满足 x2^T E x1 = 0）。"""
    pts1 = np.asarray(pts1, dtype=np.float64)
    pts2 = np.asarray(pts2, dtype=np.float64)
    if pts1.shape[0] < 8 or pts2.shape[0] < 8:
        raise ValueError("eight_point: 至少需要 8 组点（得到 %d）" % pts1.shape[0])
    n1, T1 = _normalize_pts(pts1)
    n2, T2 = _normalize_pts(pts2)
    A = np.stack([n2[:, 0] * n1[:, 0], n2[:, 0] * n1[:, 1], n2[:, 0],
                  n2[:, 1] * n1[:, 0], n2[:, 1] * n1[:, 1], n2[:, 1],
                  n1[:, 0], n1[:, 1], np.ones(len(n1))], axis=1)
    _, _, Vt = np.linalg.svd(A)
    E = Vt[-1].reshape(3, 3)
    if pts1.shape[0] > 8:
        # 过约束才投影到流形（保符号，见 _eight_point_normalized 的说明）
        U, S, Vt2 = np.linalg.svd(E)
        s = (S[0] + S[1]) / 2.0
        E = U @ np.diag([s, s, 0.0]) @ Vt2
    # 反归一化
    E = T2.T @ E @ T1
    n = np.linalg.norm(E)
    return E / n if n > 0 else E


def _skew(v: Array) -> Array:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def decompose_essential(E: Array) -> List[Tuple[Array, Array]]:
    """SVD 分解本质矩阵 → 4 组 (R, t) 候选（t 已归一化为单位长度）。"""
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U = -U
    if np.linalg.det(Vt) < 0:
        Vt = -Vt
    W = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    Rs = [U @ W @ Vt, U @ W.T @ Vt]
    t = U[:, 2]
    return [(R, t.copy()) for R in Rs] + [(R, -t) for R in Rs]


def _count_positive_depth(R: Array, t: Array, pts1: Array, pts2: Array,
                          K: Array) -> int:
    """统计「在两相机前都有正深度」的点数（选唯一解的判据）。

    ★ 必须与 `PinholeCamera` 同一 K 约定（含 fy 负号），否则 chirality 判据会选错解
    ——实测错解会让 R 偏 8.9°、t 反号（twisted pair）。
    """
    # 输入 pts1/pts2 是**归一化像平面坐标** x=K^-1·[u,v,1]（见 ransac_essential）。
    # 相机 1 在原点、朝向 +z ⇒ 其相机系方向就是 normalize([x, y, 1])。
    # 相机 2 的位姿为 (R,t)（Xc2 = R·Xc1 + t）。
    # 曾把 K 再乘一遍（rays_from_camera 用带 K 的相机）⇒ 双重归一化，
    # 同一候选解在 K/单位阵两种写法下正深度数完全相反（实测 24/24 vs 0/24）。
    cnt = 0
    for p1, p2 in zip(pts1, pts2):
        d1 = np.array([p1[0], p1[1], 1.0])
        d1 = d1 / np.linalg.norm(d1)
        d2 = np.array([p2[0], p2[1], 1.0])
        d2 = d2 / np.linalg.norm(d2)
        r = triangulate_rays([np.zeros(3), t],
                             [d1, R @ d2])
        if r is None:
            continue
        X1 = r["point"]                       # 相机 1 系
        X2 = R @ X1 + t                        # 相机 2 系
        if X1[2] > 0 and X2[2] > 0:
            cnt += 1
    return cnt


def _triangulate_dlt(P1: Array, P2: Array, p1: Sequence[float],
                     p2: Sequence[float]) -> Optional[Array]:
    """两视图 DLT 三角化（齐次 4 维）。"""
    A = np.zeros((4, 4))
    A[0] = p1[0] * P1[2] - P1[0]
    A[1] = p1[1] * P1[2] - P1[1]
    A[2] = p2[0] * P2[2] - P2[0]
    A[3] = p2[1] * P2[2] - P2[1]
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    if abs(X[3]) < 1e-12:
        return None
    return X / X[3]


def recover_pose_from_essential(E: Array, K: Array, pts1: Array,
                                pts2: Array) -> Tuple[Array, Array, int]:
    """从 E 恢复唯一 (R, t)：语义为**相机 2 相对相机 1 的位姿**。

    约定（与 `PinholeCamera` 一致）：Xc2 = R·Xc1 + t，Xc1 = Xw（相机 1 为世界系）。

    ⚠ 本质矩阵有两个等价形式（E 与 -E 描述同一极几何），而「x2ᵀEx1=0」只约束方向；
    选解必须靠 **chirality（正深度）**。此处对 E 与 -E 各试一次，避免符号约定不一致
    导致 t 整体反号（实测反号时 t_dir_dot≈-1）。
    """
    pts1 = np.asarray(pts1, dtype=np.float64)
    pts2 = np.asarray(pts2, dtype=np.float64)
    best, best_n = None, -1
    for Esign in (E, -E):
        for R, t in decompose_essential(Esign):
            n = _count_positive_depth(R, t, pts1, pts2, K)
            if n > best_n:
                best, best_n = (R, t), n
    if best is None or best_n <= 0:
        raise ValueError("recover_pose_from_essential: 所有候选解均无正深度点（退化配置）")
    return best[0], best[1], best_n


def ransac_essential(pts1: Array, pts2: Array, K: Array, *, threshold_px: float = 2.0,
                     iters: int = 500, seed: int = 0) -> Dict[str, Any]:
    """RANSAC 外点鲁棒的本质矩阵估计。

    返回 {E, R, t, inliers, inlier_ratio, error_px}；失败抛 ValueError。
    """
    pts1 = np.asarray(pts1, dtype=np.float64)
    pts2 = np.asarray(pts2, dtype=np.float64)
    n = pts1.shape[0]
    if n < 8:
        raise ValueError("ransac_essential: 至少 8 组点")
    rng = np.random.default_rng(seed)
    K_inv = np.linalg.inv(K)
    # 归一化像平面坐标（x_n = K^-1 [u,v,1]）
    h1 = np.hstack([pts1, np.ones((n, 1))]) @ K_inv.T
    h2 = np.hstack([pts2, np.ones((n, 1))]) @ K_inv.T
    x1 = h1[:, :2] / h1[:, 2:3]
    x2 = h2[:, :2] / h2[:, 2:3]
    f_avg = float(K[0, 0] + K[1, 1]) / 2.0
    thr_n = threshold_px / f_avg

    best = None
    best_n = -1
    for _ in range(int(iters)):
        idx = rng.choice(n, size=8, replace=False)
        try:
            E = _eight_point_normalized(x1[idx], x2[idx])
        except (ValueError, np.linalg.LinAlgError):
            # 退化 8 点样本 ⇒ 跳过（RANSAC 正常路径）
            continue
        errs = _sampson_errors(E, x1, x2)
        inl = errs < thr_n
        cnt = int(inl.sum())
        if cnt > best_n:
            best_n, best = cnt, (E, idx)
    if best is None or best_n < 8:
        raise DegenerateGeometry(
            "ransac_essential: 未找到足够内点（最好 %d）" % max(best_n, 0))

    # ---- 重估（**带守卫**）----
    # ★ v0.18 修：原先重估后直接采纳并重新统计内点，**从不与 RANSAC 最优样本比较**。
    #   后果：迭代越多，越可能抽到一个"碰巧内点很多"的 8 点样本，
    #   而用它重估出的 E 反而更差 ⇒ 报告的最终内点数**随迭代数增加而下降**。
    #   实测（cnint_000↔cnint_002，f=650）：
    #       iters=1200 → 120 内点；iters=20000 → 47；iters=200000 → 69
    #   RANSAC 的迭代数增加只应改善或持平，出现下降就是 bug。
    #   修法：**只有当重估不减少内点数时才采纳**（与 OpenCV refineF 的守卫同义）。
    E0, _ = best
    inl_mask = _sampson_errors(E0, x1, x2) < thr_n
    E = E0
    if int(inl_mask.sum()) >= 8:
        try:
            E_r = _eight_point_normalized(x1[inl_mask], x2[inl_mask])
            mask_r = _sampson_errors(E_r, x1, x2) < thr_n
            if int(mask_r.sum()) >= int(inl_mask.sum()):
                E, inl_mask = E_r, mask_r
        except (ValueError, np.linalg.LinAlgError):
            pass                                   # 重估失败（退化）⇒ 保留 RANSAC 原解
    errs = _sampson_errors(E, x1, x2)
    inl_mask = errs < thr_n
    # ---- 退化检测：零空间是否唯一 ----
    # ★ 只在**过约束**（内点 > 8）时才有意义：n=8 时 A 是 8×9，秩必 8，
    #   σ8/σ9 退化成噪声比，会把健康解误判（实测 depth 场景 σ8/σ9 计算成 0）。
    n_inl8 = int(inl_mask.sum())
    ns = _null_space_ratio(x1[inl_mask], x2[inl_mask]) if n_inl8 > 8 else float("inf")
    if n_inl8 > 8 and ns < 1.5:
        raise DegenerateGeometry(
            "ransac_essential: 零空间不唯一（σ8/σ9=%.2f < 1.5，内点 %d）——"
            "对应点近似共面或纯旋转" % (ns, n_inl8))

    # ★ E 由**归一化像平面坐标**解出 ⇒ 分解时内参必须是单位阵（不是 K）。
    #   用 K 会把"已归一化的坐标"再归一化一次 ⇒ chirality 全错（实测 5/11 正深度）。
    R, t, pos = recover_pose_from_essential(E, np.eye(3), x1[inl_mask], x2[inl_mask])
    err_px = float(np.sqrt((errs[inl_mask] ** 2).mean()) * f_avg) if inl_mask.any() else None

    # ---- 结果健全性：正确解必须让**绝大多数内点**有正深度 ----
    # 阈值 0.9 而非 1.0：RANSAC 内点里仍可能混入少量外点（Sampson 小但真实深度反），
    # 要求 100% 会把健康解误判为退化（实测 basic 从 0° 精确退化为失败）。
    n_inl = int(inl_mask.sum())
    if pos < 0.9 * n_inl:
        raise DegenerateGeometry(
            "ransac_essential: 仅 %d/%d 内点有正深度（分解解不自洽）" % (pos, n_inl))
    if err_px is not None and err_px > threshold_px:
        raise DegenerateGeometry(
            "ransac_essential: 内点重投影 %.2fpx 超阈值 %.2fpx" % (err_px, threshold_px))
    # ★ 坐标系转换（必须做，否则与 triangulate_views 的 y-up 相机系差一个反射）：
    #   8 点法/分解都在**标准 y-down 归一化像平面**里（x=(u−cx)/fx, y=(v−cy)/fy），
    #   而三角化用 PinholeCamera（y 向上）。二者差 D = diag(1,−1,1)。
    #   X2_yd = R_yd·X1_yd + t_yd 且 X_yd = D·X_yup
    #     ⇒ R_yup = D·R_yd·D，t_yup = D·t_yd
    D = np.diag([1.0, -1.0, 1.0])
    R = D @ R @ D
    # ★ v0.38：这里**不**强行改符号。实测发现 t 的符号相对下游三角化并非恒定——
    #   有的配置下原样可用，有的必须取负（同一份代码、只换场景）。
    #   正确做法是在**消费端**用正深度判据定符号（见 reconstruct/robust.py），
    #   而不是在这里赌一个约定。
    t = D @ t
    return {"E": E, "R": R, "t": t,
            "inliers": np.flatnonzero(inl_mask).tolist(),
            "inlier_ratio": round(float(inl_mask.mean()), 4),
            "error_px": round(err_px, 4) if err_px is not None else None,
            "n_corr": int(n), "n_inliers": n_inl,
            "null_space_ratio": round(ns, 4)}


class DegenerateGeometry(ValueError):
    """几何退化（8 点法不适用）：对应点太少 / 近似共面 / 零空间不唯一。

    这不是实现缺陷，而是**方法边界**：本质矩阵需要非共面、非纯旋转的对应点。
    显式抛错而不是返回坏结果——坏结果会被下游当成"重建成功"。
    """


def _null_space_ratio(x1: Array, x2: Array) -> float:
    """8 点法 A 矩阵的 σ8/σ9 比。≈1 表示零空间不唯一（退化）；越大越健康。"""
    A = np.stack([x2[:, 0] * x1[:, 0], x2[:, 0] * x1[:, 1], x2[:, 0],
                  x2[:, 1] * x1[:, 0], x2[:, 1] * x1[:, 1], x2[:, 1],
                  x1[:, 0], x1[:, 1], np.ones(len(x1))], axis=1)
    sv = np.linalg.svd(A, compute_uv=False)
    if sv[-1] <= 0:
        return float("inf")
    return float(sv[-2] / sv[-1])


def _eight_point_normalized(x1: Array, x2: Array) -> Array:
    """8 点法（输入为**归一化像平面坐标** x=K^-1·[u,v,1]）。

    内部做 Hartley 归一化再反归一化（`T2^T·En·T1`，实测 Sampson=0；反序会引入
    1e-2 量级残差）。`raw`（不归一化）在 24 点精确数据上同样为 0，但过约束时更脆。

    ★ 只在**过约束**（n>8）时投影到本质矩阵流形；n==8 时 A 的零空间唯一，
    投影反而会破坏精确解（实测：wide 场景 raw Sampson=0，投影后变 0.034）。
    投影保留前两个奇异值、第三置 0 并**保符号**：E 与 −E 等价，
    随意改符号会让后级分解拿到反向解。
    """
    n1, T1 = _normalize_pts(x1)
    n2, T2 = _normalize_pts(x2)
    A = np.stack([n2[:, 0] * n1[:, 0], n2[:, 0] * n1[:, 1], n2[:, 0],
                  n2[:, 1] * n1[:, 0], n2[:, 1] * n1[:, 1], n2[:, 1],
                  n1[:, 0], n1[:, 1], np.ones(len(n1))], axis=1)
    _, _, Vt = np.linalg.svd(A)
    En = Vt[-1].reshape(3, 3)
    if len(x1) > 8:
        U, S, Vt2 = np.linalg.svd(En)
        sign = 1.0 if (S[0] + S[1]) >= 0 else -1.0
        s = (S[0] + S[1]) / 2.0 * sign
        En = U @ np.diag([s, s, 0.0]) @ Vt2
    E = T2.T @ En @ T1
    n = np.linalg.norm(E)
    return E / n if n > 0 else E


def _sampson_errors(E: Array, x1: Array, x2: Array) -> Array:
    """Sampson 距离（归一化坐标下的近似点到极线距离）。"""
    h1 = np.hstack([x1, np.ones((len(x1), 1))])
    h2 = np.hstack([x2, np.ones((len(x2), 1))])
    Ex1 = h1 @ E.T
    Etx2 = h2 @ E
    num = np.abs((h2 * Ex1).sum(axis=1))
    den = np.sqrt(Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 +
                  Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2)
    den[den < 1e-12] = 1e-12
    return num / den


# --------------------------------------------------------------------------
# 三角化（多视图最小二乘）
# --------------------------------------------------------------------------


def triangulate_rays(origins: Sequence[Sequence[float]],
                     directions: Sequence[Sequence[float]]) -> Optional[Dict[str, Any]]:
    """多视图射线最小二乘交汇（等价于"最近点"），返回点 + 残差。"""
    Os = [np.asarray(o, dtype=np.float64) for o in origins]
    Ds = []
    for d in directions:
        v = np.asarray(d, dtype=np.float64)
        n = np.linalg.norm(v)
        if n < 1e-12:
            return None
        Ds.append(v / n)
    n = len(Os)
    if n < 2:
        return None
    # 最小化 Σ |(I - dd^T)(X - O)|²  ⇒ A X = b
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for O, D in zip(Os, Ds):
        M = np.eye(3) - np.outer(D, D)
        A += M
        b += M @ O
    if abs(np.linalg.det(A)) < 1e-12:
        return None                                   # 全部射线平行/共面退化
    X = np.linalg.solve(A, b)
    residuals = []
    for O, D in zip(Os, Ds):
        v = X - O
        residuals.append(float(np.linalg.norm(v - np.dot(v, D) * D)))
    return {"point": X, "residuals": residuals,
            "rms": float(np.sqrt(np.mean(np.square(residuals))))}


def rays_from_camera(cam: PinholeCamera, uv: Sequence[float]) -> Tuple[Array, Array]:
    """像素 → 世界射线 (origin, unit direction)。

    相机系 y 向上 ⇒ 先按标准针孔反解出 (x, y_img, 1)，再把 y 翻回相机系。
    """
    fx, fy = cam.K[0, 0], cam.K[1, 1]
    cx, cy = cam.K[0, 2], cam.K[1, 2]
    d_cam = np.array([(float(uv[0]) - cx) / fx,
                      -(float(uv[1]) - cy) / fy,
                      1.0])
    d_world = cam.R.T @ d_cam
    n = np.linalg.norm(d_world)
    return cam.center, d_world / n


def reprojection_residual(cam: PinholeCamera, X: Sequence[float],
                          uv: Sequence[float]) -> Optional[float]:
    """单点重投影误差（像素）。"""
    r = cam.project(X)
    if r is None:
        return None
    return math.hypot(r[0] - float(uv[0]), r[1] - float(uv[1]))


def triangulate_views(cams: Sequence[PinholeCamera],
                      uvs: Sequence[Sequence[float]]) -> Optional[Dict[str, Any]]:
    """多视图（各给一个像素）→ 3D 点 + 重投影残差。"""
    origins, dirs = [], []
    for cam, uv in zip(cams, uvs):
        o, d = rays_from_camera(cam, uv)
        origins.append(o)
        dirs.append(d)
    r = triangulate_rays(origins, dirs)
    if r is None:
        return None
    res = [reprojection_residual(cam, r["point"], uv)
           for cam, uv in zip(cams, uvs)]
    res = [x for x in res if x is not None]
    if len(res) != len(cams):
        return None                                   # 有点落在某相机后方
    r["reproj_px"] = res
    r["reproj_rmse"] = float(np.sqrt(np.mean(np.square(res))))
    return r
