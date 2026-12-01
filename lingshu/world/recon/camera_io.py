# -*- coding: utf-8 -*-
"""camera_io · 相机元数据导入/导出（W1-3）。

要解决的问题：真实相机位姿几乎不会以「本仓 P2 的 yaw/pitch/roll」形式给出。
最常见的是 **Blender 风格**：Z-up 世界 + 4x4 world matrix（或 location + euler/quaternion）
+ 镜头焦距(mm)/传感器宽度(mm)。本模块做**显式、可验证**的转换。

坐标约定（全部显式写出，避免"看起来对"的静默错位）：
  · Blender 世界：**Z 向上**，相机朝 **−Z_local** 看，up = +Y_local
  · 本仓世界：**Y 向上**，相机系 x 右 / y 下 / z 前
  · 世界变换：`C = [[1,0,0],[0,0,1],[0,-1,0]]`（blender(x,y,z) → lingshu(x,z,−y)）

验证方式：`import_blender` 产出的相机，与 `world3d.Camera3D` 对同一世界点的投影
必须逐像素一致（`test_camera_io.py` 守这条）。
"""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import contracts as C

#: blender 世界 → 本仓世界（y-up）的旋转矩阵
BLENDER_TO_LINGSHU = np.array([[1.0, 0.0, 0.0],
                               [0.0, 0.0, 1.0],
                               [0.0, -1.0, 0.0]])


class CameraIOError(ValueError):
    """相机元数据无法转换（缺字段 / 数值非法 / 退化姿态）。"""


# --------------------------------------------------------------------------
# Blender → camera/1
# --------------------------------------------------------------------------


def _as_mat3(value: Any, field: str) -> np.ndarray:
    a = np.asarray(value, dtype=np.float64)
    if a.shape != (3, 3):
        raise CameraIOError("%s: 必须是 3x3 矩阵，得到 %s" % (field, a.shape))
    if not np.isfinite(a).all():
        raise CameraIOError("%s: 含非有限值" % field)
    return a


def _euler_xyz_deg_to_mat(rx: float, ry: float, rz: float) -> np.ndarray:
    """Blender 默认 euler 顺序 XYZ（弧度）→ 3x3。这里收角度(deg)便于阅读。"""
    rx, ry, rz = (math.radians(v) for v in (rx, ry, rz))
    Rx = np.array([[1, 0, 0],
                   [0, math.cos(rx), -math.sin(rx)],
                   [0, math.sin(rx), math.cos(rx)]])
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)],
                   [0, 1, 0],
                   [-math.sin(ry), 0, math.cos(ry)]])
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0],
                   [math.sin(rz), math.cos(rz), 0],
                   [0, 0, 1]])
    return Rz @ Ry @ Rx


def focal_px_from_lens(lens_mm: float, sensor_width_mm: float,
                       res_x: int) -> float:
    """Blender 的 焦距(mm)+传感器宽度(mm)+分辨率 → 像素焦距。"""
    if not (lens_mm > 0 and sensor_width_mm > 0 and res_x > 0):
        raise CameraIOError("focal_px_from_lens: lens/sensor/res 必须 > 0")
    return lens_mm / sensor_width_mm * res_x


def import_blender(cam: Dict[str, Any], *,
                   up_axis_is_z: bool = True) -> Dict[str, Any]:
    """Blender 相机描述 → P2 `camera/1`。

    `cam` 支持两种位姿给法（二选一）：
      · `world_matrix`  : 4x4（相机局部 → Blender 世界）
      · `location` + (`rotation_euler_deg` | `rotation_quat`)

    其它必填：`lens_mm`、`sensor_width_mm`、`resolution`=[w,h]。
    可选：`pose_source`（默认 "blender"）、`residual_px`。
    """
    res = cam.get("resolution")
    if not res or len(res) != 2:
        raise CameraIOError("import_blender: 需要 resolution=[w,h]")
    res_x, res_y = int(res[0]), int(res[1])
    lens = float(cam["lens_mm"])
    sensor = float(cam["sensor_width_mm"])

    # ---- 位姿 ----
    if "world_matrix" in cam and cam["world_matrix"] is not None:
        M = np.asarray(cam["world_matrix"], dtype=np.float64)
        if M.shape != (4, 4):
            raise CameraIOError("world_matrix: 必须是 4x4，得到 %s" % (M.shape,))
        if not np.isfinite(M).all():
            raise CameraIOError("world_matrix: 含非有限值")
        R_bl = M[:3, :3]
        eye_bl = M[:3, 3]
    else:
        loc = cam.get("location")
        if loc is None:
            raise CameraIOError("import_blender: 需要 world_matrix 或 location")
        eye_bl = np.asarray(loc, dtype=np.float64).reshape(3)
        if not np.isfinite(eye_bl).all():
            raise CameraIOError("location: 含非有限值")
        if cam.get("rotation_euler_deg") is not None:
            e = cam["rotation_euler_deg"]
            R_bl = _euler_xyz_deg_to_mat(float(e[0]), float(e[1]), float(e[2]))
        elif cam.get("rotation_quat") is not None:
            q = np.asarray(cam["rotation_quat"], dtype=np.float64).reshape(4)
            R_bl = _quat_to_mat(q)
        else:
            raise CameraIOError(
                "import_blender: 位姿需 world_matrix 或 location+rotation_*；"
                "缺失时不得默认单位旋转（会把相机当朝 −Z 且无视输入）")

    # ---- Blender 相机基 → 本仓世界 ----
    right_bl = R_bl[:, 0]
    up_bl = R_bl[:, 1]
    back_bl = R_bl[:, 2]
    forward_bl = -back_bl                        # Blender 相机朝 −Z_local

    Cw = BLENDER_TO_LINGSHU if up_axis_is_z else np.eye(3)
    forward = Cw @ forward_bl
    up = Cw @ up_bl
    right = Cw @ right_bl
    f = np.linalg.norm(forward)
    if f < 1e-12:
        raise CameraIOError("import_blender: 前向退化为零向量")
    forward = forward / f
    # 正交基重建（输入矩阵可能带微小非正交，显式重正交化后再判退化）
    # 右手系 (right, up, forward) 满足 right × up = forward ⇒
    #   right = up × forward，up = forward × right
    # （曾写反成 cross(forward,up)/cross(right,forward)：得到左手基，det=−1，
    #   同一相机两种表示投影差 1229 px。）
    right = np.cross(up, forward)
    rn = np.linalg.norm(right)
    if rn < 1e-9:
        raise CameraIOError("import_blender: up 与前向共线（相机姿态退化）")
    right = right / rn
    up = np.cross(forward, right)

    eye = Cw @ eye_bl
    # 本仓相机系：x=右、y=**上**、z=前（右手系）⇒ 世界→相机 R 的三行
    R_cam = np.vstack([right, up, forward])

    fpx = focal_px_from_lens(lens, sensor, res_x)
    doc = {
        "schema": C.SCHEMA_CAM,
        "intrinsics": {"fx": fpx, "fy": fpx,
                       "cx": res_x / 2.0, "cy": res_y / 2.0,
                       "image_size": [float(res_x), float(res_y)]},
        "basis": [[float(v) for v in row] for row in R_cam],
        # basis 只给旋转；位置仍必须显式给出（契约 w1：eye 必填）
        "extrinsics": {"eye": [float(v) for v in eye]},
        "pose_source": cam.get("pose_source", "blender"),
    }
    if cam.get("residual_px") is not None:
        doc["residual_px"] = float(cam["residual_px"])
    return C.validate_camera(doc)


def _quat_to_mat(q: Sequence[float]) -> np.ndarray:
    """四元数 (w,x,y,z) → 3x3。"""
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        raise CameraIOError("rotation_quat: 四元数模长为 0")
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


# --------------------------------------------------------------------------
# camera/1 → blender（导出，便于 roundtrip 与外部工具对接）
# --------------------------------------------------------------------------


def export_blender(camera: Dict[str, Any]) -> Dict[str, Any]:
    """P2 `camera/1` → Blender 风格描述（`world_matrix` 形式）。"""
    cam = C.validate_camera(camera)
    intr = cam["intrinsics"]
    res_x = float(intr.get("image_size", [800, 600])[0])
    res_y = float(intr.get("image_size", [800, 600])[1])
    if cam.get("basis") is not None:
        R_cam = np.asarray(cam["basis"], dtype=np.float64)
    else:
        from .reconstruct.geometry import PinholeCamera
        R_cam = PinholeCamera.from_p2(cam).R
    # 世界→相机 R 的三行 = (right, up, forward) ⇒ 反解
    right = R_cam[0]
    up = R_cam[1]
    forward = R_cam[2]
    # 本仓世界 → blender 世界
    Cw_inv = BLENDER_TO_LINGSHU.T
    right_bl = Cw_inv @ right
    up_bl = Cw_inv @ up
    forward_bl = Cw_inv @ forward
    R_bl = np.column_stack([right_bl, up_bl, -forward_bl])
    eye_bl = Cw_inv @ np.asarray(cam["extrinsics"]["eye"], dtype=np.float64) \
        if cam.get("extrinsics") else np.zeros(3)
    M = np.eye(4)
    M[:3, :3] = R_bl
    M[:3, 3] = eye_bl
    # 像素焦距 → Blender 的 (lens_mm, sensor_width_mm)。
    # 取 sensor_width_mm = res_x（即"1 像素 = 1 mm 传感器"），则 lens_mm 数值上等于 fx。
    # 这是**等价换算**：只要 lens/sensor 的比值不变，成像就相同；
    # roundtrip 验证见 test_camera_io.py（投影逐像素一致）。
    fpx = float(intr["fx"])
    return {"world_matrix": [[float(v) for v in row] for row in M],
            "lens_mm": fpx, "sensor_width_mm": res_x,
            "focal_px": fpx, "resolution": [int(res_x), int(res_y)]}


# --------------------------------------------------------------------------
# 批量导入 + 残差校验
# --------------------------------------------------------------------------


def import_cameras(path: str, *, up_axis_is_z: bool = True) -> Dict[str, Any]:
    """从 JSON 导入多台相机。文件形如：
    `{"cameras": [{"view_id": "cam0", "lens_mm": 50, "sensor_width_mm": 36,
                     "resolution": [800,600], "location": [...], ...}]}`
    """
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    items = raw["cameras"] if isinstance(raw, dict) else raw
    cams, errors = {}, []
    for i, item in enumerate(items):
        vid = item.get("view_id") or ("cam%d" % i)
        try:
            cams[vid] = import_blender(item, up_axis_is_z=up_axis_is_z)
        except (CameraIOError, C.ContractError) as exc:
            errors.append({"view_id": vid, "reason": str(exc)})
    return {"cameras": cams, "errors": errors,
            "summary": {"accepted": len(cams), "rejected": len(errors)}}


def reprojection_check(camera: Dict[str, Any],
                       world_points: Sequence[Sequence[float]],
                       image_points: Sequence[Sequence[float]]) -> Dict[str, Any]:
    """用给定相机重投影已知点，返回残差（`residual_px` 的实测值）。

    这是"相机到底准不准"的**唯一客观判据**——不看它是不是叫 calibrated。
    """
    from .scenes import project
    cam = C.validate_camera(camera)
    w = float(cam["intrinsics"].get("image_size", [800, 600])[0])
    h = float(cam["intrinsics"].get("image_size", [800, 600])[1])
    res = []
    for P, uv in zip(world_points, image_points):
        r = project(cam, tuple(float(v) for v in P), w, h)
        if r is None:
            continue
        res.append(math.hypot(r[0] - float(uv[0]), r[1] - float(uv[1])))
    if not res:
        return {"residual_px": None, "n": 0,
                "reason": "没有点落在相机前方（位姿或内参不自洽）"}
    rms = math.sqrt(sum(x * x for x in res) / len(res))
    return {"residual_px": round(rms, 6), "max_px": round(max(res), 6),
            "n": len(res)}
