# -*- coding: utf-8 -*-
"""camera_spec · 由**真实相机规格**推内参（E2：输入是真实世界物理数据）。

为什么需要：本包此前所有相机都来自 `scenes.camera_doc`（合成，E1）。
真实相机只给三样东西：镜头焦距(mm)、传感器尺寸(mm)、分辨率。
把它们换成 P2 `camera/1` 是"真实→虚拟"的第一个接口，必须可独立验证。

三重冗余校验（这是本模块存在的理由）：
  同一个相机有三条互不相干的表达：
    ① 物理：焦距 f(mm) + 传感器宽 w(mm)
    ② 等效：35mm 等效焦距 f35（厂商常公布）
    ③ 视场：水平 FOV（厂商也常公布）
  三者满足恒等关系：
      crop = 43.2666 / sqrt(w² + h²)        （43.2666 = 35mm 画幅对角线）
      f35  = f × crop
      FOV  = 2·atan(w / (2f))
      fx   = f / w × res_x
  任给其中两个就能解第三个。**若三个都来自真实规格且互相吻合，
  这个换算就被真实世界数据验证过了**（而不是自己跟自己对）。

诚实边界：
  · 只覆盖**针孔 + 径向畸变**能描述的画幅；鱼眼/超广角未覆盖
  · 传感器尺寸取"有效成像区域"规格值；厂商有时给 1/1.28" 这类**光学格式名**，
    实际尺寸需查表（本表用行业标准的有效区域尺寸，非格式名换算）
  · 手机多摄模组的"等效焦距"常按 4:3 算，16:9 裁切后 FOV 会变——本模块不处理裁切
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Dict, Optional, Tuple

from . import contracts as C

#: 35mm 全画幅对角线（mm）—— 定义值，不是实测值
FULLFRAME_DIAG_MM = math.hypot(36.0, 24.0)      # 43.2666...


class SpecError(ValueError):
    """相机规格不自洽（缺字段 / 数值非法 / 冗余校验不通过）。"""


def _finite_real(value: Any, name: str) -> float:
    """校验有限实数且拒绝 bool / 非数值。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecError("%s: 必须是有限数值，收到 %r" % (name, value))
    try:
        f = float(value)
    except OverflowError as exc:
        raise SpecError("%s: 数值溢出，收到 %r" % (name, value)) from exc
    if not math.isfinite(f):
        raise SpecError("%s: 必须是有限数值，收到 %r" % (name, value))
    return f


def _pos_finite(value: Any, name: str) -> float:
    """校验有限正实数且拒绝 bool / 非数值 / <= 0。"""
    f = _finite_real(value, name)
    if f <= 0.0:
        raise SpecError("%s: 必须为正，收到 %r" % (name, value))
    return f


def _pos_int(value: Any, name: str) -> int:
    """校验正整数且拒绝 bool / 非 int / <= 0。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise SpecError("%s: 必须是正整数，收到 %r" % (name, value))
    if value <= 0:
        raise SpecError("%s: 必须为正，收到 %r" % (name, value))
    return value


def _fov_finite(value: Any, name: str) -> float:
    """校验有限水平视场角在 (0, 180) 度。"""
    f = _finite_real(value, name)
    if not (0.0 < f < 180.0):
        raise SpecError("%s: FOV 必须在 (0,180) 度，得到 %r" % (name, value))
    return f


def _check_resolution(resolution: Any, name: str) -> Tuple[int, int]:
    """校验分辨率为长度 2 的正整数序列。"""
    if isinstance(resolution, (str, bytes)) or not isinstance(resolution, Sequence) or len(resolution) != 2:
        raise SpecError("%s: 必须是长度为 2 的序列，收到 %r" % (name, resolution))
    return _pos_int(resolution[0], "%s[0]" % name), _pos_int(resolution[1], "%s[1]" % name)


#: 真实传感器有效成像区尺寸（mm）。来源：行业标准画幅规格（非格式名换算）。
#: 键 → (宽, 高, 说明)
SENSORS: Dict[str, Tuple[float, float, str]] = {
    "fullframe":        (36.00, 24.00, "35mm 全画幅"),
    "aps-c_canon":      (22.30, 14.90, "佳能 APS-C"),
    "aps-c_sony":       (23.50, 15.60, "索尼/尼康/宾得 APS-C"),
    "aps-c_fuji":       (23.50, 15.60, "富士 APS-C"),
    "mft":              (17.30, 13.00, "M4/3"),
    "one_inch":         (13.20,  8.80, "1 英寸"),
    "1_1.7":            ( 7.60,  5.70, "1/1.7 英寸"),
    "1_2.3":            ( 6.17,  4.55, "1/2.3 英寸"),
}


def sensor_dims(name: str) -> Tuple[float, float]:
    key = name.strip().lower()
    if key not in SENSORS:
        raise SpecError("sensor_dims: 未知画幅 %r；已知: %s"
                        % (name, ", ".join(sorted(SENSORS))))
    w, h, _ = SENSORS[key]
    return w, h


def crop_factor(sensor_width_mm: float, sensor_height_mm: float) -> float:
    """裁剪系数 = 全画幅对角线 / 传感器对角线。全画幅恰好 1.0（可作为自检）。"""
    w = _pos_finite(sensor_width_mm, "crop_factor.sensor_width_mm")
    h = _pos_finite(sensor_height_mm, "crop_factor.sensor_height_mm")
    diag = math.hypot(w, h)
    return FULLFRAME_DIAG_MM / diag


def focal35(lens_mm: float, sensor_width_mm: float,
            sensor_height_mm: float) -> float:
    """35mm 等效焦距。"""
    lens = _pos_finite(lens_mm, "focal35.lens_mm")
    return lens * crop_factor(sensor_width_mm, sensor_height_mm)


def hfov_deg(lens_mm: float, sensor_width_mm: float) -> float:
    """水平视场角（度）。"""
    lens = _pos_finite(lens_mm, "hfov_deg.lens_mm")
    w = _pos_finite(sensor_width_mm, "hfov_deg.sensor_width_mm")
    return 2.0 * math.degrees(math.atan(w / (2.0 * lens)))


def lens_from_focal35(f35: float, sensor_width_mm: float,
                      sensor_height_mm: float) -> float:
    """35mm 等效焦距 → 实际焦距(mm)（反解，用于与厂商数据对照）。"""
    f35_val = _pos_finite(f35, "lens_from_focal35.f35")
    return f35_val / crop_factor(sensor_width_mm, sensor_height_mm)


def lens_from_hfov(hfov: float, sensor_width_mm: float) -> float:
    """水平视场角 → 焦距(mm)（反解）。"""
    fov = _fov_finite(hfov, "lens_from_hfov.hfov")
    w = _pos_finite(sensor_width_mm, "lens_from_hfov.sensor_width_mm")
    return w / (2.0 * math.tan(math.radians(fov) / 2.0))


def from_camera_spec(*, sensor: str, lens_mm: float,
                     resolution: Tuple[int, int],
                     eye: Tuple[float, float, float] = (0.0, 0.0, 0.0),
                     yaw_deg: float = 0.0, pitch_deg: float = 0.0,
                     roll_deg: float = 0.0,
                     name: str = "spec") -> Dict[str, Any]:
    """真实相机规格 → P2 `camera/1`。

    像素焦距 fx = fy = lens_mm / sensor_width_mm × res_x（与 `camera_io.focal_px_from_lens` 同式）。
    主点取画幅中心（规格数据里没有主点，这是**显式假设**，不是观测）。
    """
    w_mm, h_mm = sensor_dims(sensor)
    lens_val = _pos_finite(lens_mm, "from_camera_spec.lens_mm")
    res_x, res_y = _check_resolution(resolution, "from_camera_spec.resolution")
    fpx = lens_val / w_mm * res_x
    doc = {
        "schema": C.SCHEMA_CAM,
        "intrinsics": {"fx": fpx, "fy": fpx,
                       "cx": res_x / 2.0, "cy": res_y / 2.0,
                       "image_size": [float(res_x), float(res_y)]},
        "extrinsics": {"eye": list(eye), "yaw_deg": yaw_deg,
                       "pitch_deg": pitch_deg, "roll_deg": roll_deg},
        "basis": None,
        # 规格换算不是标定，也不是估计：用 given 表示"外部给定"
        "pose_source": "given",
    }
    cam = C.validate_camera(doc)
    cam["attrs"] = {
        "spec_name": name, "sensor": sensor,
        "sensor_mm": [w_mm, h_mm], "lens_mm": lens_val,
        "focal35_mm": round(focal35(lens_val, w_mm, h_mm), 4),
        "crop_factor": round(crop_factor(w_mm, h_mm), 4),
        "hfov_deg": round(hfov_deg(lens_val, w_mm), 4),
        "focal_px": round(fpx, 4),
        "principal_point_source": "center_assumption",
    }
    return cam


def cross_check(*, sensor: str, lens_mm: float, resolution: Tuple[int, int],
                claim_focal35_mm: Optional[float] = None,
                claim_hfov_deg: Optional[float] = None,
                tol_frac: float = 0.02) -> Dict[str, Any]:
    """用厂商公布的 f35 / FOV 验证换算链是否自洽。

    这是本模块的**核心验证入口**：三个量（f、f35、FOV）来自真实规格，
    互相能解出对方 ⇒ 换算被真实世界数据验证过。

    `tol_frac` 默认 2%：厂商数据常做四舍五入（如"24mm 等效"实际 23.5），
    2% 是这类标称值本身的精度量级，不是放水。
    """
    w_mm, h_mm = sensor_dims(sensor)
    lens_val = _pos_finite(lens_mm, "cross_check.lens_mm")
    res_x, res_y = _check_resolution(resolution, "cross_check.resolution")
    tol_val = _finite_real(tol_frac, "cross_check.tol_frac")
    if tol_val < 0.0:
        raise SpecError("cross_check.tol_frac: 不能为负，收到 %r" % (tol_frac,))
    if claim_focal35_mm is None and claim_hfov_deg is None:
        raise SpecError("cross_check: 至少给 claim_focal35_mm 或 claim_hfov_deg 之一")
    if claim_focal35_mm is not None:
        claim_focal35_mm = _pos_finite(claim_focal35_mm, "cross_check.claim_focal35_mm")
    if claim_hfov_deg is not None:
        claim_hfov_deg = _fov_finite(claim_hfov_deg, "cross_check.claim_hfov_deg")
    derived_f35 = focal35(lens_val, w_mm, h_mm)
    derived_fov = hfov_deg(lens_val, w_mm)
    out: Dict[str, Any] = {
        "sensor": sensor, "sensor_mm": [w_mm, h_mm], "lens_mm": lens_val,
        "derived_focal35_mm": round(derived_f35, 4),
        "derived_hfov_deg": round(derived_fov, 4),
        "crop_factor": round(crop_factor(w_mm, h_mm), 4),
        "checks": [],
    }
    ok = True
    if claim_focal35_mm is not None:
        rel = abs(derived_f35 - claim_focal35_mm) / claim_focal35_mm
        pass1 = rel <= tol_val
        ok = ok and pass1
        out["checks"].append({"what": "focal35", "claimed": claim_focal35_mm,
                              "derived": round(derived_f35, 4),
                              "rel_err": round(rel, 6), "pass": pass1})
        # 反解：由厂商 f35 反推焦距，再算像素焦距，与正向链对照
        back = lens_from_focal35(claim_focal35_mm, w_mm, h_mm)
        out["checks"][-1]["back_solved_lens_mm"] = round(back, 6)
        out["checks"][-1]["back_solve_rel_err"] = round(abs(back - lens_val) / lens_val, 6)
    if claim_hfov_deg is not None:
        rel = abs(derived_fov - claim_hfov_deg) / claim_hfov_deg
        pass2 = rel <= tol_val
        ok = ok and pass2
        out["checks"].append({"what": "hfov", "claimed": claim_hfov_deg,
                              "derived": round(derived_fov, 4),
                              "rel_err": round(rel, 6), "pass": pass2})
        back = lens_from_hfov(claim_hfov_deg, w_mm)
        out["checks"][-1]["back_solved_lens_mm"] = round(back, 6)
        out["checks"][-1]["back_solve_rel_err"] = round(abs(back - lens_val) / lens_val, 6)
    out["pass"] = ok
    cam = from_camera_spec(sensor=sensor, lens_mm=lens_val, resolution=(res_x, res_y))
    out["camera"] = cam
    return out


def self_check_fullframe() -> Dict[str, Any]:
    """全画幅自检：crop 必须恰好 1.0，50mm 的 f35 必须恰好 50。

    这不是"相信实现"，而是用**画幅定义**检验公式：裁剪系数对全画幅恒等于 1。
    """
    w, h = sensor_dims("fullframe")
    cf = crop_factor(w, h)
    f35 = focal35(50.0, w, h)
    return {"crop_factor": round(cf, 12), "focal35_of_50mm": round(f35, 12),
            "pass": abs(cf - 1.0) < 1e-12 and abs(f35 - 50.0) < 1e-12}