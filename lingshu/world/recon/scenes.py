# -*- coding: utf-8 -*-
"""scenes · 合成真值场景生成器（W6-1）。

用途：给重建/评测提供**可复现的真值**（相机内外参 + 实体真值 + 轨迹 + 遮挡关系）。
纪律（架构 v2.1 §11 R1）：真值不得来自被测系统自身 ⇒ 本模块的 GT 由**解析几何**直接给出，
不由 `world3d.add_vprim`（先验反投影）反推。

⚠ 明确边界：本生成器用 `world3d` 渲染器出图，与 `World3D` 同源 ⇒
**不能**作为"真实感"证据，只能作为**几何真值**（位姿/点/深度/重投影）。
E1 用它；E2 需要真实图或 Blender 渲染。

零重依赖（带 1：纯标准库；渲染需 Pillow，已在 `.[world]` extras 内）。
"""
from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from . import contracts as C

SCENES_SCHEMA = "recon_scene/1"


# --------------------------------------------------------------------------
# 场景规格
# --------------------------------------------------------------------------


@dataclass
class EntitySpec:
    """真值实体（解析给出，非先验表）。"""
    name: str
    category: str
    center: Tuple[float, float, float]
    size: Tuple[float, float, float]
    color: Tuple[int, int, int] = (200, 170, 150)
    shape: str = "box"
    ground: bool = True
    #: 每 tick 位移（米/tick）。W7 时序用；静态场景保持 (0,0,0)
    velocity: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    def at(self, tick: int) -> "EntitySpec":
        """第 tick 帧的实体副本（位置按匀速外推）。"""
        vx, vy, vz = self.velocity
        return EntitySpec(self.name, self.category,
                           (self.center[0] + vx * tick,
                            self.center[1] + vy * tick,
                            self.center[2] + vz * tick),
                           self.size, self.color, self.shape, self.ground,
                           self.velocity)

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "category": self.category,
                "center": list(self.center), "size": list(self.size),
                "color": list(self.color), "shape": self.shape,
                "ground": self.ground, "velocity": list(self.velocity)}


@dataclass
class ViewSpec:
    """一个视角：eye/look_at + fov + 图像尺寸（真值相机）。"""
    view_id: str
    eye: Tuple[float, float, float]
    target: Tuple[float, float, float]
    fov_deg: float = 60.0
    width: int = 800
    height: int = 600

    def to_dict(self) -> Dict[str, Any]:
        return {"view_id": self.view_id, "eye": list(self.eye),
                "target": list(self.target), "fov_deg": self.fov_deg,
                "width": self.width, "height": self.height}


@dataclass
class SceneSpec:
    name: str
    entities: List[EntitySpec] = field(default_factory=list)
    views: List[ViewSpec] = field(default_factory=list)
    seed: int = 0
    tick_hz: float = 30.0

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCENES_SCHEMA, "name": self.name, "seed": self.seed,
                "tick_hz": self.tick_hz,
                "entities": [e.to_dict() for e in self.entities],
                "views": [v.to_dict() for v in self.views]}


# --------------------------------------------------------------------------
# 预设场景族（覆盖遮挡 / 尺度 / 基线 / 多物体）
# --------------------------------------------------------------------------


def make_scene(kind: str, seed: int = 42) -> SceneSpec:
    """按名字造一个场景。`kind` ∈ {basic, occlude, depth, wide, cluster}。

    · basic   ：3 个物体、3 视角、常规基线（几何基线用例）
    · occlude ：一前一后（遮挡真值显式）
    · depth   ：纵深大（3–18 m），检验深度误差与基线/深度比
    · wide    ：宽基线（左右 ±1.2 m），检验三角化
    · cluster ：同类多物体（检验关联不能混桶，对应 issue #211/#711）
    """
    rng = random.Random(seed)
    if kind == "basic":
        ents = [EntitySpec("box_a", "box", (-1.0, 0.5, 7.0), (1.0, 1.0, 1.0)),
                EntitySpec("box_b", "box", (1.2, 0.6, 9.0), (0.8, 1.2, 0.8)),
                EntitySpec("pillar", "pillar", (0.0, 1.1, 12.0), (0.6, 2.2, 0.6))]
        views = [ViewSpec("cam0", (-0.35, 0.0, 0.0), (0.0, 0.8, 9.0)),
                 ViewSpec("cam1", (0.35, 0.0, 0.0), (0.0, 0.8, 9.0)),
                 ViewSpec("cam2", (0.0, 0.30, 0.0), (0.0, 0.8, 9.0))]
    elif kind == "occlude":
        ents = [EntitySpec("front_small", "box", (0.0, 0.5, 6.0), (0.6, 1.0, 0.6),
                           (220, 80, 80)),
                EntitySpec("back_big", "box", (0.0, 0.9, 9.0), (1.6, 1.8, 1.6),
                           (80, 120, 220))]
        views = [ViewSpec("cam0", (-0.5, 0.0, 0.0), (0.0, 0.7, 7.5)),
                 ViewSpec("cam1", (0.5, 0.0, 0.0), (0.0, 0.7, 7.5))]
    elif kind == "depth":
        ents = [EntitySpec("near", "box", (-0.6, 0.4, 3.0), (0.5, 0.8, 0.5)),
                EntitySpec("mid", "box", (0.4, 0.6, 8.0), (0.7, 1.2, 0.7)),
                EntitySpec("far", "box", (0.0, 0.8, 18.0), (1.0, 1.6, 1.0))]
        views = [ViewSpec("cam0", (-0.25, 0.0, 0.0), (0.0, 0.7, 10.0)),
                 ViewSpec("cam1", (0.25, 0.0, 0.0), (0.0, 0.7, 10.0))]
    elif kind == "wide":
        ents = [EntitySpec("center_box", "box", (0.0, 0.5, 10.0), (0.8, 1.0, 0.8))]
        views = [ViewSpec("cam0", (-1.2, 0.0, 0.0), (0.0, 0.6, 10.0)),
                 ViewSpec("cam1", (1.2, 0.0, 0.0), (0.0, 0.6, 10.0))]
    elif kind == "cluster":
        ents = []
        for i in range(3):
            x = -1.2 + 1.2 * i + rng.uniform(-0.05, 0.05)
            ents.append(EntitySpec("twin_%d" % i, "box", (round(x, 3), 0.5, 8.0),
                                   (0.4, 1.0, 0.4), (150 + 30 * i, 150, 150)))
        views = [ViewSpec("cam0", (-0.4, 0.0, 0.0), (0.0, 0.6, 8.0)),
                 ViewSpec("cam1", (0.4, 0.0, 0.0), (0.0, 0.6, 8.0)),
                 ViewSpec("cam2", (0.0, 0.35, -0.6), (0.0, 0.6, 8.0))]
    else:
        raise ValueError("未知场景类型 %r（支持 basic/occlude/depth/wide/cluster）" % (kind,))
    return SceneSpec(name=kind, entities=ents, views=views, seed=seed)


def scene_family(n: int = 5, seed: int = 42) -> List[SceneSpec]:
    """一组场景（默认 5 类），供 bench 批量跑。"""
    kinds = ["basic", "occlude", "depth", "wide", "cluster"]
    return [make_scene(kinds[i % len(kinds)], seed=seed + i) for i in range(n)]


# --------------------------------------------------------------------------
# 真值计算（解析，不经被测系统）
# --------------------------------------------------------------------------


def _corners(center, size, rot=(0.0, 0.0, 0.0)) -> List[Tuple[float, float, float]]:
    x, y, z = center
    hw, hh, hd = size[0] / 2.0, size[1] / 2.0, size[2] / 2.0
    pts = [(x - hw, y - hh, z - hd), (x + hw, y - hh, z - hd),
           (x + hw, y + hh, z - hd), (x - hw, y + hh, z - hd),
           (x - hw, y - hh, z + hd), (x + hw, y - hh, z + hd),
           (x + hw, y + hh, z + hd), (x - hw, y + hh, z + hd)]
    if any(rot):
        raise NotImplementedError("旋转物体的 GT 投影暂未支持")
    return pts


def project(cam_doc: Dict[str, Any], p3: Tuple[float, float, float],
            width: float, height: float) -> Optional[Tuple[float, float, float]]:
    """P2 相机 + 世界点 → (u, v, depth_cam)。depth<=0 视为在相机后方，返回 None。

    ★ 相机系约定**全包统一为 y 向上**（x 右 / y 上 / z 前，右手系），与
    `world3d.Camera3D` 及其 `v = cy − fy·y/z` 完全一致。
    （曾出现 extrinsics 用 y-up、basis 用 y-down 两套并存：同一相机两种
      表示投影差 1268 px；也试过统一到 y-down，但那是反射（det=−1），
      会破坏多视图几何——约定必须只有一套，且必须是**旋转**。）

    独立实现（不调用被测系统）：只按 P2 契约字段计算，保证 GT 与被测实现解耦。
    """
    intr = cam_doc["intrinsics"]
    fx, fy, cx0, cy0 = intr["fx"], intr["fy"], intr["cx"], intr["cy"]
    ext = cam_doc.get("extrinsics") or {}
    eye = ext["eye"]
    d = [float(p3[i]) - float(eye[i]) for i in range(3)]

    if cam_doc.get("basis") is not None:
        b = cam_doc["basis"]
        xc = sum(b[0][i] * d[i] for i in range(3))
        yc = sum(b[1][i] * d[i] for i in range(3))
        zc = sum(b[2][i] * d[i] for i in range(3))
    else:
        yaw = math.radians(ext.get("yaw_deg", 0.0))
        pitch = math.radians(ext.get("pitch_deg", 0.0))
        roll = math.radians(ext.get("roll_deg", 0.0))
        # 与 PinholeCamera.from_p2 同式：先 yaw(绕Y) 再 pitch(绕X) 再 roll，最后翻 y
        cy_, sy_ = math.cos(yaw), math.sin(yaw)
        x1 = d[0] * cy_ + d[2] * sy_
        z1 = -d[0] * sy_ + d[2] * cy_
        cp, sp = math.cos(pitch), math.sin(pitch)
        y1 = d[1] * cp - z1 * sp
        z2 = d[1] * sp + z1 * cp
        xc, yc, zc = x1, y1, z2
        if roll:
            cr, sr = math.cos(roll), math.sin(roll)
            xc, yc = xc * cr - yc * sr, xc * sr + yc * cr
        # y 已向上，无需翻转

    if zc <= 1e-9:
        return None
    xn, yn = xc / zc, yc / zc
    # 畸变（若相机声明了 radial）：在**归一化平面**施加，再投影
    dist = intr.get("distortion")
    if dist and dist.get("model") == "radial" and len(dist.get("k") or []) == 2:
        k1, k2 = float(dist["k"][0]), float(dist["k"][1])
        r2 = xn * xn + yn * yn
        fac = 1.0 + k1 * r2 + k2 * r2 * r2
        xn, yn = xn * fac, yn * fac
    u = fx * xn + cx0
    v = cy0 - fy * yn            # y 向上 ⇒ v 取负
    return (u, v, zc)


def bbox_of(cam_doc: Dict[str, Any], ent: EntitySpec) -> Optional[List[float]]:
    """实体真值 bbox（投影 8 角点取包围）。"""
    w = cam_doc["intrinsics"].get("image_size", [800, 600])[0]
    h = cam_doc["intrinsics"].get("image_size", [800, 600])[1]
    us, vs = [], []
    for p in _corners(ent.center, ent.size):
        r = project(cam_doc, p, w, h)
        if r is None:
            return None
        us.append(r[0]); vs.append(r[1])
    return [min(us), min(vs), max(us), max(vs)]


def camera_doc(view: ViewSpec) -> Dict[str, Any]:
    """ViewSpec → camera/1（fov 贴在宽上，与 world3d.Camera3D.focal 同口径）。"""
    f = (view.width / 2.0) / math.tan(math.radians(view.fov_deg) / 2.0)
    dx = view.target[0] - view.eye[0]
    dy = view.target[1] - view.eye[1]
    dz = view.target[2] - view.eye[2]
    yaw = math.degrees(math.atan2(-dx, dz))
    pitch = math.degrees(math.atan2(dy, math.hypot(dx, dz)))
    doc = {
        "schema": C.SCHEMA_CAM,
        "intrinsics": {"fx": f, "fy": f, "cx": view.width / 2.0,
                       "cy": view.height / 2.0,
                       "image_size": [float(view.width), float(view.height)]},
        "extrinsics": {"eye": list(view.eye), "yaw_deg": yaw,
                       "pitch_deg": pitch, "roll_deg": 0.0},
        "pose_source": "blender",
        "residual_px": 0.0,
    }
    return C.validate_camera(doc)


def gt_occlusion(scene: SceneSpec) -> List[Dict[str, Any]]:
    """遮挡真值：同一视角下，近物体 bbox 覆盖远物体 bbox 中心 ⇒ 记一条 occludes。"""
    out = []
    for v in scene.views:
        cam = camera_doc(v)
        info = []
        for e in scene.entities:
            bb = bbox_of(cam, e)
            if bb is None:
                continue
            depth = project(cam, e.center, v.width, v.height)
            if depth is None:
                continue
            info.append((e, bb, depth[2]))
        for a, bba, da in info:
            for b, bbb, db in info:
                if a is b or da >= db:
                    continue
                cu, cv = (bbb[0] + bbb[2]) / 2.0, (bbb[1] + bbb[3]) / 2.0
                if bba[0] <= cu <= bba[2] and bba[1] <= cv <= bba[3]:
                    out.append({"view": v.view_id, "src": a.name,
                                "dst": b.name, "kind": "occludes"})
    return out


def build_scene(scene: SceneSpec) -> Dict[str, Any]:
    """产出完整真值包（相机 + 实体 + 每视角 bbox + 遮挡 + 清单）。"""
    views = []
    for v in scene.views:
        cam = camera_doc(v)
        dets = []
        for e in scene.entities:
            bb = bbox_of(cam, e)
            if bb is None:
                continue
            pr = project(cam, e.center, v.width, v.height)
            dets.append({"name": e.name, "category": e.category,
                         "bbox": [round(x, 3) for x in bb],
                         "center_px": [round(pr[0], 3), round(pr[1], 3)],
                         "depth_m": round(pr[2], 4)})
        views.append({"view_id": v.view_id, "camera": cam, "detections": dets,
                      "image_size": [v.width, v.height],
                      "eye": list(v.eye), "target": list(v.target),
                      "fov_deg": v.fov_deg})
    return {
        "schema": SCENES_SCHEMA, "name": scene.name, "seed": scene.seed,
        "tick_hz": scene.tick_hz,
        "entities": [e.to_dict() for e in scene.entities],
        "views": views,
        "occlusion": gt_occlusion(scene),
        "corpus": {"source": "analytic_gt", "renderer": "world3d",
                   "note": "GT 由解析几何给出；渲染与 world3d 同源，仅作几何真值"},
    }


def render_scene(scene: SceneSpec, out_dir: str, *, background=(20, 24, 40),
                 ground_color=(30, 34, 50)) -> List[str]:
    """用 world3d 渲染每个视角的 PNG（仅 Pillow；返回文件路径列表）。

    渲染是**可选步骤**：几何真值（build_scene）不依赖它。
    """
    from lingshu.world.world3d import Camera3D, Object3D, World3D
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for v in scene.views:
        cam = Camera3D.from_look_at(v.eye, v.target, up=(0.0, 1.0, 0.0),
                                    fov_deg=v.fov_deg)
        w3 = World3D(cam)
        for e in scene.entities:
            w3.objects.append(Object3D(category=e.category, center=e.center,
                                       size=e.size, color=e.color,
                                       shape=e.shape, confidence=0.9))
        img = w3.render(v.width, v.height, background=background,
                        ground_color=ground_color)
        p = os.path.join(out_dir, "%s.png" % v.view_id)
        img.save(p)
        paths.append(p)
    return paths


def render_scene_arrays(scene: SceneSpec, *, background=(20, 24, 40),
                        ground_color=(30, 34, 50),
                        flip_horizontal: bool = True) -> Dict[str, Any]:
    """渲染每个视角并返回 numpy 数组（`view_id -> HxWx3 uint8`）。

    与 `render_scene` 同一渲染路径，只是不落盘——供 W4 生产者直接消费。

    ★ **必须水平翻转**（`flip_horizontal=True`）：
      `world3d.Camera3D` 的投影是**镜像**的——实测
      `project(x=+2.0) → u=246.6`（左侧）、`project(x=-2.0) → u=553.4`（右侧），
      而本包 `scenes.project` 用标准针孔 `u = fx·x/z + cx`（x 增大 u 增大）。
      两者左右相反。

      不翻转的后果：VPrim 从镜像图提取，但 bbox/三角化都按标准约定算 ⇒
      水平坐标整体反号。三个物体恰好近似左右对称时会"看起来只差十几个像素"
      （实测 9.8–18.6 px），极易被误判成"光照渐变导致的区域碎片"，进而
      白白尝试色度归一化/梯度分割等无效方案（v0.4 记录里那三行就是这次误判）。
      真实后果是 W7 的位置误差 1.3–2.8 m。
    """
    import numpy as _np
    from lingshu.world.world3d import Camera3D, Object3D, World3D
    out = {}
    for v in scene.views:
        cam = Camera3D.from_look_at(v.eye, v.target, up=(0.0, 1.0, 0.0),
                                    fov_deg=v.fov_deg)
        w3 = World3D(cam)
        for e in scene.entities:
            w3.objects.append(Object3D(category=e.category, center=e.center,
                                       size=e.size, color=e.color,
                                       shape=e.shape, confidence=0.9))
        img = w3.render(v.width, v.height, background=background,
                        ground_color=ground_color)
        arr = _np.asarray(img, dtype=_np.uint8)
        if flip_horizontal:
            arr = arr[:, ::-1, :].copy()      # 与 scenes.project 的左右约定对齐
        out[v.view_id] = arr
    return out


def write_scene(scene: SceneSpec, out_dir: str, *, render: bool = False) -> str:
    """把真值包写到 `<out_dir>/scene.json`（可选渲染）。返回 json 路径。"""
    os.makedirs(out_dir, exist_ok=True)
    doc = build_scene(scene)
    p = os.path.join(out_dir, "scene.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1, sort_keys=True)
    if render:
        render_scene(scene, os.path.join(out_dir, "images"))
    return p


def load_scene(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------
# 时序场景（W7：4D 时空）
# --------------------------------------------------------------------------


def make_motion_scene(kind: str, n_ticks: int = 10, seed: int = 42) -> Dict[str, Any]:
    """造一个**多 tick 运动场景**：相机固定，实体按匀速移动。

    返回 {name, views, ticks:[{tick, entities:[EntitySpec], tick_hz}], seed}。

    设计意图（W7 要能评 ADE/FDE）：
      · 至少一个实体做横向平移（最容易看出轨迹对错）
      · 至少一个实体做纵深移动（检验深度方向的轨迹）
      · 一个静态实体作为对照（不应产生虚假运动）
    """
    if n_ticks < 2:
        raise ValueError("make_motion_scene: n_ticks 必须 >= %d，得到 %d" % (2, n_ticks))
    if kind == "motion_basic":
        ents = [
            # 横向移动：每 tick 0.05 m
            EntitySpec("mover_x", "box", (-1.2, 0.5, 8.0), (0.6, 1.0, 0.6),
                       (220, 90, 90), "box", True, (0.05, 0.0, 0.0)),
            # 纵深移动：每 tick 0.08 m（远离相机）
            EntitySpec("mover_z", "box", (1.0, 0.6, 7.0), (0.7, 1.2, 0.7),
                       (90, 140, 220), "box", True, (0.0, 0.0, 0.08)),
            # 静态对照
            EntitySpec("static_ref", "pillar", (0.0, 1.1, 11.0), (0.5, 2.2, 0.5),
                       (200, 200, 120), "pillar", True, (0.0, 0.0, 0.0)),
        ]
        views = [ViewSpec("cam0", (-0.4, 0.0, 0.0), (0.0, 0.8, 9.0)),
                 ViewSpec("cam1", (0.4, 0.0, 0.0), (0.0, 0.8, 9.0))]
    elif kind == "motion_fast":
        ents = [
            EntitySpec("fast_x", "box", (-2.0, 0.5, 9.0), (0.6, 1.0, 0.6),
                       (220, 90, 90), "box", True, (0.18, 0.0, 0.0)),
            EntitySpec("slow_z", "box", (1.5, 0.6, 6.0), (0.7, 1.2, 0.7),
                       (90, 140, 220), "box", True, (0.0, 0.0, 0.03)),
        ]
        views = [ViewSpec("cam0", (-0.5, 0.0, 0.0), (0.0, 0.8, 9.0)),
                 ViewSpec("cam1", (0.5, 0.0, 0.0), (0.0, 0.8, 9.0))]
    else:
        raise ValueError("make_motion_scene: 未知类型 %r（支持 motion_basic/motion_fast）"
                         % (kind,))
    ticks = []
    for k in range(n_ticks):
        ticks.append({"tick": k,
                      "entities": [e.at(k) for e in ents]})
    return {"name": kind, "seed": seed, "tick_hz": 30.0,
            "views": views, "ticks": ticks,
            "entities_spec": [e.to_dict() for e in ents]}


def build_motion_scene(motion: Dict[str, Any]) -> Dict[str, Any]:
    """时序场景 → 每帧的完整真值包 + GT 轨迹。

    返回 {schema, name, seed, tick_hz, views:[{view_id,camera,...}],
          frames:[{tick, entities:[{name,center,...}], detections_by_view:{...}}],
          tracks:[{name, tick, center}]}
    """
    name = motion["name"]
    seed = motion["seed"]
    views_meta = []
    for v in motion["views"]:
        cam = camera_doc(v)
        views_meta.append({"view_id": v.view_id, "camera": cam,
                           "image_size": [v.width, v.height],
                           "eye": list(v.eye), "target": list(v.target),
                           "fov_deg": v.fov_deg})

    tracks: List[Dict[str, Any]] = []
    frames = []
    for tk in motion["ticks"]:
        k = int(tk["tick"])
        ents = tk["entities"]
        det_by_view = {}
        for v in motion["views"]:
            cam = next(x["camera"] for x in views_meta if x["view_id"] == v.view_id)
            dets = []
            for e in ents:
                bb = bbox_of(cam, e)
                if bb is None:
                    continue
                pr = project(cam, e.center, v.width, v.height)
                if pr is None:
                    continue
                dets.append({"name": e.name, "category": e.category,
                             "bbox": [round(x, 3) for x in bb],
                             "center_px": [round(pr[0], 3), round(pr[1], 3)],
                             "depth_m": round(pr[2], 4)})
                tracks.append({"name": e.name, "tick": k,
                                "center": [round(c, 6) for c in e.center]})
            det_by_view[v.view_id] = dets
        frames.append({"tick": k,
                       "entities": [{"name": e.name, "category": e.category,
                                     "center": list(e.center),
                                     "size": list(e.size)} for e in ents],
                       "detections_by_view": det_by_view})
    return {"schema": "recon_motion/1", "name": name, "seed": seed,
            "tick_hz": motion["tick_hz"], "views": views_meta,
            "frames": frames, "tracks": tracks,
            "corpus": {"source": "analytic_gt", "renderer": "world3d",
                       "note": "GT 由解析匀速外推给出；渲染与 world3d 同源"}}
