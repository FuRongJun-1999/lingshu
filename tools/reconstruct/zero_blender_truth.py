"""Zero-Blender multi-view geometry/depth truth renderer.

Pure stdlib + NumPy implementation that loads a triangle mesh (OBJ), renders
exact pinhole views matching ``evaluate_truth_assets.camera_rays()`` pixel
centers ``(xs + 0.5, ys + 0.5)`` and camera-forward ``depth_z`` in meters, and
writes ``lingshu.independent-reconstruction-truth/1`` truth suites without
requiring Blender, Open3D, Pillow, SciPy, trimesh, or Atta.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import zlib

import numpy as np

SCHEMA_VERSION = "lingshu.independent-reconstruction-truth/1"
TRUTH_SOURCE_DEFAULT = "zero-blender-pinhole-raycast/1"
SENSOR_WIDTH_MM = 36.0
_UNIT_SCALE = {"m": 1.0, "mm": 1e-3}


def _write_json(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def _validate_mesh_arrays(vertices, triangles) -> tuple[np.ndarray, np.ndarray]:
    verts = np.asarray(vertices, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 1:
        raise ValueError("vertices must be a non-empty (N, 3) array")
    if not np.isfinite(verts).all():
        raise ValueError("vertices must be finite")

    tris_raw = np.asarray(triangles)
    if not np.issubdtype(tris_raw.dtype, np.integer):
        raise ValueError("triangles must have an integer dtype")
    tris = tris_raw.astype(np.int64, copy=False)
    if tris.ndim != 2 or tris.shape[1] != 3 or tris.shape[0] < 1:
        raise ValueError("triangles must be a non-empty (M, 3) array")
    if np.any(tris < 0) or np.any(tris >= len(verts)):
        raise ValueError("triangle vertex indices out of range")
    return verts, tris.astype(np.int32, copy=False)


def load_obj_mesh(path, *, units: str = "m") -> tuple[np.ndarray, np.ndarray]:
    """Load a Wavefront OBJ mesh with fail-closed validation and unit scaling."""
    if units not in _UNIT_SCALE:
        raise ValueError(f"unsupported units {units!r}; expected 'm' or 'mm'")
    scale = _UNIT_SCALE[units]

    obj_path = Path(path)
    text = obj_path.read_text(encoding="utf-8", errors="replace")

    vertices: list[tuple[float, float, float]] = []
    raw_faces: list[list[int]] = []

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        cmd = parts[0]
        if cmd == "v":
            if len(parts) < 4:
                raise ValueError(f"OBJ line {line_no}: vertex requires 3 coordinates")
            try:
                x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
            except ValueError as exc:
                raise ValueError(f"OBJ line {line_no}: invalid vertex coordinate") from exc
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                raise ValueError(f"OBJ line {line_no}: non-finite vertex coordinate")
            vertices.append((x * scale, y * scale, z * scale))
        elif cmd == "f":
            if len(parts) < 4:
                raise ValueError(f"OBJ line {line_no}: face requires at least 3 vertices")
            face_indices: list[int] = []
            for token in parts[1:]:
                v_str = token.split("/", 1)[0]
                if not v_str:
                    raise ValueError(f"OBJ line {line_no}: missing face vertex index")
                try:
                    idx = int(v_str)
                except ValueError as exc:
                    raise ValueError(f"OBJ line {line_no}: invalid face index {v_str!r}") from exc
                if idx <= 0:
                    raise ValueError(f"OBJ line {line_no}: face index must be > 0, got {idx}")
                face_indices.append(idx - 1)
            raw_faces.append(face_indices)

    n_verts = len(vertices)
    if n_verts == 0 or not raw_faces:
        raise ValueError(f"OBJ mesh {obj_path.name!r} is empty")

    triangles: list[tuple[int, int, int]] = []
    for face in raw_faces:
        for idx in face:
            if idx >= n_verts:
                raise ValueError(f"OBJ face index {idx + 1} exceeds vertex count {n_verts}")
        v0 = face[0]
        for k in range(1, len(face) - 1):
            triangles.append((v0, face[k], face[k + 1]))

    return _validate_mesh_arrays(vertices, triangles)


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)


def write_rgba_png(path, rgba) -> None:
    """Encode an (H, W, 4) uint8 array as a valid RGBA PNG using pure stdlib."""
    arr = np.asarray(rgba)
    if arr.ndim != 3 or arr.shape[2] != 4 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError("rgba must have shape (H, W, 4) with H >= 1 and W >= 1")
    if arr.dtype != np.uint8:
        raise ValueError(f"rgba must have uint8 dtype, got {arr.dtype}")

    height, width, _ = arr.shape
    contiguous = np.ascontiguousarray(arr)
    scanlines = np.empty((height, 1 + width * 4), dtype=np.uint8)
    scanlines[:, 0] = 0
    scanlines[:, 1:] = contiguous.reshape(height, width * 4)
    compressed = zlib.compress(scanlines.tobytes(), level=6)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 6, 0, 0, 0)
    payload = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_bytes(payload)
    tmp.replace(out_path)


def _clip_triangle_near_z(a: np.ndarray, b: np.ndarray, c: np.ndarray, z_near: float) -> np.ndarray | None:
    """Clip a 3D triangle in camera coordinates to the half-space z >= z_near."""
    poly = [a, b, c]
    clipped: list[np.ndarray] = []
    n = len(poly)
    for i in range(n):
        cur = poly[i]
        nxt = poly[(i + 1) % n]
        cur_in = cur[2] >= z_near
        nxt_in = nxt[2] >= z_near
        if cur_in:
            clipped.append(cur)
        if cur_in != nxt_in:
            alpha = (z_near - cur[2]) / (nxt[2] - cur[2])
            clipped.append(cur + alpha * (nxt - cur))
    if len(clipped) < 3:
        return None
    return np.asarray(clipped, dtype=np.float64)


def _validate_camera(camera: dict) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(camera, dict):
        raise ValueError("camera must be a mapping")
    width = camera.get("width")
    height = camera.get("height")
    if isinstance(width, bool) or isinstance(height, bool) or not isinstance(width, int) or not isinstance(height, int):
        raise ValueError("camera width and height must be integers")
    if width < 1 or height < 1:
        raise ValueError("camera width and height must be >= 1")

    k = np.asarray(camera["intrinsics"], dtype=np.float64)
    if k.shape != (3, 3) or not np.isfinite(k).all() or abs(float(np.linalg.det(k))) <= 1e-12:
        raise ValueError("camera intrinsics must be an invertible finite 3x3 matrix")

    pose = np.asarray(camera["cam_from_world"], dtype=np.float64)
    if pose.shape != (3, 4) or not np.isfinite(pose).all():
        raise ValueError("cam_from_world must be a finite 3x4 matrix")

    r = pose[:, :3]
    t = pose[:, 3]
    if abs(float(np.linalg.det(r)) - 1.0) > 1e-4 or not np.allclose(r.T @ r, np.eye(3), atol=1e-4):
        raise ValueError("cam_from_world rotation must be a proper SO(3) matrix with det == +1")
    return width, height, k, r, t


def render_mesh_view(
    vertices,
    triangles,
    camera: dict,
    *,
    light_dir=None,
    base_rgb=(180, 190, 200),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render an exact pixel-center pinhole view returning (rgba, depth_z, mask)."""
    verts, tris = _validate_mesh_arrays(vertices, triangles)
    width, height, k, r, t = _validate_camera(camera)

    rgb_base = np.asarray(base_rgb, dtype=np.float64)
    if rgb_base.shape != (3,) or not np.isfinite(rgb_base).all() or np.any(rgb_base < 0) or np.any(rgb_base > 255):
        raise ValueError("base_rgb must contain 3 finite values in [0, 255]")

    if light_dir is None:
        light_world = np.array([-0.35, -0.45, 0.82], dtype=np.float64)
    else:
        light_world = np.asarray(light_dir, dtype=np.float64)
        if light_world.shape != (3,) or not np.isfinite(light_world).all():
            raise ValueError("light_dir must be a finite 3-vector")
    light_norm = float(np.linalg.norm(light_world))
    if light_norm <= 1e-12:
        raise ValueError("light_dir must be non-zero")
    light_cam = r @ (light_world / light_norm)

    k_inv = np.linalg.inv(k)
    ys, xs = np.mgrid[:height, :width]
    pix = np.stack((xs + 0.5, ys + 0.5, np.ones((height, width), dtype=np.float64)), axis=-1)
    d_cam = pix @ k_inv.T

    v_cam = verts @ r.T + t
    tri_v = v_cam[tris]
    a = tri_v[:, 0, :]
    b = tri_v[:, 1, :]
    c = tri_v[:, 2, :]

    e1 = b - a
    e2 = c - a
    n_tri = np.cross(e1, e2)
    norm_n = np.linalg.norm(n_tri, axis=1)
    num_t = np.einsum("ij,ij->i", a, n_tri)
    c0 = np.cross(b, c)
    c1 = np.cross(c, a)
    c2 = np.cross(a, b)

    z_near = 1e-6
    tri_z = tri_v[:, :, 2]
    all_in_front = np.all(tri_z > z_near, axis=1)
    any_in_front = np.any(tri_z > z_near, axis=1)
    non_degenerate = norm_n > 1e-18
    candidate = any_in_front & non_degenerate

    m_tris = len(tris)
    x_min = np.full(m_tris, width, dtype=np.int64)
    x_max = np.full(m_tris, -1, dtype=np.int64)
    y_min = np.full(m_tris, height, dtype=np.int64)
    y_max = np.full(m_tris, -1, dtype=np.int64)

    fast_mask = candidate & all_in_front
    if np.any(fast_mask):
        proj = tri_v[fast_mask] @ k.T
        px = proj[:, :, 0] / proj[:, :, 2]
        py = proj[:, :, 1] / proj[:, :, 2]
        x_min[fast_mask] = np.maximum(0, np.floor(px.min(axis=1) - 0.5).astype(np.int64) - 1)
        x_max[fast_mask] = np.minimum(width - 1, np.ceil(px.max(axis=1) - 0.5).astype(np.int64) + 1)
        y_min[fast_mask] = np.maximum(0, np.floor(py.min(axis=1) - 0.5).astype(np.int64) - 1)
        y_max[fast_mask] = np.minimum(height - 1, np.ceil(py.max(axis=1) - 0.5).astype(np.int64) + 1)

    straddle_indices = np.flatnonzero(candidate & ~all_in_front)
    for idx in straddle_indices:
        poly = _clip_triangle_near_z(a[idx], b[idx], c[idx], z_near)
        if poly is None:
            continue
        proj = poly @ k.T
        px = proj[:, 0] / proj[:, 2]
        py = proj[:, 1] / proj[:, 2]
        x_min[idx] = max(0, int(math.floor(float(px.min()) - 0.5)) - 1)
        x_max[idx] = min(width - 1, int(math.ceil(float(px.max()) - 0.5)) + 1)
        y_min[idx] = max(0, int(math.floor(float(py.min()) - 0.5)) - 1)
        y_max[idx] = min(height - 1, int(math.ceil(float(py.max()) - 0.5)) + 1)

    active_indices = np.flatnonzero(candidate & (x_min <= x_max) & (y_min <= y_max))

    n_unit = np.zeros_like(n_tri)
    n_unit[non_degenerate] = n_tri[non_degenerate] / norm_n[non_degenerate, None]
    flip = np.einsum("ij,ij->i", n_unit, a) > 0
    n_face = np.where(flip[:, None], -n_unit, n_unit)
    shade = 0.35 + 0.65 * np.clip(n_face @ light_cam, 0.0, 1.0)

    depth_buf = np.full((height, width), np.inf, dtype=np.float64)
    tri_id_buf = np.full((height, width), -1, dtype=np.int32)
    bary_tol = -1e-9

    for idx in active_indices:
        y0, y1 = int(y_min[idx]), int(y_max[idx])
        x0, x1 = int(x_min[idx]), int(x_max[idx])
        rays = d_cam[y0:y1 + 1, x0:x1 + 1]
        w0 = rays @ c0[idx]
        w1 = rays @ c1[idx]
        w2 = rays @ c2[idx]
        denom = w0 + w1 + w2
        valid_d = np.abs(denom) > 1e-12 * norm_n[idx]
        inv_d = np.where(valid_d, 1.0 / np.where(valid_d, denom, 1.0), 0.0)
        u0 = w0 * inv_d
        u1 = w1 * inv_d
        u2 = w2 * inv_d
        t_hit = num_t[idx] * inv_d
        hit = valid_d & (u0 >= bary_tol) & (u1 >= bary_tol) & (u2 >= bary_tol) & (t_hit > z_near)
        if not np.any(hit):
            continue
        sub_depth = depth_buf[y0:y1 + 1, x0:x1 + 1]
        closer = hit & (t_hit < sub_depth)
        if np.any(closer):
            sub_depth[closer] = t_hit[closer]
            tri_id_buf[y0:y1 + 1, x0:x1 + 1][closer] = idx

    fg = tri_id_buf >= 0
    mask = fg.astype(np.uint8)
    depth_z = np.where(fg, depth_buf, np.nan).astype(np.float32)
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    if np.any(fg):
        fg_shades = shade[tri_id_buf[fg]][:, None]
        rgba[fg, :3] = np.clip(np.round(fg_shades * rgb_base[None, :]), 0, 255).astype(np.uint8)
        rgba[fg, 3] = 255
    return rgba, depth_z, mask


def _look_at_cam_from_world(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Construct right-handed (right, down, forward) 3x4 cam_from_world with det(R) == +1."""
    forward = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    dist = float(np.linalg.norm(forward))
    if dist <= 1e-12:
        raise ValueError("camera eye and target must be distinct")
    forward = forward / dist

    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(forward, world_up))) > 0.999:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    right = np.cross(forward, world_up)
    right = right / float(np.linalg.norm(right))
    down = np.cross(forward, right)
    down = down / float(np.linalg.norm(down))

    r = np.vstack((right, down, forward))
    if abs(float(np.linalg.det(r)) - 1.0) > 1e-6:
        raise RuntimeError("constructed camera rotation is not proper SO(3)")
    t = -r @ np.asarray(eye, dtype=np.float64)
    return np.column_stack((r, t))


def _pinhole_intrinsics(width: int, height: int, focal_mm: float) -> list[list[float]]:
    focal_px = float(focal_mm) / SENSOR_WIDTH_MM * float(width)
    return [
        [focal_px, 0.0, width / 2.0],
        [0.0, focal_px, height / 2.0],
        [0.0, 0.0, 1.0],
    ]


def plane_depth_calibration(width: int = 128, height: int = 96) -> dict:
    """Verify pinhole raycast depth semantics on a frontoparallel Z=0 plane at z=5m."""
    if isinstance(width, bool) or isinstance(height, bool) or not isinstance(width, int) or not isinstance(height, int):
        raise ValueError("width and height must be integers")
    if width < 8 or height < 8:
        raise ValueError("calibration width and height must be >= 8")

    plane_v = np.array(
        [[-10.0, -10.0, 0.0], [10.0, -10.0, 0.0], [10.0, 10.0, 0.0], [-10.0, 10.0, 0.0]],
        dtype=np.float64,
    )
    plane_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    camera = {
        "width": width,
        "height": height,
        "intrinsics": _pinhole_intrinsics(width, height, 36.0),
        "cam_from_world": _look_at_cam_from_world(
            np.array([0.0, 0.0, 5.0]), np.array([0.0, 0.0, 0.0])
        ).tolist(),
    }
    _, depth_z, mask = render_mesh_view(plane_v, plane_f, camera)
    valid = mask.astype(bool) & np.isfinite(depth_z) & (depth_z > 0)
    expected = np.ones((height, width), dtype=bool)
    union = int(np.count_nonzero(valid | expected))
    iou = float(np.count_nonzero(valid & expected) / union) if union else 0.0
    if not np.any(valid):
        raise RuntimeError("plane depth calibration rendered zero foreground pixels")
    abs_err = np.abs(depth_z[valid].astype(np.float64) - 5.0)
    median_err = float(np.median(abs_err))
    max_err = float(np.max(abs_err))
    if median_err > 1e-5 or iou < 1.0:
        raise RuntimeError(
            f"zero-blender plane depth calibration failed: iou={iou}, median_err={median_err}"
        )
    return {
        "truth_source": TRUTH_SOURCE_DEFAULT,
        "selected_depth_semantics": "camera_z",
        "expected_plane_z_m": 5.0,
        "median_abs_z_error_m": median_err,
        "max_abs_z_error_m": max_err,
        "iou": iou,
        "valid_pixels": int(valid.sum()),
        "total_pixels": int(width * height),
        "pixel_center_offset": 0.5,
        "depth_is_independent_of_reconstruction": True,
    }


def _save_mesh_assets(truth_dir: Path, vertices: np.ndarray, triangles: np.ndarray) -> dict[str, int]:
    truth_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(truth_dir / "mesh.npz", vertices=vertices, triangles=triangles)
    ply_lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(vertices)}",
        "property double x",
        "property double y",
        "property double z",
        f"element face {len(triangles)}",
        "property list uchar int vertex_indices",
        "end_header",
    ]
    for vertex in vertices:
        ply_lines.append(" ".join(f"{v:.12g}" for v in vertex))
    for tri in triangles:
        ply_lines.append("3 " + " ".join(str(int(idx)) for idx in tri))
    tmp_ply = truth_dir / "mesh.ply.tmp"
    tmp_ply.write_text("\n".join(ply_lines) + "\n", encoding="ascii")
    tmp_ply.replace(truth_dir / "mesh.ply")
    return {"vertices": int(len(vertices)), "triangles": int(len(triangles))}


def generate_truth_scene(
    vertices,
    triangles,
    out_dir,
    *,
    scene_id: str,
    views: int = 5,
    width: int = 256,
    height: int = 192,
    focal_mm: float = 36.0,
    radius: float | None = None,
    arc_radians: float = 0.45,
    camera_height: float | None = None,
    units: str = "m",
    truth_source: str = TRUTH_SOURCE_DEFAULT,
) -> dict:
    """Validate inputs fail-closed, render multi-view truth, and write scene assets."""
    if not isinstance(scene_id, str) or not scene_id.strip() or scene_id != scene_id.strip():
        raise ValueError("scene_id must be a non-empty string without leading/trailing whitespace")
    if "/" in scene_id or "\\" in scene_id or ".." in scene_id:
        raise ValueError("scene_id must not contain path separators or '..'")
    if units not in _UNIT_SCALE:
        raise ValueError(f"unsupported units {units!r}; expected 'm' or 'mm'")
    if isinstance(views, bool) or not isinstance(views, int) or views < 3:
        raise ValueError("views must be an integer >= 3")
    if isinstance(width, bool) or isinstance(height, bool) or not isinstance(width, int) or not isinstance(height, int):
        raise ValueError("width and height must be integers")
    if width < 8 or height < 8:
        raise ValueError("width and height must be >= 8")
    if not isinstance(focal_mm, (int, float)) or isinstance(focal_mm, bool) or not math.isfinite(focal_mm) or focal_mm <= 0:
        raise ValueError("focal_mm must be a finite positive number")
    if not isinstance(arc_radians, (int, float)) or isinstance(arc_radians, bool) or not math.isfinite(arc_radians) or arc_radians <= 0:
        raise ValueError("arc_radians must be a finite positive number")
    if radius is not None and (
        not isinstance(radius, (int, float)) or isinstance(radius, bool) or not math.isfinite(radius) or radius <= 0
    ):
        raise ValueError("radius must be a finite positive number when provided")
    if camera_height is not None and (
        not isinstance(camera_height, (int, float)) or isinstance(camera_height, bool) or not math.isfinite(camera_height)
    ):
        raise ValueError("camera_height must be finite when provided")

    verts, tris = _validate_mesh_arrays(vertices, triangles)
    verts = verts * _UNIT_SCALE[units]

    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    target = 0.5 * (vmin + vmax)
    bounding_radius = float(np.linalg.norm(0.5 * (vmax - vmin)))
    if radius is None:
        if bounding_radius <= 1e-12:
            raise ValueError("cannot infer orbital radius for zero-extent mesh")
        half_fov_tan = min(0.5, 0.5 * float(height) / float(width)) * (SENSOR_WIDTH_MM / float(focal_mm))
        orb_radius = max(3.0 * bounding_radius, 1.8 * bounding_radius / max(half_fov_tan, 1e-3), 0.1)
    else:
        orb_radius = float(radius)

    calibration = plane_depth_calibration(min(width, 128), min(height, 96))
    intrinsics = _pinhole_intrinsics(width, height, float(focal_mm))

    out_path = Path(out_dir)
    truth_dir = out_path / "truth"
    depth_dir = truth_dir / "depth"
    images_dir = out_path / "images"
    depth_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    geometry = _save_mesh_assets(truth_dir, verts, tris)
    cameras: list[dict] = []
    angles = np.linspace(-float(arc_radians), float(arc_radians), views)
    for index, angle in enumerate(angles):
        z_eye = (
            float(camera_height)
            if camera_height is not None
            else float(target[2] + 0.45 * orb_radius + 0.05 * orb_radius * math.cos(float(angle) * 3.0))
        )
        eye = np.array(
            [
                float(target[0] + math.sin(float(angle)) * orb_radius),
                float(target[1] - math.cos(float(angle)) * orb_radius),
                z_eye,
            ],
            dtype=np.float64,
        )
        cam_from_world = _look_at_cam_from_world(eye, target)
        record = {
            "width": width,
            "height": height,
            "intrinsics": intrinsics,
            "cam_from_world": cam_from_world.tolist(),
        }
        rgba, depth_z, mask = render_mesh_view(verts, tris, record)
        name = f"view-{index:03d}.png"
        depth_rel = f"truth/depth/view-{index:03d}.npz"
        write_rgba_png(images_dir / name, rgba)
        np.savez_compressed(out_path / depth_rel, depth_z=depth_z, mask=mask.astype(np.uint8))
        record.update(image=name, depth=depth_rel, foreground_pixels=int(mask.sum()))
        cameras.append(record)

    cameras_meta = {
        "schema": SCHEMA_VERSION,
        "truth_source": truth_source,
        "coordinate_units": "meters",
        "world_axes": "Blender x/y horizontal, z up; cameras x right y down z forward",
        "pixel_center_offset": 0.5,
        "depth_semantics": "camera-forward z in meters",
        "calibration": calibration,
        "cameras": cameras,
    }
    _write_json(truth_dir / "cameras.json", cameras_meta)

    scene_meta = {
        "id": scene_id,
        "truth_source": truth_source,
        "geometry": geometry,
        "views": views,
        "width": width,
        "height": height,
        "focal_mm": float(focal_mm),
        "camera_radius": orb_radius,
        "camera_arc_radians": float(arc_radians),
        "coordinate_units": "meters",
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    _write_json(out_path / "scene.json", scene_meta)
    return scene_meta


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True, help="input OBJ mesh path")
    parser.add_argument("--units", choices=("m", "mm"), default="m", help="input mesh coordinate units")
    parser.add_argument("--output", type=Path, required=True, help="output truth scene directory")
    parser.add_argument("--scene-id", type=str, default=None, help="scene identifier (defaults to mesh stem)")
    parser.add_argument("--views", type=int, default=5)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--focal-mm", type=float, default=36.0)
    parser.add_argument("--radius", type=float, default=None)
    parser.add_argument("--arc-radians", type=float, default=0.45)
    parser.add_argument("--camera-height", type=float, default=None)
    return parser


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    scene_id = args.scene_id if args.scene_id is not None else args.mesh.stem
    try:
        vertices, triangles = load_obj_mesh(args.mesh, units=args.units)
        summary = generate_truth_scene(
            vertices,
            triangles,
            args.output,
            scene_id=scene_id,
            views=args.views,
            width=args.width,
            height=args.height,
            focal_mm=args.focal_mm,
            radius=args.radius,
            arc_radians=args.arc_radians,
            camera_height=args.camera_height,
            units="m",
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"status": "ok", "scene": summary}, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
