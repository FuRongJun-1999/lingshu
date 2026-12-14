"""Zero-Blender multi-view geometry/depth truth renderer.

Pure stdlib + NumPy implementation that loads a triangle mesh (OBJ), renders
exact pinhole views matching ``evaluate_truth_assets.camera_rays()`` pixel
centers ``(xs + 0.5, ys + 0.5)`` and camera-forward ``depth_z`` in meters, and
writes ``lingshu.independent-reconstruction-truth/1`` truth suites.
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


# Kept local to both standalone tools so loading either by filename works.
_BINS = 8
_PACKET = 4096
_PAIR_LIMIT = 65536
_EPS = np.finfo(np.float64).eps
_BARY_TOL = -1e-9


def _dot(x, y):
    return np.einsum("...i,...i->...", x, y)


def _vectors(values, name):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1 and array.size in (0, 3):
        array = array.reshape(-1, 3)
    if array.ndim != 2 or array.shape[1] != 3 or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite (N, 3) vectors")
    return np.ascontiguousarray(array)


def _ranges(starts, sizes):
    """Flatten node ranges, also returning the owner of each triangle."""
    owner = np.repeat(np.arange(len(starts)), sizes)
    offsets = np.cumsum(sizes) - sizes
    return owner, np.arange(len(owner)) + (starts - offsets)[owner]


def _half_area(extent):
    x, y, z = np.moveaxis(extent, -1, 0)
    return x * y + y * z + z * x


def _partition(order, starts, sizes, centers, lo, hi):
    """Choose one eight-bin SAH split per pending node in this tree level."""
    owner, slots = _ranges(starts, sizes)
    ids = order[slots]
    offsets = np.cumsum(sizes) - sizes
    xyz = centers[ids]
    low = np.minimum.reduceat(xyz, offsets, axis=0)
    span = np.maximum.reduceat(xyz, offsets, axis=0) - low
    axis = span.argmax(axis=1)
    rows = np.arange(len(starts))
    width = span[rows, axis]
    coord = xyz[np.arange(len(ids)), axis[owner]]
    delta = coord - low[rows, axis][owner]
    bins = (delta / np.where(width > 0, width, 1.0)[owner] * _BINS).astype(np.intp)
    keys = _BINS * owner + np.clip(bins, 0, _BINS - 1)
    grouped = ids[np.argsort(keys, kind="stable")]

    # Reduce occupied bins only, then scan prefix and suffix boxes for all cuts.
    counts = np.bincount(keys, minlength=len(rows) * _BINS)
    used = counts > 0
    first = (counts.cumsum() - counts)[used]
    lower = np.full((len(counts), 3), np.inf)
    upper = np.full_like(lower, -np.inf)
    lower[used] = np.minimum.reduceat(lo[grouped], first, axis=0)
    upper[used] = np.maximum.reduceat(hi[grouped], first, axis=0)
    lower = lower.reshape(-1, _BINS, 3)
    upper = upper.reshape(-1, _BINS, 3)

    def prefix_area(low, high):
        extent = np.maximum.accumulate(high, axis=1) - np.minimum.accumulate(low, axis=1)
        return _half_area(np.maximum(extent[:, :-1], 0.0))

    left = prefix_area(lower, upper)
    right = prefix_area(lower[:, ::-1], upper[:, ::-1])[:, ::-1]
    n = counts.reshape(-1, _BINS).cumsum(axis=1)[:, :-1]
    cost = n * left + (sizes[:, None] - n) * right
    cost[(n == 0) | (n == sizes[:, None])] = np.inf
    cut = cost.argmin(axis=1)
    count = n[rows, cut]
    # Empty bins repeat the same cut. Only distinct optimal partitions tie.
    tied = ((cost == cost[rows, cut, None]) & (n != count[:, None])).any(axis=1)
    median = tied | (np.minimum(count, sizes - count) * 32 < sizes)
    if median.any():
        count[median] = sizes[median] // 2
        select = median[owner] & (width[owner] > 0)
        grouped[select] = ids[select][np.lexsort((coord[select], owner[select]))]
    order[slots] = grouped
    return starts + count


class MeshBVH:
    """Flat triangle hierarchy. Public face indices refer to the input order."""

    def __init__(self, vertices, triangles, *, leaf_size=12):
        verts, faces = _validate_mesh_arrays(vertices, triangles)
        if isinstance(leaf_size, bool) or not isinstance(leaf_size, (int, np.integer)) or leaf_size < 1:
            raise ValueError("leaf_size must be a positive integer")
        self.leaf_size = int(leaf_size)
        self.n_tris = n = len(faces)
        a, b, c = (verts[col] for col in faces.T)
        lo = np.minimum(np.minimum(a, b), c)
        hi = np.maximum(np.maximum(a, b), c)
        e1, e2 = b - a, c - a
        centers = (a - a[0]) + (e1 + e2) / 3.0
        order = np.arange(n)

        # Allocate consecutive sibling nodes. Each node owns a half-open range.
        start = np.empty(2 * n, dtype=np.intp)
        end = np.empty_like(start)
        left = np.full_like(start, -1)
        start[0], end[0] = 0, n
        used = 1
        level = np.array([0])
        parents = []
        while len(level):
            size = end[level] - start[level]
            nodes = level[size > self.leaf_size]
            if not len(nodes):
                break
            parents.append(nodes)
            mid = _partition(order, start[nodes], end[nodes] - start[nodes], centers, lo, hi)
            level = np.arange(used, used + 2 * len(nodes))
            used += len(level)
            lchild, rchild = level[::2], level[1::2]
            left[nodes] = lchild
            start[lchild], end[lchild] = start[nodes], mid
            start[rchild], end[rchild] = mid, end[nodes]

        self.tri_start, self.tri_end = start[:used].copy(), end[:used].copy()
        self.left = left[:used].copy()
        self.right = np.where(self.left < 0, -1, self.left + 1)
        self.faces_orig_idx = order
        self.tmin, self.tmax = lo[order], hi[order]
        self.v0, self.e1, self.e2 = a[order], e1[order], e2[order]
        self.cross = np.cross(self.e1, self.e2)
        self._valid_face = np.any(self.cross != 0, axis=1)
        self._e1_sq = _dot(self.e1, self.e1)
        lengths = np.linalg.norm(self.cross, axis=1)
        self.fn = self.cross / np.where(lengths > 0, lengths, 1.0)[:, None]

        leaves = np.flatnonzero(self.left < 0)
        leaves = leaves[np.argsort(self.tri_start[leaves])]
        first = self.tri_start[leaves]
        self.bmin = np.empty((used, 3))
        self.bmax = np.empty_like(self.bmin)
        self.bmin[leaves] = np.minimum.reduceat(self.tmin, first, axis=0)
        self.bmax[leaves] = np.maximum.reduceat(self.tmax, first, axis=0)
        for nodes in reversed(parents):
            lchild, rchild = self.left[nodes], self.right[nodes]
            self.bmin[nodes] = np.minimum(self.bmin[lchild], self.bmin[rchild])
            self.bmax[nodes] = np.maximum(self.bmax[lchild], self.bmax[rchild])
        # Two weights can be slightly negative in a valid boundary hit.
        self._box_pad = (-2 * _BARY_TOL) * (self.bmax - self.bmin)

    def _expand(self, rows, nodes):
        """Stream bounded (query, triangle) arrays even for oversized leaves."""
        starts = self.tri_start[nodes]
        sizes = self.tri_end[nodes] - starts
        total = int(sizes.sum())
        if total <= _PAIR_LIMIT:
            owner, tri = _ranges(starts, sizes)
            yield rows[owner], tri
            return
        ends = sizes.cumsum()
        for first in range(0, total, _PAIR_LIMIT):
            pos = np.arange(first, min(first + _PAIR_LIMIT, total))
            owner = np.searchsorted(ends, pos, side="right")
            yield rows[owner], self.tri_end[nodes[owner]] + pos - ends[owner]

    def _walk(self, rows, bound, best):
        """Descend the nearer child for each query, deferring the other one."""
        root = np.zeros_like(rows)
        stack = [(rows, root, bound(rows, root))]
        while stack:
            # Pack small deferred subtrees and recheck against tightened bounds.
            batch = [stack.pop()]
            size = len(batch[0][0])
            while stack and size < _PACKET:
                batch.append(stack.pop())
                size += len(batch[-1][0])
            rows, nodes, lower = (np.concatenate(x) for x in zip(*batch))
            if size > _PACKET:
                stack.append((rows[_PACKET:], nodes[_PACKET:], lower[_PACKET:]))
                rows, nodes, lower = rows[:_PACKET], nodes[:_PACKET], lower[:_PACKET]
            keep = np.isfinite(lower) & (lower <= best[rows])
            rows, nodes = rows[keep], nodes[keep]
            leaves = []
            while len(rows):
                left = self.left[nodes]
                leaf = left < 0
                if leaf.any():
                    leaves.append((rows[leaf], nodes[leaf]))
                    rows, left = rows[~leaf], left[~leaf]
                    if not len(rows):
                        break
                right = left + 1
                a, b = bound(np.tile(rows, 2), np.concatenate((left, right))).reshape(2, -1)
                near, far = np.minimum(a, b), np.maximum(a, b)
                take = np.isfinite(far) & (far <= best[rows])
                if take.any():
                    stack.append((rows[take], np.where(a <= b, right, left)[take], far[take]))
                take = np.isfinite(near) & (near <= best[rows])
                rows, nodes = rows[take], np.where(a <= b, left, right)[take]
            if leaves:
                yield from self._expand(*(np.concatenate(x) for x in zip(*leaves)))

    def _winners(self, rows, tri, values, best, faces):
        """Reduce repeated rows in place, breaking equal-distance ties by input ID."""
        improved = (values < best[rows]) | ((values == best[rows]) & (faces[rows] < 0))
        faces[rows[improved]] = self.n_tris
        np.minimum.at(best, rows, values)
        pick = np.flatnonzero(values == best[rows])
        original = self.faces_orig_idx[tri[pick]]
        np.minimum.at(faces, rows[pick], original)
        return pick[original == faces[rows[pick]]]

    def raycast_first(self, origins, dirs, t_min=1e-6):
        """Return nearest t > t_min and input face ID, or (+inf, -1) on a miss."""
        origins = _vectors(origins, "origins")
        dirs = _vectors(dirs, "dirs")
        t_min = float(t_min)
        if len(origins) != len(dirs) or not math.isfinite(t_min):
            raise ValueError("expected one direction per origin and a finite t_min")
        best = np.full(len(dirs), np.inf)
        faces = np.full(len(dirs), -1, dtype=np.int32)
        bary_tol = _BARY_TOL
        with np.errstate(divide="ignore", over="ignore"):
            inv = 1.0 / dirs

        # A pinhole view shares one origin. Reuse its slab offsets and the
        # direction-independent parts of Möller–Trumbore across the image.
        # Avoid a linear pass over a large mesh for a handful of rays.
        shared = len(origins) * self.leaf_size >= self.n_tris and np.all(origins == origins[0])
        lower, upper = self.bmin, self.bmax
        if shared:
            lower, upper = lower - origins[0] - self._box_pad, upper - origins[0] + self._box_pad
            offset = origins[0] - self.v0
            qvec = np.cross(offset, self.e1)
            t_num = _dot(self.e2, qvec)

        def entry(rows, nodes):
            reciprocal = inv.take(rows, axis=0)
            lo, hi = lower.take(nodes, axis=0), upper.take(nodes, axis=0)
            if not shared:
                o, margin = origins.take(rows, axis=0), self._box_pad.take(nodes, axis=0)
                lo, hi = lo - o - margin, hi - o + margin
            with np.errstate(invalid="ignore"):
                a, b = lo * reciprocal, hi * reciprocal
            # On a parallel slab boundary, 0 * inf makes BOTH ends NaN
            # after minimum/maximum. Ignore that axis in both reductions.
            x, y, z = np.minimum(a, b).T
            near = np.fmax(np.fmax(x, y), np.fmax(z, t_min))
            x, y, z = np.maximum(a, b).T
            far = np.fmin(np.fmin(x, y), np.fmin(z, np.inf))
            return np.where(near <= far, near, np.inf)

        def intersect(rows, tri=None):
            # Paired BVH candidates, or broadcast a packet against every face
            # when the mesh is tiny. Use the same two-sided test for both.
            def select(values):
                return values if tri is None else values.take(tri, axis=0)

            d = dirs[rows]
            e1, e2 = select(self.e1), select(self.e2)
            h = np.cross(d, e2)
            det = _dot(e1, h)
            valid = np.abs(det) > 8 * _EPS * np.sqrt(select(self._e1_sq) * _dot(h, h))
            valid &= select(self._valid_face)
            inv_det = np.divide(1.0, det, out=np.zeros_like(det), where=valid)
            if shared:
                s, q, numerator = select(offset), select(qvec), select(t_num)
            else:
                s = origins[rows] - select(self.v0)
                q = np.cross(s, e1)
                numerator = _dot(e2, q)
            u = _dot(s, h) * inv_det
            v = _dot(d, q) * inv_det
            t = numerator * inv_det
            valid &= (u >= bary_tol) & (v >= bary_tol) & (u + v <= 1.0 - bary_tol)
            return t, valid & (t > t_min)

        for first in range(0, len(dirs), _PACKET):
            end = min(first + _PACKET, len(dirs))
            if self.n_tris <= 32:
                t, hits = intersect((slice(first, end), None))
                rows, tri = np.nonzero(hits)
                self._winners(rows + first, tri, t[rows, tri], best, faces)
                continue
            for rows, tri in self._walk(np.arange(first, end), entry, best):
                t, valid = intersect(rows, tri)
                valid &= t <= best[rows]
                if valid.any():
                    self._winners(rows[valid], tri[valid], t[valid], best, faces)
        return best, faces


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
    """Return (rgba, depth_z, mask) with float64 hits before float32 file storage."""
    tree = MeshBVH(vertices, triangles)
    return _render_view(tree, camera, light_dir, base_rgb)


def _render_view(tree, camera, light_dir=None, base_rgb=(180, 190, 200)):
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
    # Match camera_rays(), including its float32 world-ray representation.
    # Directions have unit camera-forward component and must stay unnormalized.
    ys, xs = np.mgrid[:height, :width]
    pixels = np.column_stack((xs.ravel() + 0.5, ys.ravel() + 0.5, np.ones(height * width)))
    directions = (pixels @ np.linalg.inv(k).T @ r).astype(np.float32)
    center = -r.T @ t
    origins = np.broadcast_to(center.astype(np.float32), directions.shape)
    hits, faces = tree.raycast_first(origins, directions, t_min=1e-6)

    # Orient the shading normal toward the eye, as in the camera-space view.
    flip = _dot(tree.fn, tree.v0 - center) > 0
    intensity = (tree.fn @ (light_world / light_norm)) * np.where(flip, -1.0, 1.0)
    shade = np.empty(tree.n_tris)
    shade[tree.faces_orig_idx] = 0.35 + 0.65 * np.clip(intensity, 0.0, 1.0)
    tri_id_buf = faces.reshape(height, width)
    fg = tri_id_buf >= 0
    mask = fg.astype(np.uint8)
    depth_z = np.where(fg, hits.reshape(height, width), np.nan)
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
    tree = MeshBVH(verts, tris)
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
        rgba, depth_z, mask = _render_view(tree, record)
        name = f"view-{index:03d}.png"
        depth_rel = f"truth/depth/view-{index:03d}.npz"
        write_rgba_png(images_dir / name, rgba)
        np.savez_compressed(out_path / depth_rel, depth_z=depth_z.astype(np.float32), mask=mask)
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
