"""Zero-dependency 3D mesh geometry and topology evaluator.

Pure stdlib + NumPy implementation for loading ``.ply`` / ``.obj`` / ``.npz``
triangle meshes, checking topology (watertightness, boundary/non-manifold
edges, Euler characteristic), sampling surfaces uniformly by area, optionally
fitting proper Sim(3) alignment (Umeyama with ``det(R) == +1``), and reporting
bidirectional surface error metrics (Chamfer, Hausdorff, F-scores).
"""

from __future__ import annotations

import argparse
from fractions import Fraction
from functools import cached_property
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np

SCHEMA_VERSION = "lingshu.mesh-3d-eval/1"
_UNIT_SCALE = {"m": 1.0, "mm": 1e-3}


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


def _load_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    text = path.read_text(encoding="utf-8", errors="replace")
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
            vertices.append((x, y, z))
        elif cmd == "f":
            if len(parts) < 4:
                raise ValueError(f"OBJ line {line_no}: face requires at least 3 vertices")
            face: list[int] = []
            for tok in parts[1:]:
                v_str = tok.split("/", 1)[0]
                if not v_str:
                    raise ValueError(f"OBJ line {line_no}: missing face vertex index")
                try:
                    idx = int(v_str)
                except ValueError as exc:
                    raise ValueError(f"OBJ line {line_no}: invalid face index {v_str!r}") from exc
                if idx <= 0:
                    raise ValueError(f"OBJ line {line_no}: face index must be > 0, got {idx}")
                face.append(idx - 1)
            raw_faces.append(face)

    n_verts = len(vertices)
    if n_verts == 0 or not raw_faces:
        raise ValueError(f"OBJ mesh {path.name!r} is empty")

    triangles: list[tuple[int, int, int]] = []
    for face in raw_faces:
        for idx in face:
            if idx >= n_verts:
                raise ValueError(f"OBJ face index {idx + 1} exceeds vertex count {n_verts}")
        v0 = face[0]
        for k in range(1, len(face) - 1):
            triangles.append((v0, face[k], face[k + 1]))
    return _validate_mesh_arrays(vertices, triangles)


_PLY_TYPES = {
    "char": "b", "int8": "b", "uchar": "B", "uint8": "B",
    "short": "h", "int16": "h", "ushort": "H", "uint16": "H",
    "int": "i", "int32": "i", "uint": "I", "uint32": "I",
    "float": "f", "float32": "f", "double": "d", "float64": "d",
}
_PLY_ENDIAN = {"ascii": "", "binary_little_endian": "<", "binary_big_endian": ">"}
_PLY_LIMITS = {code: np.iinfo(code) for code in "bBhHiI"}


def _ply_header(stream, file_size):
    """Parse ordered elements with (value type, optional list count type)."""
    if stream.readline(5) not in (b"ply\n", b"ply\r\n"):
        raise ValueError("missing PLY signature")
    elements = {}
    props = None
    endian = None
    while True:
        line = stream.readline(65537)
        if not line or stream.tell() > 65536:
            raise ValueError("missing or oversized PLY header")
        tokens = line.decode("ascii").split()
        if not tokens or tokens[0] in ("comment", "obj_info"):
            continue
        if tokens == ["end_header"]:
            break
        if tokens[0] == "format" and len(tokens) == 3:
            if endian is not None or tokens[1] not in _PLY_ENDIAN or tokens[2] != "1.0":
                raise ValueError("unsupported or duplicate PLY format")
            endian = _PLY_ENDIAN[tokens[1]]
        elif tokens[0] == "element" and len(tokens) == 3 and endian is not None:
            name = tokens[1]
            if name in elements or not tokens[2].isdecimal() or int(tokens[2]) > file_size:
                raise ValueError("duplicate PLY element or invalid element count")
            props = {}
            elements[name] = (int(tokens[2]), props)
        elif tokens[0] == "property" and props is not None:
            if len(tokens) == 3 and tokens[1] in _PLY_TYPES:
                code, length = _PLY_TYPES[tokens[1]], None
            elif (len(tokens) == 5 and tokens[1] == "list"
                  and _PLY_TYPES.get(tokens[2]) in _PLY_LIMITS and tokens[3] in _PLY_TYPES):
                code, length = _PLY_TYPES[tokens[3]], _PLY_TYPES[tokens[2]]
            else:
                raise ValueError("invalid PLY property declaration")
            if tokens[-1] in props:
                raise ValueError("duplicate PLY property")
            props[tokens[-1]] = code, length
        else:
            raise ValueError("invalid PLY header")

    if endian is None or any(name not in elements or not elements[name][0] for name in ("vertex", "face")):
        raise ValueError("PLY mesh needs a format, vertices and faces")
    coords = elements["vertex"][1]
    if any(key not in coords or coords[key][1] is not None for key in "xyz"):
        raise ValueError("PLY vertices need scalar x/y/z properties")
    faces = elements["face"][1]
    names = faces.keys() & {"vertex_indices", "vertex_index"}
    if len(names) != 1:
        raise ValueError("PLY faces need a vertex_indices list")
    indices = names.pop()
    code, length = faces[indices]
    if length is None or code not in _PLY_LIMITS:
        raise ValueError("PLY face vertex indices must be an integer list")
    if any(count and not props for count, props in elements.values()):
        raise ValueError("PLY element needs properties")
    return endian, elements, indices


def _ascii_scalar(token, code):
    if b"_" in token:
        raise ValueError("invalid PLY number")
    if code in _PLY_LIMITS:
        value = int(token)
        limits = _PLY_LIMITS[code]
        if not limits.min <= value <= limits.max:
            raise ValueError("out-of-range PLY integer")
        return value
    value = float(token)
    if not math.isfinite(value) or (code == "f" and abs(value) > float(np.finfo(np.float32).max)):
        raise ValueError("invalid PLY float")
    return value


def _ascii_row(stream, properties):
    line = stream.readline(16 * 1024**2 + 1)
    if not line or len(line) > 16 * 1024**2:
        raise ValueError("missing or oversized PLY row")
    tokens = line.split()
    row = {}
    cursor = 0
    for name, (code, length) in properties.items():
        if cursor >= len(tokens):
            raise ValueError("truncated ASCII PLY row")
        if length is None:
            row[name] = _ascii_scalar(tokens[cursor], code)
            cursor += 1
        else:
            size = _ascii_scalar(tokens[cursor], length)
            cursor += 1
            if size < 0 or cursor + size > len(tokens):
                raise ValueError("invalid PLY list length")
            row[name] = [_ascii_scalar(t, code) for t in tokens[cursor:cursor + size]]
            cursor += size
    if cursor != len(tokens):
        raise ValueError("extra ASCII PLY row values")
    return row


def _binary_row(stream, properties, readers, endian, file_size):
    row = {}
    for name, (code, length) in properties.items():
        reader = readers[length or code]
        value, = reader.unpack(stream.read(reader.size))
        if length is None:
            if not math.isfinite(value):
                raise ValueError("non-finite binary PLY value")
            row[name] = value
        else:
            nbytes = value * readers[code].size
            if value < 0 or nbytes > file_size - stream.tell():
                raise ValueError("invalid or truncated binary PLY list")
            items = struct.unpack(f"{endian}{value}{code}", stream.read(nbytes))
            if code in "fd" and not all(map(math.isfinite, items)):
                raise ValueError("non-finite binary PLY list")
            row[name] = items
    return row


def _load_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read declared ASCII or binary records in order and triangulate polygons."""
    file_size = path.stat().st_size
    triangles = []
    with path.open("rb") as stream:
        endian, elements, indices = _ply_header(stream, file_size)
        n_verts = elements["vertex"][0]
        readers = {code: struct.Struct(endian + code) for code in _PLY_TYPES.values()}
        for element, (count, props) in elements.items():
            if not count:
                continue
            # Decode packed scalar records, including interleaved vertex
            # attributes, in one operation without any native struct padding.
            if endian and all(length is None for _, length in props.values()):
                dtype = np.dtype([(name, endian + code) for name, (code, _) in props.items()])
                nbytes = count * dtype.itemsize
                if nbytes > file_size - stream.tell():
                    raise ValueError("truncated binary PLY records")
                data = np.frombuffer(stream.read(nbytes), dtype=dtype, count=count)
                if any(code in "fd" and not np.isfinite(data[key]).all()
                       for key, (code, _) in props.items()):
                    raise ValueError("non-finite binary PLY value")
                if element == "vertex":
                    vertices = np.column_stack([data[key].astype(np.float64) for key in "xyz"])
                continue

            if element == "vertex":
                vertices = []
            for _ in range(count):
                if endian:
                    try:
                        row = _binary_row(stream, props, readers, endian, file_size)
                    except struct.error as exc:
                        raise ValueError("truncated binary PLY record") from exc
                else:
                    row = _ascii_row(stream, props)
                if element == "vertex":
                    vertices.append((row["x"], row["y"], row["z"]))
                elif element == "face":
                    corners = row[indices]
                    if len(corners) < 3 or min(corners) < 0 or max(corners) >= n_verts:
                        raise ValueError("invalid PLY face corner count or vertex index")
                    for i in range(1, len(corners) - 1):
                        triangles.append((corners[0], corners[i], corners[i + 1]))
        if any(chunk.strip() for chunk in iter(lambda: stream.read(65536), b"")):
            raise ValueError("extra PLY payload")
    return _validate_mesh_arrays(vertices, triangles)


def load_mesh(path, *, units: str = "m") -> tuple[np.ndarray, np.ndarray]:
    """Load an ASCII or binary PLY, OBJ, or NPZ mesh with unit scaling."""
    if units not in _UNIT_SCALE:
        raise ValueError(f"unsupported units {units!r}; expected 'm' or 'mm'")
    scale = _UNIT_SCALE[units]
    mesh_path = Path(path)
    suffix = mesh_path.suffix.lower()

    if suffix == ".npz":
        with np.load(mesh_path) as data:
            if "vertices" not in data.files or "triangles" not in data.files:
                raise ValueError("NPZ mesh must contain 'vertices' and 'triangles' arrays")
            verts, tris = _validate_mesh_arrays(data["vertices"], data["triangles"])
    elif suffix == ".obj":
        verts, tris = _load_obj(mesh_path)
    elif suffix == ".ply":
        verts, tris = _load_ply(mesh_path)
    else:
        raise ValueError(f"unsupported mesh file extension {suffix!r}")

    if scale != 1.0:
        verts = verts * scale
    return verts, tris


# Kept local to both standalone tools so loading either by filename works.
_BINS = 8
_PACKET = 4096
_PAIR_LIMIT = 65536
_EPS = np.finfo(np.float64).eps


def _dot(x, y):
    return np.einsum("ij,ij->i", x, y)


def _vectors(values, name):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1 and array.size in (0, 3):
        array = array.reshape(-1, 3)
    if array.ndim != 2 or array.shape[1] != 3 or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite (N, 3) vectors")
    return array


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
        self._verts = verts.copy()
        self._faces = faces[order]
        self._tri_idx = np.empty_like(order)
        self._tri_idx[order] = np.arange(n)
        self._origin = a[0].copy()
        self._moments(leaves, parents, centers[order], 0.5 * lengths)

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

    def _moments(self, leaves, parents, centers, area):
        """Integrate the first three dipole moments in local coordinates."""
        mass = np.empty(len(self.left))
        local = np.empty_like(self.bmin)
        self.P = np.empty_like(local)
        self.Q = np.empty((len(mass), 3, 3))
        self.H = np.empty((len(mass), 3, 3, 3))
        first = self.tri_start[leaves]

        def reduce_leaves(values):
            return np.add.reduceat(values, first, axis=0)

        mass[leaves] = reduce_leaves(area)
        weights = np.where(mass[leaves] > 0, mass[leaves], 1.0)
        local[leaves] = reduce_leaves(centers * area[:, None]) / weights[:, None]
        empty = leaves[mass[leaves] == 0]
        local[empty] = centers[self.tri_start[empty]]
        delta = centers - np.repeat(local[leaves], self.tri_end[leaves] - first, axis=0)
        dipole = 0.5 * self.cross
        self.P[leaves] = reduce_leaves(dipole)
        self.Q[leaves] = reduce_leaves(delta[:, :, None] * dipole[:, None, :])
        # A triangle has nonzero covariance about its own centroid. Integrate
        # one symmetric component at a time to avoid a full per-face tensor.
        offset = (self.e1 + self.e2) / 3.0
        for i in range(3):
            for j in range(i + 1):
                covariance = (self.e1[:, i] * self.e1[:, j] + self.e2[:, i] * self.e2[:, j]
                              - 3 * offset[:, i] * offset[:, j]) / 12
                second = delta[:, i] * delta[:, j] + covariance
                self.H[leaves, i, j] = self.H[leaves, j, i] = reduce_leaves(second[:, None] * dipole)

        for nodes in reversed(parents):
            left, right = self.left[nodes], self.right[nodes]
            mass[nodes] = mass[left] + mass[right]
            w = np.divide(mass[right], mass[nodes], out=np.full(len(nodes), 0.5), where=mass[nodes] > 0)
            local[nodes] = local[left] + w[:, None] * (local[right] - local[left])
            self.P[nodes] = self.P[left] + self.P[right]
            self.Q[nodes] = self.Q[left] + self.Q[right]
            self.H[nodes] = self.H[left] + self.H[right]
            for child in (left, right):
                shift = local[child] - local[nodes]
                dp = np.einsum("ni,nj->nij", shift, self.P[child])
                dq = np.einsum("ni,njk->nijk", shift, self.Q[child])
                self.Q[nodes] += dp
                self.H[nodes] += dq + dq.swapaxes(1, 2) + np.einsum("ni,njk->nijk", shift, dp)

        self._local_center = local
        self.centroid = self._origin + local
        corner = np.maximum((self.bmax - self._origin) - local, local - (self.bmin - self._origin))
        self.radius = np.linalg.norm(corner, axis=1)

    def _project(self, p, tri):
        """Ericson Voronoi projection for paired queries and triangles."""
        a = self.v0[tri]
        ab, ac, normal = self.e1[tri], self.e2[tri], self.fn[tri]
        ap = p - a
        height = _dot(normal, ap)
        # A rounded normal can give a nonzero dot product with its own
        # edges. Preserve exact vertex hits even with a zero distance limit.
        at_corner = (ap == ab).all(axis=1) | (ap == ac).all(axis=1)
        height[at_corner] = 0
        projected = ap - height[:, None] * normal
        # Signed subareas avoid subtracting nearly equal Gram products on slivers.
        va = _dot(np.cross(ab - projected, ac - projected), normal)
        vb = _dot(np.cross(projected, ac), normal)
        vc = _dot(np.cross(ab, projected), normal)
        total = va + vb + vc
        inside = (va >= 0) & (vb >= 0) & (vc >= 0) & (total > 0)
        bary = np.column_stack((va, vb, vc)) / np.where(inside, total, 1.0)[:, None]
        closest = p - height[:, None] * normal
        best = np.where(inside, height * height, np.inf)

        # A negative coordinate selects its opposite edge. Clamp to include
        # vertex regions, testing all three segments when a face has collapsed.
        for i, side in enumerate((va, vb, vc)):
            rows = np.flatnonzero(~inside & (side <= 0))
            if not len(rows):
                continue
            j, k = (i + 1) % 3, (i + 2) % 3
            faces = self._faces[tri[rows]]
            start, end = self._verts[faces[:, j]], self._verts[faces[:, k]]
            edge = end - start
            length2 = _dot(edge, edge)
            u = np.clip(_dot(p[rows] - start, edge) / np.where(length2 > 0, length2, 1.0), 0, 1)
            q = start + u[:, None] * edge
            q[u == 1] = end[u == 1]
            delta = p[rows] - q
            d2 = _dot(delta, delta)
            take = d2 < best[rows]
            rows = rows[take]
            best[rows], closest[rows] = d2[take], q[take]
            bary[rows, i] = 0
            bary[rows, j], bary[rows, k] = 1.0 - u[take], u[take]
        return best, closest, bary

    def closest_points(self, points, *, max_dist=np.inf, return_barycentrics=False):
        """Return distance, projection and input face ID, optionally barycentric weights.

        The distance limit is inclusive. Misses return inf, NaN vectors and ID -1.
        """
        points = _vectors(points, "points")
        limit = float(max_dist)
        if not limit >= 0:
            raise ValueError("max_dist must be non-negative")
        best = np.full(len(points), limit * limit)
        closest = np.full_like(points, np.nan)
        faces = np.full(len(points), -1, dtype=np.int32)
        if return_barycentrics:
            bary = np.full_like(points, np.nan)

        def bound(rows, nodes):
            p = points[rows]
            gap = np.maximum(np.maximum(self.bmin[nodes] - p, p - self.bmax[nodes]), 0)
            return _dot(gap, gap)

        for first in range(0, len(points), _PACKET):
            packet = np.arange(first, min(first + _PACKET, len(points)))
            for rows, tri in self._walk(packet, bound, best):
                # Any candidate vertex gives an upper bound before projection.
                p = points[rows]
                witness = p - self.v0[tri]
                upper = best[packet]
                np.minimum.at(upper, rows - first, _dot(witness, witness))
                gap = np.maximum(np.maximum(self.tmin[tri] - p, p - self.tmax[tri]), 0)
                keep = _dot(gap, gap) <= upper[rows - first]
                if not keep.any():
                    continue
                rows, tri = rows[keep], tri[keep]
                d2, q, weights = self._project(p[keep], tri)
                pick = self._winners(rows, tri, d2, best, faces)
                closest[rows[pick]] = q[pick]
                if return_barycentrics:
                    bary[rows[pick]] = weights[pick]
        best[faces < 0] = np.inf
        answer = (np.sqrt(best), closest, faces)
        return answer + (bary,) if return_barycentrics else answer


    @cached_property
    def _edges(self):
        # Within a face, directed edge i is opposite barycentric coordinate i.
        u = self._faces[:, [1, 2, 0]].ravel()
        v = self._faces[:, [2, 0, 1]].ravel()
        key = np.minimum(u, v).astype(np.int64) * len(self._verts) + np.maximum(u, v)
        order = np.argsort(key, kind="stable")
        first = np.flatnonzero(np.r_[True, np.diff(key[order]) != 0])
        return u, v, order, first, np.diff(first, append=len(order))

    @cached_property
    def _signed_volume(self):
        # Translate the tetrahedral fan to the first input vertex. Taking the
        # cross of the two local edges is equivalent to crossing shifted b,c.
        return math.fsum(_dot(self.v0 - self._origin, self.cross)) / 6.0

    @cached_property
    def is_closed_manifold(self):
        """Check oriented edge pairs and connected vertex links, then cache normals."""
        if not np.any(self.cross, axis=1).all() or self._signed_volume == 0:
            return False
        u, v, order, _, counts = self._edges
        if np.any(counts != 2):
            return False
        a, b = order[::2], order[1::2]
        if np.any(u[a] != v[b]) or np.any(v[a] != u[b]):
            return False
        twin = np.empty_like(order)
        twin[a], twin[b] = b, a
        # Follow one outgoing half-edge around each vertex. A bow tie leaves
        # another cycle unvisited even though all its edges have twins.
        start = np.full(len(self._verts), -1, dtype=np.intp)
        start[u] = np.arange(len(u))
        start = start[start >= 0]
        successor = twin + np.where(twin % 3 == 2, -2, 1)
        current = start
        visited = 0
        while len(current):
            visited += len(current)
            current = successor[current]
            more = current != start
            start, current = start[more], current[more]
        if visited != len(u):
            return False

        self._face_normals = self.fn * np.sign(self._signed_volume)
        other = twin.reshape(-1, 3) // 3
        self._edge_normals = self._face_normals[:, None] + self._face_normals[other]
        self._vertex_normals = np.zeros_like(self._verts)
        magnitude = np.linalg.norm(self.cross, axis=1)
        ab, ac = self.e1, self.e2
        for corner, (x, y) in enumerate(((ab, ac), (-ab, ac - ab), (-ac, ab - ac))):
            angle = np.arctan2(magnitude, _dot(x, y))
            np.add.at(self._vertex_normals, self._faces[:, corner], angle[:, None] * self._face_normals)
        return True

    def is_inside(self, points):
        """Use Bærentzen–Aanæs pseudonormals on closed meshes, winding elsewhere."""
        points = _vectors(points, "points")
        if not self.is_closed_manifold:
            return np.abs(self.winding_number(points)) > 0.5
        _, q, face, weights = self.closest_points(points, return_barycentrics=True)
        tri = self._tri_idx[face]
        normal = self._face_normals[tri]
        zero = weights <= 8 * _EPS
        count = zero.sum(axis=1)
        edges, corners = count == 1, count >= 2
        normal[edges] = self._edge_normals[tri[edges], zero[edges].argmax(axis=1)]
        vertex = self._faces[tri[corners], weights[corners].argmax(axis=1)]
        normal[corners] = self._vertex_normals[vertex]
        return _dot(points - q, normal) < 0

    def _far_angles(self, nodes, r, d2):
        """Contract the Barill expansion with the radial unit vector."""
        inv = 1.0 / np.sqrt(d2)
        u = r * inv[:, None]
        q, h = self.Q[nodes], self.H[nodes]
        monopole = _dot(u, self.P[nodes])
        first = np.trace(q, axis1=1, axis2=2) - 3 * np.einsum("ni,nij,nj->n", u, q, u)
        traces = np.einsum("niik->nk", h) + 2 * np.einsum("nikk->ni", h)
        second = 7.5 * np.einsum("nijk,ni,nj,nk->n", h, u, u, u) - 1.5 * _dot(traces, u)
        return (monopole + inv * (first + inv * second)) / d2

    def winding_number(self, points, accuracy_beta=2.0):
        """Signed winding, positive for outward normals. Infinite beta requests exact sums."""
        points = _vectors(points, "points")
        beta = float(accuracy_beta)
        if not beta >= 1.0:
            raise ValueError("accuracy_beta must be at least 1")
        result = np.zeros(len(points))

        def exact(rows, nodes):
            # Van Oosterom–Strackee solid angles. The triple product uses local
            # edges, with zero principal value for singular or collapsed faces.
            for ids, tri in self._expand(rows, nodes):
                a = self.v0[tri] - points[ids]
                b, c = a + self.e1[tri], a + self.e2[tri]
                la, lb, lc = (np.sqrt(_dot(v, v)) for v in (a, b, c))
                num = _dot(a, self.cross[tri])
                den = la * lb * lc + la * _dot(b, c) + lb * _dot(c, a) + lc * _dot(a, b)
                regular = (num != 0) & (la > 0) & (lb > 0) & (lc > 0)
                angles = np.where(regular, 2 * np.arctan2(num, den), 0.0)
                np.add.at(result, ids, angles)

        for start in range(0, len(points), _PACKET):
            rows = np.arange(start, min(start + _PACKET, len(points)))
            root = np.zeros_like(rows)
            if math.isinf(beta):
                exact(rows, root)
                continue
            stack = [(rows, root)]
            while stack:
                rows, nodes = stack.pop()
                leaf = self.left[nodes] < 0
                if leaf.any():
                    exact(rows[leaf], nodes[leaf])
                    rows, nodes = rows[~leaf], nodes[~leaf]
                    if not len(rows):
                        continue
                r = self._local_center[nodes] - (points[rows] - self._origin)
                d2 = _dot(r, r)
                far = d2 > (beta * self.radius[nodes]) ** 2
                if far.any():
                    angles = self._far_angles(nodes[far], r[far], d2[far])
                    np.add.at(result, rows[far], angles)
                    rows, nodes = rows[~far], nodes[~far]
                for first in range(0, len(rows), _PACKET):
                    batch = slice(first, first + _PACKET)
                    left = self.left[nodes[batch]]
                    stack.append((np.tile(rows[batch], 2), np.concatenate((left, left + 1))))

        result /= 4 * np.pi
        if math.isfinite(beta):
            borderline = np.abs(np.abs(result) - 0.5) < 0.1
            if borderline.any():
                result[borderline] = self.winding_number(points[borderline], np.inf)
        return result


    def overlapping_pairs(self):
        """Yield unique pairs of original face IDs with overlapping closed boxes."""
        root = np.zeros(1, dtype=np.intp)
        stack = [(root, root)]
        while stack:
            a, b = stack.pop()
            if len(a) > _PACKET:
                stack.append((a[_PACKET:], b[_PACKET:]))
                a, b = a[:_PACKET], b[:_PACKET]
            overlap = ((self.bmin[a] <= self.bmax[b]) & (self.bmin[b] <= self.bmax[a])).all(axis=1)
            a, b = a[overlap], b[overlap]
            leaf = (self.left[a] < 0) & (self.left[b] < 0)
            if leaf.any():
                yield from self._leaf_overlaps(a[leaf], b[leaf])
                a, b = a[~leaf], b[~leaf]
            if not len(a):
                continue

            # Hold a lone leaf in place. On the diagonal, (R,L) would just
            # repeat (L,R), so descend into only three of the four quadrants.
            split_a, split_b = self.left[a] >= 0, self.left[b] >= 0
            x = np.where(split_a, self.left[a], a)
            y = np.where(split_b, self.left[b], b)
            rl = split_a & (a != b)
            rr = split_a & split_b
            stack.append((np.concatenate((x, x[split_b], x[rl] + 1, x[rr] + 1)),
                          np.concatenate((y, y[split_b] + 1, y[rl], y[rr] + 1))))

    def _leaf_overlaps(self, a, b):
        # Stream the Cartesian products in bounded batches, including when
        # the caller chooses a leaf large enough to contain the whole mesh.
        na = self.tri_end[a] - self.tri_start[a]
        nb = self.tri_end[b] - self.tri_start[b]
        ends = (na * nb).cumsum()
        for first in range(0, int(ends[-1]), _PAIR_LIMIT):
            pos = np.arange(first, min(first + _PAIR_LIMIT, ends[-1]))
            owner = np.searchsorted(ends, pos, side="right")
            i, j = np.divmod(ends[owner] - 1 - pos, nb[owner])
            x = self.tri_start[a[owner]] + i
            y = self.tri_start[b[owner]] + j
            keep = x < y
            for axis in range(3):
                keep &= self.tmin[x, axis] <= self.tmax[y, axis]
                keep &= self.tmin[y, axis] <= self.tmax[x, axis]
            if keep.any():
                u, v = self.faces_orig_idx[x[keep]], self.faces_orig_idx[y[keep]]
                yield np.minimum(u, v), np.maximum(u, v)


def _exact_overlap(a, b):
    """Test positive-length crossings or positive-area coplanar overlap exactly."""
    # Binary64 denominators are powers of two, so the largest clears all of
    # them. Plane and orientation predicates then use unbounded integers.
    ratios = [float(x).as_integer_ratio() for x in np.asarray((a, b)).flat]
    scale = max(d for _, d in ratios)
    coords = [n * (scale // d) for n, d in ratios]
    vertices = list(zip(coords[::3], coords[1::3], coords[2::3]))
    a, b = vertices[:3], vertices[3:]

    def sub(x, y):
        return x[0] - y[0], x[1] - y[1], x[2] - y[2]

    def cross(x, y):
        return (x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2],
                x[0] * y[1] - x[1] * y[0])

    def dot(x, y):
        return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]

    def normal(tri):
        return cross(sub(tri[1], tri[0]), sub(tri[2], tri[0]))

    na, nb = normal(a), normal(b)
    if not any(na) or not any(nb):
        return False
    da = [dot(nb, sub(p, b[0])) for p in a]
    db = [dot(na, sub(p, a[0])) for p in b]
    if any(min(side) > 0 or max(side) < 0 for side in (da, db)):
        return False
    line = cross(na, nb)
    if not any(line):
        # In a common plane, a supporting line also excludes pure edge contact.
        for tri, other, n in ((a, b, na), (b, a, nb)):
            for i in range(3):
                inward = cross(n, sub(tri[i], tri[i - 1]))
                if all(dot(inward, sub(p, tri[i])) <= 0 for p in other):
                    return False
        return True
    if da.count(0) == db.count(0) == 2:
        return False  # two boundary edges, e.g. an unwelded seam

    # Intersect both triangles with the line of their planes. Only the
    # interval endpoints formed by proper edge cuts require rational numbers.
    axis = max(range(3), key=lambda k: abs(line[k]))

    def cut(tri, side):
        x = [p[axis] for p in tri]
        values = [v for v, d in zip(x, side) if d == 0]
        for i in range(3):
            j = i - 1
            if side[i] * side[j] < 0:
                values.append(Fraction(x[j] * side[i] - x[i] * side[j], side[i] - side[j]))
        return min(values), max(values)

    a0, a1 = cut(a, da)
    b0, b1 = cut(b, db)
    return max(a0, b0) < min(a1, b1)


def _triangle_overlaps(a, b):
    """Filter decisive plane and edge signs, resolving roundoff with exact predicates."""
    hit = np.zeros(len(a), dtype=bool)
    # Normalize each pair about one vertex. Since the boxes overlap, all
    # coordinate differences are bounded by twice the largest local span.
    span = np.maximum(np.ptp(a, axis=1).max(axis=1), np.ptp(b, axis=1).max(axis=1))
    scale = np.where(span > 0, span, 1.0)[:, None, None]
    x, y = (a - a[:, :1]) / scale, (b - a[:, :1]) / scale
    tol = 512 * _EPS

    def plane(tri, other):
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        return np.einsum("ni,nji->nj", n, other - tri[:, :1])

    def same_side(values):
        return (values > tol).all(axis=-1) | (values < -tol).all(axis=-1)

    dx, dy = plane(y, x), plane(x, y)
    candidates = np.flatnonzero(~(same_side(dx) | same_side(dy)))
    if not len(candidates):
        return hit
    uncertain = ((np.abs(dx[candidates]) <= tol) | (np.abs(dy[candidates]) <= tol)).any(axis=1)
    clear = candidates[~uncertain]
    if len(clear):
        # The nine edge-edge orientations serve both directions. A crossing
        # segment pierces the opposite face when its three signs agree.
        p, q = x[clear], y[clear]
        signs = np.empty((len(clear), 3, 3))
        for i in range(3):
            rel = q - p[:, i - 1, None, :]
            edge = p[:, i] - p[:, i - 1]
            signs[:, i] = np.einsum("ni,nji->nj", edge, np.cross(rel[:, [2, 0, 1]], rel))
        for side, values in ((dx[clear], signs), (dy[clear], signs.swapaxes(1, 2))):
            crossing = (side > 0) != (side[:, [2, 0, 1]] > 0)
            hit[clear] |= (crossing & same_side(values)).any(axis=1)
        uncertain[~uncertain] = (np.abs(signs) <= tol).any(axis=(1, 2))

    pending = candidates[uncertain & ~hit[candidates]]
    if len(pending):
        # An in-plane separating axis can still rule out coplanar patches.
        p, q = x[pending], y[pending]
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        inward = np.cross(n[:, None], p - p[:, [2, 0, 1]])
        projections = np.einsum("nij,nikj->nik", inward, q[:, None] - p[:, :, None])
        pending = pending[~(projections.max(axis=2) < -16 * tol).any(axis=1)]

    # Repeated instances can have identical coordinates under distinct IDs.
    # Cache only within the current bounded packet, without rounding positions.
    exact = {}
    for i in pending:
        key = a[i].tobytes(), b[i].tobytes()
        if key not in exact:
            exact[key] = _exact_overlap(a[i], b[i])
        hit[i] = exact[key]
    return hit


def _self_intersections(tree, max_pairs=200_000):
    """Count non-adjacent crossings, charging only narrow-phase candidates."""
    checked = intersections = 0
    involved = np.zeros(tree.n_tris, dtype=bool)
    truncated = False
    for u, v in tree.overlapping_pairs():
        i, j = tree._tri_idx[u], tree._tri_idx[v]
        a, b = tree._faces[i], tree._faces[j]
        keep = ~(a[:, :, None] == b[:, None, :]).any(axis=(1, 2))
        # A contact between two positive-width boxes on their common support
        # plane can only touch both triangle boundaries. Retain flat boxes.
        for axis in range(3):
            al, ah = tree.tmin[i, axis], tree.tmax[i, axis]
            bl, bh = tree.tmin[j, axis], tree.tmax[j, axis]
            keep &= ~(((al == bh) | (bl == ah)) & (al < ah) & (bl < bh))
        rows = np.flatnonzero(keep)
        if not len(rows):
            continue
        if checked + len(rows) > max_pairs:
            rows = rows[:max_pairs - checked]
            truncated = True
        if len(rows):
            checked += len(rows)
            hit = _triangle_overlaps(tree._verts[a[rows]], tree._verts[b[rows]])
            intersections += int(hit.sum())
            involved[u[rows[hit]]] = involved[v[rows[hit]]] = True
        if truncated:
            break
    return {
        "self_intersection_pair_count": intersections,
        "self_intersection_checked_pairs": checked,
        "self_intersection_ratio": float(involved.mean()),
        "self_intersection_truncated": truncated,
    }


def mesh_topology_facts(vertices, triangles) -> dict:
    """Compute extents, oriented enclosure, edge topology and self-intersections."""
    return _topology_facts(MeshBVH(vertices, triangles))


def _topology_facts(tree):
    verts = tree._verts
    bbox_min, bbox_max = verts.min(axis=0), verts.max(axis=0)
    bbox_size = bbox_max - bbox_min
    u, v, order, first, counts = tree._edges
    boundary = order[first[counts == 1]]
    dangling = np.linalg.norm(verts[u[boundary]] - verts[v[boundary]], axis=1).sum()
    non_manifold_edges = int(np.count_nonzero(counts > 2))
    n_vertices, n_edges, n_triangles = len(verts), len(first), tree.n_tris

    area_vectors = 0.5 * tree.cross
    surface_area = float(np.linalg.norm(area_vectors, axis=1).sum())
    volume = tree._signed_volume
    closure = float(np.linalg.norm(area_vectors.sum(axis=0))) / surface_area if surface_area else 0.0
    # |V - |V|| / |V| is two for a reversed surface, zero for outward winding.
    orientation = 2.0 if volume < 0 else 0.0
    if not np.isfinite([surface_area, volume, closure, dangling, *bbox_size]).all():
        raise ValueError("mesh measurements exceed the finite numeric range")

    return {
        "n_vertices": n_vertices,
        "n_edges": n_edges,
        "n_triangles": n_triangles,
        "surface_area": surface_area,
        "bbox_min": bbox_min.tolist(),
        "bbox_max": bbox_max.tolist(),
        "bbox_size": bbox_size.tolist(),
        "boundary_edges": len(boundary),
        "non_manifold_edges": non_manifold_edges,
        "is_watertight": len(boundary) == 0 and non_manifold_edges == 0,
        "euler_characteristic": n_vertices - n_edges + n_triangles,
        "signed_volume_m3": volume,
        "flux_enclosure_error": max(closure, orientation),
        "dangling_edge_length_m": float(dangling),
        **_self_intersections(tree),
    }


def sample_mesh_surface(vertices, triangles, n_samples: int, seed: int = 0) -> np.ndarray:
    """Deterministically sample ``n_samples`` points uniformly by triangle area."""
    return _sample_mesh_surface_with_faces(vertices, triangles, n_samples, seed)[0]


def _sample_mesh_surface_with_faces(vertices, triangles, n_samples, seed=0):
    verts, tris = _validate_mesh_arrays(vertices, triangles)
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 1:
        raise ValueError("n_samples must be an integer >= 1")

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total_area = float(areas.sum())
    if not math.isfinite(total_area) or total_area <= 0.0:
        raise ValueError("cannot sample surface with non-positive total area")

    probs = areas / total_area
    rng = np.random.default_rng(seed)
    tri_idx = rng.choice(len(tris), size=n_samples, replace=True, p=probs)
    r1 = rng.random(n_samples)
    r2 = rng.random(n_samples)
    s1 = np.sqrt(r1)
    w0 = 1.0 - s1
    w1 = s1 * (1.0 - r2)
    w2 = s1 * r2
    pts = w0[:, None] * v0[tri_idx] + w1[:, None] * v1[tri_idx] + w2[:, None] * v2[tri_idx]
    return pts.astype(np.float64), tri_idx


def umeyama_sim3(src, dst, weights=None) -> dict:
    """Fit proper Sim(3) mapping ``dst ~= scale * (src @ R.T) + t`` with ``det(R) == +1``."""
    src_arr = np.asarray(src, dtype=np.float64)
    dst_arr = np.asarray(dst, dtype=np.float64)
    if src_arr.ndim != 2 or src_arr.shape[1] != 3 or dst_arr.shape != src_arr.shape:
        raise ValueError("src and dst must have identical (N, 3) shapes")
    if len(src_arr) < 3:
        raise ValueError("at least 3 corresponding points are required for Umeyama Sim(3)")
    if not np.isfinite(src_arr).all() or not np.isfinite(dst_arr).all():
        raise ValueError("src and dst points must be finite")

    n = len(src_arr)
    if weights is None:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (n,) or not np.isfinite(w).all() or np.any(w < 0.0):
            raise ValueError("weights must be finite non-negative 1D array matching src")
        w_sum = float(w.sum())
        if w_sum <= 0.0:
            raise ValueError("sum of weights must be positive")
        w = w / w_sum

    mu_src = np.sum(w[:, None] * src_arr, axis=0)
    mu_dst = np.sum(w[:, None] * dst_arr, axis=0)
    x = src_arr - mu_src
    y = dst_arr - mu_dst

    var_src = float(np.sum(w * np.sum(x * x, axis=1)))
    if not math.isfinite(var_src) or var_src <= 1e-18:
        raise ValueError("source point set has degenerate variance")

    cov = (w[:, None] * y).T @ x
    u, d, vt = np.linalg.svd(cov)
    s_diag = np.ones(3, dtype=np.float64)
    if float(np.linalg.det(u @ vt)) < 0.0:
        s_diag[2] = -1.0
    r = u @ np.diag(s_diag) @ vt
    det_r = float(np.linalg.det(r))
    if abs(det_r - 1.0) > 1e-6:
        raise RuntimeError(f"Umeyama failed to produce proper rotation: det(R)={det_r}")

    scale = float(np.sum(d * s_diag) / var_src)
    if not math.isfinite(scale) or scale <= 1e-12:
        raise ValueError("Umeyama produced non-positive scale")

    t = mu_dst - scale * (r @ mu_src)
    return {"scale": scale, "rotation": r, "translation": t, "det_r": det_r}


def _nearest_indices_and_dists(
    src: np.ndarray, dst: np.ndarray, chunk_size: int = 512
) -> tuple[np.ndarray, np.ndarray]:
    # Subtract a common origin before the squared-distance identity. In world
    # coordinates, cancellation can make unrelated samples look coincident.
    origin = dst[0]
    local_dst = dst - origin
    dst_sq = np.sum(local_dst * local_dst, axis=1)
    n = len(src)
    indices = np.empty(n, dtype=np.int64)
    dists = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        block = src[start:end] - origin
        block_sq = np.sum(block * block, axis=1, keepdims=True)
        d2 = np.maximum(block_sq + dst_sq[None, :] - 2.0 * (block @ local_dst.T), 0.0)
        nn = np.argmin(d2, axis=1)
        indices[start:end] = nn
        dists[start:end] = np.linalg.norm(src[start:end] - dst[nn], axis=1)
    return indices, dists


def _proper_pca_basis(pts: np.ndarray) -> np.ndarray:
    centered = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt.T
    if float(np.linalg.det(basis)) < 0.0:
        basis[:, 2] *= -1.0
    return basis


def _align_meshes_sim3(src_pts: np.ndarray, dst_pts: np.ndarray, max_iters: int = 25) -> dict:
    mu_src = src_pts.mean(axis=0)
    mu_dst = dst_pts.mean(axis=0)
    var_src = float(np.mean(np.sum((src_pts - mu_src) ** 2, axis=1)))
    var_dst = float(np.mean(np.sum((dst_pts - mu_dst) ** 2, axis=1)))
    if var_src <= 1e-18 or var_dst <= 1e-18:
        raise ValueError("cannot align degenerate point cloud with zero variance")
    s0 = math.sqrt(var_dst / var_src)

    u_s = _proper_pca_basis(src_pts)
    u_d = _proper_pca_basis(dst_pts)
    sign_flips = (
        np.diag([1.0, 1.0, 1.0]),
        np.diag([1.0, -1.0, -1.0]),
        np.diag([-1.0, 1.0, -1.0]),
        np.diag([-1.0, -1.0, 1.0]),
    )
    candidates = [np.eye(3, dtype=np.float64)] + [u_d @ f @ u_s.T for f in sign_flips]

    best_chamfer = math.inf
    best_fit: dict | None = None

    for r_init in candidates:
        scale = s0
        r = r_init
        t = mu_dst - scale * (r @ mu_src)
        prev_chamfer = math.inf
        for _ in range(max_iters):
            transformed = scale * (src_pts @ r.T) + t
            fwd_idx, fwd_d = _nearest_indices_and_dists(transformed, dst_pts)
            bwd_idx, bwd_d = _nearest_indices_and_dists(dst_pts, transformed)
            chamfer = 0.5 * (float(fwd_d.mean()) + float(bwd_d.mean()))
            src_corr = np.vstack((src_pts, src_pts[bwd_idx]))
            dst_corr = np.vstack((dst_pts[fwd_idx], dst_pts))
            fit = umeyama_sim3(src_corr, dst_corr)
            scale = fit["scale"]
            r = fit["rotation"]
            t = fit["translation"]
            if abs(prev_chamfer - chamfer) <= 1e-8:
                break
            prev_chamfer = chamfer

        transformed = scale * (src_pts @ r.T) + t
        _, fwd_d = _nearest_indices_and_dists(transformed, dst_pts)
        _, bwd_d = _nearest_indices_and_dists(dst_pts, transformed)
        final_chamfer = 0.5 * (float(fwd_d.mean()) + float(bwd_d.mean()))
        if final_chamfer < best_chamfer:
            best_chamfer = final_chamfer
            best_fit = {
                "scale": float(scale),
                "rotation": r,
                "translation": t,
                "det_r": float(np.linalg.det(r)),
            }

    if best_fit is None:
        raise RuntimeError("Sim(3) alignment produced no valid candidate")
    return best_fit


def _dist_summary(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(np.max(values)),
    }


def _distance_metrics(d_t2r, d_r2t, thresholds):
    """Use the same directional conventions for sample and surface distances."""
    t2r, r2t = _dist_summary(d_t2r), _dist_summary(d_r2t)
    chamfer_l1_m = 0.5 * (t2r["mean"] + r2t["mean"])
    chamfer_l2_m = 0.5 * (float(np.mean(d_t2r ** 2)) + float(np.mean(d_r2t ** 2)))

    f_scores: dict[str, dict[str, float]] = {}
    for tau in thresholds:
        precision = float(np.mean(d_r2t <= tau))
        recall = float(np.mean(d_t2r <= tau))
        denom = precision + recall
        f1 = float(2.0 * precision * recall / denom) if denom > 0.0 else 0.0
        f_scores[f"{tau:g}"] = {
            "threshold_m": tau,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    return {
        "truth_to_recon": t2r,
        "recon_to_truth": r2t,
        "chamfer_l1_m": chamfer_l1_m,
        "chamfer_l2_m": chamfer_l2_m,
        "hausdorff_p95_m": max(t2r["p95"], r2t["p95"]),
        "hausdorff_max_m": max(t2r["max"], r2t["max"]),
        "f_scores": f_scores,
    }


def _surface_metrics(truth, recon, truth_pts, recon_pts, truth_tri_idx, recon_tri_idx, thresholds):
    d_t2r, _, r_face = recon.closest_points(truth_pts)
    d_r2t, _, t_face = truth.closest_points(recon_pts)
    if np.any(r_face < 0) or np.any(t_face < 0):
        raise ValueError("cannot compute finite point-to-surface distances")

    def agreement(src, src_face, dst, dst_face):
        a = src.fn[src._tri_idx[src_face]]
        b = dst.fn[dst._tri_idx[dst_face]]
        return float(np.clip(np.abs(_dot(a, b)), 0, 1).mean())

    t2r = agreement(truth, truth_tri_idx, recon, r_face)
    r2t = agreement(recon, recon_tri_idx, truth, t_face)
    return {
        "point_to_surface": _distance_metrics(d_t2r, d_r2t, thresholds),
        "normal_consistency": 0.5 * (t2r + r2t),
        "normal_consistency_details": {"truth_to_recon_mean": t2r, "recon_to_truth_mean": r2t},
    }


def _volumetric_metrics(truth, recon, resolution=20):
    """Estimate volumetric IoU on the same union-box cell centers for both meshes."""
    lo = np.minimum(truth._verts.min(axis=0), recon._verts.min(axis=0))
    hi = np.maximum(truth._verts.max(axis=0), recon._verts.max(axis=0))
    span = hi - lo
    # Give a flat domain two distinct sides, including at large world offsets.
    padding = np.maximum(span.max() * 1e-6, resolution * _EPS * np.abs(lo))
    padding = np.where(span == 0, padding, 0.0)
    cells = np.indices((resolution,) * 3).reshape(3, -1).T
    grid = (lo - padding) + ((cells + 0.5) / resolution) * (span + 2 * padding)
    a = truth.is_inside(grid)
    b = a if recon is truth else recon.is_inside(grid)
    intersection = int(np.count_nonzero(a & b))
    union = int(np.count_nonzero(a | b))
    return {
        "volumetric_iou": intersection / union if union else 0.0,
        "volumetric_iou_details": {
            "grid_resolution": resolution,
            "grid_points": len(grid),
            "truth_inside": int(a.sum()),
            "recon_inside": int(b.sum()),
            "intersection": intersection,
            "union": union,
            "truth_closed_manifold": truth.is_closed_manifold,
            "recon_closed_manifold": recon.is_closed_manifold,
        },
    }


def evaluate_mesh_pair(
    truth_v,
    truth_f,
    recon_v,
    recon_f,
    *,
    n_samples: int = 2000,
    seed: int = 0,
    thresholds_m: tuple[float, ...] = (0.005, 0.01, 0.02),
    align: str = "none",
) -> dict:
    """Evaluate a reconstructed triangle mesh against a reference truth mesh."""
    if align not in ("none", "sim3"):
        raise ValueError(f"unsupported alignment mode {align!r}; expected 'none' or 'sim3'")
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 1:
        raise ValueError("n_samples must be an integer >= 1")
    thresholds = [float(tau) for tau in thresholds_m]
    if not thresholds or any(not math.isfinite(tau) or tau <= 0.0 for tau in thresholds):
        raise ValueError("thresholds_m must be a non-empty sequence of finite positive floats")

    tv, tf = _validate_mesh_arrays(truth_v, truth_f)
    rv, rf = _validate_mesh_arrays(recon_v, recon_f)

    same_mesh = (
        tv.shape == rv.shape
        and tf.shape == rf.shape
        and np.array_equal(tv, rv)
        and np.array_equal(tf, rf)
    )
    truth_pts, truth_tri_idx = _sample_mesh_surface_with_faces(tv, tf, n_samples, seed)
    recon_pts, recon_tri_idx = _sample_mesh_surface_with_faces(rv, rf, n_samples, seed if same_mesh else seed + 1)

    if align == "sim3":
        fit = _align_meshes_sim3(recon_pts, truth_pts)
        scale = fit["scale"]
        r = fit["rotation"]
        t = fit["translation"]
        det_r = fit["det_r"]
        recon_pts_eval = scale * (recon_pts @ r.T) + t
        rv_eval = scale * (rv @ r.T) + t
    else:
        scale = 1.0
        r = np.eye(3, dtype=np.float64)
        t = np.zeros(3, dtype=np.float64)
        det_r = 1.0
        recon_pts_eval = recon_pts
        rv_eval = rv

    truth_bvh = MeshBVH(tv, tf)
    truth_topo = _topology_facts(truth_bvh)
    if same_mesh and align == "none":
        recon_bvh, recon_topo = truth_bvh, truth_topo.copy()
        d_t2r = d_r2t = np.zeros(n_samples)
    else:
        # Preserve the raw reconstruction's topology and metric extents.
        # The new surface and volume comparisons use the aligned geometry.
        recon_bvh = MeshBVH(rv_eval, rf)
        recon_topo = _topology_facts(recon_bvh) if align == "none" else mesh_topology_facts(rv, rf)
        _, d_t2r = _nearest_indices_and_dists(truth_pts, recon_pts_eval)
        _, d_r2t = _nearest_indices_and_dists(recon_pts_eval, truth_pts)

    t_size = np.asarray(truth_topo["bbox_size"], dtype=np.float64)
    r_size = rv_eval.max(axis=0) - rv_eval.min(axis=0)
    t_diag = float(np.linalg.norm(t_size))
    r_diag = float(np.linalg.norm(r_size))
    bbox_ratio = {
        axis: (float(r_size[i] / t_size[i]) if t_size[i] > 1e-12 else None)
        for i, axis in enumerate(("x", "y", "z"))
    }
    bbox_ratio["diag"] = float(r_diag / t_diag) if t_diag > 1e-12 else None

    report = {
        "schema": SCHEMA_VERSION,
        "n_samples": n_samples,
        "seed": int(seed),
        **_distance_metrics(d_t2r, d_r2t, thresholds),
        **_surface_metrics(truth_bvh, recon_bvh, truth_pts, recon_pts_eval,
                           truth_tri_idx, recon_tri_idx, thresholds),
        **_volumetric_metrics(truth_bvh, recon_bvh),
        "bbox_ratio": bbox_ratio,
        "topology": {"truth": truth_topo, "recon": recon_topo},
        "alignment": {
            "mode": align,
            "scale": float(scale),
            "det_r": float(det_r),
            "rotation": r.tolist(),
            "translation": t.tolist(),
        },
    }
    # Apply the same finite-number contract to library callers as to the CLI.
    json.dumps(report, allow_nan=False)
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth", type=Path, required=True, help="truth mesh (.ply/.obj/.npz)")
    parser.add_argument("--recon", type=Path, required=True, help="reconstructed mesh (.ply/.obj/.npz)")
    parser.add_argument("--out", type=Path, required=True, help="output JSON report path")
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--align", choices=("none", "sim3"), default="none")
    parser.add_argument("--truth-units", choices=("m", "mm"), default="m")
    parser.add_argument("--recon-units", choices=("m", "mm"), default="m")
    parser.add_argument(
        "--thresholds-m",
        type=float,
        nargs="+",
        default=[0.005, 0.01, 0.02],
        help="F-score distance thresholds in meters",
    )
    return parser


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        truth_v, truth_f = load_mesh(args.truth, units=args.truth_units)
        recon_v, recon_f = load_mesh(args.recon, units=args.recon_units)
        report = evaluate_mesh_pair(
            truth_v,
            truth_f,
            recon_v,
            recon_f,
            n_samples=args.samples,
            seed=args.seed,
            thresholds_m=tuple(args.thresholds_m),
            align=args.align,
        )
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        tmp.replace(out_path)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "status": "ok",
                "chamfer_l1_m": report["chamfer_l1_m"],
                "hausdorff_p95_m": report["hausdorff_p95_m"],
                "align": report["alignment"]["mode"],
            },
            ensure_ascii=False,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
