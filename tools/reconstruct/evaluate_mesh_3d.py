"""Zero-dependency 3D mesh geometry and topology evaluator.

Pure stdlib + NumPy implementation for loading ``.ply`` / ``.obj`` / ``.npz``
triangle meshes, checking topology (watertightness, boundary/non-manifold
edges, Euler characteristic), sampling surfaces uniformly by area, optionally
fitting proper Sim(3) alignment (Umeyama with ``det(R) == +1``), and reporting
bidirectional surface error metrics (Chamfer, Hausdorff, F-scores).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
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


def _load_ascii_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines or lines[0].strip() != "ply":
        raise ValueError("PLY file must start with 'ply'")

    fmt_seen = False
    elements: list[tuple[str, int, list[tuple[str, str]]]] = []
    cur_elem: str | None = None
    header_end = -1

    for idx, raw_line in enumerate(lines[1:], start=1):
        line = raw_line.strip()
        if not line or line.startswith("comment ") or line.startswith("obj_info "):
            continue
        parts = line.split()
        cmd = parts[0]
        if cmd == "format":
            if len(parts) < 3 or parts[1] != "ascii":
                raise ValueError("only ASCII PLY format is supported")
            fmt_seen = True
        elif cmd == "element":
            if len(parts) != 3:
                raise ValueError(f"PLY header line {idx + 1}: invalid element declaration")
            try:
                count = int(parts[2])
            except ValueError as exc:
                raise ValueError(f"PLY header line {idx + 1}: invalid element count") from exc
            if count < 0:
                raise ValueError(f"PLY header line {idx + 1}: negative element count")
            cur_elem = parts[1]
            elements.append((cur_elem, count, []))
        elif cmd == "property":
            if cur_elem is None or len(parts) < 3:
                raise ValueError(f"PLY header line {idx + 1}: invalid property declaration")
            if parts[1] == "list":
                if len(parts) < 5:
                    raise ValueError(f"PLY header line {idx + 1}: invalid list property")
                elements[-1][2].append(("list", parts[-1]))
            else:
                elements[-1][2].append(("scalar", parts[-1]))
        elif cmd == "end_header":
            header_end = idx
            break

    if not fmt_seen or header_end < 0:
        raise ValueError("PLY file missing ASCII format or end_header")

    body_idx = header_end + 1
    vertices: list[tuple[float, float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    found_vertex = False
    found_face = False

    for elem_name, count, props in elements:
        if body_idx + count > len(lines):
            raise ValueError(f"PLY truncated while reading element {elem_name!r}")
        elem_lines = lines[body_idx:body_idx + count]
        body_idx += count

        if elem_name == "vertex":
            found_vertex = True
            prop_names = [name for kind, name in props if kind == "scalar"]
            if len(prop_names) != len(props):
                raise ValueError("PLY vertex element cannot contain list properties")
            try:
                ix = prop_names.index("x")
                iy = prop_names.index("y")
                iz = prop_names.index("z")
            except ValueError as exc:
                raise ValueError("PLY vertex element missing x/y/z properties") from exc
            for row_offset, raw_row in enumerate(elem_lines):
                tokens = raw_row.split()
                if len(tokens) < len(prop_names):
                    raise ValueError(f"PLY vertex row {row_offset} has too few columns")
                try:
                    vx, vy, vz = float(tokens[ix]), float(tokens[iy]), float(tokens[iz])
                except ValueError as exc:
                    raise ValueError(f"PLY vertex row {row_offset} has non-numeric coordinate") from exc
                if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz)):
                    raise ValueError(f"PLY vertex row {row_offset} is non-finite")
                vertices.append((vx, vy, vz))
        elif elem_name == "face":
            found_face = True
            if len(props) != 1 or props[0][0] != "list":
                raise ValueError("PLY face element must declare a single list property")
            for row_offset, raw_row in enumerate(elem_lines):
                tokens = raw_row.split()
                if not tokens:
                    raise ValueError(f"PLY face row {row_offset} is empty")
                try:
                    n_corners = int(tokens[0])
                except ValueError as exc:
                    raise ValueError(f"PLY face row {row_offset}: invalid vertex count") from exc
                if n_corners < 3 or len(tokens) < 1 + n_corners:
                    raise ValueError(f"PLY face row {row_offset}: invalid face corner count")
                corners: list[int] = []
                for tok in tokens[1:1 + n_corners]:
                    try:
                        c_idx = int(tok)
                    except ValueError as exc:
                        raise ValueError(f"PLY face row {row_offset}: invalid vertex index") from exc
                    corners.append(c_idx)
                v0 = corners[0]
                for k in range(1, len(corners) - 1):
                    triangles.append((v0, corners[k], corners[k + 1]))

    if not found_vertex or not found_face or not vertices or not triangles:
        raise ValueError("PLY mesh is missing vertices or faces")
    return _validate_mesh_arrays(vertices, triangles)


def load_mesh(path, *, units: str = "m") -> tuple[np.ndarray, np.ndarray]:
    """Load an ASCII ``.ply``, ``.obj``, or ``.npz`` mesh with unit scaling."""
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
        verts, tris = _load_ascii_ply(mesh_path)
    else:
        raise ValueError(f"unsupported mesh file extension {suffix!r}")

    if scale != 1.0:
        verts = verts * scale
    return verts, tris


def mesh_topology_facts(vertices, triangles) -> dict:
    """Compute geometric extents and edge-manifold topology facts for a mesh."""
    verts, tris = _validate_mesh_arrays(vertices, triangles)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    surface_area = float(areas.sum())

    bbox_min = verts.min(axis=0)
    bbox_max = verts.max(axis=0)
    bbox_size = bbox_max - bbox_min

    e01 = np.sort(tris[:, [0, 1]], axis=1)
    e12 = np.sort(tris[:, [1, 2]], axis=1)
    e20 = np.sort(tris[:, [2, 0]], axis=1)
    edges = np.vstack((e01, e12, e20))
    unique_edges, counts = np.unique(edges, axis=0, return_counts=True)

    n_vertices = int(len(verts))
    n_edges = int(len(unique_edges))
    n_triangles = int(len(tris))
    boundary_edges = int(np.count_nonzero(counts == 1))
    non_manifold_edges = int(np.count_nonzero(counts >= 3))
    is_watertight = bool(boundary_edges == 0 and non_manifold_edges == 0 and n_triangles > 0)

    return {
        "n_vertices": n_vertices,
        "n_edges": n_edges,
        "n_triangles": n_triangles,
        "surface_area": surface_area,
        "bbox_min": bbox_min.tolist(),
        "bbox_max": bbox_max.tolist(),
        "bbox_size": bbox_size.tolist(),
        "boundary_edges": boundary_edges,
        "non_manifold_edges": non_manifold_edges,
        "is_watertight": is_watertight,
        "euler_characteristic": int(n_vertices - n_edges + n_triangles),
    }


def sample_mesh_surface(vertices, triangles, n_samples: int, seed: int = 0) -> np.ndarray:
    """Deterministically sample ``n_samples`` points uniformly by triangle area."""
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
    return pts.astype(np.float64)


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
    dst_sq = np.sum(dst * dst, axis=1)
    n = len(src)
    indices = np.empty(n, dtype=np.int64)
    dists = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        block = src[start:end]
        block_sq = np.sum(block * block, axis=1, keepdims=True)
        d2 = np.maximum(block_sq + dst_sq[None, :] - 2.0 * (block @ dst.T), 0.0)
        nn = np.argmin(d2, axis=1)
        indices[start:end] = nn
        dists[start:end] = np.linalg.norm(block - dst[nn], axis=1)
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

    truth_topo = mesh_topology_facts(tv, tf)
    recon_topo = mesh_topology_facts(rv, rf)

    same_mesh = (
        tv.shape == rv.shape
        and tf.shape == rf.shape
        and np.array_equal(tv, rv)
        and np.array_equal(tf, rf)
    )
    truth_pts = sample_mesh_surface(tv, tf, n_samples, seed=seed)
    recon_pts = sample_mesh_surface(rv, rf, n_samples, seed=seed if same_mesh else seed + 1)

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

    _, d_t2r = _nearest_indices_and_dists(truth_pts, recon_pts_eval)
    _, d_r2t = _nearest_indices_and_dists(recon_pts_eval, truth_pts)

    chamfer_l1_m = 0.5 * (float(np.mean(d_t2r)) + float(np.mean(d_r2t)))
    chamfer_l2_m = 0.5 * (float(np.mean(d_t2r ** 2)) + float(np.mean(d_r2t ** 2)))
    hausdorff_p95_m = max(float(np.quantile(d_t2r, 0.95)), float(np.quantile(d_r2t, 0.95)))
    hausdorff_max_m = max(float(np.max(d_t2r)), float(np.max(d_r2t)))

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

    t_size = np.asarray(truth_topo["bbox_size"], dtype=np.float64)
    r_size = rv_eval.max(axis=0) - rv_eval.min(axis=0)
    t_diag = float(np.linalg.norm(t_size))
    r_diag = float(np.linalg.norm(r_size))
    bbox_ratio = {
        axis: (float(r_size[i] / t_size[i]) if t_size[i] > 1e-12 else None)
        for i, axis in enumerate(("x", "y", "z"))
    }
    bbox_ratio["diag"] = float(r_diag / t_diag) if t_diag > 1e-12 else None

    return {
        "schema": SCHEMA_VERSION,
        "n_samples": n_samples,
        "seed": seed,
        "truth_to_recon": _dist_summary(d_t2r),
        "recon_to_truth": _dist_summary(d_r2t),
        "chamfer_l1_m": chamfer_l1_m,
        "chamfer_l2_m": chamfer_l2_m,
        "hausdorff_p95_m": hausdorff_p95_m,
        "hausdorff_max_m": hausdorff_max_m,
        "f_scores": f_scores,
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
