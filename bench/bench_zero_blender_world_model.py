"""Benchmark a verified Atta delivery through world replay and multiview truth.

Synthetic mode needs Python and NumPy. The optional external CLI builds the
same box from Spec v3. Both modes use a synthetic box sweep. The 3D comparison
measures supply fidelity to the delivered tessellation. No camera reconstruction
or rigid-body simulation is performed.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BRIDGE_ROOT = ROOT / "bridges" / "blender"
sys.path[:0] = [str(ROOT), str(BRIDGE_ROOT)]

from bridges.atta.priors import build_prior_worldstate, facts_to_entity_prior, load_strict_json
from tools.reconstruct import evaluate_mesh_3d, evaluate_truth_assets, zero_blender_truth
from wm_bridge import world_atta
from wm_bridge.atta_motion import export_motion_oracle
from wm_bridge.atta_receipt import verify_atta_receipt
from wm_bridge.atta_supply import supply_from_atta
from lingshu.world import mesh3d
from lingshu.world.world_model import UnifiedWorldModel


SCHEMA = "lingshu.zero_blender_world_eval/1"
MODES = ("synthetic", "atta-cli")
SIZE_MM = (120, 80, 60)
VIEWS = 6
WIDTH, HEIGHT = 96, 72


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(data):
    return json.dumps(data, allow_nan=False, indent=2, sort_keys=True) + "\n"


def _write_json(path, data):
    path.write_text(_json(data), encoding="utf-8", newline="\n")


def _synthetic_delivery(root):
    """Write the same Z-up box as the live spec, with outward triangle winding."""
    x, y, z = SIZE_MM
    corners = [(-x / 2, -y / 2), (x / 2, -y / 2), (x / 2, y / 2), (-x / 2, y / 2)]
    vertices = [(a, b, h) for h in (0, z) for a, b in corners]
    faces = [(1, 4, 3), (1, 3, 2), (5, 6, 7), (5, 7, 8),
             (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6),
             (3, 4, 8), (3, 8, 7), (4, 1, 5), (4, 5, 8)]
    lines = ["o model", *("v %g %g %g" % v for v in vertices),
             *("f %d %d %d" % f for f in faces)]
    obj = ("\n".join(lines) + "\n").encode("utf-8")
    delivery = root / "delivery"
    delivery.mkdir()
    (delivery / "model.obj").write_bytes(obj)
    model = {
        "model_id": "synthetic-slider", "material": "steel", "units": "mm",
        "spec_hash": hashlib.sha256((root / "spec.json").read_bytes()).hexdigest(),
        "mesh_hash": hashlib.sha256(obj).hexdigest(),
    }
    _write_json(delivery / "verify.json", {**model, "verdict": "pass"})
    _write_json(delivery / "model_manifest.json", {
        **model, "schema": "atta.deliver/v3", "method": "atta.deliver/v3",
        "verify": {"verdict": "pass", "receipt": "verify.json"},
        "files": [{"format": "obj", "path": "model.obj", "bytes": len(obj),
                   "sha256": model["mesh_hash"], "units": "mm", "ok": True}],
        "errors": [],
    })
    _write_json(root / "facts.json", {
        **model, "method": "atta.facts/v1", "name": "slider", "verdict": "pass",
        "bbox_mm": {"min": vertices[0], "max": vertices[6],
                    "center": [0, 0, z / 2], "size": SIZE_MM},
        "volume_mm3": x * y * z, "area_mm2": 2 * (x * y + y * z + z * x),
        "closed": True, "genus": 0, "components": 1, "euler": 2,
        "boundary_edges": 0, "non_manifold_edges": 0,
        "n_vertices": len(vertices), "n_tris": len(faces), "exact": False,
    })


def _live_delivery(root, python):
    """Keep the external model store and command envelopes private to this run."""
    with tempfile.TemporaryDirectory(dir=root) as home:
        env = dict(os.environ, ATTA_BLENDER="__nonexistent__", ATTA_HOME=home)

        def invoke(command, *args):
            proc = subprocess.run(
                [python, "-I", "-B", "-X", "utf8", "-m", "atta", "--json", command, *args],
                cwd=root, env=env, capture_output=True, text=True, encoding="utf-8", timeout=90,
            )
            if proc.returncode and not proc.stdout:
                raise RuntimeError(f"Atta {command} failed ({proc.returncode}): {proc.stderr.strip()}")
            # Use the bridge's duplicate-key and finite-number checks on CLI output too.
            reply = Path(home) / "reply.json"
            reply.write_text(proc.stdout, encoding="utf-8")
            envelope = load_strict_json(reply)
            if proc.returncode or envelope.get("ok") is not True:
                raise RuntimeError(f"Atta {command} failed: {envelope.get('error')}")
            data = envelope.get("data")
            _require(isinstance(data, dict) and data.get("status") == "ok",
                     f"Incomplete Atta {command} result")
            return data

        built = invoke("model", "--op", "build", "--spec-file", str(root / "spec.json"))
        model_id = built.get("model_id")
        _require(isinstance(model_id, str) and model_id.strip(), "Missing Atta model ID")
        inspected = invoke("inspect", "--model-id", model_id)
        _require(inspected.get("model_id") == model_id and
                 isinstance(inspected.get("model"), dict) and
                 isinstance(inspected.get("facts"), dict) and
                 isinstance(inspected.get("verify"), dict) and
                 inspected["verify"].get("verdict") == "pass", "Invalid Atta inspection")
        _write_json(root / "facts.json", {
            "model": inspected["model"], "facts": inspected["facts"],
            "verdict": inspected["verify"]["verdict"],
        })
        delivered = invoke("deliver", "--model-id", model_id, "--formats", "obj",
                           "--outdir", str(root / "delivery"), "--name", "model")
        _require(delivered.get("model_id") == model_id, "Atta model ID changed during delivery")


def _supply_zbuffer(root, mode, atta_python):
    start = time.perf_counter()
    _write_json(root / "spec.json", {
        "schema": "atta.spec/v3", "name": "slider", "material": "steel", "quality": "draft",
        "model": {"kind": "graph", "units": "mm", "output": "body", "features": [
            {"id": "body", "op": "box", "args": {"size": SIZE_MM, "center": [0, 0, SIZE_MM[2] / 2]}},
        ]},
    })
    if mode == "synthetic":
        _synthetic_delivery(root)
    else:
        _live_delivery(root, atta_python)

    delivery = root / "delivery"
    verified = verify_atta_receipt(delivery)
    _require(verified["verdict"] == "pass" and verified["verified_file_count"] >= 1,
             "Unverified Atta delivery")
    supply = supply_from_atta(delivery, root / "supply")
    receipt = load_strict_json(supply["receipt_path"])
    geom, output = receipt["geometry"], receipt["output"]
    _require(output["units"] == "m" and output["axes"] == "z-up", "Expected Z-up metric OBJ")
    _require(geom["watertight"] and geom["outward_oriented"], "Invalid supply topology")
    _require(Path(supply["mtl_path"]).is_file(), "Missing supply material")

    # The mesh loader registers by category. Remove only this run's entry.
    key = f"zero-blender-{root.name}"
    try:
        reg = mesh3d.register_mesh(key, supply["obj_path"], supply["mtl_path"], axis_swap=True)
        mesh = mesh3d.MESH_LIBRARY[key]
    finally:
        mesh3d.MESH_LIBRARY.pop(key, None)
    dropped = geom["parse_stats"]["degenerate_dropped"] + reg["dropped"]
    lo, hi = mesh.bounds()
    size_y_up = [b - a for a, b in zip(lo, hi)]
    # A pinhole at the origin looking along +Z. Submit both front and back
    # surfaces so the nearest depth at the center exercises the depth test.
    cam = SimpleNamespace(cx=0.0, cy=0.0, cz=0.0, to_camera=lambda p: p, focal=lambda w: w)
    zb = mesh3d.ZBuffer(WIDTH, HEIGHT)
    stats = {}
    distance = 0.3
    mesh3d.render_mesh_bitmap(mesh, (0, 0, distance), cam, zb.w, zb.h, zb.depth, zb.color,
                              cull=False, stats=stats)
    pixels = sum(depth > 0 for depth in zb.depth)
    inv_z = zb.depth_at(zb.w // 2, zb.h // 2)
    _require(math.isfinite(inv_z) and inv_z > 0, "No finite Z-buffer depth at the box center")
    front_z = distance - geom["size_m"][1] / 2  # source Y becomes viewer -Z
    return {
        "receipt_status": verified["status"], "verdict": verified["verdict"],
        "verified_files": verified["verified_file_count"], "obj_sha256": output["obj_sha256"],
        "vertices": reg["verts"], "faces": reg["tris"], "dropped_faces": dropped,
        "rendered_pixels": pixels, "center_depth_m": 1 / inv_z, "watertight_supply": geom["watertight"],
        "size_m": geom["size_m"], "size_y_up_m": size_y_up, "center_y_up_m": list(reg["recenter_offset"]),
        "passed": (dropped == 0 and math.isclose(1 / inv_z, front_z, abs_tol=1e-6) and
                   reg["tris"] == geom["faces"] and stats["kept"] == reg["tris"] and
                   reg["verts"] == geom["vertices"] and stats["pixels_shaded"] >= pixels > 0),
        "elapsed_s": time.perf_counter() - start,
    }, verified


def _box_sweep(size_m):
    """Translate one copy past a fixed stop. A third copy stays clear of both."""
    x, y, z = (s * 1000 for s in size_m)
    offsets = [(1.5 * (t - 4) + 0.25) * x for t in range(9)]

    def pose(dx, dy):
        return {"translate_mm": [dx, dy, 0], "rotate_deg": [0, 0, 0]}

    frames, collisions = [], []
    for tick, dx in enumerate(offsets):
        overlap = x - abs(dx)
        frames.append({
            "step": tick, "value": dx, "status": "ok", "worst_residual_mm": 0,
            "has_collision": overlap > 0, "min_clearance_mm": min(y, max(0, -overlap)),
            "poses": {"slider": pose(dx, 0), "stop": pose(0, 0), "guide": pose(0, 2 * y)},
        })
        if overlap > 0:
            collisions.append({"step": tick, "value": dx, "collisions": [
                {"a": "slider", "b": "stop", "volume_mm3": overlap * y * z, "reliable": True},
            ]})
    return {
        "schema": "atta.assembly.motion/v1", "steps": len(frames), "frames": frames,
        "ok": not collisions, "has_dynamic_collision": bool(collisions),
        "collision_frames": collisions, "min_swept_clearance_mm": 0,
        "swept_envelope_mm": {"min_mm": [offsets[0] - x / 2, -y / 2, 0],
                              "max_mm": [offsets[-1] + x / 2, 2.5 * y, z],
                              "size_mm": [offsets[-1] - offsets[0] + x, 3 * y, z]},
    }


def _kinematic_oracle(root, size_m):
    start = time.perf_counter()
    sweep = _box_sweep(size_m)
    _write_json(root / "motion.json", sweep)
    report = export_motion_oracle(root / "motion.json", root / "oracle", driver_unit="mm",
                                  delivery_dir=root / "delivery")["report"]
    scene = world_atta.load_scene(root / "oracle")
    ticks, entities = world_atta.ticks(scene), scene["entities"]
    _require(scene["schema"] == "wm_bridge.oracle/1" and
             scene["scene"]["motion"] == report["motion"] == "kinematic_sweep" and
             ticks == list(range(sweep["steps"])) and entities == report["parts"],
             "Incomplete kinematic oracle")
    model = UnifiedWorldModel(size=8, seed=42)
    model.set_coord_frame("world")
    total = hits = point_hits = 0
    errors = []
    events = []
    for tick in ticks:
        obs = world_atta.as_observations(scene, tick=tick)
        collision = sweep["frames"][tick]["has_collision"]
        partners = {o["eid"]: o["oracle"]["colliding_with"] for o in obs}
        expected = {"guide": [], "slider": ["stop"] if collision else [],
                    "stop": ["slider"] if collision else []}
        _require(partners == expected and all(
            o["has_collision"] is collision and o["part_in_collision"] is bool(partners[o["eid"]])
            for o in obs), f"Collision attribution mismatch at tick {tick}")
        if collision:
            events.append({"tick": tick, "partners": partners})

        # Score the previous forecast before issuing the next one.
        model.perceive(obs, tool="world-atta", tick=tick)
        if tick:
            score = model.verify()
            _require(score["tick"] == tick and not score.get("stale_observation") and
                     score["pending"] == 0 and score["total"] == len(entities),
                     f"Missing future verification at tick {tick}")
            # hits counts bounds. The point numerator drives both reported hit rates.
            _require(score["hit_rate"] == score["point_hit_rate"] ==
                     round(score["point_hits"] / score["total"], 4),
                     f"Inconsistent point hit rate at tick {tick}")
            total += score["total"]
            hits += score["hits"]
            point_hits += score["point_hits"]
            errors.extend(d["distance"] for d in score["details"])
        if tick < ticks[-1]:
            forecast = model.generate(horizon=1)["predictions"]
            _require(sorted(forecast) == entities and
                     all(p["target_tick"] == tick + 1 for p in forecast.values()),
                     f"Missing next-tick prediction at tick {tick}")

    _require(len(errors) == total > 0 and report["collision_steps"] == [e["tick"] for e in events],
             "Oracle report and replay disagree")
    cleared = bool(events) and events[-1]["tick"] < ticks[-1]
    return {
        "motion": report["motion"], "motion_source": "synthetic_box_sweep",
        "ticks": len(ticks), "entities": len(entities), "oracle_sha256": report["oracle_sha256"],
        "total": total, "hits": hits, "point_hits": point_hits, "bound_coverage": hits / total,
        "hit_rate": point_hits / total, "point_hit_rate": point_hits / total,
        "max_point_error_m": max(errors), "mean_point_error_m": math.fsum(errors) / total,
        "point_threshold_m": model.hit_threshold,
        "collision_events": len(events), "collision_attribution": events,
        "has_collision": report["has_dynamic_collision"], "cleared": cleared,
        "passed": (total == point_hits == hits and report["has_dynamic_collision"] and cleared),
        "elapsed_s": time.perf_counter() - start,
    }


def _geometry_prior(root, supply, verified):
    start = time.perf_counter()
    entity = facts_to_entity_prior(load_strict_json(root / "facts.json"), mesh_ref="supply/mesh.obj")
    evidence = entity["evidence"]
    _require(evidence["kind"] == "prior" and entity["attrs"]["synthetic"] is True,
             "Metrology must remain a synthetic prior")
    _require(all(evidence["provenance"][0][key] == verified[key]
                 for key in ("model_id", "spec_hash", "mesh_hash")),
             "Prior and delivery describe different assets")
    geometry = entity["geometry"]
    _require(np.allclose(geometry["size"], supply["size_y_up_m"], atol=1e-6, rtol=0) and
             np.allclose(geometry["center"], supply["center_y_up_m"], atol=1e-6, rtol=0),
             "Prior and mesh bounds disagree")
    metrology = entity["attrs"]["metrology"]
    _require(metrology["closed"] and metrology["n_tris"] == supply["faces"] and
             math.isclose(metrology["volume_m3"], math.prod(supply["size_m"]), abs_tol=1e-9),
             "Metrology disagrees with the supplied box")
    state = build_prior_worldstate([entity])
    stats = state["stats"]
    _write_json(root / "worldstate.json", state)
    return {
        "eid": entity["eid"], "evidence_kind": evidence["kind"],
        "synthetic": entity["attrs"]["synthetic"],
        "n_entities": stats["n_entities"], "n_observed": stats["n_observed"],
        "n_prior": stats["n_prior"], "worldstate_hash": state["hash"],
        "passed": (state["schema"] == "worldstate/1" and state["hash"].startswith("sha256:") and
                   stats["n_observed"] == 0 and stats["n_prior"] == stats["n_entities"] >= 1),
        "elapsed_s": time.perf_counter() - start,
    }


def _raycast_depth(camera, vertices, triangles):
    """Two-sided Moller-Trumbore in world space, vectorized over pinhole rays.

    All rays share one origin. Keep the directions unnormalized so t is camera Z.
    """
    rays = evaluate_truth_assets.camera_rays(camera).astype(np.float64)
    origin, directions = rays[0, 0, :3], rays[:, :, 3:]
    depth = np.full(directions.shape[:2], np.inf)
    for a, b, c in vertices[triangles]:
        e1, e2 = b - a, c - a
        p = np.cross(directions, e2)
        det = p @ e1
        inv = np.divide(1.0, det, out=np.zeros_like(det), where=np.abs(det) > 1e-12)
        offset = origin - a
        q = np.cross(offset, e1)
        u = (p @ offset) * inv
        v = (directions @ q) * inv
        t = (e2 @ q) * inv
        hit = (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
        np.minimum(depth, t, out=depth, where=hit)
    return depth


def _score_view(root, camera, vertices, triangles):
    png = (root / "images" / camera["image"]).read_bytes()
    _require(png.startswith(b"\x89PNG\r\n\x1a\n"), "Missing RGBA PNG signature")
    with np.load(root / camera["depth"], allow_pickle=False) as data:
        depth, mask = data["depth_z"], data["mask"]
    hits = _raycast_depth(camera, vertices, triangles)
    _require(depth.shape == mask.shape == hits.shape and np.isin(mask, (0, 1)).all(),
             "Invalid depth or foreground mask")
    rendered = mask.astype(bool)
    _require(np.all(np.isfinite(depth[rendered]) & (depth[rendered] > 0)),
             "Invalid foreground depth")
    traced = np.isfinite(hits)
    common = rendered & traced
    _require(common.any(), "No shared foreground for depth evaluation")
    iou = int(common.sum()) / int((rendered | traced).sum())
    errors = evaluate_truth_assets._summary(np.abs(hits[common] - depth[common]))
    return {
        "image": camera["image"], "png_sha256": hashlib.sha256(png).hexdigest(),
        "rendered_foreground_pixels": int(rendered.sum()), "mesh_hit_pixels": int(traced.sum()),
        "foreground_iou": iou, "abs_z_error_m": errors,
    }


def _multiview_3d_eval(root, verified):
    start = time.perf_counter()
    source, = [row for row in verified["files"] if row["format"] == "obj"]
    truth_v, truth_f = zero_blender_truth.load_obj_mesh(
        source["path"], units=source.get("units") or verified["units"])
    supplied_v, supplied_f = zero_blender_truth.load_obj_mesh(root / "supply/mesh.obj", units="m")

    # The scene generator calls render_mesh_view and writes RGBA, depth, mask,
    # camera matrices and a metric mesh. Score the actual artifacts on disk.
    zero_blender_truth.generate_truth_scene(
        supplied_v, supplied_f, root, scene_id="slider", views=VIEWS, width=WIDTH, height=HEIGHT,
        arc_radians=math.pi * (1 - 1 / VIEWS),
    )
    cameras = load_strict_json(root / "truth/cameras.json")["cameras"]
    _require(len(cameras) == len({cam["image"] for cam in cameras}) == VIEWS,
             "Incomplete camera set")
    rows = [_score_view(root, camera, truth_v, truth_f) for camera in cameras]
    min_iou = min(r["foreground_iou"] for r in rows)
    max_err = max(r["abs_z_error_m"]["median"] for r in rows)

    # Supply canonicalizes face order. Preserve winding and match that order so
    # the evaluator uses paired surface samples for exactly identical meshes.
    truth_f = np.array(sorted(min((a, b, c), (b, c, a), (c, a, b)) for a, b, c in truth_f))
    mesh_v, mesh_f = evaluate_mesh_3d.load_mesh(root / "truth/mesh.npz")
    pair = evaluate_mesh_3d.evaluate_mesh_pair(
        truth_v, truth_f, mesh_v, mesh_f, n_samples=128, seed=0, align="sim3",
    )
    topo = pair["topology"]["recon"]
    watertight = topo["is_watertight"] and pair["topology"]["truth"]["is_watertight"]
    chamfer, hausdorff = pair["chamfer_l1_m"], pair["hausdorff_max_m"]
    scale = pair["alignment"]["scale"]
    return {
        "views": len(rows), "per_view": rows, "min_iou": min_iou, "max_median_err_m": max_err,
        "comparison": "delivery_obj_vs_supplied_truth_mesh", "surface_samples": pair["n_samples"],
        "chamfer_l1_m": chamfer, "hausdorff_m": hausdorff,
        "alignment": pair["alignment"]["mode"], "sim3_scale": scale,
        "watertight": watertight, "euler_characteristic": topo["euler_characteristic"],
        "passed": (min_iou >= 0.99 and max_err <= 1e-3 and watertight and
                   topo["euler_characteristic"] == 2 and math.isclose(scale, 1.0, abs_tol=1e-6) and
                   0 <= chamfer <= 1e-4 and 0 <= hausdorff <= 1e-3),
        "elapsed_s": time.perf_counter() - start,
    }


def _run_once(root, mode, atta_python):
    supply, verified = _supply_zbuffer(root, mode, atta_python)
    return {
        "stage_1_supply_zbuffer": supply,
        "stage_2_kinematic_oracle": _kinematic_oracle(root, supply["size_m"]),
        "stage_3_geometry_prior": _geometry_prior(root, supply, verified),
        "stage_4_multiview_3d_eval": _multiview_3d_eval(root, verified),
    }


def run_benchmark(mode: str = "synthetic", *, atta_python: str | Path | None = None,
                  workdir: str | Path | None = None, repeats: int = 1) -> dict:
    """Run in fresh directories, retaining artifacts under workdir when supplied.

    Timings are cumulative across repeats. All other stage readings must match.
    """
    _require(mode in MODES, f"Unsupported mode {mode!r}")
    _require(type(repeats) is int and repeats > 0, "--repeats must be a positive integer")
    if mode == "atta-cli":
        _require(atta_python, "--atta-python is required for --mode atta-cli")
        executable = shutil.which(os.fspath(atta_python))
        _require(executable, "Cannot find --atta-python executable")
        atta_python = os.path.abspath(executable)

    start = time.perf_counter()
    stages = {}
    elapsed = {}
    with (tempfile.TemporaryDirectory() if workdir is None else nullcontext(workdir)) as base:
        base = Path(base).resolve()
        base.mkdir(parents=True, exist_ok=True)
        for index in range(repeats):
            root = Path(tempfile.mkdtemp(prefix=f"run-{index + 1:03}-", dir=base))
            current = _run_once(root, mode, atta_python)
            for name, metrics in current.items():
                elapsed[name] = elapsed.get(name, 0.0) + metrics.pop("elapsed_s")
                if index and metrics != stages[name]:
                    raise RuntimeError(f"Non-deterministic {name} on repeat {index + 1}")
            stages = current
    for name, metrics in stages.items():
        metrics["elapsed_s"] = elapsed[name]
    supply, oracle, prior, truth = stages.values()
    summary = {
        "dropped_faces": supply["dropped_faces"], "hit_rate": oracle["hit_rate"],
        "total_verified": oracle["total"], "n_observed": prior["n_observed"],
        "min_iou": truth["min_iou"], "max_median_err_m": truth["max_median_err_m"],
        "chamfer_l1_m": truth["chamfer_l1_m"], "hausdorff_m": truth["hausdorff_m"],
        "watertight": truth["watertight"], "total_elapsed_s": time.perf_counter() - start,
        "passed": all(row["passed"] for row in stages.values()),
    }
    result = {"schema": SCHEMA, "mode": mode, "repeats": repeats, "stages": stages,
              "summary": summary, "passed": summary["passed"]}
    _json(result)  # Enforce strict JSON for Python callers too.
    return result


def _table(result):
    supply, oracle, prior, truth = result["stages"].values()
    rows = [
        ("Supply / ZBuffer", supply,
         f"{supply['rendered_pixels']} pixels, {supply['dropped_faces']} dropped faces"),
        ("Kinematic oracle", oracle,
         f"{oracle['point_hits']}/{oracle['total']} point hits, collisions {oracle['collision_events']}"),
        ("Geometry prior", prior, f"{prior['n_prior']} prior, {prior['n_observed']} observed"),
        ("Multiview / 3D", truth,
         f"IoU {truth['min_iou']:.4f}, depth {truth['max_median_err_m']:.3g} m, "
         f"Chamfer {truth['chamfer_l1_m']:.3g} m"),
    ]
    lines = [f"Zero-Blender world evaluation ({result['mode']}, repeats={result['repeats']})",
             f"{'Stage':<20} {'Result':<6} {'Time (s)':>9}  Measurements"]
    for label, metrics, readings in rows:
        status = "PASS" if metrics["passed"] else "FAIL"
        lines.append(f"{label:<20} {status:<6} {metrics['elapsed_s']:9.4f}  {readings}")
    status = "PASS" if result["passed"] else "FAIL"
    lines.append(f"{'Total':<20} {status:<6} {result['summary']['total_elapsed_s']:9.4f}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="synthetic")
    parser.add_argument("--atta-python", help="Python executable with Atta installed for atta-cli mode")
    parser.add_argument("--workdir", type=Path, help="Retain each run in a new subdirectory here")
    parser.add_argument("--repeats", type=int, default=1, help="Check identical results across runs")
    parser.add_argument("--output", type=Path, help="Write the complete JSON report")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of the table")
    args = parser.parse_args(argv)
    try:
        result = run_benchmark(args.mode, atta_python=args.atta_python,
                               workdir=args.workdir, repeats=args.repeats)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            _write_json(args.output, result)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))
    sys.stdout.write(_json(result) if args.json else _table(result) + "\n")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
