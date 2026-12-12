"""Tests for zero-Blender multi-view truth renderer and 3D mesh evaluator."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import zlib

import numpy as np
import pytest


def _load_tool(name):
    # Resolve from this checkout without relying on cwd or changing sys.path.
    path = Path(__file__).resolve().parents[1] / "tools" / "reconstruct" / (name + ".py")
    spec = importlib.util.spec_from_file_location("_test_" + name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


em3 = _load_tool("evaluate_mesh_3d")
eta = _load_tool("evaluate_truth_assets")
zbt = _load_tool("zero_blender_truth")


REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_unit_cube(scale: float = 1.0, offset=(0.0, 0.0, 0.0)):
    ox, oy, oz = offset
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    verts = verts * scale + np.array([ox, oy, oz], dtype=np.float64)
    tris = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return verts, tris


def _independent_world_raycast(rays_hw6: np.ndarray, vertices: np.ndarray, triangles: np.ndarray):
    """Independent Möller-Trumbore world-space raycast for cross-checking depth_z."""
    h, w, _ = rays_hw6.shape
    origins = rays_hw6[:, :, :3].reshape(-1, 3).astype(np.float64)
    dirs = rays_hw6[:, :, 3:].reshape(-1, 3).astype(np.float64)
    best_t = np.full(len(origins), np.inf, dtype=np.float64)
    tol = -1e-9

    for tri in triangles:
        v0, v1, v2 = vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]
        e1 = v1 - v0
        e2 = v2 - v0
        pvec = np.cross(dirs, e2[None, :])
        det = np.einsum("ij,j->i", pvec, e1)
        valid = np.abs(det) > 1e-12
        inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)
        tvec = origins - v0[None, :]
        u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
        qvec = np.cross(tvec, e1[None, :])
        v = np.einsum("ij,ij->i", dirs, qvec) * inv_det
        t = np.einsum("ij,j->i", qvec, e2) * inv_det
        hit = valid & (u >= tol) & (v >= tol) & (u + v <= 1.0 - tol) & (t > 1e-6)
        closer = hit & (t < best_t)
        best_t[closer] = t[closer]

    mask = np.isfinite(best_t).reshape(h, w)
    depth = np.where(mask, best_t.reshape(h, w), np.nan)
    return depth, mask


def test_load_obj_mesh_units_quads_and_fail_closed(tmp_path):
    obj_path = tmp_path / "quad.obj"
    obj_path.write_text(
        "# unit quad in mm\n"
        "v 0 0 0\n"
        "v 1000 0 0\n"
        "v 1000 1000 0\n"
        "v 0 1000 0\n"
        "f 1/1/1 2/2/1 3/3/1 4/4/1\n",
        encoding="utf-8",
    )
    verts_mm, tris_mm = zbt.load_obj_mesh(obj_path, units="mm")
    assert verts_mm.shape == (4, 3)
    assert tris_mm.shape == (2, 3)
    np.testing.assert_allclose(verts_mm.max(axis=0), [1.0, 1.0, 0.0])

    verts_m, _ = zbt.load_obj_mesh(obj_path, units="m")
    np.testing.assert_allclose(verts_m.max(axis=0), [1000.0, 1000.0, 0.0])

    with pytest.raises(ValueError, match="units"):
        zbt.load_obj_mesh(obj_path, units="cm")

    for bad_name, content in [
        ("nan.obj", "v 0 0 nan\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"),
        ("zero_idx.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2\n"),
        ("neg_idx.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf -1 2 3\n"),
        ("oob_idx.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4\n"),
        ("two_vert_face.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2\n"),
        ("empty_faces.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\n"),
    ]:
        bad_path = tmp_path / bad_name
        bad_path.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            zbt.load_obj_mesh(bad_path)


def test_write_rgba_png_pure_stdlib_roundtrip_and_guards(tmp_path):
    rgba = np.zeros((3, 4, 4), dtype=np.uint8)
    rgba[0, 0] = [10, 20, 30, 255]
    rgba[2, 3] = [200, 150, 100, 128]
    out_png = tmp_path / "nested" / "test.png"
    zbt.write_rgba_png(out_png, rgba)

    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    offset = 8
    chunks = {}
    while offset < len(raw):
        length = struct.unpack("!I", raw[offset:offset + 4])[0]
        tag = raw[offset + 4:offset + 8]
        data = raw[offset + 8:offset + 8 + length]
        crc = struct.unpack("!I", raw[offset + 8 + length:offset + 12 + length])[0]
        assert (zlib.crc32(tag + data) & 0xFFFFFFFF) == crc
        chunks[tag] = data
        offset += 12 + length

    w, h, bit_depth, color_type, *_ = struct.unpack("!IIBBBBB", chunks[b"IHDR"])
    assert (w, h, bit_depth, color_type) == (4, 3, 8, 6)
    scanlines = np.frombuffer(zlib.decompress(chunks[b"IDAT"]), dtype=np.uint8).reshape(3, 1 + 4 * 4)
    assert np.all(scanlines[:, 0] == 0)
    np.testing.assert_array_equal(scanlines[:, 1:].reshape(3, 4, 4), rgba)

    with pytest.raises(ValueError):
        zbt.write_rgba_png(tmp_path / "bad_shape.png", np.zeros((3, 4, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        zbt.write_rgba_png(tmp_path / "bad_dtype.png", np.zeros((3, 4, 4), dtype=np.float32))


def test_plane_calibration_and_tilted_mesh_match_camera_rays():
    cal = zbt.plane_depth_calibration(width=64, height=48)
    assert cal["truth_source"] == "zero-blender-pinhole-raycast/1"
    assert cal["iou"] == 1.0
    assert cal["median_abs_z_error_m"] <= 1e-5
    assert cal["pixel_center_offset"] == 0.5

    # Tilted wedge: z varies strongly across pixels so pixel-center (+0.5 vs 0.0) is tested.
    verts = np.array(
        [
            [-0.7, -0.6, -0.35],
            [0.8, -0.5, 0.45],
            [0.6, 0.7, -0.15],
            [-0.6, 0.6, 0.30],
            [0.0, 0.0, 0.85],
        ],
        dtype=np.float64,
    )
    tris = np.array(
        [[0, 1, 2], [0, 2, 3], [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        dtype=np.int32,
    )
    cam_from_world = zbt._look_at_cam_from_world(
        np.array([1.2, -2.1, 1.3], dtype=np.float64),
        np.array([0.05, 0.02, 0.15], dtype=np.float64),
    )
    camera = {
        "width": 64,
        "height": 48,
        "intrinsics": [[64.0, 0.0, 32.0], [0.0, 64.0, 24.0], [0.0, 0.0, 1.0]],
        "cam_from_world": cam_from_world.tolist(),
    }

    rgba, depth_z, mask = zbt.render_mesh_view(verts, tris, camera)
    rays = eta.camera_rays(camera)
    ref_depth, ref_mask = _independent_world_raycast(rays, verts, tris)

    fg = mask.astype(bool)
    assert fg.sum() > 100
    union = int(np.count_nonzero(fg | ref_mask))
    iou = float(np.count_nonzero(fg & ref_mask) / union)
    assert iou == 1.0

    err = np.abs(depth_z[fg].astype(np.float64) - ref_depth[fg])
    assert float(np.median(err)) <= 1e-6
    assert float(np.quantile(err, 0.95)) <= 1e-5
    assert float(np.max(err)) <= 5e-5
    assert np.all(rgba[fg, 3] == 255)
    assert np.all(rgba[~fg, 3] == 0)
    assert np.all(np.isnan(depth_z[~fg]))

    # Triangle partially behind camera z <= 1e-6 should clip cleanly without NaNs or errors.
    straddle_v = np.array([[-1.0, -1.0, -0.5], [1.0, -1.0, 2.0], [0.0, 1.0, 2.0]], dtype=np.float64)
    straddle_f = np.array([[0, 1, 2]], dtype=np.int32)
    identity_cam = {
        "width": 32,
        "height": 24,
        "intrinsics": [[32.0, 0.0, 16.0], [0.0, 32.0, 12.0], [0.0, 0.0, 1.0]],
        "cam_from_world": np.hstack((np.eye(3), np.zeros((3, 1)))).tolist(),
    }
    _, s_depth, s_mask = zbt.render_mesh_view(straddle_v, straddle_f, identity_cam)
    assert np.any(s_mask == 1)
    assert np.all(s_depth[s_mask == 1] > 1e-6)

    # Reflected camera (det == -1) must fail closed.
    bad_cam = dict(camera)
    bad_pose = cam_from_world.copy()
    bad_pose[0, :3] *= -1.0
    bad_cam["cam_from_world"] = bad_pose.tolist()
    with pytest.raises(ValueError, match="det == \\+1"):
        zbt.render_mesh_view(verts, tris, bad_cam)


def test_generate_truth_scene_and_cli_fail_closed(tmp_path):
    verts, tris = _make_unit_cube(scale=0.5, offset=(-0.25, -0.25, 0.0))

    bad_dir = tmp_path / "should_not_exist"
    with pytest.raises(ValueError):
        zbt.generate_truth_scene(verts, tris, bad_dir, scene_id="bad_views", views=2)
    assert not bad_dir.exists()

    with pytest.raises(ValueError):
        zbt.generate_truth_scene(verts, tris, bad_dir, scene_id="../escape", views=3)
    assert not bad_dir.exists()

    scene_dir = tmp_path / "cube_scene"
    summary = zbt.generate_truth_scene(
        verts, tris, scene_dir, scene_id="unit-cube", views=5, width=64, height=48
    )
    assert summary["views"] == 5
    assert (scene_dir / "scene.json").is_file()
    assert (scene_dir / "truth/mesh.npz").is_file()
    assert (scene_dir / "truth/mesh.ply").is_file()

    cams_doc = json.loads((scene_dir / "truth/cameras.json").read_text(encoding="utf-8"))
    assert cams_doc["schema"] == "lingshu.independent-reconstruction-truth/1"
    assert cams_doc["pixel_center_offset"] == 0.5
    assert cams_doc["depth_semantics"] == "camera-forward z in meters"
    assert len(cams_doc["cameras"]) == 5

    for cam in cams_doc["cameras"]:
        r = np.asarray(cam["cam_from_world"], dtype=np.float64)[:, :3]
        assert abs(float(np.linalg.det(r)) - 1.0) < 1e-6
        assert (scene_dir / "images" / cam["image"]).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        with np.load(scene_dir / cam["depth"]) as dz:
            depth_z, mask = dz["depth_z"], dz["mask"]
            assert depth_z.dtype == np.float32
            assert np.all(depth_z[mask == 1] > 0)
            assert np.all(np.isnan(depth_z[mask == 0]))
        rays = eta.camera_rays(cam)
        ref_depth, ref_mask = _independent_world_raycast(rays, verts, tris)
        fg = mask.astype(bool)
        iou = float(np.count_nonzero(fg & ref_mask) / np.count_nonzero(fg | ref_mask))
        assert iou == 1.0
        assert float(np.max(np.abs(depth_z[fg] - ref_depth[fg]))) <= 1e-5

    # CLI check (rc=0 on valid OBJ, rc=2 on bad input)
    obj_file = tmp_path / "cube.obj"
    lines = [f"v {v[0]} {v[1]} {v[2]}" for v in verts] + [
        f"f {f[0] + 1} {f[1] + 1} {f[2] + 1}" for f in tris
    ]
    obj_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cli_out = tmp_path / "cli_scene"
    proc = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            "tools.reconstruct.zero_blender_truth",
            "--mesh",
            str(obj_file),
            "--output",
            str(cli_out),
            "--views",
            "3",
            "--width",
            "32",
            "--height",
            "24",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, proc.stderr
    assert (cli_out / "scene.json").is_file()

    bad_proc = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            "tools.reconstruct.zero_blender_truth",
            "--mesh",
            str(tmp_path / "missing.obj"),
            "--output",
            str(tmp_path / "never_created"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert bad_proc.returncode == 2


def test_mesh_loaders_topology_and_sampling(tmp_path):
    verts, tris = _make_unit_cube()
    scene_dir = tmp_path / "cube_truth"
    zbt.generate_truth_scene(verts, tris, scene_dir, scene_id="cube", views=3, width=32, height=24)

    v_npz, f_npz = em3.load_mesh(scene_dir / "truth/mesh.npz")
    v_ply, f_ply = em3.load_mesh(scene_dir / "truth/mesh.ply")
    np.testing.assert_allclose(v_npz, v_ply)
    np.testing.assert_array_equal(f_npz, f_ply)

    topo = em3.mesh_topology_facts(v_ply, f_ply)
    assert topo["n_vertices"] == 8
    assert topo["n_triangles"] == 12
    assert topo["boundary_edges"] == 0
    assert topo["non_manifold_edges"] == 0
    assert topo["is_watertight"] is True
    assert topo["euler_characteristic"] == 2
    assert topo["surface_area"] == pytest.approx(6.0)

    # Open mesh (missing one face)
    open_topo = em3.mesh_topology_facts(verts, tris[:-2])
    assert open_topo["is_watertight"] is False
    assert open_topo["boundary_edges"] == 4

    # Non-manifold edge (3 triangles sharing edge 0-1)
    nm_v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]], dtype=np.float64)
    nm_f = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]], dtype=np.int32)
    nm_topo = em3.mesh_topology_facts(nm_v, nm_f)
    assert nm_topo["non_manifold_edges"] == 1
    assert nm_topo["is_watertight"] is False

    # Area-weighted sampling: triangle 0 has area 10.0, triangle 1 has area 1.0
    s_v = np.array([[0, 0, 0], [10, 0, 0], [0, 2, 0], [20, 0, 0], [21, 0, 0], [20, 2, 0]], dtype=np.float64)
    s_f = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    pts_a = em3.sample_mesh_surface(s_v, s_f, 2200, seed=7)
    pts_b = em3.sample_mesh_surface(s_v, s_f, 2200, seed=7)
    np.testing.assert_array_equal(pts_a, pts_b)
    frac_big = float(np.mean(pts_a[:, 0] < 15.0))
    assert 0.88 < frac_big < 0.94

    # Binary PLY must be rejected fail-closed
    bin_ply = tmp_path / "binary.ply"
    bin_ply.write_text("ply\nformat binary_little_endian 1.0\nend_header\n", encoding="ascii")
    with pytest.raises(ValueError, match="ASCII PLY"):
        em3.load_mesh(bin_ply)


def test_umeyama_sim3_proper_rotation_and_mesh_eval(tmp_path):
    rng = np.random.default_rng(42)
    src = rng.normal(size=(50, 3))
    angle = math.radians(35.0)
    r_true = np.array(
        [
            [math.cos(angle), -math.sin(angle), 0.0],
            [math.sin(angle), math.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    scale_true = 2.3
    t_true = np.array([1.2, -0.7, 0.4], dtype=np.float64)
    dst = scale_true * (src @ r_true.T) + t_true

    fit = em3.umeyama_sim3(src, dst)
    assert fit["scale"] == pytest.approx(scale_true, rel=1e-6)
    assert abs(fit["det_r"] - 1.0) < 1e-6
    np.testing.assert_allclose(fit["rotation"], r_true, atol=1e-6)
    np.testing.assert_allclose(fit["translation"], t_true, atol=1e-6)

    # Reflection input: dst is mirror-reflected across Z=0; Umeyama must still enforce det(R) == +1!
    reflected = src @ np.diag([1.0, 1.0, -1.0])
    fit_refl = em3.umeyama_sim3(src, reflected)
    assert abs(fit_refl["det_r"] - 1.0) < 1e-6
    assert abs(float(np.linalg.det(fit_refl["rotation"])) - 1.0) < 1e-6

    # Evaluate identical mesh -> exact 0.0 error
    truth_v, truth_f = _make_unit_cube(scale=0.2, offset=(-0.1, -0.1, 0.0))
    self_eval = em3.evaluate_mesh_pair(truth_v, truth_f, truth_v, truth_f, n_samples=600)
    assert self_eval["schema"] == "lingshu.mesh-3d-eval/1"
    assert self_eval["chamfer_l1_m"] == 0.0
    assert self_eval["chamfer_l2_m"] == 0.0
    assert self_eval["hausdorff_max_m"] == 0.0
    assert self_eval["topology"]["truth"]["is_watertight"] is True

    # Scaled, rotated, translated, noisy copy: --align none fails, --align sim3 recovers
    recon_v = 3.0 * (truth_v @ r_true.T) + np.array([0.8, -0.4, 0.6]) + rng.normal(scale=0.0005, size=truth_v.shape)
    raw_eval = em3.evaluate_mesh_pair(truth_v, truth_f, recon_v, truth_f, n_samples=800, align="none")
    sim3_eval = em3.evaluate_mesh_pair(truth_v, truth_f, recon_v, truth_f, n_samples=800, align="sim3")
    assert raw_eval["chamfer_l1_m"] > 0.4
    assert raw_eval["bbox_ratio"]["diag"] > 2.5
    assert sim3_eval["alignment"]["mode"] == "sim3"
    assert abs(sim3_eval["alignment"]["det_r"] - 1.0) < 1e-6
    assert sim3_eval["alignment"]["scale"] == pytest.approx(1.0 / 3.0, rel=0.03)
    assert sim3_eval["chamfer_l1_m"] < 0.01
    assert sim3_eval["bbox_ratio"]["diag"] == pytest.approx(1.0, rel=0.03)

    # CLI check (rc=0 and rc=2)
    t_npz = tmp_path / "truth.npz"
    r_npz = tmp_path / "recon.npz"
    out_json = tmp_path / "eval.json"
    np.savez_compressed(t_npz, vertices=truth_v, triangles=truth_f)
    np.savez_compressed(r_npz, vertices=recon_v, triangles=truth_f)
    proc = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            "tools.reconstruct.evaluate_mesh_3d",
            "--truth",
            str(t_npz),
            "--recon",
            str(r_npz),
            "--out",
            str(out_json),
            "--samples",
            "600",
            "--align",
            "sim3",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["schema"] == "lingshu.mesh-3d-eval/1"
    assert report["chamfer_l1_m"] < 0.01

    bad_proc = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            "tools.reconstruct.evaluate_mesh_3d",
            "--truth",
            str(tmp_path / "missing.npz"),
            "--recon",
            str(r_npz),
            "--out",
            str(tmp_path / "bad_out.json"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert bad_proc.returncode == 2
