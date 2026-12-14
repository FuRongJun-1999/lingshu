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


def _subdivide(verts, tris):
    """Split each triangle into four, sharing new vertices along common edges."""
    edges = np.stack((tris, np.roll(tris, -1, axis=1)), axis=-1).reshape(-1, 2)
    unique, inverse = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
    a, b, c = tris.T
    ab, bc, ca = (len(verts) + inverse.reshape(-1, 3)).T
    split = np.stack((a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca), axis=1)
    return np.vstack((verts, verts[unique].mean(axis=1))), split.reshape(-1, 3)


def _make_torus(n=48, m=24):
    u, v = np.mgrid[:n, :m]
    u, v = 2 * np.pi * u / n, 2 * np.pi * v / m
    r = 1 + 0.3 * np.cos(v)
    verts = np.stack((r * np.cos(u), r * np.sin(u), 0.3 * np.sin(v)), axis=-1)
    a = np.arange(n * m, dtype=np.int32).reshape(n, m)
    b = np.roll(a, -1, axis=0)
    c, d = np.roll(b, -1, axis=1), np.roll(a, -1, axis=1)
    return verts.reshape(-1, 3), np.stack((a, b, c, a, c, d), axis=-1).reshape(-1, 3)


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


@pytest.mark.parametrize("eye", [(1.2, -2.1, 2.6), (-1.4, 2.9, 0.6)])
def test_bvh_torus_matches_world_rays(eye):
    verts, tris = _make_torus()
    assert len(tris) >= 2000
    camera = {
        "width": 75, "height": 57,
        "intrinsics": [[70, 0, 37.5], [0, 70, 28.5], [0, 0, 1]],
        "cam_from_world": zbt._look_at_cam_from_world(np.array(eye), np.zeros(3)).tolist(),
    }
    rays = eta.camera_rays(camera)
    ref, expected = _independent_world_raycast(rays, verts, tris)
    assert 100 < expected.sum() < expected.size
    tree = zbt.MeshBVH(verts, tris)
    flat = rays.reshape(-1, 6)
    t, face = tree.raycast_first(flat[:, :3], flat[:, 3:])
    assert t.dtype == np.float64 and face.dtype == np.int32
    np.testing.assert_array_equal(face >= 0, expected.ravel())
    assert np.all(t[face < 0] == np.inf)
    np.testing.assert_allclose(t.reshape(expected.shape)[expected], ref[expected], atol=1e-10, rtol=0)

    rgba, depth, mask = zbt.render_mesh_view(verts, tris, camera)
    actual = mask.astype(bool)
    assert (actual & expected).sum() / (actual | expected).sum() == 1.0
    assert np.median(np.abs(depth[actual] - ref[actual])) <= 1e-8
    np.testing.assert_array_equal(rgba[:, :, 3], mask * 255)
    assert np.isnan(depth[~actual]).all()


def test_bvh_parallel_slabs_near_plane_and_input_face_ids():
    # Shuffle planes to put the nearest hit late in the input. The first two
    # rays lie exactly on box boundaries, including one zero-width slab.
    levels = np.r_[np.arange(41.0, 1.0, -1), 1e-6, 1.0]
    v = np.tile([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], (len(levels), 1))
    v[:, 2] = np.repeat(levels, 3)
    f = np.arange(len(v)).reshape(-1, 3)
    tree = zbt.MeshBVH(v, f, leaf_size=1)
    origins = [[0, 0, 0], [1, 0, 0], [0.2, 0.1, 0], [-0.1, 0, 0], [0, 0, 42]]
    dirs = [[0., -0., 1.]] * 4 + [[0., 0., -2.]]
    with np.errstate(all="raise"):
        t, face = tree.raycast_first(origins, dirs)
    np.testing.assert_array_equal(face, [41, 41, 41, -1, 0])
    np.testing.assert_allclose(t, [1, 1, 1, np.inf, 0.5])

    tiny = zbt.MeshBVH(v[-3:] * [1e-8, 1e-8, 1.], [[0, 0, 1], [0, 1, 2]])
    t, face = tiny.raycast_first([[1e-9, 2e-9, 0]], [[0, 0, 1]])
    assert face[0] == 1 and t[0] == pytest.approx(1.0)

    # Exercise the accelerated path with a triangle crossing the camera.
    v[-3:] = [[-1, -1, -0.5], [1, -1, 2], [0, 1, 2]]
    camera = {
        "width": 33, "height": 25,
        "intrinsics": [[32, 0, 16.5], [0, 32, 12.5], [0, 0, 1]],
        "cam_from_world": np.eye(3, 4).tolist(),
    }
    ref, expected = _independent_world_raycast(eta.camera_rays(camera), v, f)
    _, depth, mask = zbt.render_mesh_view(v, f, camera)
    np.testing.assert_array_equal(mask, expected)
    np.testing.assert_allclose(depth, ref, atol=1e-12)
    assert (depth[expected] > 1e-6).all()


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


@pytest.mark.parametrize("endian,fmt", [("<", "binary_little_endian"), (">", "binary_big_endian")])
@pytest.mark.parametrize("code,kind", [("f", "float"), ("d", "double")])
def test_binary_ply_mixed_records_and_polygon_fans(tmp_path, endian, fmt, code, kind):
    path = tmp_path / "attributes.ply"
    header = (
        f"ply\nformat {fmt} 1.0\ncomment arbitrary property order\n"
        "element vertex 5\nproperty uint8 red\n"
        f"property {kind} z\nproperty uchar green\nproperty {kind} x\n"
        f"property uchar blue\nproperty {kind} y\n"
        "property float nx\nproperty float32 ny\nproperty float nz\n"
        "property int8 tag\nproperty char class\nproperty float64 confidence\n"
        "element edge 1\nproperty int16 weight\nproperty list ushort uint32 labels\n"
        "element face 2\nproperty uint id\nproperty list uint16 int32 vertex_index\n"
        "property list uchar short samples\nproperty uint8 alpha\n"
        "element material 1\nproperty int color\nend_header\n"
    ).replace("\n", "\r\n").encode("ascii")
    coords = [(0, 0, 0), (1000, 0, 0), (1000, 1000, 0), (0, 1000, 0), (-50, 350, 1.25)]
    vertex = struct.Struct(endian + f"B{code}B{code}B{code}fffbbd")
    body = b"".join(vertex.pack(200, z, 25, x, 1, y, 0., 0., 1., -3, 2, 0.8) for x, y, z in coords)
    body += struct.pack(endian + "hH2I", -5, 2, 123, 2**32 - 1)
    body += struct.pack(endian + "IH4iB2hB", 1, 4, 0, 1, 2, 3, 2, -10, 20, 255)
    body += struct.pack(endian + "IH5iBB", 2, 5, 0, 1, 2, 3, 4, 0, 128)
    path.write_bytes(header + body + struct.pack(endian + "i", -3) + b" \r\n")
    v, f = em3.load_mesh(path, units="mm")
    assert v.dtype == np.float64 and f.dtype == np.int32
    np.testing.assert_allclose(v, np.asarray(coords) * 1e-3)
    np.testing.assert_array_equal(f, [[0, 1, 2], [0, 2, 3], [0, 1, 2], [0, 2, 3], [0, 3, 4]])


_PLY_HEADER = (
    b"ply\nformat binary_little_endian 1.0\nelement vertex 3\n"
    b"property float x\nproperty float y\nproperty float z\n"
    b"element face 1\nproperty list uchar int vertex_indices\nend_header\n"
)


def test_large_binary_ply_and_truncated_list(tmp_path):
    v, f = _make_torus(128, 80)
    path = tmp_path / "large.ply"
    header = _PLY_HEADER.replace(b"vertex 3", f"vertex {len(v)}".encode("ascii"))
    header = header.replace(b"face 1", f"face {len(f)}".encode("ascii"))
    packed = np.empty(len(f), dtype=[("count", "u1"), ("indices", "<i4", (3,))])
    packed["count"], packed["indices"] = 3, f
    path.write_bytes(header + v.astype("<f4").tobytes() + packed.tobytes())
    got_v, got_f = em3.load_mesh(path)
    np.testing.assert_array_equal(got_v, v.astype(np.float32))
    np.testing.assert_array_equal(got_f, f)

    # The declared list would consume more than the entire file.
    header = _PLY_HEADER.replace(b"list uchar", b"list uint")
    path.write_bytes(header + v[:3].astype("<f4").tobytes() + struct.pack("<I", 2**32 - 1))
    with pytest.raises(ValueError):
        em3.load_mesh(path)


def test_binary_ply_validation(tmp_path):
    path = tmp_path / "strict.ply"
    verts = struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
    face = struct.pack("<B3i", 3, 0, 1, 2)
    path.write_bytes(_PLY_HEADER + verts + face)
    np.testing.assert_array_equal(em3.load_mesh(path)[1], [[0, 1, 2]])
    for bad in (
        verts[:-1], verts, verts + face[:-1], verts + face + b"\x00",
        verts + struct.pack("<B3i", 3, 0, -1, 2),
        verts + struct.pack("<B3i", 3, 0, 1, 3),
        verts + struct.pack("<B2i", 2, 0, 1),
        struct.pack("<f", np.nan) + verts[4:] + face,
        struct.pack("<f", np.inf) + verts[4:] + face,
    ):
        path.write_bytes(_PLY_HEADER + bad)
        with pytest.raises(ValueError):
            em3.load_mesh(path)


@pytest.mark.parametrize("before,after", [
    (b"ply\n", b""),
    (b" 1.0", b" 2.0"),
    (b"binary_little_endian", b"other"),
    (b"end_header\n", b""),
    (b"end_header", b"comment " + b"x" * 65536 + b"\nend_header"),
    (b"vertex 3", b"vertex 0"),
    (b"face 1", b"face -1"),
    (b"face 1", b"face 999999999"),
    (b"face 1", b"other 1"),
    (b"float x", b"float z"),
    (b"uchar int", b"float int"),
    (b"uchar int", b"uchar float"),
    (b"vertex_indices", b"unrelated"),
], ids=["signature", "version", "format", "end", "oversize", "empty", "negative", "too-many",
        "missing-face", "duplicate", "float-count", "float-index", "missing-indices"])
def test_invalid_ply_headers(tmp_path, before, after):
    path = tmp_path / "bad.ply"
    body = struct.pack("<9fB3i", 0, 0, 0, 1, 0, 0, 0, 1, 0, 3, 0, 1, 2)
    path.write_bytes(_PLY_HEADER.replace(before, after) + body)
    with pytest.raises(ValueError):
        em3.load_mesh(path)


def test_ascii_ply_strict_rows_and_extra_elements(tmp_path):
    header = _PLY_HEADER.replace(b"binary_little_endian", b"ascii").replace(
        b"element face", b"property list int8 float quality\nelement edge 1\nproperty uchar tag\nelement face"
    )
    path = tmp_path / "ascii.ply"
    data = b"0 0 0 0\n1 0 0 2 .5 .8\n0 1 0 0\n255\n3 0 1 2\n"
    path.write_bytes(header + data + b"  \t\n")
    v, f = em3.load_mesh(path)
    np.testing.assert_array_equal(v, [[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    np.testing.assert_array_equal(f, [[0, 1, 2]])
    for bad in (data[:-3], data + b"extra", data.replace(b"255", b"256"),
                data.replace(b"1 0 0 2", b"1 0 0 -1"), data.replace(b"1 0 0 2", b"1 0 0 3"),
                data.replace(b"3 0 1 2", b"3 0 1 2 3"), data.replace(b"3 0 1 2", b"3 0 1 -1"),
                data.replace(b"0 1 0 0", b"0 nan 0 0")):
        path.write_bytes(header + bad)
        with pytest.raises(ValueError):
            em3.load_mesh(path)


@pytest.mark.parametrize("module", [zbt, em3])
def test_bvh_guards_and_median_splits(module):
    v, f = _make_unit_cube()
    for invalid in (f.astype(float), [[0, 1, -1]], [[0, 1, 8]], np.zeros((0, 3), int)):
        with pytest.raises(ValueError):
            module.MeshBVH(v, invalid)
    with pytest.raises(ValueError):
        module.MeshBVH([[0, 0, np.nan]], [[0, 0, 0]])
    with pytest.raises(ValueError):
        module.MeshBVH(v, f, leaf_size=0)

    # All centroid spans vanish. Every split still has to make progress.
    repeated = np.tile(f[:1], (129, 1))
    tree = module.MeshBVH(v, repeated, leaf_size=3)
    np.testing.assert_array_equal(np.sort(tree.faces_orig_idx), np.arange(129))
    sizes = tree.tri_end - tree.tri_start
    assert np.all((sizes[tree.left < 0] > 0) & (sizes[tree.left < 0] <= 3))
    assert sizes[tree.left[0]] == 64
    if module is zbt:
        t, face = tree.raycast_first([[0.8, 0.2, 2]], [[0, 0, -1]])
        assert t[0] == 2 and face[0] == 0
    else:
        d, _, face = tree.closest_points([[0.8, 0.2, 2]])
        assert d[0] == 2 and face[0] == 0


def test_closest_points_features_slivers_and_cutoff():
    v = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1e-11, 0.],
                  [3., 0., 0.], [4., 0., 0.], [5., 0., 0.], [7., 0., 0.]])
    f = np.array([[3, 4, 5], [6, 6, 6], [0, 1, 2]])
    tree = em3.MeshBVH(v, f, leaf_size=1)
    points = [[0.75, 2.5e-12, 0.25], [3.25, 0, 1], [7, -1, 0], [0.5, -0.5, 0], [-2, 0, 0]]
    d, q, ids, bary = tree.closest_points(points, max_dist=1, return_barycentrics=True)
    np.testing.assert_array_equal(ids, [2, 0, 1, 2, -1])
    np.testing.assert_allclose(d, [0.25, 1, 1, 0.5, np.inf])
    np.testing.assert_allclose(q[:-1], [[0.75, 2.5e-12, 0], [3.25, 0, 0], [7, 0, 0], [0.5, 0, 0]])
    np.testing.assert_allclose(bary[0], [0.25, 0.5, 0.25])
    np.testing.assert_allclose(bary[:-1].sum(axis=1), 1)
    np.testing.assert_allclose(np.einsum("ni,nij->nj", bary[:-1], v[f[ids[:-1]]]), q[:-1])
    assert np.isnan(q[-1]).all() and np.isnan(bary[-1]).all()
    assert tree.closest_points([[0, 0, 0]], max_dist=0)[0][0] == 0
    assert tree.closest_points([])[1].shape == (0, 3)
    for bad in (-1, np.nan):
        with pytest.raises(ValueError):
            tree.closest_points(points, max_dist=bad)
    with pytest.raises(ValueError):
        tree.closest_points([[np.inf, 0, 0]])


def test_closest_points_and_pseudonormals_on_subdivided_cube():
    v, f = _subdivide(*_make_unit_cube())
    pts = np.random.default_rng(5).uniform(-0.25, 1.25, (4101, 3))
    outside = np.linalg.norm(pts - np.clip(pts, 0, 1), axis=1)
    inside = np.min(np.minimum(pts, 1 - pts), axis=1)
    expected = np.maximum(outside, inside)
    for faces in (f, f[:, ::-1]):
        tree = em3.MeshBVH(v, faces, leaf_size=3)
        assert tree.is_closed_manifold is True
        d, q, ids, bary = tree.closest_points(pts, return_barycentrics=True)
        np.testing.assert_allclose(d, expected, atol=1e-14)
        np.testing.assert_allclose(np.linalg.norm(q - pts, axis=1), d, atol=1e-14)
        np.testing.assert_allclose(np.einsum("ni,nij->nj", bary, v[faces[ids]]), q, atol=1e-14)
        np.testing.assert_array_equal(tree.is_inside(pts), inside > 0)


def test_winding_moments_open_surface_and_bow_tie():
    v, f = _subdivide(*_make_unit_cube())
    shift = np.array([1e6, -2e6, 3e6])
    points = np.array([[0.5, 0.5, 0.5], [0.5, 0.5, 0.01], [0.1, 0.9, 2.], [9., 10., 4.]])
    closed = em3.MeshBVH(v, f, leaf_size=2)
    np.testing.assert_allclose(closed.centroid[0], [0.5] * 3)
    np.testing.assert_allclose(closed.P[0], 0, atol=1e-15)
    np.testing.assert_allclose(closed.Q[0], np.eye(3), atol=1e-15)
    np.testing.assert_allclose(closed.H[0], 0, atol=1e-15)
    np.testing.assert_allclose(closed.winding_number(points, np.inf), [1, 1, 0, 0], atol=1e-14)

    # Remove the bottom square. The center loses 1/6 of its solid angle.
    opened = em3.MeshBVH(v, f[8:], leaf_size=2)
    shifted = em3.MeshBVH(v + shift, f[8:], leaf_size=2)
    assert opened.is_closed_manifold is False
    for key in ("P", "Q", "H", "radius"):
        np.testing.assert_allclose(getattr(shifted, key), getattr(opened, key), atol=1e-14)
    exact = opened.winding_number(points, np.inf)
    approx = opened.winding_number(points)
    assert exact[0] == pytest.approx(5 / 6)
    assert 0.4 < exact[1] < 0.6 and approx[1] == exact[1]
    np.testing.assert_allclose(approx, exact, atol=3e-3)
    np.testing.assert_allclose(shifted.winding_number(points + shift), approx, atol=1e-9)
    np.testing.assert_array_equal(opened.is_inside(points), np.abs(exact) > 0.5)
    with pytest.raises(ValueError):
        opened.winding_number(points, accuracy_beta=0.5)

    # Two closed shells sharing only vertex 6 have two disjoint link cycles.
    v, f = _make_unit_cube()
    other = f + 7
    other[other == 7] = 6
    bow = em3.MeshBVH(np.vstack((v, v[1:] + 1)), np.vstack((f, other)))
    assert bow.is_closed_manifold is False
    np.testing.assert_array_equal(bow.is_inside([[0.5] * 3, [1.5] * 3, [-1.] * 3]), [True, True, False])
    f[0] = f[0, ::-1]
    assert em3.MeshBVH(v, f).is_closed_manifold is False


def test_topology_volume_flux_perimeter_and_intersections():
    v, f = _make_unit_cube()
    for sign, faces in ((1, f), (-1, f[:, ::-1])):
        topo = em3.mesh_topology_facts(v + [1e6, -2e6, 3e6], faces)
        assert topo["signed_volume_m3"] == sign
        assert topo["flux_enclosure_error"] == (0.0 if sign == 1 else 2.0)
        assert topo["dangling_edge_length_m"] == 0
        assert topo["self_intersection_pair_count"] == 0
        json.dumps(topo, allow_nan=False)

    opened = em3.mesh_topology_facts(v, f[:-1])
    assert opened["flux_enclosure_error"] > 0
    assert opened["dangling_edge_length_m"] == pytest.approx(2 + math.sqrt(2))
    assert em3.mesh_topology_facts(v, f[:-2])["dangling_edge_length_m"] == 4.0
    torus = em3.mesh_topology_facts(*_make_torus())
    assert torus["euler_characteristic"] == 0
    assert torus["self_intersection_pair_count"] == 0
    assert torus["self_intersection_truncated"] is False

    boxes = em3.mesh_topology_facts(np.vstack((v, v + 0.5)), np.vstack((f, f + 8)))
    assert boxes["self_intersection_pair_count"] == 6
    assert boxes["self_intersection_checked_pairs"] >= 6
    assert boxes["self_intersection_ratio"] == pytest.approx(10 / 24)
    assert boxes["self_intersection_truncated"] is False
    json.dumps(boxes, allow_nan=False)


def test_exact_contacts_and_intersection_budget():
    a = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
    cases = [
        (a + [0.25, 0.25, 0], True),                 # coplanar interiors
        (a + [0, 0, np.nextafter(0., 1.)], False),   # distinct parallel planes
        (a + [1., 1., 0.], False),                    # isolated point
        (2 - a - [0, 0, 2], False),                   # unwelded common edge
        (a * [1, 0, 1], False),                       # collapsed face
        (np.array([[0.5, 0., -1.], [0.5, 0., 1.], [0.5, 1., 0.]]), True),
    ]
    for b, expected in cases:
        assert em3._exact_overlap(a, b) is expected
        facts = em3.mesh_topology_facts(np.vstack((a, b)), np.arange(6).reshape(-1, 3))
        assert facts["self_intersection_pair_count"] == int(expected)
    tree = em3.MeshBVH(np.tile(a, (6, 1)), np.arange(18).reshape(-1, 3), leaf_size=1)
    pairs = [(int(i), int(j)) for left, right in tree.overlapping_pairs() for i, j in zip(left, right)]
    assert sorted(pairs) == [(i, j) for i in range(6) for j in range(i + 1, 6)]
    limited = em3._self_intersections(tree, max_pairs=3)
    assert limited["self_intersection_checked_pairs"] == limited["self_intersection_pair_count"] == 3
    assert limited["self_intersection_truncated"] is True
    assert em3._self_intersections(tree, max_pairs=15)["self_intersection_truncated"] is False


def test_surface_metrics_subdivision_grid_and_normal_consistency():
    v, f = _make_unit_cube()
    fine_v, fine_f = _subdivide(*_subdivide(v, f))
    report = em3.evaluate_mesh_pair(v, f, fine_v, fine_f, n_samples=500, seed=7, thresholds_m=(1e-6,))
    assert report["chamfer_l1_m"] > 0.01  # different samples on the very same surface
    surface = report["point_to_surface"]
    assert surface["chamfer_l1_m"] < 1e-14
    assert surface["chamfer_l2_m"] < 1e-28
    assert surface["hausdorff_p95_m"] < 1e-14
    assert surface["hausdorff_max_m"] < 1e-14
    assert surface["truth_to_recon"]["max"] < 1e-14
    assert surface["recon_to_truth"]["max"] < 1e-14
    assert surface["f_scores"]["1e-06"]["f1"] == 1.0
    assert report["normal_consistency"] == pytest.approx(1)
    assert report["normal_consistency_details"] == {"truth_to_recon_mean": 1.0, "recon_to_truth_mean": 1.0}
    assert report["volumetric_iou"] == 1.0
    assert report["volumetric_iou_details"]["intersection"] == 8000
    assert report["volumetric_iou_details"]["union"] == 8000

    offset = np.array([1e6, -2e6, 3e6])
    shifted = em3.evaluate_mesh_pair(v + offset, f, fine_v + offset, fine_f, n_samples=500, seed=7)
    assert shifted["chamfer_l1_m"] == pytest.approx(report["chamfer_l1_m"], abs=1e-9)
    assert shifted["point_to_surface"]["hausdorff_max_m"] < 1e-9
    assert shifted["volumetric_iou"] == 1.0

    angle = np.pi / 6
    rotation = [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    rotated = (v - 0.5) @ rotation + 0.5
    turned = em3.evaluate_mesh_pair(v, f, rotated, f, n_samples=500)
    assert 0 < turned["normal_consistency"] < 0.95
    assert 0 < turned["volumetric_iou"] < 1.0
    assert turned["point_to_surface"]["chamfer_l1_m"] > 0.01

    disjoint = em3.evaluate_mesh_pair(v, f, v + [2, 0, 0], f, n_samples=128)
    assert disjoint["volumetric_iou"] == 0
    assert disjoint["volumetric_iou_details"]["intersection"] == 0
    assert disjoint["volumetric_iou_details"]["union"] > 0
    hole = em3.evaluate_mesh_pair(v, f, fine_v, fine_f[:-1], n_samples=128)
    assert hole["volumetric_iou_details"]["recon_closed_manifold"] is False
    assert 0.9 < hole["volumetric_iou"] <= 1.0
    for result in (report, shifted, turned, disjoint, hole):
        json.dumps(result, allow_nan=False)


def test_flat_surface_and_degenerate_normals_are_finite():
    v, f = _make_unit_cube()
    sheet = np.vstack((f[:2], [0, 0, 0]))
    with np.errstate(all="raise"):
        report = em3.evaluate_mesh_pair(v[:4], sheet, v[:4], sheet[:, ::-1], n_samples=128)
    assert report["volumetric_iou"] == 0.0
    assert report["volumetric_iou_details"]["union"] == 0
    assert report["bbox_ratio"]["z"] is None
    assert report["normal_consistency"] == pytest.approx(1)
    json.dumps(report, allow_nan=False)


def test_exact_vertices_have_zero_distance_and_principal_solid_angle():
    # Rounding a unit normal need not preserve exact orthogonality to its edges.
    verts = np.random.default_rng(1).normal(size=(90, 3))
    tris = np.arange(len(verts)).reshape(-1, 3)
    tree = em3.MeshBVH(verts, tris)
    dist, q, face, bary = tree.closest_points(verts, max_dist=0, return_barycentrics=True)
    np.testing.assert_array_equal(dist, 0)
    np.testing.assert_array_equal(q, verts)
    np.testing.assert_array_equal(face, np.repeat(np.arange(len(tris)), 3))
    np.testing.assert_array_equal(bary, np.tile(np.eye(3), (len(tris), 1)))
    for triangle in tris[:5]:
        single = em3.MeshBVH(verts, triangle[None, :])
        np.testing.assert_array_equal(single.winding_number(verts[triangle]), 0)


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
    assert self_eval["volumetric_iou"] == 1.0
    assert self_eval["normal_consistency"] == pytest.approx(1)
    assert self_eval["point_to_surface"]["hausdorff_max_m"] < 1e-14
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
    assert sim3_eval["point_to_surface"]["chamfer_l1_m"] < 0.005
    assert sim3_eval["normal_consistency"] > 0.9
    assert sim3_eval["volumetric_iou"] > 0.9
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
    assert report["point_to_surface"]["chamfer_l1_m"] < 0.005
    json.dumps(report, allow_nan=False)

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
