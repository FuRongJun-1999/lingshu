"""Depth is optional, frame-local evidence. It never updates an unseen object."""

import json
from hashlib import sha256

import pytest

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")

from lingshu.world_video import session
from lingshu.world_video.__main__ import main
from lingshu.world_video.engine import VideoWorld
from lingshu.world_video.registered_depth import measure_surfaces, read_depth_png


def pair():
    return [
        {"label": "figure", "box": [10, 10, 50, 50], "template_id": "upper"},
        {"label": "figure", "box": [40, 30, 50, 50], "template_id": "lower"},
    ]


def layers(a=1.0, b=2.0, shared=4.0):
    depth = np.zeros((90, 100), np.float32)
    depth[10:60, 10:60] = a
    depth[30:80, 40:90] = b
    depth[30:60, 40:60] = shared
    return depth


def test_ordering_disagreement_is_explicit_and_does_not_rewrite_monocular_evidence():
    reference = VideoWorld(100, 90)
    live = VideoWorld(100, 90)
    a = reference.step(0, 0.0, pair())
    assert "registered_depth" not in a
    depth = layers()
    before = depth.copy()
    b = live.step(0, 0.0, pair(), depth_m=depth)
    report = b.pop("registered_depth")
    assert np.array_equal(depth, before)
    assert a == b
    assert live.state() == reference.state()
    assert a["interactions"][0]["front_id"] == "lower"
    assert report["frame"] == 0
    upper, lower = [report["surfaces"][name] for name in ("upper", "lower")]
    assert upper["z_m"] == 1.0 and lower["z_m"] == 2.0
    assert upper["sampled"] == 625 and upper["exclusive"] == 475
    assert upper["exclusive"] == lower["valid"] == lower["support"]
    (evidence,) = report["pairs"]
    assert evidence["nearer_id"] == "upper" and evidence["agrees_with_image"] is False
    assert evidence["gap_m"] == 1 and evidence["threshold_m"] == pytest.approx(0.036)
    # Changing shared samples or input order cannot reverse the measured layers.
    c = VideoWorld(100, 90).step(0, 0, pair()[::-1], depth_m=layers(shared=0.1))
    assert c["registered_depth"] == report


def test_comparison_margin_and_missing_data_never_promote_a_depth_hypothesis():
    world = VideoWorld(100, 90)
    close = world.step(0, 0.0, pair(), depth_m=layers(1, 1.01))
    (item,) = close["registered_depth"]["pairs"]
    assert item["reason"] == "overlapping_margins" and "nearer_id" not in item
    far = world.step(1, 0.1, pair(), depth_m=layers(2, 1))
    (item,) = far["registered_depth"]["pairs"]
    assert item["nearer_id"] == "lower" and item["agrees_with_image"] is True
    unknown = world.step(2, 0.2, pair(), depth_m=layers(2, 0))
    (item,) = unknown["registered_depth"]["pairs"]
    assert item["reason"] == "unsupported_surface" and "nearer_id" not in item
    hidden = world.step(3, 0.3, pair()[:1], depth_m=layers(2, 1))
    assert hidden["latent"]["lower"]["observed"] is False
    assert set(hidden["registered_depth"]["surfaces"]) == {"upper"}
    assert hidden["registered_depth"]["pairs"] == []
    empty = world.step(4, 0.4, [], depth_m=layers())
    assert empty["registered_depth"] == {"frame": 4, "surfaces": {}, "pairs": []}
    resumed = world.step(5, 0.5, pair())
    assert "registered_depth" not in resumed
    assert all(o["verified"] is None for o in resumed["objects"])


def test_no_duplicate_votes_from_a_tiny_box_or_from_invalid_depth():
    small = np.full((5, 5), 0.35, np.float64)
    a, b = measure_surfaces(small, [[0, 0, 3, 3], [0, 0, 5, 5]], 5, 5)
    assert a["sampled"] == 9 and a["exclusive"] == 0
    assert b["sampled"] == 25 and b["exclusive"] == 16
    assert all(m["reason"] == "insufficient_exclusive_pixels" for m in (a, b))
    depth = np.resize([np.nan, np.inf, -np.inf, 0, -1, 2], (16, 16))
    (m,) = measure_surfaces(depth, [[0, 0, 16, 16]], 16, 16)
    assert m["valid"] == 42 and m["reason"] == "missing_depth"
    assert "z_m" not in m
    json.dumps(m, allow_nan=False)


def test_balanced_layers_and_narrow_support_are_not_one_surface():
    depth = np.ones((24, 24))
    depth[:, 12:] = 3
    (m,) = measure_surfaces(depth, [[0, 0, 24, 24]], 24, 24)
    assert m["reason"] == "mixed_depth" and "z_m" not in m
    near, far = measure_surfaces(depth, [[0, 0, 24, 24], [4, 0, 20, 24]], 24, 24)
    assert near["reason"] == "limited_extent"
    assert far["exclusive"] == 0
    assert "z_m" not in near


def test_per_frame_sensor_validation_precedes_all_model_mutation():
    world = VideoWorld(100, 90)
    world.step(0, 0, pair())
    before = json.dumps(world.state(), sort_keys=True)
    frame = layers()
    for bad in (
        frame.T,
        frame[:, :, None],
        frame.astype(np.uint16),
        np.ma.masked_array(frame),
        frame.astype(np.float16),
        frame.tolist(),
    ):
        with pytest.raises(ValueError):
            world.step(1, 0.1, pair(), depth_m=bad)
    with pytest.raises(ValueError, match="重复"):
        world.step(1, 0.1, [pair()[0]] * 2, depth_m=frame)
    for box in (
        [0, 0, 0, 90],
        [0, 0, 101, 90],
        [-1, 0, 100, 90],
        [0, False, 30, 30],
        [0.5, 0, 30, 30],
        [0, 0, 20],
        None,
    ):
        with pytest.raises(ValueError):
            world.step(1, 0.1, [{"label": "other", "box": box}], depth_m=frame)
    with pytest.raises(ValueError):
        world.step(1, 0.1, pair() * 65, depth_m=frame)
    assert json.dumps(world.state(), sort_keys=True) == before
    assert world.graph.tick == 1


def test_mask_and_holes_preserve_true_depth_units_with_absolute_and_relative_noise():
    d = np.full((25, 25), 2.0, dtype=np.float64)
    d[::4, ::3] = np.nan
    d[1::4, 1::3] = 0
    d[10:13, 10:13] = 0.1
    d.setflags(write=False)
    (m,) = measure_surfaces(d, [[0, 0, 25, 25]], 25, 25)
    assert m["z_m"] == 2 and m["tolerance_m"] == pytest.approx(0.08)
    assert m["valid"] < m["sampled"] and m["support"] == m["valid"] - 9
    assert m["margin_m"] == pytest.approx(0.024)
    json.dumps(m, allow_nan=False)


def test_shared_pixels_can_veto_but_never_replace_an_exclusive_surface():
    # Both sides support a far layer. A central occluder explains the rest.
    depth = np.full((25, 25), 2.0)
    boxes = [[0, 0, 25, 25], [6, 0, 13, 25]]
    depth[:, 6:19] = 1
    result, other = measure_surfaces(depth, boxes, 25, 25)
    assert result["reason"] == "center_conflict"
    assert result["center_median_m"] == 1 and result["center_delta_m"] == 1
    assert "z_m" not in result and "z_m" not in other
    depth[:, 4:21] = np.nan
    (measurement,) = measure_surfaces(depth, boxes[:1], 25, 25)
    assert measurement["reason"] == "missing_depth"
    assert "z_m" not in measurement


def test_empty_center_cannot_be_filled_by_surrounding_depth():
    depth = np.ones((25, 25))
    depth[5:20, 5:20] = 0.0
    (m,) = measure_surfaces(depth, [[0, 0, 25, 25]], 25, 25)
    assert m["reason"] == "missing_center" and m["center_valid"] == 0
    assert "z_m" not in m


def test_sensor_is_stateless_across_checkpoint_and_variable_frame_order():
    reference, live = VideoWorld(100, 90), VideoWorld(100, 90)
    for i in range(54):
        readings = pair() if i != 42 else []
        for obs in readings:
            del obs["template_id"]
        if i % 2:
            readings.reverse()
        if i == 48:
            live = VideoWorld(100, 90, json.loads(json.dumps(live.state())))
        original = reference.step(i, i / 30, readings)
        result = live.step(i, i / 30, readings, depth_m=layers(0.8, 3.5))
        report = result.pop("registered_depth")
        assert report["frame"] == i
        assert list(report["surfaces"]) == [o["id"] for o in result["objects"]]
        assert original == result and live.state() == reference.state()
        json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(
    "scale", [0, False, -1.0, float("inf"), float("nan"), 1e-320, 10**400, "5000"]
)
def test_png_depth_units_must_be_explicit_and_usable(scale, tmp_path):
    with pytest.raises(ValueError):
        read_depth_png(tmp_path / "no-file-needed.png", 16, 16, scale)


def test_single_channel_16_bit_png_only_and_no_resizing(tmp_path):
    path = tmp_path / "frame.png"
    for array in (
        np.zeros((14, 23), np.uint8),
        np.zeros((14, 23, 3), np.uint8),
        np.ones((23, 14), np.uint16),
    ):
        Image.fromarray(array).save(path)
        with pytest.raises(ValueError):
            read_depth_png(path, 23, 14, 1000)
    path.write_bytes(b"short PNG")
    with pytest.raises(ValueError):
        read_depth_png(path, 23, 14, 1000)
    d = np.zeros((14, 23), np.uint16)
    d[0, 0] = 12345
    Image.fromarray(d).save(path)
    converted, digest = read_depth_png(path, 23, 14, 5000)
    assert converted[0, 0] == pytest.approx(2.469)
    assert converted[1, 1] == 0
    assert sha256(path.read_bytes()).hexdigest() == digest
    truncated = path.read_bytes()[:-14]
    path.write_bytes(truncated)
    with pytest.raises(ValueError):
        read_depth_png(path, 23, 14, 5000)


def test_cli_reads_only_the_requested_committed_frame(tmp_path, capsys):
    pytest.importorskip("cv2")
    from lingshu.world_video.demo import make_demo

    source = make_demo(tmp_path / "demo.avi", frames=4)
    db = tmp_path / "session.sqlite"
    session.analyze(source, db, mode="shapes", limit=3)
    picture = tmp_path / "depth.png"
    Image.fromarray(np.full((300, 480), 6250, np.uint16)).save(picture)
    original = db.read_bytes()
    cmd = ["depth", str(db), str(picture), "--units-per-meter", "5000", "--frame"]
    assert main([*cmd, "1"]) == 0
    value = json.loads(capsys.readouterr().out)
    assert value["video_sha256"] == sha256(source.read_bytes()).hexdigest()
    assert value["depth_sha256"] == sha256(picture.read_bytes()).hexdigest()
    assert value["units_per_meter"] == 5000 and value["frame"] == 1
    assert value["surfaces"]["T00001"]["z_m"] == 1.25
    assert not value["pairs"]
    assert main([*cmd, "3"]) == 1
    assert "尚无记录" in capsys.readouterr().err
    assert db.read_bytes() == original
    for invalid in (-1, True, 0.5, 2**63):
        with pytest.raises(ValueError):
            session.review_depth(db, invalid, picture, 1000)
    assert main([*cmd, "0"]) == 0
    assert db.read_bytes() == original


@pytest.mark.parametrize("scale", [1, 2, 3])
def test_stripes_sample_painted_columns_not_the_gaps(scale):
    pytest.importorskip("cv2")
    from lingshu.world_video.shape_regions import detect_shape_regions

    frame = np.full((204, 384, 3), 29, np.uint8)
    d = np.full(frame.shape[:2], 3.5)
    for x in range(51, 120, 12):
        frame[121:173, x : x + 4] = (45, 221, 32)
        d[121:173, x : x + 4] = 2.0
    image = frame.repeat(scale, axis=0).repeat(scale, axis=1)
    depth = d.repeat(scale, axis=0).repeat(scale, axis=1)
    h, w = depth.shape
    objects, _ = detect_shape_regions(image)
    (obs,) = json.loads(json.dumps(objects))
    assert obs["label"] == "stripe|green"
    grid = obs["shape_evidence"]["color_grid"]
    assert grid["box"] == obs["box"] and len(grid["rows"]) == 25
    # Inspect each set bit against the independent source raster.
    x, y, width, height = grid["box"]
    for i, row in enumerate(grid["rows"]):
        for j in range(25):
            v, u = y + (2 * i + 1) * height // 50, x + (2 * j + 1) * width // 50
            assert (depth[v, u] == 2.0) == bool(row & (1 << j))

    def read(z):
        result = VideoWorld(w, h).step(0, 0.0, [obs], depth_m=z)
        return result["registered_depth"]["surfaces"]["T00001"]

    assert read(depth)["z_m"] == 2.0
    assert read(depth)["color_samples"] == sum(row.bit_count() for row in grid["rows"])
    assert read(np.where(depth == 2.0, 0, depth))["reason"] == "missing_depth"
    del obs["shape_evidence"]["color_grid"]
    assert read(depth)["reason"] == "missing_color_grid"
    del obs["shape_evidence"]
    assert read(depth)["reason"] == "missing_color_grid"


def test_color_grid_cannot_be_applied_to_another_box_or_malformed_rows():
    world = VideoWorld(100, 90)
    before = json.dumps(world.state(), sort_keys=True)
    item = pair()[0]
    box = item["box"][:]
    for rows in ([0] * 24, [-1] * 25, [1 << 25] * 25, [True] * 25, None):
        item["shape_evidence"] = {"color_grid": {"box": box, "rows": rows}}
        with pytest.raises(ValueError, match="颜色采样"):
            world.step(0, 0.0, [item], depth_m=layers())
    item["shape_evidence"]["color_grid"]["rows"] = [1] * 25
    item["box"][0] += 1
    with pytest.raises(ValueError, match="颜色采样"):
        world.step(0, 0.0, [item], depth_m=layers())
    assert json.dumps(world.state(), sort_keys=True) == before
    item["box"] = box
    report = world.step(0, 0.0, [item], depth_m=layers())["registered_depth"]
    assert report["surfaces"]["upper"]["reason"] == "insufficient_color"


@pytest.mark.parametrize("bar_width", [4, 6])
def test_stripe_grid_survives_a_saved_session_and_keeps_the_center_veto(
    tmp_path, bar_width
):
    cv2 = pytest.importorskip("cv2")
    frame = np.full((204, 384, 3), 31, np.uint8)
    depth = np.full(frame.shape[:2], 3400, np.uint16)
    for x in range(51, 120, 12):
        frame[121:173, x : x + bar_width] = (92, 203, 39)
        depth[121:173, x : x + bar_width] = 2100
    video = tmp_path / "bars.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5, (384, 204))
    assert writer.isOpened()
    try:
        writer.write(frame)
        writer.write(frame)
    finally:
        writer.release()
    db = tmp_path / "bars.sqlite"
    session.analyze(video, db, mode="shape-regions")
    image = tmp_path / "bars.png"
    Image.fromarray(depth).save(image)
    reading = session.review_depth(db, 1, image, 1000)["surfaces"]["T00001"]
    assert reading["reason"] == "supported" and reading["z_m"] == 2.1
    # The center check must not promote holes to background measurements.
    depth[130:164, 62:106] = 0
    Image.fromarray(depth).save(image)
    masked = session.review_depth(db, 1, image, 1000)["surfaces"]["T00001"]
    assert "z_m" not in masked
    assert masked["color_samples"] == reading["color_samples"]
    # MJPEG can move the detected edges of a narrow bar. With a 62-pixel
    # box the remaining samples may already fail the spatial support check.
    # Wider bars keep enough support to reach the center check on both codecs.
    if bar_width == 4 and masked["reason"] == "limited_extent":
        assert "center_valid" not in masked
        assert masked["support"] >= 16
    elif bar_width == 4 and masked["reason"] == "missing_depth":
        assert masked["valid"] < max(
            24, 0.08 * masked["sampled"], 0.4 * masked["exclusive"]
        )
    else:
        assert masked["reason"] == "missing_center"
        assert masked["center_valid"] == 0


def test_exclusive_grid_matches_brute_force_for_intersections_and_gaps():
    # Include a box between adjacent samples, touching edges, a thin strip,
    # and repeated boxes which jointly remove all evidence for one target.
    boxes = [[0, 0, 101, 79], [4, 0, 1, 79], [101, 0, 6, 79], [6, 4, 1, 60]]
    boxes += [[25, 10, 15, 30]] * 12
    depth = np.ones((79, 107), dtype=np.float64)[:, ::-1]
    depth[::3, ::2] = np.nan
    depth.setflags(write=False)
    results = measure_surfaces(depth, boxes, 107, 79)
    for i, (x, y, w, h) in enumerate(boxes):
        nx, ny = min(w, 25), min(h, 25)
        exclusive = []
        for row in range(ny):
            for col in range(nx):
                u = x + (2 * col + 1) * w // (2 * nx)
                v = y + (2 * row + 1) * h // (2 * ny)
                if not any(j != i and a <= u < a + c and b <= v < b + d
                           for j, (a, b, c, d) in enumerate(boxes)):
                    exclusive.append(depth[v, u])
        assert results[i]["exclusive"] == len(exclusive)
        assert results[i]["valid"] == int(np.isfinite(exclusive).sum())
    json.dumps(results, allow_nan=False)


def test_png_band_boundaries_preserve_exact_scale_and_digest(tmp_path):
    height, width = 707, 801
    raw = np.arange(height * width, dtype=np.uint16).reshape(height, width)
    path = tmp_path / "bands.png"
    Image.fromarray(raw).save(path)
    depth, digest = read_depth_png(path, width, height, 1234.5)
    assert depth.dtype == np.float64
    assert np.array_equal(depth, raw.astype(np.float64) / 1234.5)
    assert digest == sha256(path.read_bytes()).hexdigest()


def test_png_rejects_partial_or_corrupted_end_and_multiple_images(tmp_path):
    path = tmp_path / "end.png"
    Image.fromarray(np.ones((7, 8), np.uint16)).save(path)
    data = path.read_bytes()
    for bad in (data[:-1], data[:-4], data[:-1] + b"!", data + data):
        path.write_bytes(bad)
        with pytest.raises(ValueError):
            read_depth_png(path, 8, 7, 1000)


def test_png_rejects_invalid_dimensions_and_oversize_before_decoding(tmp_path):
    path = tmp_path / "size.png"
    for width, height in ((True, 1), (3.0, 5), (1, 0), (np.int16(8192), np.int16(4096))):
        with pytest.raises(ValueError):
            read_depth_png(path, width, height, 1000)
    with path.open("wb") as stream:
        stream.truncate(64 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="64 MiB"):
        read_depth_png(path, 1, 1, 1000)


def test_ordered_samples_on_a_large_zero_stride_view():
    import sys

    width = sys.maxsize // 32 + 1
    depth = np.broadcast_to(np.float32(1), (3, width))
    boxes = [[0, 0, width, 3], [0, 0, 5 * width // 8, 3]]
    assert measure_surfaces(depth, boxes, width, 3)[0]["exclusive"] == 27
