"""Local shape evidence, conservative corrections and replayable video observations."""

import json
import sqlite3
from contextlib import closing

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from lingshu.world_video import perception, session
from lingshu.world_video.__main__ import main
from lingshu.world_video.geometry import iou
from lingshu.world_video.shape_regions import detect_shape_regions


def _blank():
    return np.full((240, 384, 3), 18, np.uint8)


def _scene():
    frame = _blank()
    cv2.circle(frame, (65, 75), 23, (24, 34, 224), -1, cv2.LINE_AA)
    cv2.fillConvexPoly(frame, np.int32([[250, 42], [209, 115], [291, 115]]), (220, 28, 20), cv2.LINE_AA)
    cv2.circle(frame, (290, 170), 23, (24, 34, 224), -1, cv2.LINE_AA)
    for i in range(6):
        frame[160:211, 30 + i * 9 : 34 + i * 9] = (30, 228, 35)
    return frame


@pytest.mark.parametrize("jpeg", [False, True])
def test_separate_same_color_regions_and_reconstruct_geometry(jpeg):
    frame = _scene()
    if jpeg:
        ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        assert ok
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
    untouched = frame.copy()
    objects, audit = detect_shape_regions(frame)
    assert np.array_equal(untouched, frame)
    json.dumps([objects, audit], allow_nan=False)
    assert audit["analysis_wh"] == [384, 240]
    expected = [
        ("triangle|blue", [209, 42, 83, 74]),
        ("circle|red", [42, 52, 47, 47]),
        ("circle|red", [267, 147, 47, 47]),
        ("stripe|green", [30, 160, 49, 51]),
    ]
    for obj, (label, box) in zip(objects, expected, strict=True):
        assert obj["label"] == label and iou(obj["box"], box) > 0.85
        assert 0 < obj["score"] <= 1
        ev = obj["shape_evidence"]
        if label == "stripe|green":
            assert ev["bars"] == 6 and ev["period"] == pytest.approx(9, abs=0.5)
        else:
            assert ev["overlap"] >= 0.9 and ev["stable"] >= 0.9
    triangle = objects[0]["shape_evidence"]
    assert triangle["third_moment"] == pytest.approx(2.26, abs=0.25)
    assert triangle["whitened_angle_rad"] == pytest.approx(np.pi / 6, abs=0.1)


def test_solid_only_corrects_a_supported_single_hex_reading(monkeypatch):
    frame = _blank()
    cv2.circle(frame, (65, 75), 23, (24, 34, 224), -1, cv2.LINE_AA)
    (result,) = perception.shape_observations(frame)
    assert result["label"] == "circle|red"
    ev = result["shape_evidence"]
    assert ev["hex_label"] == "triangle|red" and ev["analysis_wh"] == [384, 240]

    def reading(**changes):
        row = {
            "shape": "triangle",
            "color": "red",
            "category": "triangle|red",
            "confidence": 0.75,
            "bbox": (14, 17, 29, 32),
        }
        row.update(changes)
        monkeypatch.setattr(perception, "perceive_scene_hex", lambda *a, **kw: row)

    for changes in (
        {"color": "blue", "category": "triangle|blue"},
        {"bbox": (1, 1, 9, 9)},
        {"features": {"method": "noise_matched_shape"}},
    ):
        reading(**changes)
        (obj,) = perception.shape_observations(frame)
        assert "shape_evidence" not in obj
    reading()
    (obj,) = perception.shape_observations(_scene())
    assert obj["label"] == "triangle|red" and "shape_evidence" not in obj


@pytest.mark.parametrize("angle", [0, 37, 91, 145, 224, 309])
def test_rotated_scalene_triangle_with_source_axis_rounding(angle):
    frame = np.full((343, 737, 3), 27, np.uint8)
    points = np.float64([[312, 103], [271, 231], [429, 221]])
    rotation = cv2.getRotationMatrix2D((350, 165), angle, 1.0)
    polygon = np.int32(np.rint(points @ rotation[:, :2].T + rotation[:, 2]))
    cv2.fillConvexPoly(frame, polygon, (30, 223, 29), cv2.LINE_AA)
    objects, audit = detect_shape_regions(frame)
    (obj,) = objects
    assert audit["analysis_wh"] == [384, 179]
    assert obj["label"] == "triangle|green"
    assert iou(obj["box"], cv2.boundingRect(polygon)) > 0.92


def test_refuse_unsupported_or_partial_geometry_and_unstable_color():
    frame = _blank()
    cv2.rectangle(frame, (10, 50), (60, 100), (25, 205, 24), -1)
    cv2.circle(frame, (180, 52), 36, (255, 22, 35), 6)
    cv2.circle(frame, (375, 112), 19, (35, 205, 37), -1)
    cv2.circle(frame, (285, 165), 29, (12, 30, 112), -1)
    # Two parallel lines do not establish a periodic stripe.
    frame[130:190, 25:28] = frame[130:190, 34:37] = (31, 217, 18)
    objects, audit = detect_shape_regions(frame)
    assert not objects
    reasons = audit["solid_rejections"]
    assert reasons["border"] == 1 and reasons["weak_color"] == 1
    assert reasons["unexplained_contour"] == 2


def test_interleaved_color_hypotheses_are_not_two_independent_targets():
    frame = _blank()
    for i in range(12):
        frame[110:176, 30 + i * 6 : 34 + i * 6] = (30, 228, 35) if i % 2 else (220, 35, 32)
    cv2.circle(frame, (260, 80), 20, (24, 24, 218), -1)
    obj, audit = detect_shape_regions(frame)
    assert [r["label"] for r in obj] == ["circle|red"]
    assert audit["ambiguous_regions"] == 2


def test_limits_abstain_instead_of_selecting_the_first_components():
    frame = _blank()
    for y in range(12, 215, 17):
        for x in range(10, 370, 18):
            frame[y : y + 4, x : x + 4] = (190, 20, 20)
    result, report = detect_shape_regions(frame)
    assert not result and report["reason"] == "clutter"
    frame = _blank()
    for x in range(13):
        cv2.circle(frame, (18 + 22 * x, 80), 8, (223, 25, 24), -1)
    result, report = detect_shape_regions(frame)
    assert not result and report["reason"] == "too_many_regions"
    for bad in ([], frame[:0], frame[:, :, 0], frame.astype(np.float32)):
        with pytest.raises(ValueError):
            detect_shape_regions(bad)
    assert detect_shape_regions(frame[:1, :1])[0] == []


def _frames(db):
    with closing(sqlite3.connect(db)) as con:
        return [json.loads(row[0]) for row in con.execute("select record from frames order by n")]


def test_mjpeg_cli_resume_preserves_visual_checks_and_never_fills_a_gap(tmp_path):
    video = tmp_path / "two.avi"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 12, (384, 240))
    assert out.isOpened()
    try:
        for n in range(32):
            frame = _blank()
            if n != 17:
                cv2.circle(frame, (48 + n, 110), 18, (40, 44, 225), -1, cv2.LINE_AA)
            triangle = np.int32([[240, 52], [209, 125], [291, 125]])
            cv2.fillConvexPoly(frame, triangle, (224, 28, 20), cv2.LINE_AA)
            out.write(frame)
    finally:
        out.release()
    whole, resumed = tmp_path / "whole.sqlite", tmp_path / "resumed.sqlite"
    assert session.analyze(video, whole, mode="shape-regions")["complete"]
    assert main(["analyze", str(video), str(resumed), "--mode", "shape-regions", "--limit", "16"]) == 0
    assert session.session_info(resumed)["last_frame"] == 15
    with pytest.raises(ValueError):
        session.analyze(video, resumed, mode="shapes")
    assert main(["resume", str(resumed), "--source", str(video)]) == 0
    rows = _frames(whole)
    assert len(rows) == 32 and rows == _frames(resumed)
    ids = {o["label"]: o["id"] for o in rows[0]["objects"]}
    assert set(ids) == {"circle|red", "triangle|blue"}
    for n, row in enumerate(rows):
        assert row["shape_regions"]["analysis_wh"] == [384, 240]
        assert len(row["objects"]) == (1 if n == 17 else 2)
        for obj in row["objects"]:
            assert obj["id"] == ids[obj["label"]]
            assert obj["shape_evidence"]["overlap"] >= 0.84
            if n == 18 and obj["label"] == "circle|red":
                assert obj["verified"] is None
    assert rows[17]["unseen"] == [ids["circle|red"]]
    assert rows[17]["latent"][ids["circle|red"]]["observed"] is False


def test_desktop_explains_geometry_and_competing_hypotheses(tmp_path):
    import sys

    from lingshu.world_video import gui
    from lingshu.world_video.engine import VideoWorld

    if gui.tk is None:
        pytest.skip("Tk is not installed")
    try:
        root = gui.tk.Tk()
    except gui.tk.TclError:
        if sys.platform == "win32":
            raise
        pytest.skip("The desktop test requires a display")
    root.withdraw()
    try:
        studio = gui.Studio(root, demo=tmp_path / "no-demo.avi")
        button = next(item for item in studio.selectors if item.cget("text") == "多图形")
        button.invoke()
        assert gui.MODES[studio.mode.get()] == "shape-regions"
        frame = _scene()
        objects, audit = detect_shape_regions(frame)
        row = VideoWorld(384, 240).step(0, 0.0, objects)
        studio.show(frame, dict(row, shape_regions=audit), 0)
        root.update()
        assert "轮廓重合" in studio.details.get()
        assert "下步半径" in studio.details.get()
        studio.objects.selection_set(row["objects"][-1]["id"])
        root.update()
        assert "竖条  6 根" in studio.details.get()
        assert len(studio.canvas.find_withtag("forecast_radius")) == 1
        studio.show(frame, dict(row, objects=[], shape_regions={"ambiguous_regions": 2}), 0)
        root.update()
        assert "不同解释" in studio.details.get()
        assert not studio.canvas.find_withtag("forecast_radius")
        report = {"rejected_disks": [{"harmonic": 6, "oval": 0.01}]}
        studio.show(frame, dict(row, objects=[], shape_regions=report), 0)
        root.update()
        assert "6 次起伏" in studio.details.get()
    finally:
        root.destroy()


def test_small_pattern_in_gaps_of_a_larger_stripe_is_not_a_second_object():
    frame = _blank()
    for j in range(8):
        frame[60:106, 50 + 5 * j : 52 + 5 * j] = (222, 28, 27)
    for j in range(3):
        frame[76:90, 62 + 5 * j : 65 + 5 * j] = (23, 28, 223)
    objects, report = detect_shape_regions(frame)
    assert report["nested_stripes"] == 1
    assert [obj["label"] for obj in objects] == ["stripe|blue"]


def test_single_shape_correction_separates_a_colored_disk_from_a_brightness_gradient():
    frame = _blank()
    frame[:] = np.linspace(20, 214, 384, dtype=np.uint8)[None, :, None]
    cv2.circle(frame, (62, 73), 16, (22, 230, 31), -1, cv2.LINE_AA)
    (obj,) = perception.shape_observations(frame)
    assert obj["label"] == "circle|green" and iou(obj["box"], [46, 57, 33, 33]) > 0.9
    assert obj["shape_evidence"]["hex_box"] == [0, 0, 384, 240]
    assert obj["shape_evidence"]["correction"] == "large_mask"


@pytest.mark.parametrize("interruption", ("none", "gap", "other_color", "short"))
def test_weak_bars_must_be_measured_in_phase_and_cannot_bridge_a_gap(interruption):
    frame = np.full((100, 164, 3), 44, np.uint8)
    for j in range(7):
        color = (23, 206, 35) if 1 <= j <= 4 else (36, 76, 37)
        if j == 5 and interruption == "gap":
            continue
        if j == 5 and interruption == "other_color":
            color = (210, 46, 34)
        end = 50 if j == 5 and interruption == "short" else 72
        frame[20:end, 50 + 7 * j] = color
    objects, _ = detect_shape_regions(frame)
    (obj,) = objects
    evidence = obj["shape_evidence"]
    xs = [50, 85, 92] if interruption == "none" else [50]
    assert obj["label"] == "stripe|green"
    assert evidence["bars"] == 4 + len(xs)
    assert evidence["extra_bars"] == [{"x": x, "channel": "chroma", "support": 1.0} for x in xs]
    assert obj["box"][2] == (43 if interruption == "none" else 29)


@pytest.mark.parametrize("sides", [6, 7, 8])
@pytest.mark.parametrize("rotation", [0, 20])
def test_reject_nearly_round_polygons_with_measured_repetition(sides, rotation):
    frame = np.full((96, 96, 3), 18, np.uint8)
    angles = np.deg2rad(rotation) + np.arange(sides) * 2 * np.pi / sides
    points = 48 + 25 * np.array([np.cos(angles), np.sin(angles)]).T
    cv2.fillConvexPoly(frame, np.int32(np.rint(points)), (30, 202, 30), cv2.LINE_AA)
    objects, audit = detect_shape_regions(frame)
    assert not objects and audit["solid_rejections"]["angular_variation"] == 1
    (evidence,) = audit["rejected_disks"]
    assert evidence["harmonic"] == sides and evidence["variation"] > 0.16
    assert evidence["color"] == "green"


def test_two_by_two_color_blocks_need_a_separate_light_edge_to_refine_the_rim():
    y, x = np.ogrid[:60, :80]
    blocks = np.uint8(np.hypot(2 * (x // 2) + 0.5 - 36, 2 * (y // 2) + 0.5 - 30) <= 8)
    disk = (x - 36) ** 2 + (y - 30) ** 2 <= 8**2

    def read(gray):
        plane = gray - 26 * blocks
        return detect_shape_regions(np.uint8(np.stack([plane, plane, gray + 98 * blocks], axis=2)))

    (obj,), _ = read(np.where(disk, 136, 46))
    ev = obj["shape_evidence"]
    assert obj["label"] == "circle|red"
    assert ev["profile_uses_light"] and ev["light_contrast"] > 90
    assert ev["color_pixels"] == 208 and ev["pixels"] < ev["color_pixels"]
    assert ev["color_overlap"] > 0.8 and ev["overlap"] >= 0.91
    objects, _ = read(np.full(disk.shape, 63))
    assert objects == []


def test_skipping_one_stripe_channel_is_explicit_and_blocks_single_target_correction():
    from lingshu.world_video.shape_regions import refine_single

    frame = _blank()
    for i in range(49):
        x, y = 12 + 28 * (i % 7), 12 + 28 * (i // 7)
        frame[y : y + 8, x : x + 8] = (180, 20, 16)
    cv2.circle(frame, (320, 80), 20, (26, 29, 233), -1, cv2.LINE_AA)
    (obj,), audit = detect_shape_regions(frame)
    assert obj["label"] == "circle|red" and audit["skipped_stripe_channels"] == ["blue"]
    initial = {"label": "triangle|red", "box": obj["box"], "score": 0.6}
    assert refine_single(frame, initial) == initial


def test_packaged_red_disk_is_not_mistaken_for_a_triangle():
    from pathlib import Path

    path = Path(perception.__file__).parent / "assets" / "demo.avi"
    with session.video_reader(path) as cap:
        for n in range(121):
            ok, frame = cap.read()
            assert ok
            if n in (0, 74, 76, 113, 120):
                (obj,) = perception.shape_observations(frame)
                assert obj["label"] == "circle|red"
                assert iou(obj["box"], detect_shape_regions(frame)[0][0]["box"]) > 0.75
