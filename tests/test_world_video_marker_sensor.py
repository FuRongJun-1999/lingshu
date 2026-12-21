"""Calibrated pixel measurements must stay separate from possible hidden positions."""

from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

from lingshu.world_video.approach import MarkerCamera, VisualApproach, run_approach
from lingshu.world_video.marker_sensor import BACKGROUND, COLORS, HEIGHT, WIDTH, read_markers


def _frame(body=(42, 44), target=(64, 80)):
    frame = np.full((HEIGHT, WIDTH, 3), BACKGROUND, np.uint8)
    x, y = body
    frame[y:y + 4, x:x + 4] = COLORS["body"]
    x, y = target
    rim = np.ones((10, 10), bool)
    rim[2:8, 2:8] = False
    frame[y:y + 10, x:x + 10][rim] = COLORS["target"]
    return frame


def _jpeg(image):
    data = BytesIO()
    Image.fromarray(image).save(data, format="JPEG", quality=95, subsampling=2)
    data.seek(0)
    with Image.open(data) as decoded:
        return np.asarray(decoded)


def test_ring_extent_and_area_do_not_prove_a_target():
    frame = _frame()
    frame[80, 69] = BACKGROUND
    frame[82, 69] = COLORS["target"]
    assert np.all(frame == COLORS["target"], axis=2).sum() == 64
    observed, evidence = read_markers(frame)
    assert observed == [{"label": "body", "box": [42, 44, 4, 4]}]
    assert evidence["rejected_shapes"] == 1
    for img in (frame, _jpeg(frame)):
        rows, _ = read_markers(img, photometry="bounded")
        assert not any(obj["label"] == "target" for obj in rows)


def test_bad_ring_after_action_defers_feedback_and_next_movement(monkeypatch):
    demo = VisualApproach()
    render = demo.camera.render

    def broken(markers):
        frame = render(markers).copy()
        frame[67, 144] = BACKGROUND
        frame[69, 144] = COLORS["target"]
        return frame

    monkeypatch.setattr(demo.camera, "render", broken)
    first = demo.step()
    assert first["action"] == "east" and first["target_position"] is None
    assert first["distance_after"] is None and first["feedback"] == "feedback_deferred"
    assert first["marker_evidence"]["rejected_shapes"] == 1
    assert demo.step()["action"] is None


def test_common_contrast_fit_uses_only_current_pixels_and_handles_saturation():
    image = _frame()
    expected, _ = read_markers(image)
    shifted = np.clip((image.astype(int) - BACKGROUND) * 1.2 + [36, 22, 49], 0, 255).astype(np.uint8)
    assert not read_markers(shifted)[0]
    observed, evidence = read_markers(shifted, photometry="bounded")
    assert observed == expected and evidence["background_rgb"] == [36, 22, 49]
    lo, hi = evidence["contrast"]["gain_range"]
    assert lo <= 1.2 <= hi
    json.dumps(evidence, allow_nan=False)
    shifted[0] = 255
    rejected, reason = read_markers(shifted, photometry="bounded")
    assert not rejected and reason["reason"] == "uncalibrated_border"


@pytest.mark.parametrize("body", [(42, 44), (67, 83), (62, 82)])
def test_subsampled_chroma_does_not_move_a_marker_or_complete_its_occlusion(body):
    frame = _frame(body=body)
    reference, support = read_markers(frame)
    observed, actual = read_markers(_jpeg(frame), photometry="bounded")
    assert reference == observed
    assert actual["body_status"] == support["body_status"]
    assert actual["contrast"]["method"] == "420"
    if actual["body_status"] == "partial":
        assert actual["possible_body_boxes"] == [[*body, 4, 4]]
        assert not any(o["label"] == "body" for o in observed)


def test_matching_average_colour_does_not_hide_alternating_stripes():
    frame = _frame()
    frame[44:48:2, 42:46] = [63, 197, 113]
    frame[45:48:2, 42:46] = [63, 183, 183]
    assert frame[44:48, 42:46].mean(axis=(0, 1)).tolist() == list(COLORS["body"])
    rows, evidence = read_markers(frame, photometry="bounded")
    assert not rows and evidence["reason"] == "inconsistent_contrast"


@pytest.mark.parametrize("mode", ["exact", "bounded"])
def test_eight_visible_pixels_are_not_an_actor_position_even_with_one_possible_box(mode):
    steps = run_approach("right", 10, target_motion="patrol", photometry=mode)["steps"]
    partial, following = steps[8:]
    report = partial["marker_evidence"]
    assert report["frame"] == 9 and report["body_pixels"] == 8
    assert report["body_status"] == "partial"
    assert report["possible_body_boxes"] == [[142, 46, 4, 4]]
    assert partial["body_position"] is partial["distance_after"] is partial["at_goal"] is None
    assert following["action"] is None and following["action_status"] == "controlled_unobserved"
    assert "possible_body_boxes" not in following["marker_evidence"]


def test_unexplained_loss_and_ambiguous_actuator_cannot_become_a_measurement():
    camera = MarkerCamera()
    frame = _frame()
    frame[44, 42] = BACKGROUND
    assert "body" not in camera.measure(0, frame, "body")
    assert camera.evidence["possible_body_boxes"] == []
    frame[44, 42] = COLORS["body"]
    frame[32:34, 60] = COLORS["body"]
    assert "body" not in camera.measure(1, frame, "body")
    assert camera.evidence["body_status"] == "ambiguous"
    assert "body" in camera.measure(2, _frame(), "body")
    with pytest.raises(ValueError):
        camera.measure(3, frame.astype(float), "body")
    assert camera.evidence == {"frame": 3} and not camera.objects
    with pytest.raises(ValueError):
        MarkerCamera(photometry="guess")


def test_low_saturation_without_external_colour_spread_cannot_use_attenuation():
    frame = _frame()
    # Preserve body luma but keep only half the chroma contrast. The surround
    # contains none of the spread that would justify an attenuated 4:2:0 fit.
    rgb = np.subtract(COLORS["body"], BACKGROUND)
    grey = rgb @ [0.299, 0.587, 0.114]
    frame[44:48, 42:46] = np.rint(BACKGROUND + 0.5 * (rgb + grey)).astype(np.uint8)
    detections, report = read_markers(frame, photometry="bounded")
    assert not detections and report["reason"] == "inconsistent_contrast"


def test_inconsistent_rings_and_unknown_colour_remain_unobserved():
    frame = _frame()
    frame[50:74, 24:58] = COLORS["target"]
    rows, evidence = read_markers(frame, photometry="bounded")
    assert not rows and evidence["reason"] == "ambiguous_rings"
    assert evidence["body_status"] == "unobserved"
    with pytest.raises(ValueError):
        read_markers(frame, photometry="future")


def test_attenuation_needs_neighbouring_pixels_outside_the_body():
    from lingshu.world_video.marker_sensor import YCC

    frame = np.full((HEIGHT, WIDTH, 3), BACKGROUND, np.uint8)
    # Centred 2x2 sampling over a block-aligned 4x4 square gives these
    # separable interpolation weights on the square and its one-pixel rim.
    edge = np.array([0.25, 0.75, 1.0, 1.0, 0.75, 0.25])
    patch = np.zeros((6, 6, 3))
    contrast = YCC @ np.subtract(COLORS["body"], BACKGROUND)
    patch[1:-1, 1:-1, 0] = contrast[0]
    patch[:, :, 1:] = np.outer(edge, edge)[:, :, None] * 0.55 * contrast[1:]
    rgb = patch @ np.linalg.inv(YCC).T + BACKGROUND
    frame[39:45, 39:45] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    rows, evidence = read_markers(frame, photometry="bounded")
    assert rows == [{"label": "body", "box": [40, 40, 4, 4]}]
    report = evidence["contrast"]["attenuation"]["body"]
    assert report["factor"] == pytest.approx(0.55, abs=0.02)
    assert report["outside_error_ratio"] < 0.1
    no_spread = np.full_like(frame, BACKGROUND)
    no_spread[40:44, 40:44] = frame[40:44, 40:44]
    assert read_markers(no_spread, photometry="bounded")[0] == []
