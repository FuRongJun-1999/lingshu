"""Numeric guards for SVG parsing, dash splitting, and rasterization."""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT / "bridges" / "blender"
if str(BRIDGE) not in sys.path:
    sys.path.insert(0, str(BRIDGE))

from wm_bridge.factory.vec import raster


NEEDS_NUMPY = pytest.mark.skipif(raster.np is None, reason="rasterization requires numpy")
NONFINITE = (float("nan"), float("inf"), -float("inf"))
BAD_NUMS = NONFINITE + (True, False, "10", 10**400, None)
NON_POS_NUMS = (0, 0.0, -1, -5) + BAD_NUMS
BAD_SVG_NUMS = ("NaN", "inf", "-Inf", "1e500")
TRANSPARENT = (0.0, 0.0, 0.0, 0.0)
SVG = """<svg width="20px" viewBox="0,0 20,20">
  <g fill="#f00" opacity="0.5">
    <rect transform="translate(1, 1)" width="4" height="4" fill-opacity=".5"/>
    <circle cx="8" cy="3" r="2"/>
    <ellipse cx="15" cy="3" rx="3" ry="2"/>
    <polygon points="1,7 5,7 5,11 1,11"/>
    <polyline points="7,7 10,7 10,10" stroke="#0f0"/>
    <path d="M13 7h4v4h-4z"/>
  </g>
  <line x1="1.5" y1="15.5" x2="19" y2="15.5" stroke="rgb(0,0,255)"
        stroke-width="1" stroke-opacity="0.5" stroke-dasharray="2 2"/>
</svg>"""


def test_stdlib_geometry_and_styles_without_numpy(monkeypatch):
    monkeypatch.setattr(raster, "np", None)
    shapes, meta, report = raster.parse_svg(SVG)
    assert meta == {"width": 20, "height": 20, "viewbox": (0, 0, 20, 20)}
    assert report["unsupported"] == {}
    assert [s["kind"] for s in shapes] == [
        "rect", "circle", "ellipse", "polygon", "polyline", "path", "line",
    ]
    assert all(math.isfinite(c) for shape in shapes for sp in shape["subpaths"]
               for point in sp for c in point)
    assert shapes[0]["subpaths"][0] == [(1, 1), (5, 1), (5, 5), (1, 5)]
    assert raster._Ctx._style_color(shapes[0], "fill", "fill-opacity")[1] == 0.25
    line = shapes[-1]
    segments = raster._dash_split(line["subpaths"][0], False, line["dash"], 1)
    assert segments[0] == ((1.5, 15.5), (3.5, 15.5))
    assert segments[1] == ((5.5, 15.5), (7.5, 15.5))
    with pytest.raises(ValueError, match="points"):
        raster.parse_svg('<svg><polyline points="1,0 NaN,2 3,4"/></svg>')
    with pytest.raises(ValueError, match="coordinates"):
        raster.parse_svg('<svg><line x2="1e308" transform="scale(2)"/></svg>')
    with pytest.raises(ModuleNotFoundError, match="numpy"):
        raster.rasterize(SVG)
    with pytest.raises(ModuleNotFoundError, match="numpy"):
        raster.iou([], [])


@NEEDS_NUMPY
def test_roundtrip_pixels_opacity_and_mask():
    img, report = raster.rasterize(SVG, ss=1)
    assert img.shape == (20, 20, 4)
    assert report["unsupported"] == {}
    assert report["shapes_parsed"] == report["shapes_drawn"] == 7
    assert tuple(img[2, 2]) == (64, 0, 0, 64)
    assert tuple(img[3, 8]) == (128, 0, 0, 128)
    assert tuple(img[15, 2]) == (0, 0, 128, 128)
    assert img[15, 4, 3] == 0
    mask, other, _ = raster.foreground_mask(SVG, 20, 20, ss=1, threshold=0.5)
    assert (img == other).all()
    assert not mask[2, 2] and mask[3, 8] and mask[15, 2] and not mask[15, 4]


def test_omitted_dimensions_and_fractional_units():
    assert raster.parse_svg("<svg/>")[1] == {
        "width": 300, "height": 150, "viewbox": (0, 0, 300, 150),
    }
    assert raster.parse_svg('<svg viewBox="-3.5, +2, 4e1, 10.75"/>')[1] == {
        "width": 40, "height": 10.75, "viewbox": (-3.5, 2, 40, 10.75),
    }
    meta = raster.parse_svg('<svg width=" 100.5px " height="1e2"/>')[1]
    assert meta["width"] == 100.5 and meta["height"] == 100


@pytest.mark.parametrize("name", ("width", "height"))
@pytest.mark.parametrize("raw", ("", "   ", "auto", "abc", "px", "0", "-10", "0px",
                                 "10px 20px", "100oops", "x1", "1e-500") + BAD_SVG_NUMS)
def test_bad_svg_dimensions(name, raw):
    with pytest.raises(ValueError, match=name):
        raster.parse_svg(f'<svg {name}="{raw}"/>')


@pytest.mark.parametrize("vb", ("", "  ", "0 0", "0 0 1 1 2", "bad", "0 0 junk 10 10",
                                "0 0 10 10px", "0,,0,10,10", "0 0 0 10", "0 0 -10 10",
                                "0 0 10 0", "0 0 10 -10"))
def test_viewbox_requires_exactly_four_numbers_and_positive_size(vb):
    with pytest.raises(ValueError, match="viewBox"):
        raster.parse_svg(f'<svg viewBox="{vb}"/>')


@pytest.mark.parametrize("bad", BAD_SVG_NUMS)
def test_nonfinite_viewbox_component(bad):
    for i in range(4):
        fields = ["0", "0", "10", "10"]
        fields[i] = bad
        with pytest.raises(ValueError, match="viewBox"):
            raster.parse_svg('<svg viewBox="%s"/>' % " ".join(fields))


@pytest.mark.parametrize("tag,attrs", [
    ("rect", "x y width height"), ("circle", "cx cy r"),
    ("ellipse", "cx cy rx ry"), ("line", "x1 y1 x2 y2"),
])
@pytest.mark.parametrize("bad", BAD_SVG_NUMS)
def test_nonfinite_geometry_attributes(tag, attrs, bad):
    for name in attrs.split():
        elem = ET.Element(tag, dict.fromkeys(attrs.split(), "5"))
        elem.set(name, bad)
        with pytest.raises(ValueError, match=name):
            raster._geometry(tag, elem)
        with pytest.raises(ValueError, match=name):
            raster.parse_svg(f'<svg>{ET.tostring(elem, encoding="unicode")}</svg>')


@pytest.mark.parametrize("tag", ("polygon", "polyline"))
@pytest.mark.parametrize("bad", BAD_SVG_NUMS + ("abc",))
def test_bad_point_cannot_be_dropped_from_a_list(tag, bad):
    elem = ET.Element(tag, points=f"1,0 2,{bad} 3,4 5,6")
    with pytest.raises(ValueError, match="points"):
        raster._geometry(tag, elem)


@pytest.mark.parametrize("d", [f"M0 0L1 1L{bad} 2" for bad in BAD_SVG_NUMS] +
                         ["M1e308 0h1e308", "M0 1e308l0 1e308"])
def test_nonfinite_path_rejects_the_whole_path_as_unsupported(d):
    assert raster._path_subpaths(d) == ([], [])
    assert raster._geometry("path", ET.Element("path", d=d)) == ([], False)
    shapes, _, report = raster.parse_svg(f'<svg><path d="{d}"/></svg>')
    assert shapes == [] and report["unsupported"] == {"path:empty": 1}


@pytest.mark.parametrize("bad", BAD_SVG_NUMS)
def test_nonfinite_transform_and_applied_points(bad):
    for transform in (f"translate({bad},0)", f"scale(1,{bad})", f"rotate(45 {bad} 2)",
                      f"matrix(1 0 0 1 0 {bad})"):
        with pytest.raises(ValueError, match="transform"):
            raster._parse_transform(transform)
    with pytest.raises(ValueError, match="coordinates"):
        raster._apply(raster._mat_identity(), [(0, float(bad))])


@pytest.mark.parametrize("element", [
    '<rect x="1e308" width="1e308" height="1"/>',
    '<circle cx="1e308" r="1e308"/>',
    '<line x2="1e308" transform="scale(2)"/>',
    '<g transform="scale(1e308) scale(2)"/>',
])
def test_finite_inputs_cannot_emit_overflowed_geometry(element):
    with pytest.raises(ValueError):
        raster.parse_svg(f"<svg>{element}</svg>")


@NEEDS_NUMPY
def test_overflow_during_bounds_color_conversion_or_drawing():
    for element in (
        '<line x2="1e308" stroke="#fff" stroke-width="1e308"/>',
        '<line x1="-1e308" x2="1e308" stroke="#fff"/>',
        '<rect width="1" height="1" fill="rgb(1e308,0,0)"/>',
    ):
        with pytest.raises(ValueError):
            raster.rasterize(f'<svg viewBox="0 0 2 2">{element}</svg>', ss=1)
    with pytest.raises(ValueError):
        raster.rasterize('<svg viewBox="0 0 2 2"/>', background=(0, 0, 1e308))


def _check_bad_dashes():
    points = [(0, 1), (8, 1)]
    for dash in ("-1 2", "1 -2", "-1 -2", "2,nan", "inf 2", "-inf 2", "1e500 2",
                 "1e308 2", "bad", "1 rubbish 2", "1,,2", "1e-300 1e-300", "2 1e-300"):
        with pytest.raises(ValueError, match="stroke-dasharray"):
            raster._dash_split(points, False, dash, 2)
        if raster.np is not None:
            svg = (f'<svg viewBox="0 0 8 2"><line x2="8" y1="1" y2="1" '
                   f'stroke="#fff" stroke-dasharray="{dash}"/></svg>')
            with pytest.raises(ValueError, match="stroke-dasharray"):
                raster.rasterize(svg, ss=2)


def test_invalid_dash_patterns_terminate():
    # Isolate the loop so a regression cannot hang the pytest process.
    result = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve())],
        capture_output=True, text=True, encoding="utf-8", timeout=5,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("ss", NON_POS_NUMS)
def test_dash_split_validates_scale_before_solid_or_empty_shortcuts(ss):
    with pytest.raises(ValueError, match="ss"):
        raster._dash_split([], False, None, ss)
    with pytest.raises(ValueError, match="ss"):
        raster._dash_split([(0, 0), (4, 0)], False, "2 2", ss)


@pytest.mark.parametrize("bad", NONFINITE + (10**400,))
def test_dash_split_rejects_nonfinite_vertices(bad):
    for dash in (None, "none", "2 2", "0 0"):
        for pt in ((bad, 1), (1, bad)):
            with pytest.raises(ValueError, match="coordinates"):
                raster._dash_split([(0, 0), pt], False, dash, 1)


def test_dash_split_solid_zero_and_across_vertices():
    a, b, c = (0, 0), (1, 0), (6, 0)
    for dash in (None, "", "   ", " none ", "NONE"):
        assert raster._dash_split([a, b, c], True, dash, 1) == [(a, b), (b, c), (c, a)]
    assert raster._dash_split([a, c], False, "0 0", 1) == []
    assert raster._dash_split([a, c], False, "0,2", 1) == [
        (a, a), ((2, 0), (2, 0)), ((4, 0), (4, 0)),
    ]
    for dash in ("2", "2, 2"):
        assert raster._dash_split([a, b, b, c], False, dash, 1) == [
            (a, b), (b, (2, 0)), ((4, 0), c),
        ]


@NEEDS_NUMPY
@pytest.mark.parametrize("bad", NON_POS_NUMS + (1.5, 2.0, 10.5, "2"))
def test_canvas_arguments_require_positive_integers(bad):
    names = ("ss",) if bad is None else ("width", "height", "ss")
    for name in names:
        for fn in (raster.rasterize, raster.foreground_mask):
            with pytest.raises(ValueError, match=name):
                fn("<svg/>", **{name: bad})


@NEEDS_NUMPY
def test_rounded_defaults_and_valid_background():
    svg = '<svg width="4.6px" height="2.4px"/>'
    img, report = raster.rasterize(svg, background=(0.5, 1, 0))
    assert (report["width"], report["height"]) == (5, 2)
    assert tuple(img[0, 0]) == (128, 255, 0, 255)
    img, _ = raster.rasterize(svg, width=3, background=(0, 0, 1, 0.5))
    assert img.shape == (2, 3, 4) and tuple(img[0, 0]) == (0, 0, 255, 128)
    with pytest.raises(ValueError, match="width"):
        raster.rasterize('<svg width=".1"/>')


@NEEDS_NUMPY
@pytest.mark.parametrize("bad", BAD_NUMS)
def test_background_and_threshold_require_finite_numbers(bad):
    for i in range(4):
        bg = list(TRANSPARENT)
        bg[i] = bad
        with pytest.raises(ValueError, match="background"):
            raster.rasterize(SVG, background=bg)
    with pytest.raises(ValueError, match="threshold"):
        raster.foreground_mask(SVG, threshold=bad)


@NEEDS_NUMPY
@pytest.mark.parametrize("bg", (None, (), (1, 2), (0, 1, 2, 3, 4)))
def test_background_requires_rgb_or_rgba(bg):
    with pytest.raises(ValueError, match="background"):
        raster.rasterize(SVG, background=bg)


@NEEDS_NUMPY
@pytest.mark.parametrize("bad", NONFINITE + (1e308, 10**400))
def test_draw_rejects_nonfinite_coordinates_before_painting(bad):
    ctx = raster._Ctx(8, 8, 2, TRANSPARENT)
    for pt in ((bad, 2), (1, bad)):
        shape = {"fill": "#fff", "closed": True,
                 "subpaths": [[(1, 1), (3, 1), (3, 3)], [(0, 0), pt, (0, 2)]]}
        with pytest.raises(ValueError, match="coordinates"):
            ctx.draw(shape)
        assert not ctx.painted.any()


@NEEDS_NUMPY
@pytest.mark.parametrize("bad", NONFINITE + (True, False, None, -1, "none", "1e500", 1e308))
def test_draw_rejects_bad_stroke_width_before_painting(bad):
    ctx = raster._Ctx(8, 8, 2, TRANSPARENT)
    shape = {"stroke": "#fff", "fill": "#f00", "closed": True,
             "subpaths": [[(1, 1), (3, 1), (3, 3)]], "stroke_width": bad}
    with pytest.raises(ValueError, match="stroke-width"):
        ctx.draw(shape)
    assert not ctx.painted.any()


@NEEDS_NUMPY
def test_stroke_width_zero_skips_stroke_and_negative_fails():
    svg = '<svg viewBox="0 0 4 4"><line x2="3" stroke="#fff" stroke-width="%s"/></svg>'
    img, report = raster.rasterize(svg % "0")
    assert not img.any() and report["shapes_drawn"] == 0
    with pytest.raises(ValueError, match="stroke-width"):
        raster.rasterize(svg % "-1")


@pytest.mark.parametrize("bad", NONFINITE + (True, False, "bad", "1e500"))
def test_style_opacity_cannot_be_hidden_by_clamping_or_missing_paint(bad):
    for key in ("fill", "stroke"):
        opacity_key = f"{key}-opacity"
        for name in ("opacity", opacity_key):
            for paint in ("#123", "none"):
                with pytest.raises(ValueError, match="opacity"):
                    raster._Ctx._style_color({key: paint, name: bad}, key, opacity_key)


@pytest.mark.parametrize("bad", BAD_SVG_NUMS)
def test_rgb_rejects_nonfinite_channels(bad):
    for value in (f"rgb({bad},0,0)", f"rgb(0,1,{bad},2)", f"rgba(0,1,2,{bad})"):
        with pytest.raises(ValueError, match="rgb"):
            raster._color(value)


@NEEDS_NUMPY
@pytest.mark.parametrize("bad", BAD_SVG_NUMS + ("bad",))
def test_bad_svg_styles_rejected_end_to_end(bad):
    for name in ("opacity", "fill-opacity", "stroke-opacity", "stroke-width"):
        svg = (f'<svg viewBox="0 0 8 8"><g {name}="{bad}">'
               '<rect width="6" height="6" fill="#f00" stroke="#00f"/></g></svg>')
        with pytest.raises(ValueError, match=name):
            raster.rasterize(svg)
    with pytest.raises(ValueError, match="rgb"):
        raster.rasterize(f'<svg><rect width="1" height="1" fill="rgb(0,{bad},0)"/></svg>')


if __name__ == "__main__":
    _check_bad_dashes()
