"""Native offline encoder, joining the sphere sampler and hexagonal NN layers."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json

import numpy as np

from lingshu.nn import hex_view
from lingshu.world.recon import spherical


_SCHEMA = "lingshu.hex-view/1"
_WIDTH = 32


@lru_cache(maxsize=2)
def _patch_sampler(step):
    return spherical.rgb_sampler(256, spherical.tangent_rays(hex_view.offsets(step)))


def describe(rgb):
    """Per-view features. This function never receives pose, identity or labels."""
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.shape != (256, 512, 3):
        raise ValueError("expected 256x512 uint8 ERP RGB")
    blocks = [spherical.ring_features(rgb)]
    for step in (4, 8):
        cells = _patch_sampler(step)(rgb)
        pooled = hex_view.pool(np.clip(cells / 255., 0., 1.))
        blocks.append(pooled.reshape(16, 32, -1))
    return np.concatenate(blocks, axis=2)


def training_pair(reference, query, rotation):
    """Build one area-weighted pair from co-centered, known-pose feature grids."""
    if any(not isinstance(g, np.ndarray) or g.shape != (16, 32, 144) for g in (reference, query)):
        raise ValueError("expected two grids from describe")
    ids = spherical.nearest_cells(rotation)
    return reference.reshape(512, 144)[ids], query.reshape(512, 144), spherical.area_weights().ravel()


def _digest(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def save(path, head, sources):
    """Write a new data-only file, with training source hashes for split checks."""
    if head.matrix.shape != (144, _WIDTH):
        raise ValueError("expected 144x32 projection")
    data = dict(schema=_SCHEMA, center=head.center.tolist(), matrix=head.matrix.tolist(),
                sources=_validate_sources(sources))
    payload = json.dumps(dict(data, sha256=_digest(data)), allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")


def _validate_sources(sources):
    if (not isinstance(sources, list) or not 1 <= len(sources) <= 1024
            or any(type(s) is not str or len(s) != 64 or any(c not in "0123456789abcdef" for c in s)
                   for s in sources)
            or len(set(sources)) != len(sources)):
        raise ValueError("expected distinct source SHA-256 values")
    return sorted(sources)


def check_split(sources, held):
    """Reject known training data in an evaluation set, even after renaming."""
    if set(_validate_sources(sources)).intersection(_validate_sources(held)):
        raise ValueError("overlap between training and evaluation")


def load(path):
    with path.open("rb") as stream:
        raw = stream.read(262145)
    if len(raw) > 262144:
        raise ValueError("oversized projection")
    try:
        data = json.loads(raw)
    except RecursionError as exc:
        raise ValueError("invalid projection encoding") from exc
    if (not isinstance(data, dict) or data.get("schema") != _SCHEMA
            or set(data) != {"schema", "matrix", "center", "sources", "sha256"}):
        raise ValueError("invalid projection schema")
    if data.pop("sha256") != _digest(data):
        raise ValueError("projection checksum mismatch")
    head = hex_view.Projection(data["center"], data["matrix"])
    if head.matrix.shape != (144, _WIDTH):
        raise ValueError("expected 144x32 projection")
    return head, _validate_sources(data["sources"])


def _cap_geometry(cap):
    if (not isinstance(cap, (list, tuple)) or len(cap) != 3
            or any(type(x) not in (int, float) for x in cap)):
        raise ValueError("expected [longitude, latitude, angular radius] in degrees")
    lon, lat, radius = cap
    if not (-180 <= lon <= 180 and -90 <= lat <= 90 and 10 <= radius <= 40):
        raise ValueError("invalid longitude, latitude or radius (10 to 40 degrees)")
    a, b = np.deg2rad([lon, lat])
    return np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)]), radius


def _local_structure(rays, axis, radius, a, b, w, scale, usable):
    """Worst contrast/structure agreement and color error in seven subcaps."""
    tangent = np.cross(np.eye(3)[np.argmin(np.abs(axis))], axis)
    tangent /= np.linalg.norm(tangent)
    phi = np.arange(6)[:, None] * np.pi / 3
    ring = np.cos(phi) * tangent + np.sin(phi) * np.cross(axis, tangent)
    angle = np.deg2rad(radius)
    centers = np.vstack([axis, np.cos(.55 * angle) * axis + np.sin(.55 * angle) * ring])
    areas = (rays @ centers.T >= np.cos(.48 * angle)).T * w
    if np.any(np.count_nonzero(areas, axis=1) < 3):
        return None
    evidence = np.count_nonzero(areas[:, usable], axis=1)
    areas /= areas.sum(axis=1, keepdims=True)
    # Stabilized contrast-structure term, pooled across RGB. Mean color
    # changes are checked separately, with no target-specific correction.
    u = a[None] - (areas @ a)[:, None, :]
    v = b[None] - (areas @ b)[:, None, :]
    scatter = np.sum(areas * (u * u + v * v).mean(axis=2), axis=1)
    residual = np.sum(areas * ((u - v) ** 2).mean(axis=2), axis=1)
    structure = 1. - residual / (scatter + 2 * (4 * scale) ** 2)
    color = areas @ np.abs(a - b).mean(axis=1)
    return float(structure.min()), float(color.max()), int(evidence.min())


def _regional_check(ref_rgb, query_rgb, estimate, axis, radius):
    region = dict(status="deferred", reason="no_alignment", observed=False)
    if estimate["rotation"] is None:
        return region
    # Predict held-out query pixels from the first RGB frame. Only complete
    # 4x4 blocks inside the spherical cap are compared, including at the seam.
    mask = spherical.directions(256) @ axis >= np.cos(np.deg2rad(radius))
    inside = mask.reshape(64, 4, 128, 4).all(axis=(1, 3))
    region["blocks"] = int(inside.sum())
    if region["blocks"] < 8:
        return dict(region, reason="too_small")
    pixels = inside.repeat(4, axis=0).repeat(4, axis=1)
    patch = spherical.rotate_erp(ref_rgb, estimate["rotation"], mask=pixels)
    light = estimate.get("photometric")
    if light is not None:
        # Never fit an exposure model on the target itself.
        patch = np.clip(light["gain"] * patch + light["bias"], 0., 255.)
    # Restore the block layout so the mean uses the same reduction order.
    predicted = np.zeros(ref_rgb.shape, dtype=patch.dtype)
    predicted[pixels] = patch
    w = spherical.area_weights(64)[inside]
    w = w / w.sum()

    def values(image):
        colors = image.reshape(64, 4, 128, 4, 3).mean(axis=(1, 3))[inside]
        luma = colors @ [.299, .587, .114]
        centered = luma - w @ luma
        return colors, centered, np.sqrt(w @ (centered * centered))

    a, u, su = values(predicted)
    b, v, sv = values(query_rgb)
    if min(su, sv) < 4.:
        return dict(region, reason="low_texture")
    corr = float(np.clip(w @ (u * v) / (su * sv), -1., 1.))
    errors = np.abs(a - b).mean(axis=1)
    error = float(w @ errors)
    region.update(correlation=corr, mean_abs_rgb=error)
    if light is not None:
        # Tighten support after compensating the background. Large changes in
        # part of the cap must not be hidden by a matching surround.
        scale = min(1., light["gain"])
        tail = float(w @ (errors > 16. * scale))
        region["outlier_area"] = tail
        # A white or black patch can agree perfectly after clipping even
        # when the underlying surface changes. Keep all pixels in the error
        # checks, but require shared, measurable channels for support.
        measured = query_rgb[pixels]
        shared = ((patch > .5) & (patch < 254.5) & (measured > 0) & (measured < 255))
        usable = np.zeros_like(pixels)
        usable[pixels] = shared.any(axis=1)
        blocks = usable.reshape(64, 4, 128, 4).sum(axis=(1, 3))[inside] >= 8
        parts = _local_structure(spherical.directions(64)[inside], axis, radius, a, b, w, scale, blocks)
        if parts is not None:
            structure, worst, live = parts
            region.update(min_structure=structure, max_local_mae=worst)
            if (corr >= .95 and error <= 8. * scale and tail <= .05
                    and structure >= .90 and worst <= 8. * scale):
                if live < 3:
                    return dict(region, reason="clipped_subregion", min_usable_blocks=live)
                return dict(region, status="supported", reason=None)
    elif corr >= .75 and error <= 32:
        return dict(region, status="supported", reason=None)
    if corr < .4 and error > 12:
        return dict(region, status="conflict", reason="appearance_disagreement")
    return dict(region, reason="uncertain_appearance")


def compare(reference, query, *, head=None, cap=None, refine=False, mount_mask=None):
    """Return feature grids, a tentative turn, and an optional local check.

    The cap is in query coordinates. It excludes every receptive field touching
    the target from matching. The checks concern these two frames only.
    With refine=True, the brightness-adjusted features are used only for
    registration. A fixed mount mask instead excludes one known occluder
    from both views and provides no local claim. Returned grids remain
    independent single-frame features.
    """
    if type(refine) is not bool:
        raise ValueError("expected a boolean refinement flag")
    fixed = mount_mask is not None
    if fixed and (cap is not None or not refine):
        raise ValueError("mount_mask requires refinement and cannot be combined with cap")
    region = mount_mask if fixed else cap
    geometry = _cap_geometry(region) if region is not None else None
    ref, cur = describe(reference), describe(query)
    if refine:
        from . import _photometric
        bg = _photometric.normalize(reference, query, cur, geometry, fixed=fixed)
        if head is not None:
            bg = head(bg)
    if head is not None:
        ref, cur = head(ref), head(cur)
    if not refine:
        bg = cur
    base = ref
    if geometry is not None:
        axis, radius = geometry
        # Four pooled rings plus the one-cell hex stencil span at most 5 * 8
        # degrees. Add 2 degrees for bilinear sampling in the input 256x512 ERP.
        bg = bg.copy()
        excluded = spherical.directions() @ axis >= np.cos(np.deg2rad(radius + 42))
        bg[excluded] = 0
        if fixed:
            base = ref.copy()
            base[excluded] = 0
    estimate = spherical.estimate_turn(base, bg)
    if refine:
        estimate = _photometric.refine(reference, query, estimate, geometry, fixed=fixed)
    if fixed:
        return ref, cur, dict(estimate, mount_mask=list(mount_mask)), None
    if geometry is None:
        return ref, cur, estimate, None
    local = _regional_check(reference, query, estimate, axis, radius)
    return ref, cur, estimate, dict(local, cap=list(cap))
