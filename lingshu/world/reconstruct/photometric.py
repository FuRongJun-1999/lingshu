"""Refine a small, already registered camera component with RGB patch tracks.

Native tracks propose overlapping projective regions. Independent image corners
then supply subpixel correspondences for bundle adjustment. Only the original
landmarks and native feature indices are published.
"""

from __future__ import annotations

import cv2
import numpy as np
import pycolmap


def _interior(mask):
    # Covers patch radius, cubic interpolation support and small flow corrections.
    return cv2.erode(mask, np.ones((19, 19), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)


def _patch_vectors(image, points):
    patches = np.array([cv2.getRectSubPix(image, (11, 11), tuple(point))
                        for point in points], dtype=np.float32)
    vectors = patches.reshape(len(points), -1)
    # Center each color channel to reject matches supported only by mean color.
    patches -= patches.mean(axis=(1, 2), keepdims=True)
    return vectors


def _match_corners(left, right, right_domain, left_support, right_support, corners):
    matched = np.full((len(corners), 2), np.nan)
    best = np.zeros(len(corners))
    flow = dict(winSize=(13, 13), maxLevel=0, minEigThreshold=1e-5,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, .005))
    x, y = np.rint(corners).astype(int).T
    size = left.shape[1::-1]
    for _ in range(6):
        if len(left_support) < 12:
            break
        warp, inliers = cv2.findHomography(left_support, right_support, cv2.RANSAC, 1.,
                                           maxIters=1500, confidence=.995)
        if warp is None or inliers.sum() < 12:
            break
        remaining = inliers.ravel() == 0
        left_support, right_support = left_support[remaining], right_support[remaining]
        rectified = cv2.warpPerspective(right, warp, size, flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
        # Exclude original invalid source pixels even under local minification.
        domain = cv2.warpPerspective(right_domain, warp, size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        indices = np.flatnonzero(_interior(domain)[y, x])
        if not len(indices):
            continue
        start = corners[indices].reshape(-1, 1, 2)
        end, forward, _ = cv2.calcOpticalFlowPyrLK(left, rectified, start, None, **flow)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(rectified, left, end, None, **flow)
        consistent = (forward.ravel().astype(bool) & reverse.ravel().astype(bool)
                      & (np.linalg.norm(start - back, axis=2).ravel() < .35)
                      & (np.linalg.norm(start - end, axis=2).ravel() < 2.))
        if not consistent.any():
            continue
        indices = indices[consistent]
        source, target = start[consistent, 0], end[consistent, 0]
        a, b = _patch_vectors(left, source), _patch_vectors(rectified, target)
        correlation = np.sum(a * b, axis=1) / (
            np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-10)
        keep = (correlation > .92) & (correlation > best[indices])
        if keep.any():
            matched[indices[keep]] = cv2.perspectiveTransform(target[keep, None], warp)[:, 0]
            best[indices[keep]] = correlation[keep]
    return matched


def _auxiliary_tracks(images, buffers, cameras, poses):
    colors = [buffers[im.name][0] for im in images]
    domains = []
    for im, color in zip(images, colors):
        mask = buffers[im.name][1]
        domains.append(np.full(color.shape[:2], 255, np.uint8) if mask is None else mask)
    # Cubic resampling of the partner must also respect its native alpha domain.
    cubic_support = [cv2.erode(mask, np.ones((5, 5), np.uint8),
                               borderType=cv2.BORDER_CONSTANT, borderValue=0) for mask in domains]
    support = [{p.point3D_id: p.xy - .5 for p in im.points2D if p.has_point3D()}
               for im in images]
    for i, color in enumerate(colors):
        corners = cv2.goodFeaturesToTrack(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY),
                                          1000, .002, 6, mask=_interior(domains[i]))
        if corners is None:
            continue
        corners = corners[:, 0]
        observations = np.full((len(corners), len(images), 2), np.nan)
        observations[:, i] = corners
        for j, partner in enumerate(colors):
            if i == j:
                continue
            common = sorted(support[i].keys() & support[j].keys())
            if len(common) < 12:
                continue
            src, dst = (np.array([support[index][k] for k in common]) for index in (i, j))
            observations[:, j] = _match_corners(color, partner, cubic_support[j], src, dst, corners)
        for row in observations:
            ids = np.flatnonzero(np.isfinite(row).all(axis=1))
            if len(ids) < 3:
                continue
            # COLMAP samples the center of the top-left pixel at (0.5, 0.5).
            pixels = row[ids] + .5
            normalized = [cameras[j].cam_from_img(x) for j, x in zip(ids, pixels)]
            if any(x is None for x in normalized) or not np.isfinite(normalized).all():
                continue
            rays = np.column_stack((normalized, np.ones(len(ids))))
            rays /= np.linalg.norm(rays, axis=1, keepdims=True)
            xyz = pycolmap.triangulate_multi_view_point([poses[j] for j in ids], rays)
            if xyz is None or not np.isfinite(xyz).all():
                continue
            in_camera = [poses[j] @ np.r_[xyz, 1.] for j in ids]
            if any(p[2] <= 0 for p in in_camera):
                continue
            projected = [cameras[j].img_from_cam(p) for j, p in zip(ids, in_camera)]
            if any(p is None or not np.isfinite(p).all() for p in projected):
                continue
            if np.max(np.linalg.norm(np.asarray(projected) - pixels, axis=1)) <= 1.25:
                yield ids, pixels, xyz


def refine_component(native, destination, buffers, threads):
    """Keep the native model on disk and write a candidate only after validation."""
    if not buffers:
        return native, {"status": "outside_capture_budget_or_disabled"}
    model = pycolmap.Reconstruction(native)
    images = sorted((im for im in model.images.values() if im.has_pose), key=lambda im: im.name)
    if len(images) < 3 or any(im.name not in buffers for im in images):
        return native, {"status": "insufficient_registered_views"}
    cameras = [model.camera(im.camera_id) for im in images]
    if any(buffers[im.name][0].shape[:2] != (cam.height, cam.width)
           for im, cam in zip(images, cameras)):
        return native, {"status": "incompatible_image_dimensions"}
    poses = [im.cam_from_world().matrix() for im in images]
    sizes = [len(im.points2D) for im in images]
    native_count = model.num_points3D()
    model.update_point_3d_errors()
    initial_error = model.compute_mean_reprojection_error()
    added = []
    support_per_image = np.zeros(len(images), dtype=int)
    for ids, pixels, xyz in _auxiliary_tracks(images, buffers, cameras, poses):
        track = pycolmap.Track()
        for j, xy in zip(ids, pixels):
            im = images[j]
            track.add_element(im.image_id, len(im.points2D))
            im.points2D.append(pycolmap.Point2D(xy))
        added.append(model.add_point3D(xyz, track))
        support_per_image[ids] += 1
    record = {"auxiliary_tracks": len(added), "observations_per_view": support_per_image.tolist(),
              "native_landmarks": native_count, "native_error_before_px": initial_error}
    if min(support_per_image) < 30:
        return native, dict(record, status="insufficient_photometric_support")
    options = pycolmap.BundleAdjustmentOptions()
    options.print_summary = False
    options.ceres.loss_function_type = pycolmap.LossFunctionType.SOFT_L1
    options.ceres.loss_function_scale = .35
    options.ceres.solver_options.num_threads = threads
    options.ceres.solver_options.function_tolerance = 1e-8
    config = pycolmap.BundleAdjustmentConfig()
    for im in images:
        config.add_image(im.image_id)
    config.fix_gauge(pycolmap.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
    solver = pycolmap.create_default_bundle_adjuster(options, config, model)
    summary = solver.solve()
    record["solver"] = summary.brief_report()
    if not summary.is_solution_usable():
        return native, dict(record, status="unusable_solution")
    del solver
    for point_id in added:
        model.delete_point3D(point_id)
    for im, size in zip(images, sizes):
        del im.points2D[size:]
    model.update_point_3d_errors()
    error = model.compute_mean_reprojection_error()
    record["native_error_after_px"] = error if np.isfinite(error) else None
    if (model.num_points3D() != native_count or not model.is_valid()
            or not np.isfinite(error) or error > initial_error + .25):
        return native, dict(record, status="native_validation_failed")
    destination.mkdir()
    model.write(destination)
    return destination, dict(record, status="refined")
