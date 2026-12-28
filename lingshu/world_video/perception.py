"""Pixel observations. Boxes use half-open source-pixel coordinates throughout."""

import base64
import math
import zlib
from pathlib import Path

import numpy as np

from lingshu.nn.hex_hier import perceive_scene_hex
from lingshu.world.time_core import cred_blend, cred_factor
from .geometry import center as center, clip_box, iou as iou


CLASSES = """person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush""".split(
    ","
)
ASSETS = Path(__file__).parent / "assets"

def _detector_pixels(image):
    pixels = image.astype(np.float32, copy=False) - np.array([103.53, 116.28, 123.675], np.float32)
    return pixels / np.array([57.375, 57.12, 58.395], np.float32)


def _tracker_pixels(image):
    pixels = image.astype(np.float32) / 255.0
    return (pixels - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
        [0.229, 0.224, 0.225], np.float32
    )


# Decoded frames have only 256 possible pixel values per channel.
_PIXELS = np.arange(256, dtype=np.float32)[:, None, None]
_DETECTOR_LUT = _detector_pixels(_PIXELS)
_TRACKER_LUT = _tracker_pixels(_PIXELS)


def _detector_blob(frame, w, h, ox, oy):
    """Write normalized RGB planes directly into the letterboxed NCHW input."""
    import cv2

    image = cv2.resize(frame, (w, h))
    blob = np.empty((1, 3, 416, 416), np.float32)
    blob[0] = _DETECTOR_LUT[0].reshape(3, 1, 1)  # Black padding after normalization.
    content = blob[0, :, oy : oy + h, ox : ox + w]
    if image.dtype == np.uint8:
        b, g, r = cv2.split(image)
        for i, channel in enumerate((r, g, b)):
            cv2.LUT(channel, _DETECTOR_LUT[:, 0, i], dst=content[i])
    else:
        content[:] = _detector_pixels(image[:, :, ::-1]).transpose(2, 0, 1)
    return blob


def context_side(w, h):
    """Side of the square context around a w x h box, as padded by SiamRPN."""
    pad = (w + h) * 0.5
    return np.sqrt((w + pad) * (h + pad))


def shape_observations(bgr):
    import cv2

    h, w = bgr.shape[:2]
    scale = min(1.0, 128 / max(h, w))
    small = cv2.resize(
        bgr,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    reading = perceive_scene_hex(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), recover_noise=True)
    if not reading:
        return []
    x, y, r, b = reading["bbox"]
    sx, sy = w / small.shape[1], h / small.shape[0]
    box = clip_box((x * sx, y * sy, (r - x + 1) * sx, (b - y + 1) * sy), w, h)
    result = dict(label=reading["category"], box=box, score=float(reading["confidence"]))
    if (reading.get("shape") and bgr.dtype == np.uint8
            and reading.get("features", {}).get("method") != "noise_matched_shape"):
        from .shape_regions import refine_single

        result = refine_single(bgr, result)
    return [result]


class ObjectDetector:
    """NanoDet Plus m 416. Decode the model's anchor-free distribution heads."""

    def __init__(self, path=None, threshold=0.35):
        import cv2

        path = Path(path) if path else ASSETS / "nanodet.onnx"
        if not path.is_file():
            raise FileNotFoundError(f"找不到离线检测模型 {path}")
        self.net = cv2.dnn.readNetFromONNX(np.fromfile(path, dtype=np.uint8))
        self.threshold = threshold

    def __call__(self, frame):
        import cv2

        height, width = frame.shape[:2]
        scale = min(416 / width, 416 / height)
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        ox, oy = (416 - w) // 2, (416 - h) // 2
        self.net.setInput(_detector_blob(frame, w, h, ox, oy))
        outputs = [
            arr.reshape(-1, arr.shape[-1])
            for arr in self.net.forward(self.net.getUnconnectedOutLayersNames())
        ]
        boxes, scores, groups = [], [], []
        for conf in (a for a in outputs if a.shape[1] == len(CLASSES)):
            dist = next(a for a in outputs if a.shape == (len(conf), 32))
            grid = round(len(conf) ** 0.5)
            stride = round(416 / grid)
            labels = conf.argmax(axis=1)
            prob = conf[np.arange(len(conf)), labels]
            indices = np.flatnonzero(prob >= self.threshold)
            if not len(indices):
                continue
            logits = dist[indices].reshape(-1, 4, 8)
            weights = np.exp(logits - logits.max(axis=2, keepdims=True))
            lengths = (weights @ np.arange(8)) / weights.sum(axis=2) * stride
            for idx, (left, top, right, bottom) in zip(indices, lengths):
                cx, cy = (
                    (idx % grid) * stride + (stride - 1) / 2,
                    (idx // grid) * stride + (stride - 1) / 2,
                )
                box = clip_box(
                    (
                        (cx - left - ox) * width / w,
                        (cy - top - oy) * height / h,
                        (left + right) * width / w,
                        (top + bottom) * height / h,
                    ),
                    width,
                    height,
                )
                if min(box[2:]) >= 2:
                    boxes.append(box)
                    scores.append(float(prob[idx]))
                    groups.append(int(labels[idx]))
        if not boxes:
            return []
        kept = cv2.dnn.NMSBoxesBatched(boxes, scores, groups, self.threshold, 0.55)
        return [
            dict(label=CLASSES[groups[i]], box=boxes[i], score=scores[i])
            for i in np.asarray(kept).ravel()[:32]
        ]


def _appearance_patch(frame, box):
    import cv2

    x, y, w, h = box
    gray = cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (32, 32))


def _patch_detail(patch):
    import cv2

    return cv2.mean(cv2.absdiff(patch, cv2.blur(patch, (3, 3))))[0]


class RegionTracker:
    """ViTTrack with an explicit serializable template and prior rectangle."""

    def __init__(self, roi, state=None):
        import cv2

        self.roi = list(roi)
        self.box = state["box"] if state else None
        # Checkpoints written before size smoothing store only the integer box.
        self.size = state.get("size") if state else None
        if self.size is None and self.box is not None:
            self.size = [float(v) for v in self.box[2:]]
        self.template = state["template"] if state else None
        self.misses = state.get("misses", 0) if state else 0
        self.net = cv2.dnn.readNetFromONNX(
            np.fromfile(ASSETS / "vittrack.onnx", np.uint8)
        )
        axis = np.hanning(18)[1:-1].astype(np.float32)
        self.window = np.outer(axis, axis)
        if self.template:
            data = np.frombuffer(base64.b64decode(self.template), np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            self.net.setInput(self._blob(image), "template")
        self.appearance = None
        self.reference_detail = 0.0
        if state and state.get("appearance"):
            self.appearance = np.frombuffer(
                base64.b64decode(state["appearance"]), np.uint8
            ).reshape(32, 32)
            self.reference_detail = _patch_detail(self.appearance)

    def state(self):
        return {
            "box": self.box,
            "size": self.size,
            "template": self.template,
            "misses": self.misses,
            "appearance": base64.b64encode(self.appearance.tobytes()).decode("ascii")
            if self.appearance is not None
            else None,
        }

    @staticmethod
    def _blob(image):
        import cv2

        pixels = cv2.LUT(image, _TRACKER_LUT) if image.dtype == np.uint8 else _tracker_pixels(image)
        return cv2.dnn.blobFromImage(pixels)

    @staticmethod
    def _crop(frame, box, factor, size):
        import cv2

        x, y, w, h = box
        side = int(np.ceil(np.sqrt(w * h) * factor))
        left, top = x + int((w - side) / 2), y + int((h - side) / 2)
        height, width = frame.shape[:2]
        right, bottom = left + side, top + side
        part = frame[
            max(0, top) : min(height, bottom), max(0, left) : min(width, right)
        ]
        crop = cv2.copyMakeBorder(
            part,
            max(0, -top),
            max(0, bottom - height),
            max(0, -left),
            max(0, right - width),
            cv2.BORDER_CONSTANT,
        )
        return cv2.resize(crop, (size, size)), left, top, side

    def _reacquire(self, frame):
        import cv2

        x, y, w, h = self.box
        padx, pady = int(2.5 * w), int(2.5 * h)
        x0, y0 = max(0, x - padx), max(0, y - pady)
        roi = cv2.cvtColor(
            frame[y0 : y + h + pady, x0 : x + w + padx], cv2.COLOR_BGR2GRAY
        )
        candidates = []
        for scale in (0.75, 1.0, 1.25):
            sw, sh = max(8, round(scale * w)), max(8, round(scale * h))
            if sw > roi.shape[1] or sh > roi.shape[0]:
                continue
            ref = cv2.resize(self.appearance, (sw, sh))
            match = cv2.matchTemplate(roi, ref, cv2.TM_CCOEFF_NORMED)
            _, score, _, p = cv2.minMaxLoc(match)
            candidates.append((score, [x0 + p[0], y0 + p[1], sw, sh]))
        best = max(candidates, key=lambda v: v[0]) if candidates else (0, None)
        return best[1] if best[0] > 0.70 else None

    def observe(self, frame):
        import cv2

        height, width = frame.shape[:2]
        if self.box is None:
            self.box = clip_box(self.roi, width, height)
            if min(self.box[2:]) < 8:
                raise ValueError("目标框需要位于画面内，宽高至少 8 像素")
            self.size = [float(v) for v in self.box[2:]]
            image, *_ = self._crop(frame, self.box, 2, 128)
            if image.std(axis=(0, 1)).max() < 2:
                raise ValueError("请选中有可见纹理或边缘的物体")
            self.template = base64.b64encode(cv2.imencode(".png", image)[1]).decode(
                "ascii"
            )
            self.net.setInput(self._blob(image), "template")
            self.appearance = _appearance_patch(frame, self.box)
            self.reference_detail = _patch_detail(self.appearance)
            score = 1.0
        else:
            factor = 4 + min(2, self.misses // 3)
            search = self.box
            if (
                self.misses >= 3
                and self.misses % 3 == 0
                and self.appearance is not None
            ):
                search = self._reacquire(frame) or self.box
            image, x, y, side = self._crop(frame, search, factor, 256)
            self.net.setInput(self._blob(image), "search")
            response, sizes, offsets = self.net.forward(
                ["output1", "output2", "output3"]
            )
            response = response.reshape(16, 16)
            widths, heights = sizes.reshape(2, 16, 16) * side
            size_w, size_h = self.size
            # SiamRPN-style penalty: a candidate that changes scale or aspect ratio
            # needs a stronger response to win.
            # Positive box widths/heights are expected from the sigmoid size head.
            # Guard saturated zeroes when forming the ratios.
            scale = np.maximum(context_side(widths, heights) / context_side(size_w, size_h), 1e-6)
            stretch = (size_w / size_h) * np.maximum(heights, 1e-6) / np.maximum(widths, 1e-6)
            distortion = np.maximum(stretch, 1 / stretch) * np.maximum(scale, 1 / scale) - 1
            weights = response * self.window
            log_support = np.full_like(weights, -np.inf)
            np.log(weights, out=log_support, where=weights > 0)
            shape_weight = 0.15
            row, col = np.unravel_index((log_support - shape_weight * distortion).argmax(), weights.shape)
            # Keep the full position prior for ranking. A strong peak near the
            # search boundary can still be an observation of a fast target.
            score = float(response[row, col] * (0.5 + 0.5 * self.window[row, col]))
            if score < 0.20:
                self.misses += 1
                return []
            dx, dy = offsets.reshape(2, 16, 16)[:, row, col]
            cx = x + (col + float(dx)) * side / 16
            cy = y + (row + float(dy)) * side / 16
            # The regressed size jitters and drifts onto the background. Move the
            # running size toward it in proportion to the support for this candidate.
            penalty = cred_factor(shape_weight, distortion[row, col])
            rate = 0.38 * penalty * float(response[row, col])
            bw = cred_blend(size_w, float(widths[row, col]) * rate, 1 - rate)
            bh = cred_blend(size_h, float(heights[row, col]) * rate, 1 - rate)
            box = clip_box((cx - bw / 2, cy - bh / 2, bw, bh), width, height)
            oldw, oldh = search[2:]
            # Under occlusion the regressor can expand onto the surrounding scene.
            # Require stronger appearance support for abrupt shape/scale changes.
            change = max(bw / oldw, oldw / max(1, bw), bh / oldh, oldh / max(1, bh))
            aspect = (bw / max(1, bh)) / (self.roi[2] / self.roi[3])
            if min(box[2:]) < 3 or (
                score < 0.65 and (change > 1.7 or not 0.32 < aspect < 3.1)
            ):
                self.misses += 1
                return []
            if score < 0.65 and self.reference_detail > 0:
                # A weak peak on a smooth background can survive the geometry checks.
                if _patch_detail(_appearance_patch(frame, box)) < 0.20 * self.reference_detail:
                    self.misses += 1
                    return []
            self.box = box
            self.size = [bw, bh]
            self.misses = 0
        return [
            dict(label="target", box=self.box.copy(), score=score, template_id="T00001")
        ]


def _balanced_similarity(matrix, start, end, width, height):
    """Refine a RANSAC similarity on its inliers, balancing regions and residuals."""
    src, dst = start.astype(np.float64), end.astype(np.float64)
    # One vote per occupied cell before residual weighting. A textured
    # foreground patch should not get extra votes just for having many corners.
    cells = (src[:, 0] * (4 / width)).astype(int) + 4 * (src[:, 1] * (3 / height)).astype(int)
    counts = np.bincount(cells)
    spatial = 1.0 / counts[cells]
    for _ in range(3):
        error = np.linalg.norm(dst - src @ matrix[:, :2].T - matrix[:, 2], axis=1)
        # Cauchy weights with a floor in reduced-image pixels for near-exact flow.
        scale = 2 * max(0.15, float(np.median(error)))
        weights = spatial / (1 + (error / scale) ** 2)
        weights /= weights.sum()
        left, right = weights @ src, weights @ dst
        x, y = src - left, dst - right
        cross = (weights[:, None] * x).T @ y
        spread = weights @ (x * x).sum(axis=1)
        if spread < 1e-6:
            return None
        a = (cross[0, 0] + cross[1, 1]) / spread
        b = (cross[0, 1] - cross[1, 0]) / spread
        rotation_scale = np.array([[a, -b], [b, a]])
        matrix = np.column_stack((rotation_scale, right - rotation_scale @ left))
    return matrix


def _identity_camera_motion(reason, evidence, *, valid=False, inliers=0, confidence=0.0):
    return {
        "valid": bool(valid),
        "evidence": {**evidence, "reason": reason},
        "model": "similarity",
        "dx": 0.0,
        "dy": 0.0,
        "scale": 1.0,
        "rotation_rad": 0.0,
        "inliers": int(inliers),
        "confidence": round(float(confidence), 4),
        "matrix": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    }


class CameraMotionEstimator:
    """Pure-CPU sparse LK optical-flow + RANSAC similarity ego-motion estimator with bit-exact checkpoints."""

    MAX_SIDE = 160
    MIN_INLIERS = 8
    MIN_INLIER_RATIO = 0.40
    MIN_CORNER_SUPPORT = 0.25
    MAX_REPROJECTION_ERROR = 1.8
    MIN_HULL_FRACTION = 0.04
    MIN_SPAN_FRACTION = 0.40

    def __init__(self, state=None):
        self.prev_gray = None
        self.frame_size = None
        if state is not None:
            self._load_state(state)

    def _load_state(self, state):
        if not isinstance(state, dict):
            raise ValueError("相机运动检查点格式无效")
        shape = state.get("shape")
        frame_size = state.get("frame_size")
        encoded = state.get("gray")
        if shape is None and frame_size is None and encoded is None:
            self.prev_gray = None
            self.frame_size = None
            return
        if (
            not isinstance(shape, list)
            or len(shape) != 2
            or not all(type(v) is int and v > 0 for v in shape)
            or not isinstance(frame_size, list)
            or len(frame_size) != 2
            or not all(type(v) is int and v > 0 for v in frame_size)
            or not isinstance(encoded, str)
        ):
            raise ValueError("相机运动检查点尺寸或灰度缓冲无效")
        try:
            raw = zlib.decompress(base64.b64decode(encoded.encode("ascii")))
        except Exception as exc:
            raise ValueError("相机运动检查点数据损坏") from exc
        if len(raw) != shape[0] * shape[1]:
            raise ValueError("相机运动检查点灰度尺寸不匹配")
        self.prev_gray = np.frombuffer(raw, dtype=np.uint8).reshape(shape[0], shape[1]).copy()
        self.frame_size = (frame_size[0], frame_size[1])

    def state(self):
        if self.prev_gray is None or self.frame_size is None:
            return {"shape": None, "frame_size": None, "gray": None}
        payload = zlib.compress(self.prev_gray.tobytes(), level=1)
        return {
            "shape": [int(self.prev_gray.shape[0]), int(self.prev_gray.shape[1])],
            "frame_size": [int(self.frame_size[0]), int(self.frame_size[1])],
            "gray": base64.b64encode(payload).decode("ascii"),
        }

    @classmethod
    def _downsample_gray(cls, frame):
        import cv2

        h, w = frame.shape[:2]
        scale = min(1.0, cls.MAX_SIDE / max(1, h, w))
        sw = max(16, round(w * scale))
        sh = max(16, round(h * scale))
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA) if (sw != w or sh != h) else frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small.copy()
        return gray, (w, h)

    def update(self, frame, *, exclude_boxes=None, foreground_box=None):
        """Require explicit exclusions, but test automatic foreground against image motion."""
        gray, size = self._downsample_gray(frame)
        prev = self.prev_gray
        resized = self.frame_size != size
        self.prev_gray, self.frame_size = gray, size
        if prev is None or prev.shape != gray.shape or resized:
            return _identity_camera_motion("first_or_resized", {})

        boxes = [] if exclude_boxes is None else list(exclude_boxes)
        full = self._estimate(prev, gray, size, boxes)
        if foreground_box is None:
            return full
        fraction = foreground_box[2] * foreground_box[3] / (size[0] * size[1])
        if fraction < 0.25:
            return full
        # A large object can dominate the global fit from the very first pair.
        # Fit the exterior independently, then compare both models on those
        # same exterior correspondences, without consulting future frames.
        outside = self._estimate(prev, gray, size, boxes + [foreground_box], reference=full)
        comp = {
            "box_fraction": round(float(fraction), 5),
            "global_inliers": full["inliers"],
            "exterior_inliers": outside["inliers"],
            "global_reason": full["evidence"]["reason"],
            "exterior_reason": outside["evidence"]["reason"],
        }
        result, choice = full, "global" if full["valid"] else "abstain"
        if outside["valid"]:
            errors = outside["evidence"].pop("comparison_errors")
            comp.update(errors)
            base, alt = errors["global_error_small_px"], errors["exterior_error_small_px"]
            if not full["valid"] or (base > alt + 0.5 and base > 2 * alt):
                result, choice = outside, "exterior"
        elif fraction >= 0.75:
            # If almost the whole frame is one object, its motion alone
            # cannot certify the motion of the camera.
            result, choice = outside, "abstain"
        result["evidence"]["comparison"] = dict(comp, choice=choice)
        return result

    def _estimate(self, prev, gray, size, exclude_boxes, *, reference=None):
        import cv2

        evidence = {}
        w, h = size
        sh, sw = gray.shape
        sx, sy = w / float(sw), h / float(sh)
        mask = None
        if exclude_boxes:
            mask = np.full((sh, sw), 255, dtype=np.uint8)
            for box in exclude_boxes:
                bx, by, bw, bh = box
                x0 = max(0, int(math.floor((bx - 4.0) / sx)))
                y0 = max(0, int(math.floor((by - 4.0) / sy)))
                x1 = min(sw, int(math.ceil((bx + bw + 4.0) / sx)))
                y1 = min(sh, int(math.ceil((by + bh + 4.0) / sy)))
                if x1 > x0 and y1 > y0:
                    mask[y0:y1, x0:x1] = 0
            if np.count_nonzero(mask) < 0.25 * sw * sh:
                # Do not re-enable foreground features when little background
                # remains. Keep corner patches away from the excluded boundary.
                mask = cv2.erode(mask, None, iterations=3)
        fraction = 1.0 if mask is None else np.count_nonzero(mask) / (sw * sh)
        evidence["background_fraction"] = round(float(fraction), 5)
        if fraction == 0:
            return _identity_camera_motion("no_background", evidence)

        pts0 = cv2.goodFeaturesToTrack(
            prev,
            maxCorners=100,
            qualityLevel=0.02,
            minDistance=8,
            blockSize=5,
            mask=mask,
        )
        if pts0 is None or len(pts0) < 3 * self.MIN_INLIERS:
            # A sparse scene can have useful lower-contrast corners. Never relax the mask.
            pts0 = cv2.goodFeaturesToTrack(
                prev, maxCorners=100, qualityLevel=0.005, minDistance=6, blockSize=5, mask=mask
            )
            evidence["retried"] = True
        evidence["corners"] = 0 if pts0 is None else len(pts0)
        if pts0 is None or len(pts0) < self.MIN_INLIERS:
            return _identity_camera_motion("few_corners", evidence)

        lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        pts1, st1, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts0, None, **lk_params)
        if pts1 is None or st1 is None:
            return _identity_camera_motion("forward_flow_failed", evidence)

        pts_back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, pts1, None, **lk_params)
        if pts_back is None or st2 is None:
            return _identity_camera_motion("backward_flow_failed", evidence)

        fb_err = np.linalg.norm(pts0.reshape(-1, 2) - pts_back.reshape(-1, 2), axis=1)
        good = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err <= 1.2)
        p0 = pts0.reshape(-1, 2)[good]
        p1 = pts1.reshape(-1, 2)[good]

        evidence["tracks"] = len(p0)
        if len(p0) < self.MIN_INLIERS:
            return _identity_camera_motion("few_tracks", evidence)

        mat, inlier_mask = cv2.estimateAffinePartial2D(
            p0,
            p1,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.MAX_REPROJECTION_ERROR,
            maxIters=500,
            confidence=0.99,
        )
        if mat is None or inlier_mask is None or not np.isfinite(mat).all():
            return _identity_camera_motion("no_model", evidence)

        selected = inlier_mask.ravel().astype(bool)
        initial = int(selected.sum())
        evidence["ransac_inliers"] = initial
        if initial < self.MIN_INLIERS or initial < self.MIN_INLIER_RATIO * len(p0):
            return _identity_camera_motion(
                "weak_consensus", evidence, inliers=initial, confidence=initial / len(p0)
            )

        mat = _balanced_similarity(mat, p0[selected], p1[selected], sw, sh)
        if mat is None or not np.isfinite(mat).all():
            return _identity_camera_motion("degenerate_fit", evidence)
        residual = np.linalg.norm(p1 - p0 @ mat[:, :2].T - mat[:, 2], axis=1)
        selected &= residual <= self.MAX_REPROJECTION_ERROR
        inliers = int(selected.sum())
        ratio = inliers / len(p0)
        if inliers < self.MIN_INLIERS or ratio < self.MIN_INLIER_RATIO:
            return _identity_camera_motion("weak_refit", evidence, inliers=inliers, confidence=ratio)

        # A handful of surviving tracks can be internally consistent across a
        # cut even when most of the original corners have disappeared.
        source_fraction = inliers / len(pts0)
        evidence["corner_support"] = round(source_fraction, 5)
        if source_fraction < self.MIN_CORNER_SUPPORT:
            return _identity_camera_motion("few_survivors", evidence, inliers=inliers, confidence=ratio)

        # A coherent moving patch alone cannot establish global camera motion.
        support = p0[selected]
        area = cv2.contourArea(cv2.convexHull(support)) / (sw * sh)
        span = float(np.max(np.ptp(support, axis=0) / (sw, sh)))
        evidence.update(
            hull_fraction=round(area, 5),
            span_fraction=round(span, 5),
            median_error_small_px=round(float(np.median(residual[selected])), 5),
        )
        if area < self.MIN_HULL_FRACTION or span < self.MIN_SPAN_FRACTION:
            return _identity_camera_motion("local_support", evidence, inliers=inliers, confidence=ratio)

        a = float(mat[0, 0])
        b = float(mat[1, 0])
        tx_s = float(mat[0, 2])
        ty_s = float(mat[1, 2])
        scale = math.hypot(a, b)
        rot = math.atan2(b, a)

        m00 = a
        m01 = -b * (sx / sy)
        m02 = sx * tx_s
        m10 = b * (sy / sx)
        m11 = a
        m12 = sy * ty_s
        cx, cy = 0.5 * w, 0.5 * h
        dx = m00 * cx + m01 * cy + m02 - cx
        dy = m10 * cx + m11 * cy + m12 - cy

        if (
            not (0.85 <= scale <= 1.18)
            or abs(rot) > 0.35
            or math.hypot(dx, dy) > 0.35 * max(w, h)
        ):
            return _identity_camera_motion("motion_limit", evidence, inliers=inliers, confidence=ratio)

        stationary = math.hypot(dx, dy) < 0.05 and abs(scale - 1.0) < 0.001 and abs(rot) < 0.001
        if reference is not None:
            # Compare all surviving exterior tracks, including RANSAC outliers.
            pixel = np.array([sx, sy])
            prior = np.asarray(reference["matrix"]).reshape(2, 3)
            mapped = (p0 * pixel) @ prior[:, :2].T + prior[:, 2]
            baseline = np.linalg.norm(p1 - mapped / pixel, axis=1)
            if stationary:
                residual = np.linalg.norm(p1 - p0, axis=1)
            evidence["comparison_errors"] = {
                "global_error_small_px": round(float(np.median(baseline)), 5),
                "exterior_error_small_px": round(float(np.median(residual)), 5),
            }

        if stationary:
            return _identity_camera_motion("stationary", evidence, valid=True, inliers=inliers, confidence=ratio)

        return {
            "valid": True,
            "evidence": {**evidence, "reason": "estimated"},
            "model": "similarity",
            "dx": round(dx, 4),
            "dy": round(dy, 4),
            "scale": round(scale, 5),
            "rotation_rad": round(rot, 5),
            "inliers": inliers,
            "confidence": round(ratio, 4),
            "matrix": [
                round(m00, 6),
                round(m01, 6),
                round(m02, 4),
                round(m10, 6),
                round(m11, 6),
                round(m12, 4),
            ],
        }
