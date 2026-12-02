"""Pixel observations. Boxes use half-open source-pixel coordinates throughout."""

import base64
from pathlib import Path

import numpy as np

from lingshu.nn.hex_hier import perceive_scene_hex
from lingshu.world.time_core import cred_blend, cred_factor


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


def clip_box(box, width, height):
    x, y, w, h = box
    left, top = max(0, round(x)), max(0, round(y))
    right, bottom = min(width, round(x + w)), min(height, round(y + h))
    return [left, top, max(0, right - left), max(0, bottom - top)]


def center(box):
    x, y, w, h = box
    return [x + w / 2, y + h / 2]


def context_side(w, h):
    """Side of the square context around a w x h box, as padded by SiamRPN."""
    pad = (w + h) * 0.5
    return np.sqrt((w + pad) * (h + pad))


def iou(a, b):
    x, y = max(a[0], b[0]), max(a[1], b[1])
    area = max(0, min(a[0] + a[2], b[0] + b[2]) - x) * max(
        0, min(a[1] + a[3], b[1] + b[3]) - y
    )
    return area / max(1, a[2] * a[3] + b[2] * b[3] - area)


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
    return [
        dict(label=reading["category"], box=box, score=float(reading["confidence"]))
    ]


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
        byte_pixels = frame.dtype == np.uint8
        image = np.zeros((416, 416, 3), np.uint8 if byte_pixels else np.float32)
        image[oy : oy + h, ox : ox + w] = cv2.resize(frame, (w, h))[:, :, ::-1]
        image = cv2.LUT(image, _DETECTOR_LUT) if byte_pixels else _detector_pixels(image)
        self.net.setInput(cv2.dnn.blobFromImage(image))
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
