"""Checkpointable CPU tracker for the NanoTrack V3 template and search networks."""

import base64
import math

import numpy as np

from lingshu.world.time_core import cred_blend, cred_factor
from .geometry import center, clip_box
from .perception import ASSETS, _appearance_patch, _patch_detail, context_side


def _color_signature(frame, box):
    import cv2

    x, y, w, h = box
    sample = cv2.resize(frame[y:y + h, x:x + w], (24, 24), interpolation=cv2.INTER_AREA)
    bins = sample.astype(np.int32) // 64
    index = 16 * bins[:, :, 0] + 4 * bins[:, :, 1] + bins[:, :, 2]
    return np.sqrt(np.bincount(index.ravel(), minlength=64) / index.size)


def _neighbor_contrast(frame, box):
    """Neighbor difference energy relative to pixel variance (about one for white noise)."""
    import cv2

    x, y, w, h = box
    pw, ph = min(w, 48), min(h, 48)
    x += (w - pw) // 2
    y += (h - ph) // 2
    gray = cv2.cvtColor(frame[y:y + ph, x:x + pw], cv2.COLOR_BGR2GRAY).astype(np.float32)
    horizontal = np.square(np.diff(gray, axis=1)).mean()
    vertical = np.square(np.diff(gray, axis=0)).mean()
    return float((horizontal + vertical) / max(4.0, 4 * gray.var()))


def _foreground_weights(frame, box):
    """Contrast the selected colors with those in a half-box-wide surrounding ring."""
    import cv2

    x, y, w, h = box
    ring = frame[max(0, y - h // 2):y + h + h // 2, max(0, x - w // 2):x + w + w // 2]

    def histogram(patch):
        counts = cv2.calcHist([patch], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
        return counts.ravel().astype(np.float64)

    foreground = histogram(frame[y:y + h, x:x + w])
    background = histogram(ring) - foreground
    if not background.any():
        return np.zeros(512, np.float32)
    fg = foreground / foreground.sum()
    bg = background / background.sum()
    return ((fg - bg) / (fg + bg + 0.001)).astype(np.float32)


def _foreground_support(weights, crop, offsets):
    """Mean foreground evidence inside each regressed box on the 15x15 response grid."""
    import cv2

    grid = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
    bins = (grid >> 5).astype(np.int32)
    integral = cv2.integral(weights[bins[:, :, 0] * 64 + bins[:, :, 1] * 8 + bins[:, :, 2]])
    left, top, right, bottom = offsets
    axis = 127 + 16 * (np.arange(15) - 7)

    def index(edges):
        return np.clip(np.rint((edges + 0.5) * (64 / 255)).astype(int), 0, 64)

    x0, x1 = index(axis - left), index(axis + right)
    y0, y1 = index(axis[:, None] - top), index(axis[:, None] + bottom)
    area = np.maximum(1, (x1 - x0) * (y1 - y0))
    return (integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]) / area


class NanoTracker:
    WEIGHTS = ("nanotrack_backbone.onnx", "nanotrack_head.onnx")

    def __init__(self, roi, state=None):
        import cv2

        self.roi = roi
        if any(not (ASSETS / name).is_file() for name in self.WEIGHTS):
            raise FileNotFoundError("找不到 NanoTrack V3 权重，请运行 tools/world_video/prepare_assets.py")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("NanoTrack V3 需要 ONNX Runtime，请安装灵枢的 video 可选依赖") from exc
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        try:
            self.backbone, self.head = (
                ort.InferenceSession(str(ASSETS / name), options, providers=["CPUExecutionProvider"])
                for name in self.WEIGHTS
            )
        except Exception as exc:
            raise RuntimeError(f"无法载入 NanoTrack V3 权重，请运行 tools/world_video/prepare_assets.py：{exc}") from exc
        axis = np.hanning(15).astype(np.float32)
        self.window = np.outer(axis, axis)
        self.template = None
        self.misses = 0
        if state and state.get("template"):
            self.template = state["template"]
            self.pos = state["pos"]
            self.size = state["size"]
            self.padding = state["padding"]
            self.reference_detail = state["detail"]
            self.reference_contrast = state["contrast"]
            self.original_color = np.asarray(state["original_color"])
            self.last_color = np.asarray(state["last_color"])
            self.foreground_weights = np.asarray(state["foreground_weights"], dtype=np.float32)
            self.misses = state["misses"]
            pixels = np.frombuffer(base64.b64decode(self.template), np.uint8)
            self.exemplar = self._template_features(cv2.imdecode(pixels, cv2.IMREAD_COLOR))

    def state(self):
        if self.template is None:
            return {}
        return {
            "template": self.template, "pos": self.pos, "size": self.size,
            "padding": self.padding, "detail": self.reference_detail, "misses": self.misses,
            "contrast": self.reference_contrast,
            "original_color": self.original_color.tolist(), "last_color": self.last_color.tolist(),
            "foreground_weights": self.foreground_weights.tolist(),
        }

    @classmethod
    def _template_features(cls, crop):
        import cv2

        # The upstream backbone declares a 255px input. OpenCV also accepts the
        # 127px exemplar, which needs one forward pass per open or resume.
        model = cv2.dnn.readNetFromONNX(np.fromfile(ASSETS / cls.WEIGHTS[0], np.uint8))
        model.setInput(cv2.dnn.blobFromImage(crop))
        return model.forward()

    def _crop(self, frame, side, output):
        import cv2

        height, width = frame.shape[:2]
        left, top = (math.floor(c - side / 2) for c in self.pos)
        right, bottom = left + side, top + side
        if left >= 0 and top >= 0 and right <= width and bottom <= height:
            return cv2.resize(frame[top:bottom, left:right], (output, output))
        # A lost, frame-sized target can have a search square many times the
        # size of the source frame. Sample the virtual padding at output size.
        axis = (np.arange(output, dtype=np.float32) + 0.5) * (side / output) - 0.5
        axis = np.clip(axis, 0, side - 1)
        xs, ys = np.meshgrid(axis + left, axis + top)
        return cv2.remap(frame, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=self.padding)

    def _initialize(self, frame):
        import cv2

        height, width = frame.shape[:2]
        box = clip_box(self.roi, width, height)
        if min(box[2:]) < 8:
            raise ValueError("目标框需要位于画面内，宽高至少 8 像素")
        self.size = [float(v) for v in box[2:]]
        self.pos = [v - 0.5 for v in center(box)]
        self.padding = [int(v) for v in cv2.mean(frame)[:3]]
        crop = self._crop(frame, round(context_side(*self.size)), 127)
        if crop.std(axis=(0, 1)).max() < 2:
            raise ValueError("请选中有可见纹理或边缘的物体")
        self.reference_detail = _patch_detail(_appearance_patch(frame, box))
        self.reference_contrast = _neighbor_contrast(frame, box)
        self.foreground_weights = _foreground_weights(frame, box)
        self.original_color = self.last_color = _color_signature(frame, box)
        self.template = base64.b64encode(cv2.imencode(".png", crop)[1]).decode("ascii")
        self.exemplar = self._template_features(crop)
        return box, 1.0

    def _locate(self, frame):
        import cv2

        height, width = frame.shape[:2]
        w, h = self.size
        context = context_side(w, h)
        scale = 127 / (context * (1 + 0.25 * min(4, self.misses // 3)))
        crop = self._crop(frame, round(255 / scale), 255)
        try:
            features, = self.backbone.run(None, {"input": cv2.dnn.blobFromImage(crop)})
            logits, offsets = self.head.run(["output1", "output2"], {"input1": self.exemplar, "input2": features})
        except Exception as exc:
            raise RuntimeError(f"NanoTrack V3 推理失败：{exc}") from exc
        odds = np.clip(logits[0, 0] - logits[0, 1], -80, 80)
        foreground = 1 / (1 + np.exp(odds))
        left, top, right, bottom = offsets[0]
        widths = np.maximum(left + right, 1e-6)
        heights = np.maximum(top + bottom, 1e-6)
        sizes = context_side(widths, heights) / (context * scale)
        aspects = (w / h) * heights / widths
        distortion = np.maximum(sizes, 1 / sizes) * np.maximum(aspects, 1 / aspects) - 1
        log_support = np.log(foreground) - 0.138 * distortion
        ranked = 0.545 * np.exp(log_support) + 0.455 * self.window
        ranked += 0.45 * _foreground_support(self.foreground_weights, crop, offsets[0])
        row, col = np.unravel_index(ranked.argmax(), ranked.shape)
        score = float(foreground[row, col])
        if score < 0.60:
            return None
        dx = (col - 7) * 16 + float(right[row, col] - left[row, col]) / 2
        dy = (row - 7) * 16 + float(bottom[row, col] - top[row, col]) / 2
        cx = float(np.clip(self.pos[0] + dx / scale, 0, width))
        cy = float(np.clip(self.pos[1] + dy / scale, 0, height))
        rate = 0.348 * score * cred_factor(0.138, distortion[row, col])
        bw = float(np.clip(cred_blend(w, rate * widths[row, col] / scale, 1 - rate), 3, width))
        bh = float(np.clip(cred_blend(h, rate * heights[row, col] / scale, 1 - rate), 3, height))
        box = clip_box((cx - bw / 2, cy - bh / 2, bw, bh), width, height)
        if min(box[2:]) < 3:
            return None
        if _patch_detail(_appearance_patch(frame, box)) < max(0.3, 0.25 * self.reference_detail):
            return None
        if self.reference_contrast < 0.65 and _neighbor_contrast(frame, box) > 0.82:
            return None
        signature = _color_signature(frame, box)
        if max(signature @ self.original_color, signature @ self.last_color) < 0.62:
            return None
        self.last_color = signature
        self.pos, self.size = [cx, cy], [bw, bh]
        return box, score

    def observe(self, frame):
        match = self._initialize(frame) if self.template is None else self._locate(frame)
        if match is None:
            self.misses += 1
            return []
        self.misses = 0
        box, score = match
        return [dict(label="target", box=box, score=score, template_id="T00001")]
