"""Small offline demo, generated from original geometry at release time."""

import math
from pathlib import Path

import numpy as np


def make_demo(destination, frames=240, fps=15.0, compact=False):
    import cv2

    path = Path(destination)
    if path.exists():
        raise FileExistsError(path)
    width, height = (96, 64) if compact else (480, 300)
    size = 8 if compact else 23
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height)
    )
    if not writer.isOpened():
        raise OSError("无法创建演示视频")
    rng = np.random.default_rng(217)
    try:
        for n in range(frames):
            t = n / fps
            img = np.full((height, width, 3), 16, np.uint8)
            x = round(
                width * (0.5 + 0.32 * math.sin(t * 0.49) + 0.045 * math.sin(t * 0.97))
            )
            y = round(height * (0.5 + 0.22 * math.sin(t * 0.78)))
            cv2.circle(img, (x, y), size, (48, 72, 220), -1, cv2.LINE_AA)
            if compact:
                cv2.line(img, (x - size // 2, y), (x + size // 2, y), (18, 40, 142), 1)
            if 5 <= t % 16 < 8:
                noise = rng.normal(0, 24 if compact else 38, img.shape)
                img = np.clip(img.astype(float) + noise, 0, 255).astype(np.uint8)
            writer.write(img)
    finally:
        writer.release()
    return path
