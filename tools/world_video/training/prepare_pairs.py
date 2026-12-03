"""Make independently annotated COCO object crops for first-frame identity training."""

import argparse
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("images", type=Path)
    p.add_argument("annotations", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    with zipfile.ZipFile(args.annotations) as z:
        records = json.loads(z.read("annotations/instances_val2017.json"))
    names = {im["id"]: im["file_name"] for im in records["images"]}
    selected = {}
    rng = np.random.default_rng(87)
    for i in rng.permutation(len(records["annotations"])):
        ann = records["annotations"][i]
        x, y, w, h = ann["bbox"]
        if (
            ann["iscrowd"]
            or min(w, h) < 20
            or max(w / h, h / w) > 6
            or ann["area"] < 0.12 * w * h
        ):
            continue
        items = selected.setdefault(ann["image_id"], [])
        if len(items) < 3:
            items.append(ann)
    size = sum(map(len, selected.values()))
    args.destination.mkdir(exist_ok=True)
    samples = np.lib.format.open_memmap(
        args.destination / "rgba.npy", "w+", np.uint8, (size, 144, 144, 4)
    )
    ids = []
    with zipfile.ZipFile(args.images) as z:
        for image_id, anns in sorted(selected.items()):
            image = cv2.imdecode(
                np.frombuffer(z.read("val2017/" + names[image_id]), np.uint8),
                cv2.IMREAD_COLOR,
            )
            for ann in anns:
                x, y, w, h = ann["bbox"]
                sx, sy = w / 36, h / 36
                to_source = np.float32(
                    [
                        [sx, 0, x + w / 2 - 0.5 - 71.5 * sx],
                        [0, sy, y + h / 2 - 0.5 - 71.5 * sy],
                    ]
                )
                rgb = cv2.warpAffine(
                    image,
                    to_source,
                    (144, 144),
                    flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                mask = np.zeros(image.shape[:2], np.uint8)
                polys = [
                    np.round(np.reshape(poly, (-1, 2))).astype(np.int32)
                    for poly in ann["segmentation"]
                    if len(poly) >= 6
                ]
                for poly in polys:
                    cv2.fillPoly(mask, [poly], 255)
                alpha = cv2.warpAffine(
                    mask,
                    to_source,
                    (144, 144),
                    flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                )
                samples[len(ids), :, :, :3] = rgb
                samples[len(ids), :, :, 3] = alpha
                ids.append([image_id, ann["id"]])
    samples.flush()
    np.save(args.destination / "ids.npy", np.array(ids))
    print("images", len(selected), "annotated crops", len(ids), flush=True)


if __name__ == "__main__":
    main()
