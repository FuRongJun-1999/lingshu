"""Build near-duplicate evaluation index and isotropic 224x224 RGBA training corpora for HexTrackV2.

Zero-leakage guarantee: screens DAVIS-train and ALL YouTube-VOS sequences against
all evaluation video directories (VOT2018, VOT2019, VOT2021, DAVIS-val, VOT-LT2019).
Extracts isotropic 224x224 RGBA crops covering 2.4 * s_z (s_z = sqrt((w+p)*(h+p)), p = 0.5*(w+h)).
"""
import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
import time
import zipfile

import cv2
import numpy as np
from PIL import Image

CROP_SIDE = 224
CACHE_CONTEXT = 2.4


def thumbnail(image):
    small = cv2.resize(image, (20, 15), interpolation=cv2.INTER_AREA).astype(np.float32)
    sig = (small - small.mean(axis=(0, 1))).ravel()
    return sig / max(1.0, float(np.linalg.norm(sig)))


def context_sz(w, h):
    p = 0.5 * (w + h)
    return float(np.sqrt((w + p) * (h + p)))


def extract_isotropic_crop(frame, mask_u8, x, y, w, h):
    sz = context_sz(w, h)
    span = CACHE_CONTEXT * sz
    scale = span / CROP_SIDE
    cx, cy = x + 0.5 * w, y + 0.5 * h
    mid = (CROP_SIDE - 1) / 2.0
    mat = np.float32([[scale, 0.0, cx - 0.5 - scale * mid], [0.0, scale, cy - 0.5 - scale * mid]])
    rgb = cv2.warpAffine(
        frame, mat, (CROP_SIDE, CROP_SIDE),
        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    alpha = cv2.warpAffine(
        mask_u8, mat, (CROP_SIDE, CROP_SIDE),
        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return np.dstack((rgb, alpha)), sz


def build_eval_index(video_dirs, out_path: Path):
    t0 = time.perf_counter()
    cv2.setNumThreads(1)
    signatures, names = [], []
    videos = []
    for root in video_dirs:
        for ext in ("*.avi", "*.mp4", "*.mkv"):
            videos.extend(sorted(Path(root).rglob(ext)))
    for idx, video in enumerate(videos):
        cap = cv2.VideoCapture(str(video))
        total_f = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        stride = max(6, total_f // 60)
        n = 0
        try:
            while cap.grab():
                if n % stride == 0:
                    ok, frame = cap.retrieve()
                    if not ok:
                        break
                    h, w = frame.shape[:2]
                    for cut in (0.0, 0.08):
                        crop = frame[int(cut * h) : h - int(cut * h), int(cut * w) : w - int(cut * w)]
                        signatures.append(thumbnail(crop))
                        names.append(f"{video.parent.name}:{video.stem}")
                n += 1
        finally:
            cap.release()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, signatures=np.asarray(signatures, dtype=np.float32), names=np.asarray(names))
    print(f"Saved eval index {out_path}: {len(videos)} videos, {len(signatures)} signatures in {time.perf_counter()-t0:.1f}s")


def load_eval_vectors(eval_index_path: Path):
    with np.load(eval_index_path) as idx:
        orig = idx["signatures"].astype(np.float32)
        names = idx["names"]
        refl = orig.reshape(-1, 15, 20, 3)[:, :, ::-1].reshape(-1, 900)
    return np.vstack((orig, refl)), np.tile(names, 2)


def prep_davis(archive: Path, eval_index: Path, dst: Path):
    vectors, eval_names = load_eval_vectors(eval_index)
    dst.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    accepted, excluded, rows = [], {}, []
    eval_stems = {str(x).split(":")[-1] for x in eval_names}
    with zipfile.ZipFile(archive) as pack, (dst / "rgba.raw").open("wb") as raw:
        files = pack.namelist()
        listfile = next(s for s in files if s.endswith("/ImageSets/2017/train.txt"))
        prefix = listfile.split("ImageSets")[0]
        seqs = pack.read(listfile).decode().split()
        for seq in seqs:
            images = sorted(n for n in files if n.startswith(prefix + "JPEGImages/480p/" + seq + "/") and n.endswith(".jpg"))
            read_im = lambda n: cv2.imdecode(np.frombuffer(pack.read(n), np.uint8), cv2.IMREAD_COLOR)
            queries = np.array([thumbnail(read_im(n)) for n in images[::5]], dtype=np.float32)
            sim = queries @ vectors.T
            indices, best = sim.argmax(1), sim.max(1)
            matches, counts = np.unique(eval_names[indices[best > 0.84]], return_counts=True)
            overlap = [str(m) for m, c in zip(matches, counts) if c >= 2]
            if overlap or (best > 0.94).any() or seq in eval_stems:
                excluded[seq] = overlap or [str(eval_names[indices[best.argmax()]])]
                continue
            seq_idx = len(accepted)
            accepted.append(seq)
            for fn_idx, name in enumerate(images):
                frame = read_im(name)
                mask_name = name.replace("JPEGImages/", "Annotations/")[:-4] + ".png"
                with Image.open(io.BytesIO(pack.read(mask_name))) as im:
                    mask = np.asarray(im)
                for k in np.unique(mask):
                    if k in (0, 255):
                        continue
                    binary = np.uint8(mask == k)
                    x, y, w, h = cv2.boundingRect(binary)
                    if min(w, h) < 12 or cv2.countNonZero(binary) < 0.12 * w * h or max(w / h, h / w) > 6.5:
                        continue
                    crop, sz = extract_isotropic_crop(frame, binary * 255, x, y, w, h)
                    raw.write(crop.tobytes())
                    rows.append((seq_idx, int(k), fn_idx, w, h, int(round(sz * 10))))
    np.save(dst / "ids.npy", np.asarray(rows, dtype=np.int32))
    (dst / "overlap.json").write_text(
        json.dumps(dict(official_train=len(seqs), accepted=accepted, excluded=excluded, crops=len(rows)), indent=2),
        encoding="utf-8",
    )
    print(f"Saved DAVIS {dst}: {len(accepted)} accepted, {len(excluded)} excluded, {len(rows)} crops")


def prep_youtube(archive: Path, eval_index: Path, dst: Path, max_frames_per_seq: int = 20):
    vectors, eval_names = load_eval_vectors(eval_index)
    dst.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    eval_stems = {str(x).split(":")[-1] for x in eval_names}
    accepted, excluded, rows = [], {}, []
    groups = defaultdict(list)
    with zipfile.ZipFile(archive) as pack, (dst / "rgba.raw").open("wb") as raw:
        for name in pack.namelist():
            parts = name.split("/")
            if len(parts) == 3 and parts[0] == "Annotations" and parts[2].endswith(".png"):
                groups[parts[1]].append(parts[2][:-4])
        all_seqs = sorted(groups)
        for seq in all_seqs:
            times = sorted(groups[seq])
            probes = np.unique(np.linspace(0, len(times) - 1, min(9, len(times))).astype(int))
            frames, thumbs = {}, []
            read_im = lambda t, s=seq: cv2.imdecode(np.frombuffer(pack.read(f"JPEGImages/{s}/{t}.jpg"), np.uint8), cv2.IMREAD_COLOR)
            for j in probes:
                fr = read_im(times[j])
                frames[times[j]] = fr
                thumbs.append(thumbnail(fr))
            sim = np.asarray(thumbs, dtype=np.float32) @ vectors.T
            indices, best = sim.argmax(1), sim.max(1)
            matches, counts = np.unique(eval_names[indices[best > 0.82]], return_counts=True)
            overlap = [str(m) for m, c in zip(matches, counts) if c >= 2]
            if overlap or best.max() > 0.925 or seq in eval_stems:
                excluded[str(seq)] = overlap or [str(eval_names[indices[best.argmax()]])]
                continue
            seq_idx = len(accepted)
            accepted.append(str(seq))
            chosen = np.unique(np.linspace(0, len(times) - 1, min(max_frames_per_seq, len(times))).round().astype(int))
            for j in chosen:
                t = times[j]
                fr = frames.get(t)
                if fr is None:
                    fr = read_im(t)
                with Image.open(io.BytesIO(pack.read(f"Annotations/{seq}/{t}.png"))) as im:
                    mask = np.asarray(im)
                for k in np.unique(mask):
                    if k in (0, 255):
                        continue
                    binary = np.uint8(mask == k)
                    x, y, w, h = cv2.boundingRect(binary)
                    if min(w, h) < 12 or max(w / h, h / w) > 7.0 or cv2.countNonZero(binary) < 0.12 * w * h:
                        continue
                    crop, sz = extract_isotropic_crop(fr, binary * 255, x, y, w, h)
                    raw.write(crop.tobytes())
                    rows.append((seq_idx, int(k), int(t), w, h, int(round(sz * 10))))
    np.save(dst / "ids.npy", np.asarray(rows, dtype=np.int32))
    (dst / "overlap.json").write_text(
        json.dumps(dict(archive_sequences=len(all_seqs), accepted=accepted, excluded=excluded, crops=len(rows)), indent=2),
        encoding="utf-8",
    )
    print(f"Saved YouTube-VOS {dst}: {len(accepted)} accepted, {len(excluded)} excluded, {len(rows)} crops")


def prep_coco(split_name: str, zip_path: Path, ann_zip: Path, dst: Path, max_per_image: int = 4, max_total=None):
    dst.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with zipfile.ZipFile(ann_zip) as z:
        records = json.loads(z.read(f"annotations/instances_{split_name}.json"))
    names = {im["id"]: im["file_name"] for im in records["images"]}
    selected = {}
    rng = np.random.default_rng(20261207)
    for i in rng.permutation(len(records["annotations"])):
        ann = records["annotations"][i]
        x, y, w, h = ann["bbox"]
        if (
            ann["iscrowd"]
            or min(w, h) < 18
            or max(w / h, h / w) > 6.5
            or ann["area"] < 0.12 * w * h
            or not isinstance(ann.get("segmentation"), list)
        ):
            continue
        items = selected.setdefault(ann["image_id"], [])
        if len(items) < max_per_image:
            items.append(ann)
    rows = []
    with zipfile.ZipFile(zip_path) as z, (dst / "rgba.raw").open("wb") as raw:
        im_ids = list(selected.keys())
        rng.shuffle(im_ids)
        for image_id in im_ids:
            if max_total is not None and len(rows) >= max_total:
                break
            image = cv2.imdecode(np.frombuffer(z.read(f"{split_name}/{names[image_id]}"), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                continue
            for ann in selected[image_id]:
                x, y, w, h = ann["bbox"]
                mask = np.zeros(image.shape[:2], np.uint8)
                polys = [np.round(np.reshape(poly, (-1, 2))).astype(np.int32) for poly in ann["segmentation"] if len(poly) >= 6]
                if not polys:
                    continue
                for poly in polys:
                    cv2.fillPoly(mask, [poly], 255)
                crop, sz = extract_isotropic_crop(image, mask, x, y, w, h)
                raw.write(crop.tobytes())
                rows.append((image_id, ann["id"], ann["category_id"], int(round(w)), int(round(h)), int(round(sz * 10))))
                if max_total is not None and len(rows) >= max_total:
                    break
    np.save(dst / "ids.npy", np.asarray(rows, dtype=np.int32))
    print(f"Saved COCO {split_name} {dst}: {len(rows)} crops")


def main():
    p = argparse.ArgumentParser(description="Prepare zero-leakage 224x224 RGBA training corpora for HexTrackV2.")
    sub = p.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("eval-index")
    pe.add_argument("--out", type=Path, required=True)
    pe.add_argument("video_dirs", nargs="+", type=Path)

    pd = sub.add_parser("davis")
    pd.add_argument("--archive", type=Path, required=True)
    pd.add_argument("--eval-index", type=Path, required=True)
    pd.add_argument("--out", type=Path, required=True)

    py = sub.add_parser("youtube")
    py.add_argument("--archive", type=Path, required=True)
    py.add_argument("--eval-index", type=Path, required=True)
    py.add_argument("--out", type=Path, required=True)
    py.add_argument("--max-frames", type=int, default=20)

    pc = sub.add_parser("coco")
    pc.add_argument("--split", choices=("val2017", "train2017"), required=True)
    pc.add_argument("--images-zip", type=Path, required=True)
    pc.add_argument("--annotations-zip", type=Path, required=True)
    pc.add_argument("--out", type=Path, required=True)
    pc.add_argument("--max-per-image", type=int, default=4)
    pc.add_argument("--max-total", type=int, default=None)

    args = p.parse_args()
    if args.cmd == "eval-index":
        build_eval_index(args.video_dirs, args.out)
    elif args.cmd == "davis":
        prep_davis(args.archive, args.eval_index, args.out)
    elif args.cmd == "youtube":
        prep_youtube(args.archive, args.eval_index, args.out, args.max_frames)
    elif args.cmd == "coco":
        prep_coco(args.split, args.images_zip, args.annotations_zip, args.out, args.max_per_image, args.max_total)


if __name__ == "__main__":
    main()
