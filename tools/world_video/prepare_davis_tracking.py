"""Prepare first-object box tracking on the official DAVIS 2017 validation split."""

import argparse
import hashlib
import io
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image


_SEQUENCE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
_WINDOWS_DEVICE = re.compile(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", re.IGNORECASE)


def _validation_split(pack):
    splits = [name for name in pack.namelist() if name.endswith("/ImageSets/2017/val.txt")]
    if len(splits) != 1:
        raise ValueError("Expected exactly one DAVIS 2017 validation split")
    split = splits[0]
    names = pack.read(split).decode("utf-8").split()
    if any(not _SEQUENCE_ID.fullmatch(name) or _WINDOWS_DEVICE.fullmatch(name) for name in names):
        raise ValueError("Invalid DAVIS sequence identifier")
    if not names or len({name.casefold() for name in names}) != len(names):
        raise ValueError("DAVIS validation split must contain unique sequence identifiers")
    return split, names


def first_object(mask):
    valid = mask[(mask > 0) & (mask < 255)]
    if not valid.size:
        raise ValueError("The first frame must contain an annotated object")
    return int(valid.min())


def box_row(mask, object_id):
    y, x = np.where(mask == object_id)
    if not x.size:
        return "nan,nan,nan,nan"
    return f"{x.min()},{y.min()},{x.max() - x.min() + 1},{y.max() - y.min() + 1}"


def prepare(archive, destination):
    destination = destination.resolve()
    with archive.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    sequences = []
    with ZipFile(archive) as pack:
        split, sequence_names = _validation_split(pack)
        files = set(pack.namelist())
        root = split.removesuffix("ImageSets/2017/val.txt")
        destination.mkdir(parents=True, exist_ok=True)
        for name in sequence_names:
            prefix = f"{root}JPEGImages/480p/{name}/"
            images = sorted(entry for entry in files if entry.startswith(prefix) and entry.endswith(".jpg"))
            if not images or [Path(entry).stem for entry in images] != [f"{n:05d}" for n in range(len(images))]:
                raise ValueError(f"Invalid frame sequence for {name}")
            with TemporaryDirectory(dir=destination) as tmp:
                video = Path(tmp) / f"{name}.avi"
                truth = Path(tmp) / f"{name}.txt"
                rows, hashes = [], []
                with subprocess.Popen(
                    ["ffmpeg", "-v", "error", "-f", "mjpeg", "-framerate", "24", "-i", "pipe:0",
                     "-c:v", "copy", "-r", "24", str(video)], stdin=subprocess.PIPE,
                ) as proc:
                    with proc.stdin as pipe:
                        for n, entry in enumerate(images):
                            mask_file = f"{root}Annotations/480p/{name}/{n:05d}.png"
                            with Image.open(io.BytesIO(pack.read(mask_file))) as image:
                                mask = np.asarray(image)
                                if mask.ndim != 2:
                                    raise ValueError(f"Expected indexed mask: {mask_file}")
                                if n == 0:
                                    object_id = first_object(mask)
                                rows.append(box_row(mask, object_id))
                            data = pack.read(entry)
                            hashes.append(hashlib.sha256(data).hexdigest())
                            pipe.write(data)
                    if proc.wait():
                        raise RuntimeError(f"Cannot mux {name}")
                summary = subprocess.check_output(
                    ["ffmpeg", "-v", "error", "-i", str(video), "-c:v", "copy", "-f", "framehash",
                     "-hash", "sha256", "-"], text=True, encoding="utf-8", errors="replace",
                )
                if [line.rsplit(",", 1)[-1].strip() for line in summary.splitlines() if line and not line.startswith("#")] != hashes:
                    raise ValueError(f"JPEG packet mismatch for {name}")
                stream, = json.loads(subprocess.check_output(
                    ["ffprobe", "-v", "error", "-select_streams", "v:0",
                     "-show_entries", "stream=nb_frames,avg_frame_rate", "-of", "json", str(video)]
                ))["streams"]
                if int(stream["nb_frames"]) != len(images) or stream["avg_frame_rate"] != "24/1":
                    raise ValueError(f"Invalid AVI frame count or rate for {name}")
                truth.write_bytes(("\n".join(rows) + "\n").encode("ascii"))
                video.replace(destination / video.name)
                truth.replace(destination / truth.name)
            sequences.append(dict(name=name, frames=len(images), object_id=object_id))
    manifest = dict(archive_sha256=digest, split=split, fps=24, sequences=sequences)
    with TemporaryDirectory(dir=destination) as tmp:
        pending = Path(tmp) / "manifest.json"
        pending.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        pending.replace(destination / pending.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.destination)
