"""Offline spherical comparison. No model runs unless explicitly requested.

Use 'rings' or 'hex' for native features, 'grids' for raw little-endian float32
or 'encode' for an external interpreter and local model. Never unpickle
a tensor, import a model SDK or download weights in the Lingshu process.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from lingshu.world.recon import spherical


_WORKER = Path(__file__).with_name("_jepa_worker.py")
_SHAPE = (16, 32, 1024)
_BYTES = 4 * 16 * 32 * 1024


def decode(data, count):
    """No variable-length headers, executable objects or inferred dimensions."""
    if type(count) is not int or not 1 <= count <= 8 or len(data) != count * _BYTES:
        raise ValueError("expected exactly 16x32x1024 little-endian float32 per grid")
    grids = np.frombuffer(data, dtype="<f4").reshape(count, *_SHAPE)
    if not np.isfinite(grids).all():
        raise ValueError("non-finite feature grid")
    return grids.astype(np.float32, copy=False)


def encode(images, *, interpreter, upstream, checkpoint=None, dino_dir=None, device="cpu"):
    """Run a bounded batch in an explicitly selected, trusted local environment."""
    if (checkpoint is None) == (dino_dir is None):
        raise ValueError("provide exactly one of checkpoint or dino_dir")
    if device not in ("cpu", "cuda"):
        raise ValueError("expected cpu or cuda")
    if not isinstance(images, (list, tuple)) or not 1 <= len(images) <= 8:
        raise ValueError("expected a batch of one to eight panoramas")
    if any(not isinstance(a, np.ndarray) or a.shape != (256, 512, 3)
           or a.dtype != np.uint8 for a in images):
        raise ValueError("expected 256x512 uint8 RGB panoramas")
    kind, path = ("--checkpoint", checkpoint) if checkpoint is not None else ("--dino-dir", dino_dir)
    cmd = [str(Path(interpreter).absolute()), "-I", str(_WORKER),
           "--upstream", str(Path(upstream).absolute()), kind, str(Path(path).absolute()),
           "--count", str(len(images)), "--device", device]
    process = subprocess.run(cmd, input=b"".join(a.tobytes() for a in images),
                             capture_output=True, timeout=300, check=False)
    if process.returncode:
        detail = process.stderr[-1000:].decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"external encoder failed ({process.returncode}): {detail}")
    return decode(process.stdout, len(images))


def _read_image(path):
    from PIL import Image
    try:
        with Image.open(path) as frame:
            if (frame.mode != "RGB" or frame.width != 2 * frame.height
                    or not 16 <= frame.height <= 4096):
                raise ValueError("expected a complete 2:1 RGB panorama")
            return np.asarray(frame.resize((512, 256), Image.Resampling.BICUBIC))
    except Image.DecompressionBombError as exc:
        raise ValueError("panorama too large") from exc


def _read_grid(path):
    with path.open("rb") as stream:
        return decode(stream.read(_BYTES + 1), 1)[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    rings = sub.add_parser("rings", help="compare two RGB panoramas without a model")
    native = sub.add_parser("hex", help="native hex features with an optional frozen projection")
    native.add_argument("--projection", type=Path)
    native.add_argument("--refine", action="store_true",
                        help="jointly refine a co-centered turn and global exposure on the background")
    native.add_argument("--cap", type=float, nargs=3, metavar=("LON", "LAT", "RADIUS"),
                        help="hold out and verify a spherical region in query coordinates")
    native.add_argument("--mount-mask", type=float, nargs=3, metavar=("LON", "LAT", "RADIUS"),
                        help="exclude a known fixed camera mount from both frames with --refine")
    grids = sub.add_parser("grids", help="read trusted raw .f32 feature grids")
    model = sub.add_parser("encode", help="explicit external encoder on two RGB panoramas")
    for command in (rings, native, grids, model):
        command.add_argument("reference", type=Path)
        command.add_argument("query", type=Path)
        command.add_argument("--rotation", type=float, nargs=9, help="query to reference, scoring only")
    model.add_argument("--interpreter", type=Path, required=True)
    model.add_argument("--upstream", type=Path, required=True)
    weights = model.add_mutually_exclusive_group(required=True)
    weights.add_argument("--checkpoint", type=Path, help="pinned 360-JEPA-C DINOv3-L release")
    weights.add_argument("--dino-dir", type=Path, help="local unadapted DINOv3-L")
    model.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    try:
        estimate, local = None, None
        if args.mode == "hex":
            from . import native_view
            head = native_view.load(args.projection)[0] if args.projection else None
            ref, cur, estimate, local = native_view.compare(
                _read_image(args.reference), _read_image(args.query), head=head, cap=args.cap,
                refine=args.refine, mount_mask=args.mount_mask)
            source = "hex-projected" if head is not None else "hex"
        elif args.mode == "rings":
            ref, cur = [spherical.ring_features(_read_image(p)) for p in (args.reference, args.query)]
            source = "rings"
        elif args.mode == "encode":
            images = [_read_image(p) for p in (args.reference, args.query)]
            ref, cur = encode(images, interpreter=args.interpreter, upstream=args.upstream,
                              checkpoint=args.checkpoint, dino_dir=args.dino_dir, device=args.device)
            source = "360-jepa-c-dinov3-l" if args.checkpoint else "dinov3-l"
        else:
            ref, cur = _read_grid(args.reference), _read_grid(args.query)
            source = "provided"
        if estimate is None:
            estimate = spherical.estimate_turn(ref, cur)
        result = dict(schema="lingshu.spherical-comparison/1", source=source, observed=False,
                      grid_sha256=[hashlib.sha256(x.astype(x.dtype.newbyteorder("<"), copy=False)
                                                  .tobytes()).hexdigest() for x in (ref, cur)],
                      estimate=estimate)
        if args.mode == "hex" and args.refine:
            result["refinement"] = "photometric"
        if local is not None:
            result["region"] = local
        if args.rotation is not None:
            result["evaluation"] = spherical.score(ref, cur, np.reshape(args.rotation, (3, 3)))
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired, ImportError) as exc:
        print(json.dumps(dict(status="error", reason=str(exc))))
        return 2
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
