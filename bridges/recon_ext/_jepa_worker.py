"""Trusted local 360-JEPA process. Read RGB bytes on stdin, write only f32 grids.

Run through panorama.encode. Requires a separate interpreter with the upstream
dependencies, a reviewed source checkout and separately licensed local weights.
"""
import argparse
import contextlib
import hashlib
import importlib.util
import os
from pathlib import Path
import sys


# DeepCybo-PhysAI/360-JEPA at 51c0adcc81ea6d156041f3a9dce3aacd9a622bd0, LF
_MODULES = {
    "data": "70bbe83d337ad780383d8df7da7515f609d7ba8d802fb839fdd9cc03054a057e",
    "models": "02dc96f3176f4a85b0a87945fd9260e1f20b163e526e00f2ec539cc896a57cb0",
}
_C_SHA256 = "33cf1b4d0d80dc419ec8a525fbe9d3e53f911261d993707f7cb526c72cb2f82f"


def _module(root, name):
    path = root / "pano_jepa" / (name + ".py")
    if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != _MODULES[name]:
        raise ValueError(f"unexpected upstream source revision: {name}")
    spec = importlib.util.spec_from_file_location("pano_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _backend(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        import torch
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Install torch and the upstream requirements in the external interpreter") from exc
    if tuple(int(s) for s in torch.__version__.split("+")[0].split(".")[:3]) < (2, 7, 1):
        raise ValueError("Use the upstream PyTorch environment (2.7.1 or newer)")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if args.checkpoint is not None:
        with args.checkpoint.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != _C_SHA256:
                raise ValueError("unexpected 360-JEPA-C checkpoint")
    elif not (args.dino_dir / "model.safetensors").is_file():
        raise ValueError("provide local DINOv3-L model.safetensors and config.json")

    data = _module(args.upstream, "data")
    models = _module(args.upstream, "models")
    config = {"backbone": "dinov3", "dino_dir": args.dino_dir}
    net = models.encoder(config, args.checkpoint).eval().to(args.device)

    @torch.inference_mode()
    def run(rgb):
        x = np.frombuffer(rgb, np.uint8).reshape(256, 512, 3).copy()
        x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(args.device)
        tokens = net(data.normalize(x))
        if tuple(tokens.shape) != (1, 512, 1024) or not torch.isfinite(tokens).all():
            raise ValueError("unexpected encoder output")
        return tokens.float().cpu().numpy().astype("<f4", copy=False).tobytes()

    return run


def _stream(source, destination, run, count):
    size = 256 * 512 * 3
    for _ in range(count):
        rgb = source.read(size)
        if len(rgb) != size:
            raise ValueError("truncated RGB frame")
        destination.write(run(rgb))
    if source.read(1):
        raise ValueError("trailing frame data")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--dino-dir", type=Path)
    parser.add_argument("--count", type=int, choices=range(1, 9), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    dest = sys.stdout.buffer
    with contextlib.redirect_stdout(sys.stderr):
        _stream(sys.stdin.buffer, dest, _backend(args), args.count)


if __name__ == "__main__":
    main()
