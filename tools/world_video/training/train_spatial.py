"""Train a spatially aligned, multiresolution hex-lattice observer."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.world_video.training import train_hex as first_stage


class Encoder(first_stage.Encoder):
    def __init__(self):
        super().__init__()
        self.coarse = nn.Sequential(
            first_stage.Hex(32, 48), first_stage.Hex(48, 48), nn.Conv2d(48, 32, 1)
        )
        nn.init.zeros_(self.coarse[-1].weight)
        nn.init.zeros_(self.coarse[-1].bias)

    def forward(self, image):
        features = super().forward(image)
        overview = self.coarse(F.avg_pool2d(features, 2))
        return F.normalize(
            features
            + F.interpolate(
                overview, scale_factor=2, mode="bilinear", align_corners=False
            ),
            dim=1,
            eps=1e-5,
        )


class SpatialHead(nn.Module):
    def __init__(self):
        super().__init__()
        # Each template cell votes at the location implied by its place in the first box.
        offsets = [-4, -1, 1, 4]
        shifted = torch.zeros(16, 1, 9, 9)
        for i in range(16):
            shifted[i, 0, 4 + offsets[i // 4], 4 + offsets[i % 4]] = 1
        self.register_buffer("stencil", shifted)
        self.merge = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 48, 1),
        )
        nn.init.zeros_(self.merge[-1].weight)
        nn.init.zeros_(self.merge[-1].bias)

    def forward(self, features, agreement):
        aligned = F.conv2d(agreement, self.stencil, padding=4, groups=16)
        return torch.cat((features, agreement), 1) + self.merge(
            torch.cat((aligned, agreement), 1)
        )


class Observer(first_stage.Observer):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.spatial = SpatialHead()

    def describe(self, first):
        part = F.avg_pool2d(self.encoder(first)[:, :, 2:14, 2:14], 3)
        return F.normalize(part, dim=1, eps=1e-5).flatten(2).transpose(1, 2)

    def locate(self, image, keys):
        pixels = self.encoder(image)
        agreement = torch.bmm(keys, pixels.flatten(2)).reshape(-1, 16, 32, 32)
        return self.head(self.spatial(pixels, agreement))

    def forward(self, first, image):
        return self.locate(image, self.describe(first))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--video-data", type=Path)
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--steps", type=int, default=4500)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--lr", type=float, default=0.0012)
    args = p.parse_args()
    torch.manual_seed(1503)
    torch.backends.cudnn.benchmark = True
    torch.set_num_threads(2)
    cache = torch.from_numpy(np.load(args.data / "rgba.npy")).to("cuda")
    ids = np.load(args.data / "ids.npy")[:, 0]
    train = torch.tensor(np.flatnonzero(ids % 13 != 0), device="cuda")
    valid = torch.tensor(np.flatnonzero(ids % 13 == 0), device="cuda")
    net = Observer().cuda().to(memory_format=torch.channels_last)
    missing, unexpected = net.load_state_dict(
        torch.load(args.initial, map_location="cpu", weights_only=True), strict=False
    )
    assert not unexpected and all(
        k.startswith(("spatial.", "encoder.coarse.")) for k in missing
    )
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0.00010)
    videos = first_stage.temporal_data(args.video_data) if args.video_data else None
    fixed = first_stage.examples(cache, valid, args.batch)
    begin = time.perf_counter()
    args.destination.mkdir(exist_ok=True)
    for step in range(1, args.steps + 1):
        template, search, center, size, visible, mask = first_stage.examples(
            cache, train, args.batch, videos
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(template, search)
            loss = first_stage.losses(out.float(), center, size, visible, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == 1:
            net.eval()
            with torch.no_grad():
                out = net(fixed[0], fixed[1])
                idx = out[:, 0].flatten(1).argmax(1)
                xy = torch.stack((idx % 32, idx // 32), dim=1) * 4 - 62
                error = (xy - fixed[2]).norm(dim=1)[fixed[4] > 0].mean().item()
            net.train()
            print(
                step,
                round(loss.item(), 4),
                round(error, 3),
                round(time.perf_counter() - begin, 1),
                flush=True,
            )
        if step == args.steps:
            torch.save(net.state_dict(), args.destination / f"step-{step}.pth")


class Template(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image):
        return self.net.describe(image)


class Search(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image, keys):
        return self.net.locate(image, keys)


def export(weights, directory):
    torch.manual_seed(1503)
    torch.set_num_threads(1)
    net = Observer().eval()
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    directory = Path(directory)
    first = torch.randn(1, 3, 64, 64)
    image = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        keys = net.describe(first)
        expected = net.locate(image, keys)
        for name, model, inputs, input_names, output in [
            ("template", Template(net), first, ["template"], "keys"),
            ("search", Search(net), (image, keys), ["search", "keys"], "response"),
        ]:
            torch.onnx.export(
                model.eval(),
                inputs,
                str(directory / f"native-{name}.onnx"),
                input_names=input_names,
                output_names=[output],
                dynamo=False,
                opset_version=17,
            )
        np.savez(
            directory / "parity.npz",
            first=first.numpy(),
            image=image.numpy(),
            keys=keys.numpy(),
            expected=expected.numpy(),
        )


if __name__ == "__main__":
    main()
