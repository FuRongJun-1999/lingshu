"""Train from masked, paired video frames and preserve the target's aspect ratio."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.world_video.training import train_hex
from tools.world_video.training.train_spatial import Observer, export


class Trajectories:
    def __init__(self, folder, batch):
        self.ids = np.load(folder / "ids.npy")
        self.frames = np.memmap(
            folder / "rgba.raw",
            mode="r",
            dtype=np.uint8,
            shape=(len(self.ids), 144, 144, 4),
        )
        self.train = np.flatnonzero(self.ids[:, 0] % 17 != 0)
        self.valid = np.flatnonzero(self.ids[:, 0] % 17 == 0)
        self.neighbors = np.empty((len(self.ids), 24), np.int32)
        groups = {}
        for index, row in enumerate(self.ids):
            groups.setdefault(tuple(row[:2]), []).append(index)
        for indices in groups.values():
            ix = np.asarray(indices)
            destination = np.rint(np.linspace(0, len(ix) - 1, 24)).astype(int)
            self.neighbors[ix] = ix[destination]
        self.rng = np.random.default_rng(4815)
        self.batch = batch

    def sample(self, valid=False):
        b = self.batch
        ref = self.rng.choice(self.valid if valid else self.train, b)
        later = self.neighbors[ref, self.rng.integers(0, 24, b)]

        def pixels(ix):
            return (
                torch.from_numpy(self.frames[ix]).to("cuda").permute(0, 3, 1, 2).float()
                / 255
            )

        def ratio(ix):
            wh = torch.from_numpy(self.ids[ix, 3:5].astype("f4")).to("cuda")
            aspect = (wh[:, 0] / wh[:, 1]).clamp(0.16, 6) ** 0.34
            return torch.stack((aspect, 1 / aspect), 1)

        def rnd(*shape):
            return torch.rand(shape, device="cuda")

        def flag(p):
            return (rnd(b, 1, 1, 1) < p).float()

        source, observation = pixels(ref), pixels(later)
        nominal = ratio(ref)
        variation = ratio(later) / nominal
        sign = torch.where(rnd(b) < 0.5, -1.0, 1.0)

        def render(data, side, shift, extent, angle):
            axis = torch.arange(side, device="cuda") - (side - 1) / 2
            yy, xx = torch.meshgrid(axis, axis, indexing="ij")
            x = xx[None] - shift[:, 0, None, None]
            y = yy[None] - shift[:, 1, None, None]
            c = angle.cos()[:, None, None]
            s = angle.sin()[:, None, None]
            grid = (
                torch.stack(
                    (
                        (c * x + s * y)
                        * sign[:, None, None]
                        / extent[:, 0, None, None],
                        (c * y - s * x) / extent[:, 1, None, None],
                    ),
                    -1,
                )
                / 72
            )
            return F.grid_sample(
                data, grid, mode="bilinear", padding_mode="border", align_corners=False
            )

        magnitude = (rnd(b, 1) - 0.50) * 0.95
        deform = (rnd(b, 2) - 0.5) * 0.48
        template = render(
            source,
            64,
            (rnd(b, 2) - 0.5) * 4,
            nominal * 0.84 * torch.exp((rnd(b, 2) - 0.5) * 0.13),
            (rnd(b) - 0.5) * 0.18,
        )
        shift = (rnd(b, 2) - 0.5) * 72
        search = render(
            observation,
            128,
            shift,
            nominal * (variation**0.70) * 0.84 * torch.exp(magnitude + deform),
            (rnd(b) - 0.5) * 0.40,
        )
        color, mask = search[:, :3], search[:, 3:]
        template = template[:, :3]
        # Introduce nearby real distractors while retaining their annotated silhouettes.
        donor = render(
            source.roll(1, 0),
            128,
            (rnd(b, 2) - 0.5) * 88,
            nominal.roll(1, 0) * (0.58 + 0.72 * rnd(b, 2)),
            (rnd(b) - 0.5) * 0.45,
        )
        cover = donor[:, 3:] * flag(0.26)
        color = color * (1 - cover) + donor[:, :3] * cover
        absent = flag(0.11)
        color = color * (1 - absent) + color.roll(1, 0) * absent

        def photo(im):
            muted = flag(0.14)
            im = im * (1 - muted) + im.mean(1, keepdim=True) * muted
            gain = 0.72 + 0.54 * rnd(b, 3, 1, 1)
            offset = (rnd(b, 3, 1, 1) - 0.5) * 0.21
            blur = flag(0.2)
            im = (1 - blur) * im + blur * F.avg_pool2d(im, 5, 1, 2)
            return (
                (
                    im * gain + offset + torch.randn_like(im) * rnd(b, 1, 1, 1) * 0.03
                ).clamp(0, 1)
                - 0.5
            ) * 2

        silhouette = mask[:, 0] > 0.42
        columns = silhouette.any(1).int()
        rows = silhouette.any(2).int()
        x0 = columns.argmax(1)
        x1 = 127 - columns.flip(1).argmax(1)
        y0 = rows.argmax(1)
        y1 = 127 - rows.flip(1).argmax(1)
        centers = torch.stack(((x0 + x1) / 2 - 63.5, (y0 + y1) / 2 - 63.5), 1)
        sizes = torch.stack((x1 - x0 + 1, y1 - y0 + 1), 1).float().clamp(min=3)
        visible = (
            (mask * (1 - cover)).sum((1, 2, 3)) / mask.sum((1, 2, 3)).clamp(min=1)
            > 0.18
        ).float() * (1 - absent[:, 0, 0, 0])
        return (
            photo(template),
            photo(color),
            centers,
            sizes,
            visible,
            F.avg_pool2d(mask * (1 - cover) * (1 - absent), 4)[:, 0],
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--steps", type=int, default=9500)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument(
        "--stop-after",
        type=int,
        help="Stop early while keeping the original learning-rate schedule",
    )
    p.add_argument("--batch", type=int, default=40)
    p.add_argument("--lr", type=float, default=0.0012)
    args = p.parse_args()
    torch.manual_seed(455 + args.offset)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = args.offset == 0
    data = Trajectories(args.data, args.batch)
    data.rng = np.random.default_rng(4815 + args.offset)
    net = Observer().cuda().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(args.initial, map_location="cpu", weights_only=True))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0.00008)
    fixed = data.sample(True)
    begin = time.perf_counter()
    args.destination.mkdir(exist_ok=True)
    last_step = args.steps if args.stop_after is None else args.stop_after
    if not 1 <= last_step <= args.steps:
        p.error("--stop-after must be between one and --steps")
    for step in range(1, last_step + 1):
        t, s, center, size, visible, mask = data.sample()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(t, s)
            loss = train_hex.losses(out.float(), center, size, visible, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
        opt.step()
        sched.step()
        if step % 400 == 0 or step == 1:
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
        if step % 1200 == 0 or step in (3200, last_step):
            path = args.destination / f"step-{args.offset + step}.pth"
            temporary = path.with_suffix(".pending")
            torch.save(net.state_dict(), temporary)
            temporary.replace(path)
    export(path, args.destination)


if __name__ == "__main__":
    main()
