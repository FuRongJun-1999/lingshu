"""Train the conditional hex-lattice region observer from random initialization."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class Hex(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(cout, cin, 7) * (2 / (7 * cin)) ** 0.5)
        self.norm = nn.BatchNorm2d(cout)
        basis = torch.zeros(2, 7, 9)
        for parity, ids in enumerate(([4, 3, 5, 0, 1, 6, 7], [4, 3, 5, 1, 2, 7, 8])):
            basis[parity, torch.arange(7), ids] = 1
        self.register_buffer("basis", basis)

    def forward(self, image):
        cout, cin, _ = self.weight.shape
        kernels = (self.weight.reshape(cout * cin, 7) @ self.basis).reshape(
            2, cout, cin, 3, 3
        )
        even = F.conv2d(image, kernels[0], padding=1)
        odd = F.conv2d(image, kernels[1], padding=1)
        # On an odd-r lattice the upper/lower neighbors shift one column on odd rows.
        x = torch.stack((even[:, :, ::2], odd[:, :, 1::2]), 3).flatten(2, 3)
        return F.relu(self.norm(x))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU()
        )
        self.low = Hex(16, 24)
        self.mid = Hex(24, 32)
        self.high = Hex(32, 32)
        self.project = nn.Conv2d(24 + 32, 32, 1)

    def forward(self, image):
        x = F.avg_pool2d(self.stem(image), 2)
        shifted = 0.5 * (x + torch.cat((x[:, :, :, 1:], x[:, :, :, -1:]), 3))
        x = torch.stack((x[:, :, ::2], shifted[:, :, 1::2]), 3).flatten(2, 3)
        low = self.low(x)
        mid = self.mid(low)
        high = self.high(mid) + mid
        return F.normalize(self.project(torch.cat((low, high), 1)), dim=1, eps=1e-5)


class Observer(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.head = nn.Sequential(
            nn.Conv2d(32 + 16, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.Conv2d(48, 48, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.Conv2d(48, 32, 3, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 6, 1),
        )

    def forward(self, first, image):
        # Four-by-four cells represent the target center, parts and its immediate border.
        keys = (
            F.normalize(
                F.avg_pool2d(self.encoder(first)[:, :, 2:14, 2:14], 3), dim=1, eps=1e-5
            )
            .flatten(2)
            .transpose(1, 2)
        )
        pixels = self.encoder(image)
        agreement = torch.bmm(keys, pixels.flatten(2)).reshape(-1, 16, 32, 32)
        return self.head(torch.cat((pixels, agreement), 1))


def examples(cache, indices, batch, videos=None, *, stills_only=False):
    dev = cache.device

    def random(*shape):
        return torch.rand(shape, device=dev)

    def choose():
        return (
            cache[indices[torch.randint(len(indices), (batch,), device=dev)]]
            .permute(0, 3, 1, 2)
            .float()
            / 255
        )

    images = choose()
    observations = images
    back = choose()
    distractor = choose()
    temporal = torch.zeros(batch, 1, 1, 1, dtype=torch.bool, device=dev)
    if videos is not None:
        frames, neighbors = videos
        temporal = random(batch, 1, 1, 1) < 0.42
        ref = torch.randint(len(frames), (batch,), device=dev)
        later = neighbors[ref, torch.randint(neighbors.shape[1], (batch,), device=dev)]
        images = torch.where(
            temporal, frames[ref].permute(0, 3, 1, 2).float() / 255, images
        )
        observations = torch.where(
            temporal, frames[later].permute(0, 3, 1, 2).float() / 255, images
        )
    flag = lambda p: (random(batch, 1, 1, 1) < p).float()
    flip = torch.where(random(batch) < 0.5, -1.0, 1.0)
    obj_scale = torch.exp((random(batch, 2) - 0.5) * 1.05)
    translation = (random(batch, 2) - 0.5) * 75
    angle = (random(batch) - 0.5) * 0.78

    def render(data, n, displacement, size, theta, mirror):
        # Source crops contain the object in the central 36 of 144 pixels.
        axis = torch.arange(n, device=dev) - (n - 1) / 2
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        x = (xx[None] - displacement[:, 0, None, None]) / size[:, 0, None, None]
        y = (yy[None] - displacement[:, 1, None, None]) / size[:, 1, None, None]
        c = theta.cos()[:, None, None]
        s = theta.sin()[:, None, None]
        grid = (
            torch.stack(((c * x + s * y) * mirror[:, None, None], c * y - s * x), -1)
            / 72
        )
        return F.grid_sample(
            data, grid, mode="bilinear", padding_mode="border", align_corners=False
        )

    torch.zeros_like(translation)
    one = torch.ones_like(obj_scale)
    template = render(
        images,
        64,
        (random(batch, 2) - 0.5) * 2,
        (0.84 + (random(batch, 2) - 0.5) * 0.11),
        angle * 0.15,
        flip,
    )
    search = render(observations, 128, translation, obj_scale * 0.84, angle, flip)
    # Replace the context in one or both views. The head must condition on identity.
    bg = render(
        back,
        128,
        (random(batch, 2) - 0.5) * 85,
        (random(batch, 2) * 1.0 + 0.9),
        angle,
        -flip,
    )
    fg = search[:, 3:]
    search = search[:, :3]
    composite = (
        flag(0.76) if stills_only else torch.where(temporal, flag(0.20), flag(0.76))
    )
    search = search * (1 - composite) + composite * (fg * search + (1 - fg) * bg[:, :3])
    second = render(
        distractor,
        128,
        (random(batch, 2) - 0.5) * 98,
        (random(batch, 2) * 0.75 + 0.50),
        -angle,
        flip,
    )
    foreground = second[:, 3:] * flag(0.36)
    search = search * (1 - foreground) + second[:, :3] * foreground
    replacement = flag(0.14)
    search = search * (1 - replacement) + bg[:, :3] * replacement
    bt = render(distractor, 64, (random(batch, 2) - 0.5) * 50, one, angle, -flip)
    alpha = template[:, 3:]
    ct = flag(0.42)
    template = template[:, :3] * (1 - ct) + ct * (
        alpha * template[:, :3] + (1 - alpha) * bt[:, :3]
    )

    def photo(x):
        muted = flag(0.15)
        x = x * (1 - muted) + x.mean(1, keepdim=True) * muted
        x = (
            x * (0.72 + 0.56 * random(batch, 3, 1, 1))
            + (random(batch, 3, 1, 1) - 0.5) * 0.21
        )
        blur = flag(0.23)
        x = x * (1 - blur) + F.avg_pool2d(x, 5, 1, 2) * blur
        return (x + torch.randn_like(x) * random(batch, 1, 1, 1) * 0.04).clamp(
            0, 1
        ) * 2 - 1

    template, search = photo(template), photo(search)
    silhouette = fg[:, 0] > 0.40
    columns = silhouette.any(1).to(torch.int32)
    rows = silhouette.any(2).to(torch.int32)
    xmin = columns.argmax(1)
    xmax = 127 - columns.flip(1).argmax(1)
    ymin = rows.argmax(1)
    ymax = 127 - rows.flip(1).argmax(1)
    centers = torch.stack(((xmin + xmax) / 2 - 63.5, (ymin + ymax) / 2 - 63.5), 1)
    sizes = torch.stack((xmax - xmin + 1, ymax - ymin + 1), 1).float().clamp(min=3)
    visible = (
        (fg * (1 - foreground)).sum((1, 2, 3)) / fg.sum((1, 2, 3)).clamp(min=1) > 0.18
    ).float()
    return (
        template,
        search,
        centers,
        sizes,
        visible * (1 - replacement[:, 0, 0, 0]),
        F.avg_pool2d(fg * (1 - foreground) * (1 - replacement), 4)[:, 0],
    )


def losses(output, centers, sizes, visible, mask):
    axis = (torch.arange(32, device=output.device) - 15.5) * 4
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    delta = (centers[:, :, None, None] - torch.stack((xx, yy))) / 4
    squared = delta.square().sum(dim=1)
    foreground = (squared < 3.4) & (visible[:, None, None] > 0)
    desired = torch.exp(-squared / 3.3) * visible[:, None, None]
    error = F.binary_cross_entropy_with_logits(output[:, 0], desired, reduction="none")
    weights = desired * 6 + (1 - desired) * (
        output[:, 0].sigmoid().detach() ** 2 + 0.008
    )
    score = (error * weights).sum() / weights.sum()
    boxes = torch.cat(
        (delta / 2, (sizes / 30.24).log()[:, :, None, None].expand_as(delta)), dim=1
    )
    reg = (
        (
            F.smooth_l1_loss(output[:, 1:5], boxes, reduction="none", beta=0.18)
            * foreground[:, None]
        ).sum()
        / foreground.sum().clamp(min=1)
        / 4
    )
    weights = 1 + 6 * mask
    segment = (
        F.binary_cross_entropy_with_logits(output[:, 5], mask, reduction="none")
        * weights
    ).sum() / weights.sum()
    return score + 2 * reg + 0.57 * segment


def temporal_data(directory):
    frames = torch.from_numpy(np.load(directory / "rgba.npy")).to("cuda")
    ids = np.load(directory / "ids.npy")
    table = np.zeros((len(ids), 32), np.int64)
    for seq, entity in np.unique(ids[:, :2], axis=0):
        ix = np.flatnonzero((ids[:, 0] == seq) & (ids[:, 1] == entity))
        ix = ix[np.argsort(ids[ix, 2])]
        hops = np.rint(
            np.linspace(-min(48, len(ix) - 1), min(48, len(ix) - 1), 32)
        ).astype(int)
        table[ix] = ix[np.clip(np.arange(len(ix))[:, None] + hops, 0, len(ix) - 1)]
    return frames, torch.from_numpy(table).to("cuda")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--steps", type=int, default=3600)
    p.add_argument("--batch", type=int, default=40)
    p.add_argument("--video-data", type=Path)
    p.add_argument("--initial", type=Path)
    args = p.parse_args()
    torch.manual_seed(913)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True
    cache = torch.from_numpy(np.load(args.data / "rgba.npy")).to("cuda")
    ids = np.load(args.data / "ids.npy")[:, 0]
    train = torch.tensor(np.flatnonzero(ids % 13 != 0), device="cuda")
    valid = torch.tensor(np.flatnonzero(ids % 13 == 0), device="cuda")
    net = Observer().cuda().to(memory_format=torch.channels_last)
    if args.initial:
        net.load_state_dict(
            torch.load(args.initial, map_location="cpu", weights_only=True)
        )
    videos = temporal_data(args.video_data) if args.video_data else None
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.00055 if args.initial else 0.002, weight_decay=0.002
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, args.steps, eta_min=0.00010 if args.initial else 0.00015
    )
    fixed = examples(cache, valid, args.batch, stills_only=videos is None)
    begin = time.perf_counter()
    args.destination.mkdir(exist_ok=True)
    for step in range(1, args.steps + 1):
        t, s, c, sz, yes, mask = examples(
            cache, train, args.batch, videos, stills_only=videos is None
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(t, s)
            loss = losses(out.float(), c, sz, yes, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == 1:
            net.eval()
            with torch.no_grad():
                out = net(fixed[0], fixed[1])
                idx = out[:, 0].flatten(1).argmax(1)
                xy = torch.stack((idx % 32, idx // 32), dim=1) * 4 - 62
                err = (xy - fixed[2]).norm(dim=1)[fixed[4] > 0].mean().item()
            net.train()
            print(
                step,
                "loss",
                round(loss.item(), 4),
                "fixed pair center error px",
                round(err, 3),
                "sec",
                round(time.perf_counter() - begin, 1),
                flush=True,
            )
        if step in (500, 1500) or step == args.steps:
            torch.save(net.state_dict(), args.destination / f"step-{step}.pth")


if __name__ == "__main__":
    main()
