"""GPU training & SWA Model Soup export script for HexTrackV2 (v12).

Trains purely from random initialization on zero-leakage 224x224 RGBA crops
(YouTube-VOS 2018 + DAVIS 2017 train + COCO val2017/train2017) with GIoU, L1,
IoU-aware Quality Focal, Global Presence, and Mask BCE/Dice losses.
"""
from concurrent.futures import ThreadPoolExecutor
import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.world_video.training.model_hexv2 import HexTrackV2, export_onnx

CROP_SIDE = 224
CACHE_CONTEXT = 2.4


class VideoCorpus:
    def __init__(self, folder: Path, val_mod: int = 19):
        self.ids = np.load(folder / "ids.npy")
        self.n = len(self.ids)
        self.raw = np.memmap(folder / "rgba.raw", mode="r", dtype=np.uint8, shape=(self.n, CROP_SIDE, CROP_SIDE, 4))
        groups = {}
        for idx, row in enumerate(self.ids):
            groups.setdefault((int(row[0]), int(row[1])), []).append(idx)
        self.train_tracks, self.val_tracks = [], []
        for (seq, _obj), indices in groups.items():
            if len(indices) < 2:
                continue
            ix = np.asarray(indices, dtype=np.int32)
            ix = ix[np.argsort(self.ids[ix, 2])]
            (self.val_tracks if seq % val_mod == 0 else self.train_tracks).append(ix)

    def sample_triplets(self, rng: np.random.Generator, count: int, valid: bool = False):
        tracks = self.val_tracks if valid else self.train_tracks
        t_ix = rng.integers(0, len(tracks), size=count)
        a_idx = np.empty(count, dtype=np.int32)
        r_idx = np.empty(count, dtype=np.int32)
        s_idx = np.empty(count, dtype=np.int32)
        for i, ti in enumerate(t_ix):
            tr = tracks[ti]
            L = len(tr)
            ia = int(rng.integers(0, L))
            if rng.random() < 0.60 and L > 2:
                lo, hi = max(0, ia - 12), min(L - 1, ia + 12)
                is_ = int(rng.integers(lo, hi + 1))
                if is_ == ia:
                    is_ = min(L - 1, ia + 1) if ia + 1 < L else max(0, ia - 1)
                ir = ia if rng.random() < 0.20 else int(rng.integers(min(ia, is_), max(ia, is_) + 1))
            else:
                is_ = int(rng.integers(0, L))
                if L > 1 and is_ == ia:
                    is_ = (ia + int(rng.integers(1, L))) % L
                ir = ia if rng.random() < 0.35 else int(rng.integers(min(ia, is_), max(ia, is_) + 1))
            a_idx[i], r_idx[i], s_idx[i] = tr[ia], tr[ir], tr[is_]
        return self.raw[a_idx].copy(), self.raw[r_idx].copy(), self.raw[s_idx].copy()

    def sample_random(self, rng: np.random.Generator, count: int):
        return self.raw[rng.integers(0, self.n, size=count)].copy()


class StillCorpus:
    def __init__(self, folders):
        self.cats, self.offsets = [], []
        total = 0
        for folder in folders:
            if not (folder / "ids.npy").exists():
                continue
            ids = np.load(folder / "ids.npy")
            n = len(ids)
            raw = np.memmap(folder / "rgba.raw", mode="r", dtype=np.uint8, shape=(n, CROP_SIDE, CROP_SIDE, 4))
            self.cats.append(ids[:, 2])
            self.offsets.append((total, total + n, raw))
            total += n
        self.n = total
        all_cats = np.concatenate(self.cats) if self.cats else np.zeros((0,), dtype=np.int32)
        by_cat = {}
        for idx, c in enumerate(all_cats):
            by_cat.setdefault(int(c), []).append(idx)
        self.by_cat = {c: np.asarray(v, dtype=np.int32) for c, v in by_cat.items() if len(v) >= 2}
        self.all_cats = all_cats

    def _fetch(self, indices):
        out = np.empty((len(indices), CROP_SIDE, CROP_SIDE, 4), dtype=np.uint8)
        for lo, hi, raw in self.offsets:
            m = (indices >= lo) & (indices < hi)
            if m.any():
                out[m] = raw[indices[m] - lo]
        return out

    def sample_with_hard_distractors(self, rng: np.random.Generator, count: int):
        ix = rng.integers(0, self.n, size=count)
        d_ix = rng.integers(0, self.n, size=count)
        for i in range(count):
            if rng.random() < 0.55:
                pool = self.by_cat.get(int(self.all_cats[ix[i]]))
                if pool is not None:
                    pick = int(pool[rng.integers(0, len(pool))])
                    if pick != ix[i]:
                        d_ix[i] = pick
        return self._fetch(ix), self._fetch(d_ix)

    def sample_random(self, rng: np.random.Generator, count: int):
        return self._fetch(rng.integers(0, self.n, size=count))


def gpu_render_batch(anchor_np, recent_np, search_np, bg_np, dist_np, is_still_mask, template_size: int, search_size: int, device="cuda"):
    B = len(anchor_np)
    to_t = lambda arr: torch.from_numpy(arr).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
    a_src, r_src, s_src, bg_src, d_src = to_t(anchor_np), to_t(recent_np), to_t(search_np), to_t(bg_np), to_t(dist_np)
    is_still = torch.from_numpy(is_still_mask).to(device, non_blocking=True).view(B, 1, 1, 1)
    rnd = lambda *sh: torch.rand(sh, device=device)
    flag = lambda p: (rnd(B, 1, 1, 1) < p).float()
    mirror = torch.where(rnd(B) < 0.5, -1.0, 1.0)

    def render_iso(data, out_side, span_sz_xy, shift_norm_xy, angle, mir, pad_mode="border"):
        axis = torch.linspace(-1.0 + 1.0 / out_side, 1.0 - 1.0 / out_side, out_side, device=device)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        x = (xx[None] - shift_norm_xy[:, 0, None, None]) * (span_sz_xy[:, 0, None, None] / CACHE_CONTEXT)
        y = (yy[None] - shift_norm_xy[:, 1, None, None]) * (span_sz_xy[:, 1, None, None] / CACHE_CONTEXT)
        c, s = angle.cos()[:, None, None], angle.sin()[:, None, None]
        gx = (c * x + s * y) * mir[:, None, None]
        gy = c * y - s * x
        out = F.grid_sample(data, torch.stack((gx, gy), dim=-1), mode="bilinear", padding_mode=pad_mode, align_corners=False)
        in_x = (1.0 - (gx.abs() - 0.92).clamp(min=0.0) / 0.08).clamp(0.0, 1.0)
        in_y = (1.0 - (gy.abs() - 0.92).clamp(min=0.0) / 0.08).clamp(0.0, 1.0)
        return out, (in_x * in_y)[:, None]

    bg_t, _ = render_iso(bg_src, template_size, 0.85 + rnd(B, 2) * 0.70, (rnd(B, 2) - 0.5) * 0.35, (rnd(B) - 0.5) * 0.6, -mirror, pad_mode="reflection")
    bg_s, _ = render_iso(bg_src, search_size, 0.85 + rnd(B, 2) * 0.75, (rnd(B, 2) - 0.5) * 0.35, (rnd(B) - 0.5) * 0.8, -mirror, pad_mode="reflection")

    a_crop, _ = render_iso(a_src, template_size, torch.exp((rnd(B, 2) - 0.5) * 0.14), (rnd(B, 2) - 0.5) * 0.09, (rnd(B) - 0.5) * 0.14, mirror)
    r_crop, _ = render_iso(r_src, template_size, torch.exp((rnd(B, 2) - 0.5) * 0.24), (rnd(B, 2) - 0.5) * 0.15, (rnd(B) - 0.5) * 0.26, mirror)
    corrupt_r = flag(0.08)
    d_small, _ = render_iso(d_src, template_size, torch.ones(B, 2, device=device), (rnd(B, 2) - 0.5) * 0.2, (rnd(B) - 0.5) * 0.3, -mirror)
    r_rgb = r_crop[:, :3] * (1.0 - corrupt_r) + d_small[:, :3] * corrupt_r

    ct_a = flag(0.40) * is_still + flag(0.10) * (1.0 - is_still)
    a_rgb = a_crop[:, :3] * (1.0 - ct_a) + ct_a * (a_crop[:, 3:] * a_crop[:, :3] + (1.0 - a_crop[:, 3:]) * bg_t[:, :3])
    ct_r = flag(0.45) * is_still + flag(0.12) * (1.0 - is_still)
    r_rgb = r_rgb * (1.0 - ct_r) + ct_r * (r_crop[:, 3:] * r_rgb + (1.0 - r_crop[:, 3:]) * bg_t[:, :3])

    s_span = 2.0 * torch.exp((rnd(B, 1) - 0.5) * 1.40) * torch.exp((rnd(B, 2) - 0.5) * 0.34)
    s_crop, in_b = render_iso(s_src, search_size, s_span, (rnd(B, 2) - 0.5) * 1.38, (rnd(B) - 0.5) * 0.90, mirror)
    s_rgb = s_crop[:, :3] * in_b + bg_s[:, :3] * (1.0 - in_b)
    s_mask = s_crop[:, 3:] * (in_b > 0.20).float()

    comp_s = flag(0.80) * is_still + flag(0.14) * (1.0 - is_still)
    s_rgb = s_rgb * (1.0 - comp_s) + comp_s * (s_mask * s_rgb + (1.0 - s_mask) * bg_s[:, :3])

    d_crop, d_in = render_iso(d_src, search_size, 2.0 * torch.exp((rnd(B, 2) - 0.5) * 0.85), (rnd(B, 2) - 0.5) * 1.50, (rnd(B) - 0.5) * 0.85, -mirror)
    d_alpha = d_crop[:, 3:] * (d_in > 0.20).float()
    occ = d_alpha * flag(0.36)
    s_rgb = s_rgb * (1.0 - occ) + d_crop[:, :3] * occ

    absent = flag(0.15)
    neg_has_dist = flag(0.55)
    neg_bg = bg_s[:, :3] * (1.0 - d_alpha * neg_has_dist) + d_crop[:, :3] * (d_alpha * neg_has_dist)
    s_rgb = s_rgb * (1.0 - absent) + neg_bg * absent

    lr_u = rnd(B, 1, 1, 1)
    lr_q = (lr_u < 0.12).float()
    lr_h = ((lr_u >= 0.12) & (lr_u < 0.24)).float()

    def apply_lowres(im, side, w_q, w_h):
        im_q = F.interpolate(F.interpolate(im, size=side // 4, mode="area"), size=side, mode="bilinear", align_corners=False)
        im_h = F.interpolate(F.interpolate(im, size=side // 2, mode="area"), size=side, mode="bilinear", align_corners=False)
        return im * (1.0 - w_q - w_h) + im_q * w_q + im_h * w_h

    a_rgb = apply_lowres(a_rgb, template_size, lr_q, lr_h)
    r_rgb = apply_lowres(r_rgb, template_size, lr_q, lr_h)
    s_rgb = apply_lowres(s_rgb, search_size, lr_q, lr_h + (1.0 - lr_q - lr_h) * flag(0.08))

    def photo(im, strong_light_p=0.20):
        gray_f = flag(0.12)
        im = im * (1.0 - gray_f) + im.mean(dim=1, keepdim=True) * gray_f
        gain, bias = 0.72 + 0.56 * rnd(B, 3, 1, 1), (rnd(B, 3, 1, 1) - 0.5) * 0.20
        sl = flag(strong_light_p)
        g_eff = gain * (1.0 - sl) + (0.45 + 1.30 * rnd(B, 3, 1, 1)) * sl
        b_eff = bias * (1.0 - sl) + ((rnd(B, 3, 1, 1) - 0.5) * 0.40) * sl
        im = (im * g_eff + b_eff).clamp(0.0, 1.0)
        b1, b2, b3 = flag(0.14), flag(0.10), flag(0.08)
        im = im * (1.0 - b1) + F.avg_pool2d(im, 5, stride=1, padding=2) * b1
        im = im * (1.0 - b2) + F.avg_pool2d(im, (1, 7), stride=1, padding=(0, 3)) * b2
        im = im * (1.0 - b3) + F.avg_pool2d(im, (7, 1), stride=1, padding=(3, 0)) * b3
        noise = torch.randn_like(im) * (rnd(B, 1, 1, 1) * 0.035)
        return ((im + noise).clamp(0.0, 1.0) * 2.0 - 1.0)

    a_out, r_out, s_out = photo(a_rgb, 0.14), photo(r_rgb, 0.18), photo(s_rgb, 0.22)

    vis_mask = s_mask * (1.0 - occ) * (1.0 - absent)
    raw_area = s_mask.sum(dim=(1, 2, 3)).clamp(min=1.0)
    vis_area = vis_mask.sum(dim=(1, 2, 3))
    sil = vis_mask[:, 0] > 0.35
    has_px = sil.any(dim=2).any(dim=1)
    cols, rows = sil.any(dim=1).to(torch.int32), sil.any(dim=2).to(torch.int32)
    x0, x1 = cols.argmax(dim=1).float() / search_size, (search_size - cols.flip(1).argmax(dim=1)).float() / search_size
    y0, y1 = rows.argmax(dim=1).float() / search_size, (search_size - rows.flip(1).argmax(dim=1)).float() / search_size
    valid_box = has_px & ((x1 - x0) >= 3.0 / search_size) & ((y1 - y0) >= 3.0 / search_size)
    visible = ((vis_area / raw_area > 0.18) & valid_box & (absent[:, 0, 0, 0] < 0.5)).float()
    gt_boxes = torch.stack((x0, y0, x1, y1), dim=1).clamp(0.0, 1.0)
    gt_mask = F.avg_pool2d(vis_mask, 8)[:, 0]
    return a_out, r_out, s_out, gt_boxes, visible, gt_mask


def compute_giou(pred_xyxy: torch.Tensor, gt_xyxy: torch.Tensor):
    ix0, iy0 = torch.maximum(pred_xyxy[..., 0], gt_xyxy[..., 0]), torch.maximum(pred_xyxy[..., 1], gt_xyxy[..., 1])
    ix1, iy1 = torch.minimum(pred_xyxy[..., 2], gt_xyxy[..., 2]), torch.minimum(pred_xyxy[..., 3], gt_xyxy[..., 3])
    inter = (ix1 - ix0).clamp(min=0.0) * (iy1 - iy0).clamp(min=0.0)
    ap = (pred_xyxy[..., 2] - pred_xyxy[..., 0]).clamp(min=0.0) * (pred_xyxy[..., 3] - pred_xyxy[..., 1]).clamp(min=0.0)
    ag = (gt_xyxy[..., 2] - gt_xyxy[..., 0]).clamp(min=0.0) * (gt_xyxy[..., 3] - gt_xyxy[..., 1]).clamp(min=0.0)
    union = (ap + ag - inter).clamp(min=1e-6)
    iou = inter / union
    cx0, cy0 = torch.minimum(pred_xyxy[..., 0], gt_xyxy[..., 0]), torch.minimum(pred_xyxy[..., 1], gt_xyxy[..., 1])
    cx1, cy1 = torch.maximum(pred_xyxy[..., 2], gt_xyxy[..., 2]), torch.maximum(pred_xyxy[..., 3], gt_xyxy[..., 3])
    c_area = ((cx1 - cx0).clamp(min=0.0) * (cy1 - cy0).clamp(min=0.0)).clamp(min=1e-6)
    return iou, iou - (c_area - union) / c_area


def losses_v2(cls_logit, ltrb, present_logit, mask_logit, gt_boxes, visible, gt_mask):
    B, _, G, _ = cls_logit.shape
    coords = (torch.arange(G, device=cls_logit.device, dtype=torch.float32) + 0.5) / G
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    pred_boxes = torch.stack(
        ((gx[None] - ltrb[:, 0]).clamp(0.0, 1.0), (gy[None] - ltrb[:, 1]).clamp(0.0, 1.0),
         (gx[None] + ltrb[:, 2]).clamp(0.0, 1.0), (gy[None] + ltrb[:, 3]).clamp(0.0, 1.0)),
        dim=-1,
    )
    gt_exp = gt_boxes[:, None, None, :].expand_as(pred_boxes)
    iou_map, giou_map = compute_giou(pred_boxes, gt_exp)

    gt_cx, gt_cy = 0.5 * (gt_boxes[:, 0] + gt_boxes[:, 2])[:, None, None], 0.5 * (gt_boxes[:, 1] + gt_boxes[:, 3])[:, None, None]
    dist2 = ((gx[None] - gt_cx) * G) ** 2 + ((gy[None] - gt_cy) * G) ** 2
    inside = (gx[None] >= gt_boxes[:, 0, None, None]) & (gx[None] <= gt_boxes[:, 2, None, None]) & \
             (gy[None] >= gt_boxes[:, 1, None, None]) & (gy[None] <= gt_boxes[:, 3, None, None])
    pos_mask = ((dist2 <= 2.2) | (inside & (dist2 <= 4.5))) & (visible[:, None, None] > 0.5)
    nearest = dist2.flatten(1).argmin(dim=1)
    pos_mask = pos_mask | (F.one_hot(nearest, G * G).reshape(B, G, G).bool() & (visible[:, None, None] > 0.5))

    c_weight = torch.exp(-dist2 / 2.0) * pos_mask.float()
    w_sum = c_weight.sum().clamp(min=1.0)
    loss_giou = ((1.0 - giou_map) * c_weight).sum() / w_sum
    loss_l1 = (F.l1_loss(pred_boxes, gt_exp, reduction="none").sum(dim=-1) * c_weight).sum() / w_sum

    sigma = 1.15 if G >= 16 else 1.05
    quality = torch.exp(-dist2 / (2.0 * sigma ** 2)) * visible[:, None, None] * (0.20 + 0.80 * iou_map.detach().clamp(0.0, 1.0))
    prob = cls_logit[:, 0].sigmoid()
    bce_cls = F.binary_cross_entropy_with_logits(cls_logit[:, 0], quality, reduction="none")
    focal_w = (prob.detach() - quality).abs().pow(2.0) * (1.0 + 4.0 * (quality > 0.1).float()) + 0.01 * quality
    loss_cls = (bce_cls * focal_w).sum() / (visible.sum().clamp(min=1.0) * 2.8)
    loss_present = F.binary_cross_entropy_with_logits(present_logit[:, 0], visible)

    m_prob = mask_logit[:, 0].sigmoid()
    m_bce = (F.binary_cross_entropy_with_logits(mask_logit[:, 0], gt_mask, reduction="none") * (1.0 + 4.0 * gt_mask)).mean()
    inter_m = (m_prob * gt_mask).sum(dim=(1, 2))
    denom_m = m_prob.sum(dim=(1, 2)) + gt_mask.sum(dim=(1, 2)) + 1.0
    vis_f = visible.clamp(min=0.0)
    loss_dice = ((1.0 - (2.0 * inter_m + 1.0) / denom_m) * vis_f).sum() / vis_f.sum().clamp(min=1.0)
    loss_mask = 0.5 * m_bce + 0.5 * loss_dice

    total = 2.5 * loss_cls + 2.0 * loss_giou + 4.0 * loss_l1 + 0.55 * loss_present + 0.65 * loss_mask
    with torch.no_grad():
        peak_idx = cls_logit[:, 0].flatten(1).argmax(dim=1)
        peak_iou = iou_map.flatten(1).gather(1, peak_idx[:, None])[:, 0]
        vis_iou = peak_iou[visible > 0.5].mean().item() if (visible > 0.5).any() else 0.0
    return total, dict(loss=float(total.item()), vis_iou=vis_iou)


def export_soup(ckpt_paths, weights, corpora_dir: Path, out_dir: Path):
    ckpts = [(w, torch.load(p, map_location="cpu", weights_only=True)) for w, p in zip(weights, ckpt_paths, strict=True)]
    cfg = ckpts[-1][1]["cfg"]
    avg_sd = {}
    for k, v in ckpts[0][1]["ema"].items():
        if v.is_floating_point():
            avg_sd[k] = sum(w * ck["ema"][k].float() for w, ck in ckpts).to(v.dtype)
        else:
            avg_sd[k] = ckpts[-1][1]["ema"][k].clone()
    net = HexTrackV2(**cfg).cuda()
    net.load_state_dict(avg_sd)
    yt = VideoCorpus(corpora_dir / "data_ytvos_full_224")
    stills = StillCorpus([corpora_dir / "data_coco_val_224"])
    rng = np.random.default_rng(77777)
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None
    net.train()
    with torch.no_grad():
        for _ in range(60):
            a, r, s = yt.sample_triplets(rng, 16)
            sc, dc = stills.sample_with_hard_distractors(rng, 16)
            bg = stills.sample_random(rng, 32)
            d = np.concatenate([yt.sample_random(rng, 16), dc], axis=0)
            a_im, r_im, s_im, _, _, _ = gpu_render_batch(
                np.concatenate([a, sc]), np.concatenate([r, sc]), np.concatenate([s, sc]),
                bg, d, np.concatenate([np.zeros(16, np.float32), np.ones(16, np.float32)]),
                cfg["template_size"], cfg["search_size"], device="cuda",
            )
            net(a_im, r_im, s_im)
    net.eval()
    export_onnx(copy.deepcopy(net), out_dir)
    torch.save({"ema": net.cpu().state_dict(), "cfg": cfg}, out_dir / "ckpt-soup.pth")
    print(f"Exported SWA Model Soup to {out_dir}")


def main():
    p = argparse.ArgumentParser(description="Train HexTrackV2 (v12) on CUDA GPU or export SWA Model Soup.")
    p.add_argument("--corpora", type=Path, required=True, help="Directory holding data_ytvos_full_224, data_davis_224, data_coco_*_224")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=45000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--resume", type=Path)
    p.add_argument("--video-ratio", type=float, default=0.50)
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--sleep-ms", type=float, default=25.0)
    p.add_argument("--amp", choices=("bf16", "none"), default="none")
    p.add_argument("--soup", nargs="+", type=Path, help="Average EMA checkpoints (e.g. ckpt-35000.pth ckpt-40000.pth ckpt-45000.pth)")
    p.add_argument("--soup-weights", nargs="+", type=float, default=[0.25, 0.35, 0.40])
    args = p.parse_args()

    if args.soup:
        export_soup(args.soup, args.soup_weights, args.corpora, args.out)
        return

    cfg = dict(template_size=128, search_size=256, widths=(16, 32, 64, 128), depths=(1, 2, 4), dim=112, num_heads=4, mlp_ratio=1.5, tower_ch=48)
    torch.manual_seed(20261207)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(2)
    use_bf16 = args.amp == "bf16"

    yt = VideoCorpus(args.corpora / "data_ytvos_full_224")
    dv = VideoCorpus(args.corpora / "data_davis_224")
    still_dirs = [args.corpora / "data_coco_val_224"]
    if (args.corpora / "data_coco_train_224" / "ids.npy").exists():
        still_dirs.append(args.corpora / "data_coco_train_224")
    stills = StillCorpus(still_dirs)

    net = HexTrackV2(**cfg).cuda()
    ema = copy.deepcopy(net).eval()
    for param in ema.parameters():
        param.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01, foreach=False)
    warmup = min(1200, max(200, args.steps // 25))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / float(warmup) if s < warmup else 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))),
    )
    start_step = 0
    if args.resume and args.resume.exists():
        ck = torch.load(args.resume, map_location="cpu", weights_only=True)
        net.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        if "sched" in ck:
            sched.load_state_dict(ck["sched"])
        start_step = int(ck.get("step", 0))

    rng = np.random.default_rng(20261207 + start_step)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    def fetch_cpu():
        B = args.batch
        n_vid = int(round(B * args.video_ratio))
        n_still = B - n_vid
        n_dv = max(2, n_vid // 6)
        n_yt = n_vid - n_dv
        a1, r1, s1 = yt.sample_triplets(rng, n_yt)
        a2, r2, s2 = dv.sample_triplets(rng, n_dv)
        pa, pr, ps = [a1, a2], [r1, r2], [s1, s2]
        dp = [yt.sample_random(rng, n_yt), dv.sample_random(rng, n_dv)]
        sf = [np.zeros(n_vid, dtype=np.float32)]
        if n_still > 0:
            sc, dc = stills.sample_with_hard_distractors(rng, n_still)
            pa.append(sc); pr.append(sc); ps.append(sc); dp.append(dc); sf.append(np.ones(n_still, dtype=np.float32))
        bg = stills.sample_random(rng, B) if stills.n >= B else yt.sample_random(rng, B)
        return np.concatenate(pa), np.concatenate(pr), np.concatenate(ps), bg, np.concatenate(dp), np.concatenate(sf)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(1) as loader:
        nxt = loader.submit(fetch_cpu)
        for step in range(start_step + 1, args.steps + 1):
            pack = nxt.result()
            if step < args.steps:
                nxt = loader.submit(fetch_cpu)
            a_im, r_im, s_im, gt_boxes, visible, gt_mask = gpu_render_batch(*pack, cfg["template_size"], cfg["search_size"])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = net(a_im, r_im, s_im)
                loss, m = losses_v2(*(v.float() for v in out), gt_boxes, visible, gt_mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0, foreach=False)
            opt.step()
            sched.step()
            if args.sleep_ms > 0:
                torch.cuda.synchronize()
                time.sleep(args.sleep_ms / 1000.0)
            decay = min(0.9990, (1.0 + step) / (15.0 + step))
            with torch.no_grad():
                for ep, np_ in zip(ema.parameters(), net.parameters()):
                    ep.mul_(decay).add_(np_, alpha=1.0 - decay)
                for eb, nb in zip(ema.buffers(), net.buffers()):
                    eb.copy_(nb)
            if step % 500 == 0 or step == args.steps:
                print(f"step={step}/{args.steps} loss={m['loss']:.3f} iou={m['vis_iou']:.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
            if step % args.save_every == 0 or step == args.steps:
                torch.save({"step": step, "cfg": cfg, "model": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict()}, args.out / f"ckpt-{step}.pth")
                export_onnx(copy.deepcopy(ema), args.out / f"onnx-{step}")


if __name__ == "__main__":
    main()
