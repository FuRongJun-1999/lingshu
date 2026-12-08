"""HexTrackV2: Pure-CPU odd-r Hex-Lattice + Dual-Template Cross-Attention + SRA tracker.

Production v12 architecture (0.63M params, 2.63 MB split FP32 ONNX):
  1. Split `native-v2-backbone.onnx` + `native-v2-head.onnx` (zero weight duplication).
  2. AVX2-fused Conv+BN+ReLU stem and detection/mask towers.
  3. Odd-r 7-neighbor DWHexConv (folded kernels on export) at stride-8 & stride-16 stages,
     with multi-scale stride-8 + stride-16 fusion.
  4. Foreground-core vs background-border zero-shot cosine contrast skip (lighting-invariant).
  5. 2-block Dual-Template [anchor, recent] Cross-Attention + Spatial-Reduction Self-Attention
     + ConvFFN + anchor-free (l, t, r, b) + global presence + 32x32 mask head.
"""
import math
from pathlib import Path
import torch
import torch.nn.functional as F
from torch import nn


class DWHexConv(nn.Module):
    """Depthwise odd-r 7-neighbor hexagonal lattice convolution."""

    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.weight = nn.Parameter(torch.randn(channels, 1, 7) * math.sqrt(2.0 / 7.0))
        basis = torch.zeros(2, 7, 9)
        for parity, ids in enumerate(([4, 3, 5, 0, 1, 6, 7], [4, 3, 5, 1, 2, 7, 8])):
            basis[parity, torch.arange(7), ids] = 1.0
        self.register_buffer("basis", basis)
        self._folded_k0 = None
        self._folded_k1 = None

    def fold_kernels(self):
        with torch.no_grad():
            self._folded_k0 = (self.weight @ self.basis[0]).reshape(self.channels, 1, 3, 3).contiguous()
            self._folded_k1 = (self.weight @ self.basis[1]).reshape(self.channels, 1, 3, 3).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training and self._folded_k0 is not None:
            k0 = self._folded_k0.to(x.device, x.dtype)
            k1 = self._folded_k1.to(x.device, x.dtype)
        else:
            k0 = (self.weight @ self.basis[0]).reshape(self.channels, 1, 3, 3)
            k1 = (self.weight @ self.basis[1]).reshape(self.channels, 1, 3, 3)
        even = F.conv2d(x, k0, padding=1, groups=self.channels)
        odd = F.conv2d(x, k1, padding=1, groups=self.channels)
        return torch.stack((even[:, :, ::2], odd[:, :, 1::2]), dim=3).flatten(2, 3)


class SqueezeExcite(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Conv2d(channels, mid, 1)
        self.fc2 = nn.Conv2d(mid, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.hardsigmoid(self.fc2(F.relu(self.fc1(w), inplace=True)), inplace=True)
        return x * w


class FastIRB(nn.Module):
    """CPU-efficient Inverted Residual Block with optional odd-r DWHexConv and post-project SE."""

    def __init__(self, cin: int, cout: int, expand: float = 2.0, stride: int = 1, use_se: bool = False, hex_dw: bool = False):
        super().__init__()
        mid = int(round(cin * expand))
        self.use_res = (stride == 1 and cin == cout)
        self.expand = nn.Sequential(
            nn.Conv2d(cin, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        ) if mid != cin else nn.Identity()
        if stride == 1 and hex_dw:
            self.spatial = nn.Sequential(
                DWHexConv(mid),
                nn.BatchNorm2d(mid),
                nn.ReLU(inplace=True),
            )
        else:
            self.spatial = nn.Sequential(
                nn.Conv2d(mid, mid, 3, stride=stride, padding=1, groups=mid, bias=False),
                nn.BatchNorm2d(mid),
                nn.ReLU(inplace=True),
            )
        self.project = nn.Sequential(
            nn.Conv2d(mid, cout, 1, bias=False),
            nn.BatchNorm2d(cout),
        )
        self.se = SqueezeExcite(cout) if use_se else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.se(self.project(self.spatial(self.expand(x))))
        return x + y if self.use_res else y


class HexBackboneV2(nn.Module):
    """Multi-scale odd-r Hex-Lattice backbone outputting stride-16 features + stride-8 mask detail."""

    def __init__(self, widths=(16, 32, 64, 128), depths=(1, 2, 4), out_dim: int = 112, expand: float = 2.0):
        super().__init__()
        c1, c2, c3, c4 = widths
        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
        )
        self.stage2 = nn.Sequential(
            *[FastIRB(c2, c2, expand=2.0, stride=1, use_se=False, hex_dw=False) for _ in range(max(0, depths[0] - 1))]
        )
        s3 = [FastIRB(c2, c3, expand=expand, stride=2, use_se=False, hex_dw=False)]
        for i in range(depths[1] - 1):
            s3.append(FastIRB(c3, c3, expand=expand, stride=1, use_se=(i == depths[1] - 2), hex_dw=(i == 0)))
        self.stage3 = nn.Sequential(*s3)

        s4 = [FastIRB(c3, c4, expand=expand, stride=2, use_se=True, hex_dw=False)]
        for i in range(depths[2] - 1):
            s4.append(FastIRB(c4, c4, expand=expand, stride=1, use_se=True, hex_dw=(i % 2 == 0)))
        self.stage4 = nn.Sequential(*s4)

        self.s3_down = nn.Sequential(
            nn.Conv2d(c3, c3, 3, stride=2, padding=1, groups=c3, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.Conv2d(c3, out_dim, 1, bias=False),
            nn.BatchNorm2d(out_dim),
        )
        self.s4_proj = nn.Sequential(
            nn.Conv2d(c4, out_dim, 1, bias=False),
            nn.BatchNorm2d(out_dim),
        )
        self.s3_mask = nn.Sequential(
            nn.Conv2d(c3, 16, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor):
        x2 = self.stage2(self.stem(x))
        x3 = self.stage3(x2)
        x4 = self.stage4(x3)
        fused = F.relu(self.s4_proj(x4) + self.s3_down(x3), inplace=True)
        return fused, self.s3_mask(x3)


class MultiHeadAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.proj = nn.Linear(dim, dim)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor) -> torch.Tensor:
        B, Nq, D = q_in.shape
        Nk = kv_in.shape[1]
        q = self.q(q_in).reshape(B, Nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(kv_in).reshape(B, Nk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(kv_in).reshape(B, Nk, self.num_heads, self.head_dim).transpose(1, 2)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, Nq, D)
        return self.proj(out)


class ConvFFN(nn.Module):
    def __init__(self, dim: int, grid_size: int, mlp_ratio: float = 1.5):
        super().__init__()
        mid = int(round(dim * mlp_ratio))
        self.g = grid_size
        self.fc1 = nn.Linear(dim, mid)
        self.dw = nn.Conv2d(mid, mid, 3, padding=1, groups=mid)
        self.fc2 = nn.Linear(mid, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        h = self.fc1(x).transpose(1, 2).reshape(B, -1, self.g, self.g)
        h = F.relu(self.dw(h), inplace=True).flatten(2).transpose(1, 2)
        return self.fc2(h)


class MatchBlock(nn.Module):
    def __init__(self, dim: int, grid_size: int, num_heads: int = 4, use_self_attn: bool = False, sr_ratio: int = 2, mlp_ratio: float = 1.5):
        super().__init__()
        self.use_self_attn = use_self_attn
        self.g = grid_size
        if use_self_attn:
            self.n_sa = nn.LayerNorm(dim)
            if sr_ratio > 1:
                self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio, groups=dim)
                self.sr_norm = nn.LayerNorm(dim)
            else:
                self.sr = None
            self.sa = MultiHeadAttention(dim, num_heads)
        self.n_ca_q = nn.LayerNorm(dim)
        self.n_ca_kv = nn.LayerNorm(dim)
        self.ca = MultiHeadAttention(dim, num_heads)
        self.n_ffn = nn.LayerNorm(dim)
        self.ffn = ConvFFN(dim, grid_size, mlp_ratio=mlp_ratio)

    def forward(self, s_tok: torch.Tensor, kv_tok: torch.Tensor) -> torch.Tensor:
        if self.use_self_attn:
            qn = self.n_sa(s_tok)
            if self.sr is not None:
                B, _, D = qn.shape
                kv_s = self.sr(qn.transpose(1, 2).reshape(B, D, self.g, self.g)).flatten(2).transpose(1, 2)
                kv_s = self.sr_norm(kv_s)
            else:
                kv_s = qn
            s_tok = s_tok + self.sa(qn, kv_s)
        s_tok = s_tok + self.ca(self.n_ca_q(s_tok), self.n_ca_kv(kv_tok))
        s_tok = s_tok + self.ffn(self.n_ffn(s_tok))
        return s_tok


class HexTrackV2(nn.Module):
    """Unified dual-template Hex-Lattice + Cross-Attention + SRA visual tracker."""

    def __init__(
        self,
        template_size: int = 128,
        search_size: int = 256,
        widths=(16, 32, 64, 128),
        depths=(1, 2, 4),
        dim: int = 112,
        num_heads: int = 4,
        mlp_ratio: float = 1.5,
        tower_ch: int = 48,
    ):
        super().__init__()
        self.template_size = template_size
        self.search_size = search_size
        self.gt = template_size // 16
        self.gs = search_size // 16
        self.dim = dim
        self.backbone = HexBackboneV2(widths=widths, depths=depths, out_dim=dim)
        self.pos_t = nn.Parameter(torch.randn(1, self.gt * self.gt, dim) * 0.02)
        self.pos_s = nn.Parameter(torch.randn(1, self.gs * self.gs, dim) * 0.02)
        self.emb_anchor = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.emb_recent = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

        lo, hi = self.gt // 4, self.gt - self.gt // 4
        fg_idx = [r * self.gt + c for r in range(lo, hi) for c in range(lo, hi)]
        fg_set = set(fg_idx)
        bg_idx = [i for i in range(self.gt * self.gt) if i not in fg_set]
        self.register_buffer("fg_idx", torch.tensor(fg_idx, dtype=torch.long))
        self.register_buffer("bg_idx", torch.tensor(bg_idx, dtype=torch.long))

        self.blocks = nn.ModuleList([
            MatchBlock(dim, self.gs, num_heads=num_heads, use_self_attn=False, mlp_ratio=mlp_ratio),
            MatchBlock(dim, self.gs, num_heads=num_heads, use_self_attn=True, sr_ratio=2, mlp_ratio=mlp_ratio),
        ])
        self.norm_out = nn.LayerNorm(dim)
        self.tower = nn.Sequential(
            nn.Conv2d(dim + 6, tower_ch, 1, bias=False),
            nn.BatchNorm2d(tower_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(tower_ch, tower_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(tower_ch),
            nn.ReLU(inplace=True),
        )
        self.cls_out = nn.Conv2d(tower_ch, 1, 1)
        nn.init.constant_(self.cls_out.bias, -2.5)
        self.box_out = nn.Conv2d(tower_ch, 4, 1)
        nn.init.constant_(self.box_out.bias, -1.95)
        self.present_head = nn.Sequential(
            nn.Linear(dim * 2 + 6, 48),
            nn.ReLU(inplace=True),
            nn.Linear(48, 1),
        )
        self.mask_pre = nn.Sequential(
            nn.Conv2d(tower_ch, 16, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.mask_head = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1),
        )

    def encode_template(self, template: torch.Tensor) -> torch.Tensor:
        feat, _ = self.backbone(template)
        return F.normalize(feat.flatten(2).transpose(1, 2), dim=-1, eps=1e-5)

    def head_forward(self, feat: torch.Tensor, s3_mask: torch.Tensor, anchor_keys: torch.Tensor, recent_keys: torch.Tensor):
        B = feat.shape[0]
        s_norm = F.normalize(feat.flatten(2).transpose(1, 2), dim=-1, eps=1e-5)
        sim_a = torch.bmm(s_norm, anchor_keys.transpose(1, 2))
        sim_r = torch.bmm(s_norm, recent_keys.transpose(1, 2))
        sa_fg = sim_a.index_select(2, self.fg_idx)
        sa_bg = sim_a.index_select(2, self.bg_idx)
        sr_fg = sim_r.index_select(2, self.fg_idx)
        sr_bg = sim_r.index_select(2, self.bg_idx)
        sim_feats = torch.stack(
            (
                sa_fg.max(dim=-1).values,
                sa_fg.mean(dim=-1),
                sa_bg.max(dim=-1).values,
                sr_fg.max(dim=-1).values,
                sr_fg.mean(dim=-1),
                sr_bg.max(dim=-1).values,
            ),
            dim=1,
        ).reshape(B, 6, self.gs, self.gs)

        s_tok = feat.flatten(2).transpose(1, 2) + self.pos_s
        kv_tok = torch.cat(
            (anchor_keys + self.pos_t + self.emb_anchor, recent_keys + self.pos_t + self.emb_recent),
            dim=1,
        )
        for blk in self.blocks:
            s_tok = blk(s_tok, kv_tok)
        fmap = self.norm_out(s_tok).transpose(1, 2).reshape(B, self.dim, self.gs, self.gs)

        tw = self.tower(torch.cat((fmap, sim_feats), dim=1))
        cls_logit = self.cls_out(tw)
        ltrb = torch.sigmoid(self.box_out(tw))
        present_logit = self.present_head(
            torch.cat((fmap.amax(dim=(2, 3)), fmap.mean(dim=(2, 3)), sim_feats.amax(dim=(2, 3))), dim=1)
        )
        up = F.interpolate(self.mask_pre(tw), scale_factor=2, mode="bilinear", align_corners=False)
        mask_logit = self.mask_head(torch.cat((up, s3_mask), dim=1))
        return cls_logit, ltrb, present_logit, mask_logit

    def locate(self, search: torch.Tensor, anchor_keys: torch.Tensor, recent_keys: torch.Tensor):
        feat, s3_mask = self.backbone(search)
        return self.head_forward(feat, s3_mask, anchor_keys, recent_keys)

    def forward(self, anchor_im: torch.Tensor, recent_im: torch.Tensor, search_im: torch.Tensor):
        return self.locate(search_im, self.encode_template(anchor_im), self.encode_template(recent_im))


class _BackboneExport(nn.Module):
    def __init__(self, net: HexTrackV2):
        super().__init__()
        self.backbone = net.backbone

    def forward(self, image: torch.Tensor):
        return self.backbone(image)


class _HeadExport(nn.Module):
    def __init__(self, net: HexTrackV2):
        super().__init__()
        self.net = net

    def forward(self, feat: torch.Tensor, s3_mask: torch.Tensor, anchor_keys: torch.Tensor, recent_keys: torch.Tensor):
        return self.net.head_forward(feat, s3_mask, anchor_keys, recent_keys)


def export_onnx(net: HexTrackV2, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    net = net.eval().cpu()
    for m in net.modules():
        if isinstance(m, DWHexConv):
            m.fold_kernels()
    T, S = net.template_size, net.search_size
    t_in = torch.randn(1, 3, T, T)
    s_in = torch.randn(1, 3, S, S)
    with torch.no_grad():
        feat_s, s3_s = net.backbone(s_in)
        keys = net.encode_template(t_in)
        torch.onnx.export(
            _BackboneExport(net).eval(),
            s_in,
            str(out_dir / "native-v2-backbone.onnx"),
            input_names=["image"],
            output_names=["feat", "mask_detail"],
            dynamic_axes={"image": {2: "h", 3: "w"}, "feat": {2: "fh", 3: "fw"}, "mask_detail": {2: "mh", 3: "mw"}},
            dynamo=False,
            opset_version=17,
        )
        torch.onnx.export(
            _HeadExport(net).eval(),
            (feat_s, s3_s, keys, keys),
            str(out_dir / "native-v2-head.onnx"),
            input_names=["feat", "mask_detail", "anchor_keys", "recent_keys"],
            output_names=["cls_logit", "ltrb", "present_logit", "mask_logit"],
            dynamo=False,
            opset_version=17,
        )
    return out_dir / "native-v2-backbone.onnx", out_dir / "native-v2-head.onnx"
