# -*- coding: utf-8 -*-
"""hex_cnn · 自研蜂窝 CNN + 并行条件路由神经网络（HEX-CNN-REV1 · 传感器层原生架构）
====================================================================================
荣 2026-09-06 裁定（四条，grill 访谈）：
  1. CNN×条件路由一体——CNN 是条件路由的特征前端，路由是 CNN 的语义判定层；
  2. 自监督+白箱固化——核参数可学习，结构/损失/梯度全程白箱可审计，
     学完固化即白箱（世界模型理论_白箱固化_v1 命题：LLM/训练引导→固化后零训练）；
  3. 统一蜂窝晶格+共享底座——各模态（图像/语音/视频/文字）前端编码为统一
     蜂窝晶格表示，共享 HexConv 底座与并行条件路由——同一架构多模态；
  4. 视觉先行——第一里程碑用图像域验证（img0/示范图，对接子部件/条件卡管线）。

设计根基：
  - 蜂窝形感知（白箱身体补充计划 §六）：6邻等距各向同性/最优镶嵌/更圆感受野/
    生物视网膜六角/匹配各向同性 3D 世界模型——HexConv 6邻 stencil（非 3x3 8邻）。
  - cnn_inpaint 先例：卷积核手写可解释（零训练黑箱）——本模块延续：核可学习但
    每步白箱（权重直读/响应图/损失曲线/梯度数值可验证）。
  - condition_route：条件卡+四态判定（ACCEPT/REJECT/DEFER/BLINDSPOT）——本模块
    把谓词参数化为滤波器组，多卡并行评估特征响应，四态语义不变。

纯 numpy + PIL（视觉域依赖惯例，D-005 零 LLM）。
"""
from __future__ import annotations
import json
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

ALGO = "hex_cnn-0.1"

# 蜂窝六邻方向（axial 坐标 ±q/±r）：E, NE, NW, W, SW, SE（pointy-top 约定）
HEX_DIRS = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]


# ==================== 蜂窝晶格（axial 坐标 ↔ 像素） ====================

class HexGrid:
    """蜂窝晶格：axial 坐标 (q, r) 存储为「错行矩形」数组（row=r, col=q+offset）。
    pointy-top：六边形尖朝上下；行间水平错位半格，垂直间距 3/4·size。

    两种坐标模式（issue #6：返回的 HexGrid 必须与 image_to_grid 的实际采样
    同一套公式，否则 center_px/pixel_to_cell 的往返与采样脱节）：

    · mode="axial"（默认，历史行为不变）：x = √3·s·(q + r/2)，y = 1.5·s·r，
      原点 (0,0)。
    · mode="odd_r_offset"（image_to_grid 同款）：奇偶错行
      x = √3·s·(q + 0.5·(r%2)) + ox，y = 1.5·s·r + oy，origin=(ox, oy)。
    """

    def __init__(self, width_cells: int, height_cells: int, cell_size: float = 1.0,
                 mode: str = "axial", origin: Tuple[float, float] = (0.0, 0.0)):
        self.W = width_cells      # 列数（q 方向）
        self.H = height_cells     # 行数（r 方向）
        self.size = float(cell_size)
        if mode not in ("axial", "odd_r_offset"):
            raise ValueError("未知坐标模式: %r（应为 'axial' 或 'odd_r_offset'）" % (mode,))
        self.mode = mode
        self.origin = (float(origin[0]), float(origin[1]))

    # ---- 像素坐标（cell 中心，图像坐标系 y 向下） ----
    def center_px(self, q: int, r: int) -> Tuple[float, float]:
        if self.mode == "odd_r_offset":
            ox, oy = self.origin
            x = self.size * math.sqrt(3) * (q + 0.5 * (r % 2)) + ox
            y = self.size * 1.5 * r + oy
            return (x, y)
        x = self.size * math.sqrt(3) * (q + r / 2.0)
        y = self.size * 1.5 * r
        return (x, y)

    def pixel_to_cell(self, x: float, y: float) -> Tuple[int, int]:
        """像素 → 最近 cell（axial 用立方坐标舍入；odd-r 比较相邻两行的中心距离）。"""
        ox, oy = self.origin
        x_ = x - ox
        y_ = y - oy
        if self.mode == "odd_r_offset":
            # y 最近行未必是离点最近的格心：相邻错行的水平偏移能抵消一部分
            # 竖直距离。只需比较 y 对应的下/上相邻行，并在每行取最近的 q。
            rf = (2.0 / 3.0 * y_) / self.size
            row_lo = math.floor(rf)
            row_hi = math.ceil(rf)
            candidates = []
            for r in sorted({row_lo, row_hi}):
                qf = (x_ / (self.size * math.sqrt(3))) - 0.5 * (r % 2)
                q = int(round(qf))
                cx, cy = self.center_px(q, r)
                dist2 = (cx - x) ** 2 + (cy - y) ** 2
                candidates.append((dist2, r, q))
            _, r, q = min(candidates)
            return (q, r)
        # 逆变换到轴向浮点
        qf = (math.sqrt(3) / 3 * x_ - y_ / 3.0) / self.size
        rf = (2.0 / 3.0 * y_) / self.size
        return self._axial_round(qf, rf)

    def _axial_round(self, qf: float, rf: float) -> Tuple[int, int]:
        sf = -qf - rf
        q, r, s = round(qf), round(rf), round(sf)
        dq, dr, ds = abs(q - qf), abs(r - rf), abs(s - sf)
        if dq > dr and dq > ds:
            q = -r - s
        elif dr > ds:
            r = -q - s
        return (q, r)

    def neighbors(self, q: int, r: int) -> List[Tuple[int, int]]:
        if self.mode == "odd_r_offset":
            # offset 列 = axial q + floor(r/2)；沿 axial 六方向后转回列号。
            row_offset = r // 2
            return [(q + dq + (r + dr) // 2 - row_offset, r + dr)
                    for dq, dr in HEX_DIRS]
        return [(q + dq, r + dr) for dq, dr in HEX_DIRS]

    def in_bounds(self, q: int, r: int) -> bool:
        """错行矩形存储：r 全宽有效，q 按列数（边界 cell 邻接由 replicate padding 处理）。"""
        return 0 <= r < self.H and 0 <= q < self.W


def image_to_grid(img_arr: np.ndarray, cells_across: int = 48) -> Tuple[np.ndarray, HexGrid]:
    """图像 (H,W,3) uint8 → 蜂窝晶格特征 (rows, cols, 3) float32（每 cell 区域均值）。
    错行布局：第 r 行中心 x = √3·s·(q + 0.5·(r%2) + 0.5)，y = 1.5·s·r + s。
    s 为外接圆半径；横向节距 √3·s = W/(cells_across+0.5)——cells_across 列（含奇行半格
    错位）恰铺满画幅宽 W，每个 cell 的采样窗都落在画内。"""
    H, W = img_arr.shape[:2]
    s3 = W / (cells_across + 0.5)       # 横向节距 √3·s（此前误作 s 用：晶格横向越出画幅 √3 倍）
    cell = s3 / math.sqrt(3)
    rows = max(1, int(round(H / (cell * 1.5)) - 1)) or 1
    # issue #6：返回的 HexGrid 与本函数的采样必须是同一套公式（odd_r_offset +
    # 原点 (s3/2, cell)），采样中心直接取 grid.center_px（单一真源——两处独立
    # 写公式正是本次脱节缺陷的根；表达式漂移由守卫 test_issue6_grid_roundtrip_guard 钉）。
    grid = HexGrid(cells_across, rows, cell, mode="odd_r_offset",
                   origin=(s3 * 0.5, cell))
    out = np.zeros((rows, cells_across, img_arr.shape[2]), dtype=np.float32)
    # 方形采样窗半径为内切圆半径 √3·s/2。将同尺寸窗合并求均值，浮点
    # 图像保留原来的像素顺序与累加类型，避免前缀和相减损失精度。
    rad = max(1, int(s3 * 0.5))
    channels = img_arr.shape[2]
    window_bytes = (2 * rad + 1) ** 2 * channels * img_arr.itemsize
    # sliding_window_view 只建视图，花式索引才复制像素。按批限制复制量，
    # 极大窗口、小晶格和非常规数组继续使用逐窗实现。
    batch = min(16384, (1024 * 1024) // max(1, window_bytes))
    # 取已解析的 Python int，避免 NumPy 窄整型列数参与乘法时溢出。
    cols = out.shape[1]
    count = rows * cols
    if (type(img_arr) is np.ndarray and img_arr.ndim == 3 and channels > 0
            and img_arr.dtype.kind in "uif" and img_arr.flags.c_contiguous
            and count >= 64 and batch >= 4):
        for start in range(0, count, batch):
            r, q = np.divmod(np.arange(start, min(start + batch, count)), cols)
            cx, cy = grid.center_px(q, r)
            x0 = np.maximum(0, (cx - rad).astype(np.intp))
            y0 = np.maximum(0, (cy - rad).astype(np.intp))
            widths = np.minimum(W, (cx + rad + 1).astype(np.intp)) - x0
            heights = np.minimum(H, (cy + rad + 1).astype(np.intp)) - y0
            # 贴边窗口按裁剪后的真实尺寸分组，不补零，不改变均值分母。
            for h in np.unique(heights):
                for w in np.unique(widths):
                    use = (heights == h) & (widths == w)
                    if h <= 0 or w <= 0 or not use.any():
                        continue
                    windows = np.lib.stride_tricks.sliding_window_view(
                        img_arr, (h, w), axis=(0, 1)).transpose(0, 1, 3, 4, 2)
                    patches = windows[y0[use], x0[use]]
                    # 大 uint8 窗先逐行相加，连续处理整行 RGB，再沿宽度归约。
                    # 255·h·w 不溢出时两次整数和均精确，最后仍用 float64 除法。
                    if (img_arr.dtype == np.uint8 and min(h, w) >= 5
                            and h * w <= (2**32 - 1) // 255):
                        totals = patches.sum(axis=1, dtype=np.uint32).sum(axis=1, dtype=np.uint32)
                        out[r[use], q[use]] = totals / (h * w)
                    else:
                        out[r[use], q[use]] = patches.reshape(-1, h * w, channels).mean(axis=1)
                    del patches  # 下一批花式索引分配前释放上一批像素
        return out, grid
    for r in range(rows):
        for q in range(cells_across):
            cx, cy = grid.center_px(q, r)
            x0, x1 = int(cx - rad), int(cx + rad + 1)
            y0, y1 = int(cy - rad), int(cy + rad + 1)
            x0c, y0c = max(0, x0), max(0, y0)
            x1c, y1c = min(W, x1), min(H, y1)
            if x1c > x0c and y1c > y0c:
                out[r, q] = img_arr[y0c:y1c, x0c:x1c].reshape(-1, img_arr.shape[2]).mean(axis=0)
    return out, grid


def grid_to_image(grid_feat: np.ndarray, grid: HexGrid, scale: int = 6) -> np.ndarray:
    """蜂窝晶格 → 图像（六边形填充可视化；错行公式与 image_to_grid 一致）。"""
    rows, cols = grid_feat.shape[:2]
    cell = grid.size
    s = cell * scale
    Wpx = int(s * math.sqrt(3) * (cols + 1)) + 8
    Hpx = int(1.5 * s * (rows - 1) + 2 * s) + 8
    canvas = np.zeros((Hpx, Wpx, 3), dtype=np.uint8)
    for r in range(rows):
        xoff = s * math.sqrt(3) * (0.5 * (r % 2) + 0.5)
        for q in range(cols):
            cx = s * math.sqrt(3) * q + xoff + 4
            cy = 1.5 * s * r + s + 4
            color = np.clip(grid_feat[r, q], 0, 255).astype(np.uint8)
            _fill_hex(canvas, cx, cy, s * 0.94, color)
    return canvas


def _fill_hex(canvas: np.ndarray, cx: float, cy: float, size: float, color: np.ndarray):
    """pointy-top 六边形填充：|dy|≤size/2 满宽(√3/2·size)，下半段线性收尖(√3·(size-|dy|))。"""
    H, W = canvas.shape[:2]
    half_full = size * math.sqrt(3) / 2
    for dy in range(int(-size), int(size) + 1):
        y = int(cy) + dy
        if not (0 <= y < H):
            continue
        ady = abs(dy)
        half = half_full if ady <= size / 2 else max(0.0, (size - ady) * math.sqrt(3))
        x0, x1 = int(cx - half), int(cx + half) + 1
        if x1 > x0:
            canvas[y, max(0, x0):min(W, x1)] = color


# ==================== HexConv · 6 邻 stencil 卷积 ====================

def hex_conv(feature: np.ndarray, kernel7: np.ndarray,
             channels: Optional[List[int]] = None) -> np.ndarray:
    """蜂窝卷积：每 cell = w0·自身 + Σ w_i·六邻（6 邻 stencil，7 参数）。
    feature: (rows, cols, C)；kernel7: (7,) 或 (C,7)——逐通道核。
    边界：出界邻取自身值（edge-replicate 的蜂窝版，保结构）。"""
    rows, cols, C = feature.shape
    k = np.asarray(kernel7, dtype=np.float32)
    if k.shape not in ((7,), (C, 7)):
        raise ValueError("kernel7 must have shape (7,) or (C, 7)")
    if k.ndim == 1:
        k = k[None, :]                  # (1,7) 沿通道广播共享核
    out = np.zeros_like(feature, dtype=np.float32)
    padded = _hex_pad_replicate(feature)
    # padded: (rows+2, cols+2, C)——错行阵列的六邻偏移
    # 行内水平邻居: (r, q±1)；斜向: (r, q∓1+2*(r%2)-1 + ...)——统一用错行表：
    # 错行存储下偶数行六邻: (q-1,r)(q+1,r)(q-1,r-1)(q,r-1)(q-1,r+1)(q,r+1)
    #                奇数行六邻: (q-1,r)(q+1,r)(q,r-1)(q+1,r-1)(q,r+1)(q+1,r+1)
    even_off = [(-1, 0), (1, 0), (-1, -1), (0, -1), (-1, 1), (0, 1)]
    odd_off = [(-1, 0), (1, 0), (0, -1), (1, -1), (0, 1), (1, 1)]
    acc = k[:, 0][None, None, :] * padded[1:-1, 1:-1, :]
    rowmask = np.zeros((rows, 1, 1), dtype=np.float32)
    rowmask[1::2] = 1.0
    for i in range(6):
        dq, dr = even_off[i]
        e = padded[1 + dr: 1 + dr + rows, 1 + dq: 1 + dq + cols, :]
        acc = acc + k[:, i + 1][None, None, :] * e
        dq2, dr2 = odd_off[i]
        o = padded[1 + dr2: 1 + dr2 + rows, 1 + dq2: 1 + dq2 + cols, :]
        # 奇数行用 odd 偏移，偶数行用 even 偏移——按行 mask 混合
        acc = acc + rowmask * k[:, i + 1][None, None, :] * (o - e)
    out[:] = acc
    return out


def _hex_pad_replicate(feature: np.ndarray) -> np.ndarray:
    rows, cols, C = feature.shape
    top = feature[0:1]      # (1, cols, C)
    bot = feature[-1:]
    left = feature[:, 0:1]  # (rows, 1, C)
    right = feature[:, -1:]
    tl = feature[0:1, 0:1]
    tr = feature[0:1, -1:]
    bl = feature[-1:, 0:1]
    br = feature[-1:, -1:]
    mid = np.concatenate([left, feature, right], axis=1)
    topm = np.concatenate([tl, top, tr], axis=1)
    botm = np.concatenate([bl, bot, br], axis=1)
    return np.concatenate([topm, mid, botm], axis=0)


# ---- 手写可解释核（7 参数：[自身, E, NE, NW, W, SW, SE] 按奇偶行混合语义） ----

def kernel_smooth() -> np.ndarray:
    """各向同性平滑：7 点均匀（方阵 3x3 做不到的等距——蜂窝独有优势）。"""
    return np.array([1.0, 1, 1, 1, 1, 1, 1], dtype=np.float32) / 7.0


def kernel_edge(vertical: bool = True) -> np.ndarray:
    """方向边缘：水平向差分（vertical=True 检测纵向边缘）或纵向向差分。"""
    if vertical:
        # 左右差：W 侧 - E 侧（近似）
        return np.array([0.0, -1, 0, 0, 1, 0, 0], dtype=np.float32)
    return np.array([0.0, 0, -1, -1, 0, 1, 1], dtype=np.float32) / 2.0


def kernel_laplacian() -> np.ndarray:
    """各向同性二阶（蜂窝离散 Laplacian：邻和×(1/6) − 自身）——蜂窝标准差分。"""
    return np.array([-1.0, 1 / 6, 1 / 6, 1 / 6, 1 / 6, 1 / 6, 1 / 6], dtype=np.float32)


def kernel_center_surround() -> np.ndarray:
    """中心- surround（视网膜感受野拮抗——生物视觉六角先例）。"""
    return np.array([1.0, -1 / 6, -1 / 6, -1 / 6, -1 / 6, -1 / 6, -1 / 6], dtype=np.float32)


def extended_prior_family(n: int) -> List[np.ndarray]:
    """扩容的单元先验族。构成:六方向 edge(六边形天然各向同性完备)
    +smooth+粗平滑+laplacian+center-surround;超出时按序加微噪变体。

    #940：微噪变体的**互异性是断言并保证的**，不是声明——旧实现对常幅基核
    （如均匀 smooth）加均匀微噪再 L1 归一，扰动被归一化**恒坍缩**回原核：
    实测 idx 16/26/36 与 idx 6 逐位相同（「互异」声明不实；#339 修 grow_kernel
    回绕时探针已见 fam dup: 16/6, 26/6, 36/6）。修法：变体扰动**逐档加强**
    （×10 递进）并在落位前 `array_equal` 复核，仍重合才落位——互异由构造保证。

    F23-02（#942 清单）如实标注：①「互异」指**逐位不同**——基族前 6 个 edge
    核是**三对反向对**（fam[3]=-fam[0]、fam[4]=-fam[1]、fam[5]=-fam[2]），
    旧 docstring「无对称重复」对基族本身不成立；微噪变体段（#940）的互异
    才是断言保证的。②HexNet 的默认初始化集自 #339 起为 family[0..3]
    （四方向 edge，非 DEFAULT_KERNELS 的具名核）——由
    tests/test_issue942_f23_02_default_family_guard.py 钉住。
    """
    fam: List[np.ndarray] = []
    for d in range(6):                                   # 六方向 edge
        k = np.zeros(7, dtype=np.float32)
        k[0] = 0.0
        k[1 + d] = -1.0
        k[1 + (d + 3) % 6] = 1.0
        fam.append(k)
    fam.append(kernel_smooth())                          # 各向同性平滑
    coarse = np.array([1.0] + [1.5] * 6, dtype=np.float32)
    fam.append(coarse / coarse.sum())                    # 粗平滑
    fam.append(kernel_laplacian())
    fam.append(kernel_center_surround())
    i = 0
    while len(fam) < n:                                  # 微噪变体(互异)
        base = fam[i % 10].copy()
        # #940：扰动逐档加强（1e-3 → 1e-2 → 1e-1 …）；均匀底核的均匀扰动会被
        # L1 归一坍缩 ⇒ 只扰动**非均匀分量**（对均匀核改为单点脉冲式偏移）。
        amp = 1e-3 * (10 ** (i // 10))
        cand = base.copy()
        cand[1 + (i % 6)] += amp
        cand = cand / (np.abs(cand).sum() + 1e-9)
        i += 1
        if any(np.array_equal(cand, ex) for ex in fam):
            continue                                     # 仍重合 ⇒ 换下一档
        fam.append(cand)
    # #940 fail-closed（#958 的**唯一增量**，不碰上面任何算法）：
    #   main 的做法是「重合就换下一档」，但没有**最终**校验 ——
    #   若 amp 用尽（极端 n）仍重合，会静默返回重复族，
    #   「声明互异」与「实际互异」再次脱钩（这正是 #940 的缺陷本体）。
    #   这里在返回前复核一遍：真出现同形核就 raise，不静默。
    out = fam[:n]
    for a in range(len(out)):
        for b in range(a + 1, len(out)):
            if np.array_equal(out[a], out[b]):
                raise ValueError(
                    f"extended_prior_family({n})：idx {a} 与 idx {b} 逐位相同，"
                    f"核族互异性被破坏（不应发生，请检查变体构造）")
    return out


DEFAULT_KERNELS: Dict[str, np.ndarray] = {
    "smooth": kernel_smooth(), "edge_v": kernel_edge(True),
    "edge_h": kernel_edge(False), "laplacian": kernel_laplacian(),
    "center_surround": kernel_center_surround(),
}


# ==================== 自监督微调 + 白箱固化 ====================

def _draw_hole(rng, shape, ratio):
    """#452：抽掩码；ratio>0 且 shape 非空时保证至少一个 cell 被遮。

    空掩码会让重建损失对空数组求均值（NaN），再以 NaN 梯度写进核参数。
    只在命中空掩码时多消耗一个整数随机数；非空路径的抽样序列与改前逐位一致。
    """
    hole = rng.random(shape) < ratio
    if ratio > 0 and hole.size and not hole.any():
        hole.flat[rng.integers(hole.size)] = True
    return hole


def selfsup_finetune(img_arr: np.ndarray, kernel_name: str = "center_surround",
                     cells_across: int = 48, epochs: int = 30, lr: float = 0.05,
                     mask_ratio: float = 0.25, seed: int = 7) -> Dict:
    """自监督：掩码重建——随机遮蔽部分 cell，用当前核从邻域预测被遮 cell，
    以重建误差的数值梯度微调 7 参数（有限差分——梯度本身可审计）。
    返回 {kernel, loss_curve, init_loss, final_loss}。

    `init_loss` / `final_loss` 是**同一个固定评估掩码**下的训练前／训练后读数
    （评估掩码在训练前抽一次、全程不变 ⇒ 两个读数同口径、可比）。训练用的
    每-epoch 掩码照旧逐轮重抽，`loss_curve` 仍是**各 epoch 训练掩码下**的曲线
    （监控用途，口径不变）。

    #593：此前 `final_loss` 取 `loss_curve[-1]`——那是末 epoch 训练掩码下的读数，
    与训练前抽的 `init_loss` 掩码是两次**独立抽样**，两者不可相互比较。修法把
    训练前那一次抽样提为评估掩码、训练后在同一掩码下重算，故训练路径逐位不变。

    `epochs <= 0` 表示「不训练」：`loss_curve` 为空，`final_loss` 回落为
    `init_loss`（没有训练就不存在「训练后」的读数），核保持为输入核。
    """
    if img_arr.ndim != 2 and (img_arr.ndim != 3 or img_arr.shape[-1] < 3):
        raise ValueError("selfsup_finetune：img_arr 须为二维灰度图或至少三通道的彩色图")
    # F23-10（#942 清单）：NaN/Inf 入参 fail-closed——块级 NaN 会让有限差分
    # 梯度全 NaN、核整体 NaN 化后**静默返回**（无任何告警），训练面产出不可用
    # 核。与 #788 stcnn NaN 输入闸同款口径：与其静默出伪读数不如拒收。
    if not np.isfinite(img_arr).all():
        raise ValueError(
            "selfsup_finetune：img_arr 含 NaN/Inf（有限差分梯度会整体 NaN 化，"
            "静默返回不可用核）——请先清洗输入（F23-10 fail-closed）")
    # #2522：同函数只查了 img_arr，`lr` 是同一训练入口的另一个数值参数——
    # `lr=nan/inf` 让 `w -= lr*grad` 首步就把核整体 NaN 化，随后 L1 归一化
    # 仍是 NaN，函数**正常返回**（kernel 全 NaN、final_loss 为 nan）。
    # `lr=0` 是合法值（test_issue351 ④ 钉住），只拒 NaN/inf/负数。
    if not (isinstance(lr, (int, float)) and not isinstance(lr, bool)
            and math.isfinite(float(lr)) and float(lr) >= 0.0):
        raise ValueError("selfsup_finetune：lr 须为有限非负数，实得 %r"
                         "（NaN/inf 会把核整体 NaN 化后静默返回）" % (lr,))
    gray = (0.299 * img_arr[..., 0] + 0.587 * img_arr[..., 1]
            + 0.114 * img_arr[..., 2]).astype(np.float32) if img_arr.ndim == 3 else img_arr.astype(np.float32)
    feat, grid = image_to_grid(gray[..., None].repeat(3, axis=2), cells_across)
    # #351：亮度归一到 0..1（与 `hex_train.images_to_lattices` / 其余训练面同口径）。
    # 旧实现保留 0..255 量纲 ⇒ 重建残差 ~1e4、数值梯度 ~1e4..1e6，而核元素 |w|~O(1)；
    # `w -= lr*grad` 后 `lr*grad ≫ |w|`，紧接着的 L1 归一化把旧核整段抹掉 ⇒ 每步核
    # 只由上一步的 `-grad/‖grad‖₁` 决定、与 lr 无关（lr 跨 5000 倍核几乎不动）。
    # 归一化后梯度 ~O(1)，lr 恢复为真实的步长量纲。
    # F23-09（#942 清单）如实标注（审计面，行为不变）：此处**无条件 /255**，即
    # 输入域契约=uint8 图像（0..255）。0..1 浮点图会被**二次归一**（信号缩至
    # 1/255，训练近乎空转——#351 的镜像失效面）。仓内调用方全 uint8（无实害）；
    # 0..1 域是否自适应属行为面裁定，不在本标注内。
    lum = feat[..., :1] / 255.0                          # 亮度通道 (rows,cols,1)，0..1
    rng = np.random.default_rng(seed)
    # #593：评估掩码——训练前抽一次、全程固定，`init_loss` / `final_loss` 都在它下面
    # 取值 ⇒ 同口径可比。此处正是 #593 之前 `init_loss` 抽的那一次 ⇒ `rng` 的抽样
    # 序列（进而各 epoch 训练掩码、核、`loss_curve`）与改前**逐位不变**；此后各
    # epoch 的掩码仍由 `rng` 逐轮重抽（本行不再额外消耗 `rng`）。
    eval_hole = _draw_hole(rng, lum.shape[:2], mask_ratio)
    rows, cols = lum.shape[:2]
    w = DEFAULT_KERNELS[kernel_name].copy()
    loss_curve = []

    def recon_loss(wv: np.ndarray, hole: np.ndarray) -> float:
        """给定掩码下的重建误差。

        掩码由调用方显式传入：同一步内的 base / w+eps / w-eps / 曲线记录必须
        共用**同一**掩码（common random numbers），否则中心差分算的是
        「两次换掩码带来的损失波动」，而不是核参数的真实曲率。
        """
        masked = lum.copy()
        masked[hole] = 0.0
        # #452：空掩码时 `.mean()` 对空数组产生 NaN，再以 NaN 梯度写核；无任务按 0 计。
        if not hole.any():
            return 0.0
        pred = hex_conv(masked, wv)[..., :1]
        return float(((pred[hole] - lum[hole]) ** 2).mean())

    init_loss = recon_loss(w, eval_hole)                 # #593：评估掩码（非训练掩码）
    for _ in range(epochs):
        hole = rng.random(lum.shape[:2]) < mask_ratio      # 每步抽一次；步内共用
        grads = np.zeros(7, dtype=np.float32)
        eps = 1e-3
        for i in range(7):                                # 有限差分数值梯度（白箱可验证）
            wp = w.copy(); wp[i] += eps
            wm = w.copy(); wm[i] -= eps
            grads[i] = (recon_loss(wp, hole) - recon_loss(wm, hole)) / (2 * eps)
        w -= lr * grads
        w /= (abs(w).sum() + 1e-8)                        # 归一化（核能量守恒——白箱约束）
        loss_curve.append(recon_loss(w, hole))
    # #593：训练后读数在**同一评估掩码**下重算（不再取 `loss_curve[-1]`——那是训练
    # 掩码下的读数，与 `init_loss` 不可比）。零轮训练 ⇒ 无「训练后」读数，回落 init
    # （沿用 #591 的「空曲线即无训练后读数」表述）。
    final_loss = recon_loss(w, eval_hole) if loss_curve else init_loss
    return {"kernel": w, "kernel_name": kernel_name, "init_loss": round(init_loss, 5),
            "final_loss": round(final_loss, 5),
            "loss_curve": loss_curve, "algo": ALGO, "epochs": epochs, "lr": lr}


def _consolidated_kernel(name: str, values) -> np.ndarray:
    """固化格式只保存一维共享核；保留六位小数写入前的原始精度。"""
    message = f"kernel {name!r} must contain seven finite float32 weights"
    try:
        k = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    with np.errstate(over="ignore", invalid="ignore"):
        valid = (k.shape == (7,) and np.isfinite(k).all()
                 and np.isfinite(k.astype(np.float32)).all())
    if not valid:
        raise ValueError(message)
    return k


def _json_safe(v):
    """把 numpy 标量/数组（含嵌套容器）透明转换为 JSON 可序列化类型（#393 残余）。

    np.generic → `.item()`（int64 → int、float32 → float）；ndarray → tolist()；
    dict/list/tuple 递归。其余类型原样返回——json.dump 对它们的既有语义不变。
    旧实现把 meta 值原样放进 payload ⇒ `{"epochs": np.int64(8)}` 这类常见形态
    在 json.dump 处抛 TypeError：临时档虽有清理、旧档无损（#393 主修复的原子
    性），但 fail-fast 把「可透明转换」的输入也拒了——本助手把该类输入收下。
    """
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {k: _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    return v


def save_consolidated(kernels: Dict[str, np.ndarray], meta: Dict, path: str) -> str:
    """白箱固化：学完的核参数 + 训练元数据落盘（JSON——可直读可审计）。

    原子落盘：先写同目录临时档再 os.replace 顶替目标档——写入中途失败（含
    元数据不可序列化）时目标档保持原样，不会被先截断成空档/半截坏档。
    每次保存独占一个定长短名临时档，仅清理自己成功创建的文件；同进程并发保存互不
    消费临时档。最终内容取最后一次成功 replace，不承诺调用顺序或合并。

    #498（#393 修复的副作用）：`os.replace` 把目标换成**新 inode** ⇒ ①新档权限
    取 `0o666 & ~umask`，不继承旧档刻意收紧的权限位（`0600` 固化档被静默放宽成
    `0644`）；②目标是符号链接时替换的是**链接本身**（链接被换成普通档，真实
    固化位置不再更新）。旧实现 `open(path, "w")` 截断写同一 inode，两者都保留。
    修法：目标先 `realpath` 穿透链接（临时档建在真实目标同目录 ⇒ 同卷原子性
    不丢），`os.replace` 前把旧档权限位拷到临时档（目标不存在则跳过，用 umask
    默认）。用 `& 0o7777` 字面量而不在顶层 `import stat`（避免打掉 #156 组件
    发现的「未知裸名」判据 D2/D4a）。边界：只搬权限位，不搬属主/属组。
    """
    import uuid

    # #349：`kernels` / `consolidated` 是本档的结构字段，meta 里的同名键不得覆盖
    # （旧实现 `**meta` 后置展开 ⇒ meta 带 `kernels` 时落盘 kernels={}、学习核全丢）。
    # #895 正交合成：落盘前逐核过 `_consolidated_kernel` 契约（一维 7 有限参数，
    # 违者当场 ValueError——与 load 侧 fail-closed 对称）。
    payload = {"algo": ALGO, "consolidated": True,
               "kernels": {k: [round(float(x), 6) for x in _consolidated_kernel(k, v)]
                           for k, v in kernels.items()}}
    for mk, mv in meta.items():
        if mk in ("kernels", "consolidated", "algo"):
            # #895：algo 亦属结构字段（固化档的算法标识），meta 同名键不覆盖
            payload.setdefault("_meta_%s" % mk, mv)
        elif mk.startswith("_meta_"):
            # F23-06（#942 清单）：`_meta_*` 是审计改道命名空间（meta 带结构字段
            # 同名键时的回显位）。meta 自带 `_meta_*` 键若走普通写入，会把该回显
            # 覆盖成调用方/攻击者值——读档审计者看到的「meta 曾带 kernels」证据
            # 即被污染。改道二级命名空间：原值保留（审计不删数据）、真回显不被
            # 覆盖；load 侧不消费 `_meta_*`（纯审计面），行为无其它变化。
            payload["_" + mk] = _json_safe(mv)
        else:
            # #393 残余：meta 值过 _json_safe（numpy 标量/数组透明转换）
            payload[mk] = _json_safe(mv)
    target = os.path.realpath(path)
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    tmp = os.path.join(os.path.dirname(target), f".lingshu-save.tmp-{os.getpid()}-{uuid.uuid4().hex}")
    owns_tmp = False
    try:
        with open(tmp, "x", encoding="utf-8") as f:
            owns_tmp = True
            json.dump(payload, f, ensure_ascii=False, indent=1)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.chmod(tmp, os.stat(target).st_mode & 0o7777)
        except FileNotFoundError:
            pass
        os.replace(tmp, target)
    except BaseException:
        if not owns_tmp:
            raise
        try:
            # #498 反向腿：临时档可能刚被 chmod 成旧档的**只读位**——Windows 上只读
            # 档删不掉（`os.unlink` ⇒ PermissionError）⇒ 失败路径留下 `.tmp-` 残件。
            # 清理前先尽力恢复可写（POSIX 上 unlink 只看目录权限，此步无害）。
            if os.path.exists(tmp):
                try:
                    os.chmod(tmp, 0o600)
                except OSError:
                    pass
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def load_consolidated(path: str) -> Dict[str, np.ndarray]:
    """加载固化核（确定性模块——零训练依赖运行）。

    #349：加载即校验「固化档契约」，坏档当场 ValueError（fail-closed）——
    旧实现来者不拒：8 参数核被下游 hex_conv 静默截断成前 7 个、6 参数核在卷积
    深处 IndexError、`consolidated` 非 True 的非固化档也照收。校验三件：
      ① payload 是对象且 `consolidated is True`（非固化档不冒充）；
      ② `kernels` 是非空对象；
      ③ 每个核是一维 7 参数（与 `DEFAULT_KERNELS` / `hex_conv` 契约一致）。
    """
    with open(path, encoding="utf-8") as f:
        try:
            payload = json.load(f)
        except RecursionError as exc:
            raise ValueError(f"固化核档 {path} 的 JSON 嵌套过深") from exc
    # #349（main 侧口径，保留）＋ #895 正交合成：结构标记/kernels 形状/逐核 7 参数
    # 三闸保留（消息含路径与实际 shape，便于定位坏档）；坏核改经 `_consolidated_kernel`
    # 做有限性核对（两侧判据并集：形状 + 有限性，fail-closed 对称于 save 侧）。
    if not isinstance(payload, dict) or payload.get("consolidated") is not True:
        raise ValueError("固化核档 %s 缺少 consolidated=true 标记，不是固化档" % path)
    kernels = payload.get("kernels")
    if not isinstance(kernels, dict) or not kernels:
        # #895：消息带 'consolidated'——坏 envelope（含 kernels 为列表/缺失）都属
        # 「固化标记/结构不成立」同一族，消费方按同一关键字过滤。
        raise ValueError("固化核档 %s 的 kernels 缺失或为空（consolidated 结构不成立）" % path)
    out: Dict[str, np.ndarray] = {}
    for k, v in kernels.items():
        arr = _consolidated_kernel(k, v).astype(np.float32)
        if arr.shape != (7,):
            raise ValueError(
                "固化核 %r 需为一维 7 参数（hex_conv 契约），实得 shape=%r（%s）"
                % (k, arr.shape, path))
        out[k] = arr
    return out


# ==================== 并行条件路由 NN 层 ====================

class ConditionFilterCard:
    """条件卡 → 滤波器组：谓词参数化为「核+通道+响应阈值」。
    响应 = |HexConv 特征| 在卡关注区域的强度 → 四态判定证据。"""

    def __init__(self, card_id: str, kernel: np.ndarray, threshold: float,
                 semantic: str, channel: int = 0, region: Optional[Tuple] = None):
        self.card_id = card_id
        self.kernel = np.asarray(kernel, dtype=np.float32)
        self.threshold = float(threshold)
        self.semantic = semantic
        self.channel = channel
        self.region = region        # (r0,c0,r1,c1) 关注域；None=全域

    def response(self, feature: np.ndarray) -> float:
        r = hex_conv(feature, self.kernel)[..., self.channel]
        if self.region:
            r0, c0, r1, c1 = self.region
            r = r[r0:r1, c0:c1]
        return float(abs(r).mean())

    def verdict(self, feature: np.ndarray) -> Dict:
        """四态判定（语义与 condition_route 一致，证据=响应强度/阈值）。"""
        resp = self.response(feature)
        ratio = resp / max(1e-6, self.threshold)
        if resp >= self.threshold:
            v, reason = "ACCEPT", f"响应 {resp:.4f} ≥ 阈值 {self.threshold:.4f}"
        elif resp >= 0.5 * self.threshold:
            v, reason = "DEFER", f"响应不足 {resp:.4f}/{self.threshold:.4f}（证据弱,待验）"
        elif resp <= 0.1 * self.threshold:
            v, reason = "REJECT", f"响应趋零 {resp:.4f}（条件冲突）"
        else:
            v, reason = "BLINDSPOT", f"响应 {resp:.4f} 落入不可判带"
        return {"card": self.card_id, "semantic": self.semantic, "verdict": v,
                "reason": reason, "response": round(resp, 5),
                "threshold": self.threshold, "ratio": round(ratio, 3)}


def parallel_route(feature: np.ndarray, cards: List[ConditionFilterCard]) -> List[Dict]:
    """并行条件路由：全部卡在同一特征图上评估（numpy 顺序循环但无状态依赖——
    语义上并行，每卡独立证据；批量核卷积可再加速，V0 先保清晰）。"""
    return [card.verdict(feature) for card in cards]
