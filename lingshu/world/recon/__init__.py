"""lingshu.world.recon · 世界模型 2D/3D 重建内核（白箱）。

分层（依赖带，见 docs/world_model/世界模型_接口契约_v1.0.md）：
  · 纯标准库：契约、坐标口径、证据分级；
  · numpy：特征/极几何/三角化/位姿筛选/联合平差/合成渲染；
  · Pillow（可选）：读写图像。

边界：本包**不改** `lingshu/world/` 既有模块；它只被新代码调用。
"""

from __future__ import annotations

__version__ = "0.2.0"
