# 世界模型 · 2D/3D 重建内核（`lingshu/world/recon`）

> 入口：`lingshu/world/recon/`（新增，**不改** `lingshu/world/` 既有模块）
> 口径：合成域 E1 为主；真实域的结论与作废清单见 `世界模型_实做记录_v0.36.md`。

## 这里有什么

| 层 | 模块 | 作用 |
|---|---|---|
| 契约 | `contracts.py` / `worldstate.py` / `observation.py` | P1–P5 schema 与 WorldState 适配器 |
| 标定 | `calibrate.py` / `calibrate_distortion.py` / `camera_io.py` | Zhang 闭式 + Brown–Conrady |
| 特征 | `features.py` | Harris + **梯度方向直方图描述子** + 零描述子守卫 |
| 两视图 | `two_view.py` | F RANSAC + 打乱对照 + 退化判据 + 留出集 |
| 三视图 | `three_view.py` / `reconstruct/bundle.py` | 四重歧义联合消解 + 尺度扫描 |
| 位姿 | `reconstruct/pose_select.py` / `robust_pose.py` / `joint_ba.py` | 符号按正深度定、3×MAD 剔除、**三角化重投影**联合优化 |
| 合成 | `distort_render.py` / `scenes.py` | 带径向畸变的多视角渲染器 + GT |
| 评测 | `eval_recon.py` | P8 指标 + Sim(3) 对齐 |

## 仓内可复跑的验收

运行 `python -m pytest -q tests/recon`。三视图测试包含五组已知点对应和一组 40 散点面渲染场景。渲染场景从图像提取匹配、去畸变，再用共同内点验证重投影中位误差低于 2 px。场景参数和随机种子随测试登记。

## 历史读数

```
描述子：真实 6 对，一致对应 84.3 → 105.3（+24.9%），留出集命中 0.694 → 0.829
渲染器：与 PinholeCamera 一致 0.054 px；生成集过 dataset_audit（reconstructible）
闭环：40 散点面下单对旋转 0.41°/2.74° → 0.24°/0.42°，中位 0.47/0.75 px
```

## 诚实边界（先读）

- **真实图像 3D 未打通**：此前用的 `cnint` 图集是车内视角、近景静止、窗外换地方，
  `bench/dataset_audit.py` 判 `not_reconstructible`，相关读数已作废；
- 原报告的 202 个匹配三元组和完整实验脚本尚未随仓库提供。仓内三视图验收使用自己生成的场景；
- 合成数据 + 共用相机模型 ⇒ 只能 E1，不能称「真实域可用」。
