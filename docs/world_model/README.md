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
| 多视图重建 | `reconstruct/three_view_init.py` / `sfm.py` / `sparse_ba.py` | 三视图初始化、多视图增量求解与稀疏平差 |
| 重建入口 | `reconstruct/world_engine.py` / `self_calib.py` | 已知内参或自动标定的重建、米制对齐、体素与时序融合 |
| 可见性与探索 | `reconstruct/visibility.py` / `world_planner.py` / `active_mapping.py` | 三态体素、离线路径规划与下一视角选择 |
| 合成 | `distort_render.py` / `scenes.py` | 带径向畸变的多视角渲染器 + GT |
| 评测 | `eval_recon.py` | P8 指标 + Sim(3) 对齐 |

## 仓内可复跑的验收

运行 `python -m pytest -q tests/recon`。三视图测试包含五组已知点对应和一组 40 散点面渲染场景。渲染场景从图像提取匹配、去畸变，再用共同内点验证重投影中位误差低于 2 px。场景参数和随机种子随测试登记。

多视图重建与探索使用仓内有真值的合成图像。传入已知相机基线时，重建引擎在同一米制坐标系下输出 WorldState、体素和网格。主动建图通过调用方提供的回调获取图像。规划在离线体素栅格上验收，真实场景和设备运行仍待验证。新增模块的用法和验收见 [v0.53 实做记录](世界模型_实做记录_v0.53.md)。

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
