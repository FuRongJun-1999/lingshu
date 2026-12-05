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

## 到可达位置采图

`run_active_exploration(..., start_world=xyz, move_fn=move)` 会按候选视角能看见的未知体素数排序，选择有正增益且能从当前位置走到的第一个视角。路径只经过确认空闲的体素，障碍膨胀半径默认为 1 个体素。首步建图包含已注册相机，后续使用相同边界和分辨率，便于比较同一片空间。起点和候选相机中心都要在可通行的栅格内。
路线起终点在体素交界上时，规划同时检查它接触的相邻体素。严格模式拒绝与禁行体素共面的端点，也拒绝棱和角的接触。

位置以初始第 0 台相机为原点，第 0、1 台的基线长度为 1。任一参考相机未注册时停止。每步都用新地图重新规划。可选回调 `move(waypoints)` 收到含准确起终点的路径，返回布尔真值后才向 `observe_fn(index)` 请求照片。省略移动回调时可用预录画面离线演练，历史记为 `planned`。移动未确认、没有正增益、没有可达视角均返回具体原因和已完成步骤。

已有地图的调用方可直接用 `engine.recommend_next_view(poses, K, image_size, start_world=xyz)` 取得路线。这里的位置沿用该引擎当前地图的坐标和尺度。省略起点沿用原来的纯信息增益排序。

历史分别记录移动回执、取得的帧号 `captured_view` 和入图状态 `view_registered`。新照片未注册时返回 `view_unregistered`。注册后还会记录相机中心 `registered_center` 与位置误差 `position_error`（初始基线为 1）。任一轴偏差超过该轴一个体素的边长时，返回 `view_position_mismatch` 并停止采集。通过核验后，下一步从重建位置规划。

在分隔地图测试中，墙后候选得分 84，同侧两处得分 12、16。两个移动回调分别确认后，采图依次选择 16 和 12 分的位置。该用例使用人造体素图和模拟移动回执。复跑命令为 `python -m pytest -q tests/recon/test_active_mapping.py tests/recon/test_world_planner.py`。

另一个用例在仓内渲染的多深度场景上运行整个流程。三帧建图后，相机横移 0.25 个场景长度单位并转动 6°，移动回调确认后才渲染第四帧。此次测得四帧全部注册，相机中心误差为 0.0069 个初始基线。地标从 573 个增加到 658 个。候选预估可见 51 个未知体素，固定范围内的未知占比前后均为 40.48%（按输出精度）。采图使用合成像素，移动使用模拟回调。

`python bench/bench_world_routes.py --checkout <签出目录> --repeats 5` 对相同输入计时并输出结果哈希。2026-12-04 在 Windows CPU 上以旧、新、新、旧的顺序测量，每次预热后采样五次。每版十次的中位数如下。基线为 `8f5a1be`，四项输出哈希均相同。

| 场景 | 主干 ms | 本版 ms | 加速比 |
|---|---:|---:|---:|
| 48³ 体素、10% 障碍、半径 2 的膨胀 | 22.250 | 0.816 | 27.26× |
| 单条直达路线 | 1.302 | 0.222 | 5.87× |
| 单条绕障路线 | 9.600 | 8.506 | 1.13× |
| 五个隔墙候选之后才有可达位置 | 41.419 | 8.500 | 4.87× |

计时覆盖表中各次规划或膨胀。SfM 重建、采图和设备移动耗时另计。

## 竞争响应与主动辨识

[Issue #110](https://github.com/FuRongJun-1999/lingshu/issues/110) 的实验接口位于 `lingshu.world.response_probe`。
`propose` 从观测位置拟合候选，`forecast` 给出每个候选在同一动作下的下一帧预测，
`choose_probe` 从调用方允许的动作和测量预算中选一组动作与观测实体，`update_evidence`
消费实际执行后的单实体测量。调用方负责动作执行与传感器读数。

需要保存会话状态时，可用 `CompetingResponseProbe`。依次调用 `observe_passive(history)`、
`select_probe()` 和 `record_measurement(position, read_tick=tick)`。一个计划只接受一个结果。
输入校验失败时可以在同一计划内补交有效结果。另一次测量需先重新规划，或用 `follow_up` 复核下一帧。
后续复核按配置的动作位移预测，回执保留本次动作、测量实体、时点与传感器模型。

| 证据状态 | 含义 |
| --- | --- |
| `observationally_compatible` | 被动轨迹与候选相容 |
| `response_supported` | 在给定候选、执行与测量模型内获得响应支持 |
| `unresolved` | 观测无法区分、预算不足、动作未执行，或测量证据未过门槛 |
| `contradicted` | 当前支持受到实测矛盾，回执可要求重开候选 |

相同响应保留未决，已有的确定先验不改变这一证据状态。如果只有零权重候选与测量相容，
回执标记 `prior_conflict` 并要求重开。全部候选越过矛盾门槛时标记 `out_of_model`。
`reopen` 接受扩展候选集。报告中的延迟响应反例说明，第一帧仍可能支持一个后来被推翻的候选。

复跑六组模拟设置、三档已知高斯观测噪声以及漏真反例，可执行：

```sh
python -I -S -B -X utf8 tests/test_issue110_competing_response_probe.py --mutate
```

六组模拟各使用 12 帧双实体被动观测，再加一次动作和一次位置读取。已知噪声校验只改变单次读数，
调用方须提供有效的候选族、可用动作和传感器模型。闭集支持的范围以回执标签为准。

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
