# 视觉世界模型优化方案与验收

## 逐帧核验 1、3、5 帧后的预测

在工作台选中一帧和一个目标，按“预测核验”。命令行的 `prediction` 显示同一帧发出的三个结果，`forecasts` 按发出帧区间汇总。示例会话需用当前版本的 `tools/world_video/prepare_assets.py` 重建。

```sh
python -m lingshu.world_video prediction lingshu/world_video/assets/example.sqlite 60 T00002
python -m lingshu.world_video forecasts lingshu/world_video/assets/example.sqlite --horizon 5
```

在每个观测时刻，将当前一步预测的图像位移投影到第 3、5 帧。按各自的应验帧核对最近八个连续观测样本。至少三次核验后，若误差中位数在半个短边内（下限 2 px）、相对原位的误差差值中位数不大于零，且最近两步位移在同一容差内，才逐级延长外推。超出推荐时长时沿用最后一个受支持的位置。新观测同时核对原始外推，避免缩短后一直缺少远期样本。距离单位为像素，时距按帧计，变帧率视频的帧间隔可以不同。

原有 `next_xy` 表示 1 帧结果。新记录附带 `recommended_horizon` 和 `forecasts` 中的 3、5 帧坐标、未缩短的 `projected_xy` 及样本数。旧记录缺少远期预测时计入 `not_recorded`。中间缺测后即使同编号重现也不补分。尚未提交的目标帧计为 `pending`，完整视频片尾以外计为 `beyond_end`。

### 对照人工标注

使用[原 VOT2018 输入和会话准备方法](testing/world-video-vot2018/README.md)。按每段名字拼接前缀 `lingshu-lead-v1/` 后的 SHA-256 升序，前 20 段为留出组，其余 40 段为开发组。另有 12 段不重名的历史素材。输入为冻结的单目标帧框，重放时先生成所有预测，再打开人工标注。真值评分保留应验帧跟丢的样本，会话内核验则要求观测连续。原有跟踪器和数据集已经历过开发使用，不能将这些结果外推到全新拍摄环境。

```sh
python bench/bench_video_horizons.py sessions annotations names.txt
```

每个名称对应 `sessions/名称.sqlite` 和 `annotations/名称/groundtruth.txt`，`names.txt` 每行一个名称。下表是同一批可评分样本的平均中心误差。“最差一成”各自取误差最大的 10% 求平均。[逐段读数](testing/world-video-vot2018/horizon-results.csv)

| 分组 | 时距 | 样本 | 自适应 | 直接外推 | 原位 | 自适应最差一成 | 直接外推最差一成 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 留出 20 段 | 3 | 6643 | 83.380 | 83.390 | 83.535 | 456.685 | 457.178 |
| 留出 20 段 | 5 | 6605 | 85.873 | 86.050 | 85.943 | 458.081 | 459.649 |
| 额外 12 段 | 3 | 5712 | 33.493 | 33.648 | 34.082 | 191.381 | 192.448 |
| 额外 12 段 | 5 | 5688 | 35.916 | 36.420 | 36.934 | 192.295 | 194.665 |

5 帧预测相对直接外推在留出组 16 段改善、4 段退步，额外组 10 段改善、2 段退步。留出组最差一成的原位误差为 456.344 px，仍低于自适应结果。原有单步轨迹关联继续使用 `next_xy`。

## 单步预测

本轮覆盖像素观测、轨迹关联、一步推演、观测核验和使用回执。验收依据是灵枢的[世界模型理论](theory/世界模型与语义时空图_完整理论整理与实现路线.md)。模型在第 n 帧依据当时的观测作出预测，第 n+1 帧才提供核验依据。

| 工作 | 改动 | 验收方法 |
| --- | --- | --- |
| 建立基线 | 在相同解释器、相同输入上计时完整视觉行动循环，保存逐帧回执哈希 | 每种场景预热一次并计时五次，分别报告可见、短时遮挡、长时丢失的中位数 |
| 加快感知 | 完整匹配 RGB 颜色，在各颜色的有效区域运行四连通分析，并还原全图坐标 | 对照原算法的检测顺序、边界和截断规则，校验逐帧编号、动作、距离及反馈 |
| 对齐录像预测 | 在只读 SQLite 快照中，按同一轨迹和相邻帧对齐预测、原地基线和新检测框中心 | 支持既有会话、指定轨迹和预测起始帧范围，分别统计已验证、缺测、待提交和片尾预测 |
| 连接身体回执 | 在 DSH 的单次目标回执中，按相同样本比较目标预测误差和使用上次位置的误差 | 从 DSH 实际发起巡逻与遮挡指令，复算误差，并验证缺测时的位置和距离反馈 |

计时涵盖渲染、像素检测、轨迹、七层推演、执行和新画面反馈。录像误差采用像素，身体回执采用标定平面上的场景单位。

逐帧人工标注、连续跟踪和分岔动作的实测见 [VOT2018 全集与动作对照](testing/world-video-vot2018/README.md)。

## 配对规则

`forecasts` 在同一个 SQLite 读事务中取得最近的已提交帧和完成标记，逐帧读取选定区间。每个已发出的预测归到发出时的模式。轨迹在紧邻的下一帧有观测时，分别计算预测位置、上次实测位置到新检测框中心的欧氏距离。两种误差共享分母。报告只需保留相邻两帧的轨迹和各模式的累计值。

`verified` 是可配对的数量。应验帧或该轨迹缺失时计入 `unobserved`；应验帧尚未提交时计入 `pending`；预测超出已结束的片尾时计入 `beyond_end`。身体回执另可用 `unqualified` 标记有位置读数但动作循环未接受核验的情形。`issued` 是这些类别的总数。没有配对样本时均值为 `null`。`skill_vs_hold = 1 − 模型误差总和 / 原地基线误差总和`，正值表示模型平均误差更小，基线总误差为零时该比例为 `null`。

## 实测

Windows，Python 3.13.14，60 帧静止目标完整行动循环。基线为 `4e36c1c`。表中为五次计时的中位数，三个场景优化前后的逐帧 JSON 哈希分别一致。

| 画面条件 | 基线毫秒 | 优化后毫秒 | 加速比 |
| --- | ---: | ---: | ---: |
| 连续可见 | 442.51 | 82.10 | 5.39× |
| 周期短遮挡 | 429.06 | 79.08 | 5.43× |
| 长时丢失原轨迹 | 425.79 | 69.90 | 6.09× |

随仓实拍示例共 108 帧、146 次预测。130 次成功配对，14 次下一帧缺测，2 次超出片尾。平均误差为 2.478 像素，原地基线为 2.442 像素，模型在这段录像上的误差高 1.45%。这里的观测是检测框中心，人工标注误差和实体摄像头延迟仍需分别测量。

从实拍 AVI 新建会话，在 60 帧暂停时有 4 次待核验，续跑至完成后与随仓会话的上述读数一致。另对 240 帧合成形状视频执行相同流程，239 次配对的平均误差为 2.158 像素，原地基线为 4.367 像素，末帧有 1 次预测落在片尾以外。

## 从干净签出复跑

在仓库根目录安装视频和测试依赖。首次运行准备脚本会下载并校验两个 OpenCV Zoo 模型，用随仓的 `real-demo.avi` 生成 `example.sqlite`。

```sh
python -m pip install -e ".[video,dev]"
python tools/world_video/prepare_assets.py
python bench/bench_visual_approach.py --frames 60 --repeats 5
python -m lingshu.world_video forecasts lingshu/world_video/assets/example.sqlite
python -m pytest -q tests/test_visual_forecast_review.py tests/test_world_video_approach.py tests/test_world_video_delivery.py
```

对照计时时，将同一脚本的 `--checkout` 指向 `4e36c1c` 的独立签出，保持解释器和帧数一致。按场景比较 `median_ms` 和 `receipt_sha256`。

要复算暂停和续跑读数，为下面的 `review-real.sqlite` 选一个新的会话路径。第一次 `forecasts` 应报告 4 次 `pending`。续跑后该值为 0，`overall` 与上面生成的示例会话一致。

```sh
python -m lingshu.world_video analyze lingshu/world_video/assets/real-demo.avi review-real.sqlite --limit 60
python -m lingshu.world_video forecasts review-real.sqlite
python -m lingshu.world_video resume review-real.sqlite --source lingshu/world_video/assets/real-demo.avi
python -m lingshu.world_video forecasts review-real.sqlite
```
