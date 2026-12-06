# v15 死锁恢复、解耦输出尺度、并行加速与不变量审计

2026 年 12 月 7 日。本版（`hex-region-15-c17d0d94-e4d15ad1-0ce9486e`）在 `e323a94`（v12）及未合入的 v13（连续输出框融合、三分支并行定位）与 v14（首帧复核次高峰找回）基础上，结合形式化不变量审查、CPU 热点剖析与受控 `DEV_32` 消融完成升级。沿用既有 6 张自训 ONNX 图，未更换或重新训练权重，完整保留 v1–v14 历史检查点逐帧位兼容。

[逐段计分、输入与输出 SHA-256、断点续跑、计时及不变量机读证据](verified-v15.json) · [v12 基线](verified-v12.md)

## 主要改动

1. **修复“先提交后核验”恢复死锁**：此前局部观测被外观记忆拒绝时，三分支仍执行 `_commit` 并将 `misses` 归零，导致 `unobserved` 持续累积数百帧而全图重搜永不激活（实测 `wingsuit` 702 帧、`liverRun` 694 帧、`carchase` 95 帧、`tightrope` 78 帧）。v15 区分真死锁（`misses == 0` 且 `unobserved >= 6`）与短暂局部遮挡（`unobserved >= 12`）激活全图重搜，同时阻止零面积候选框落入检查点。
2. **解耦输出尺度与平滑偏差门控**：局部搜索分支保留向首帧回拉的稳定性，避免模板漂移；v15 每 4 帧与 `_commit` 并行执行一次不可变首帧特征（`native-shape`）尺度探针，维护独立于搜索/学习状态的 `output_size` / `output_trust`（持久化进检查点并严格校验）。输出时以平滑对数偏差门控（`[0.14, 0.32]`）作用于验证框：小幅尺度抖动完全保留 3 分支共识，大幅缩放（如远景缩小、近景放大）全量生效。
3. **无精度漂移的 CPU 并行与热点优化**：
   - 将 `_propose_all_v15` 中的 GIL 密集相关性特征提取串行化并与无 GIL 的 3 路 ONNX 推理并行重叠，消除 8.5× Python GIL 争用；
   - 进程内按 `(model_bytes, threads)` 缓存 ONNX Runtime 会话，v15 启用 `intra_op_num_threads=2` 与 `allow_spinning=0`；
   - 使用与 `cv2.dnn.blobFromImage` 位精确一致的 `NORM_COLOR` 查表、缓存外观/视角颜色签名与纹理细节，并在长视频预处理中使用 `scene_features_fast`；
   - 保留 float64 FFT 与精确 128×128 外观裁剪（`DEV_32` 消融证实 float32 FFT 会在 `cat2` 等序列引入 45 帧精度漂移，已排除）。
4. **性质测试与安全精简**：新增 [test_world_video_properties.py](../../../tests/test_world_video_properties.py) 将既有历史 bug 修复与核心不变量固化为 24 项随机化/边界性质测试；在 [native_tracker.py](../../../lingshu/world_video/native_tracker.py) 统一 `_valid_int_box` 与 `_Observer._reanchor` 复用路径。

## 129 段权威复测（区分开发集与非调参集）

全部 129 段（123,176 帧，计分 123,047 帧）经由真实产品入口 `session.analyze(..., mode="native-verified")` 运行并核对 SQLite 完整性与输入/输出 SHA-256。所有候选筛选与参数调整仅在预先锁定的 **DEV_32**（32 段）上进行，其余 **97 段** 保持非调参验证。需要说明：全部 129 段均来自仓库既有公开基准回归集，本轮未下载新的外部留出视频，不能将结果解释为未知数据分布上的绝对保证。

| 划分 | 段数 | 可见帧命中 v14 → v15 | 帧加权命中率 | 序列等权宏平均 | 缺失误报 v14 → v15 | 找回次数 v14 → v15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 调参开发集 DEV_32 | 32 | 20,630 → 39,146 (+18,516) | 32.40% → 61.48% | 51.39% → 58.34% (+6.95pp) | 4,401 → 5,070 (+669) | 104 → 126 (+22) |
| 非调参集 97 段 | 97 | 15,277 → 18,876 (+3,599) | 35.02% → 43.27% | 49.31% → 50.74% (+1.42pp) | 2,852 → 3,894 (+1,042) | 38 → 43 (+5) |
| 全部 129 段 | 129 | 35,907 → 58,022 (+22,115) | 33.46% → 54.08% | 49.83% → 52.62% (+2.80pp) | 7,253 → 8,964 (+1,711) | 142 → 169 (+27) |

非调参 97 段分数据集拆解：VOT2018 48 段外接框 **7,019 → 7,164 (+145)**（多边形 **5,888 → 5,979 (+91)**，宏平均 +0.90pp）；VOT2019 10 段外接框 **383 → 383 (+0)**（多边形 **289 → 294 (+5)**）；VOT2021 3 段外接框 **35 → 79 (+44)**（掩码 **12 → 43**）；DAVIS 24 段 **1,182 → 1,163 (-19)**（误报不变 19）；长视频 12 段 **6,658 → 10,087 (+3,429)**（宏平均 28.10% → 34.82%，+6.72pp，找回 38 → 43）。

## 128 段同输入外部对照

连续跟踪，首帧给框、不重置，首帧不计分，IoU ≥ 0.5 记命中。DAVIS `lab-coat` 仅本地支持（v15 10/46），未混入 128 段三方共同集。外部模型结果沿用已验证的同输入、同标注指纹基线。

| 数据集 | 段数 | 自研 v13 | 自研 v14 | 自研 v15 | ViTTrack | NanoTrack V3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VOT2018 连续跟踪（外接框） | 60 | 51.32% | 51.32% | **53.35%** | 53.49% | 56.84% |
| VOT2018 连续跟踪（原多边形） | 60 | 45.43% | 45.43% | **46.87%** | 43.34% | 44.98% |
| VOT2019 短时子集（外接框） | 12 | 37.85% | 37.85% | **37.93%** | 51.78% | 54.67% |
| VOT2021 掩码子集（外接框） | 4 | 14.72% | 14.72% | **25.62%** | 32.89% | 38.43% |
| VOT2021 掩码子集（掩码命中/523） | 4 | 12 | 12 | **43** | 10 | 52 |
| DAVIS 2017 共同子集 | 29 | 71.32% | 71.32% | **71.59%** | 83.67% | 84.45% |
| VOT-LT2019 全部既有长视频（帧加权） | 23 | 27.61% | 28.01% | **54.32%** | 46.02% | 60.83% |
| 128 段合计（帧加权） | 128 | 33.16% | 33.47% | **54.09%** | 48.18% | 60.27% |
| 128 段合计（序列等权宏平均） | 128 | 50.01% | 50.05% | **52.86%** | 56.60% | 61.11% |

长视频 23 段同时列出帧加权、序列等权、缺失误报与找回次数：

| 模型 | 可见帧命中（/ 82,179） | 23 段等权宏平均 | 缺失帧误报（/ 15,728） ↓ | 找回次数 |
| --- | ---: | ---: | ---: | ---: |
| local-v13 | 22,693 (27.61%) | 36.38% | 7,254 | 141 |
| local-v14 | 23,021 (28.01%) | 36.60% | 7,232 | 142 |
| **local-v15** | **44,641 (54.32%)** | **46.84%** | **8,943** | **169** |
| vittrack | 37,815 (46.02%) | 33.74% | 10,256 | 121 |
| nanotrack-v3 | 49,987 (60.83%) | 49.56% | 10,188 | 178 |

### 诚实披露：显著改善与主要回退

- **非调参 97 段主要收益**：`freshlt:person14`（161 → 2,027，+1,866，0 新增误报）、`new:volkswagen`（937 → 2,402，+1,465，误报 +971）、`freshlt:group2`（96 → 794，+698，找回 +3）、`known:dog`（84 → 210，+126，误报 -8，找回 +5）、`short:nature`（+108）、`short:conduction1`（+57）、`short:handball2`（+55）、`held8:tightrope`（+53）、`2021:animal`（外接框 +44，掩码 12 → 41）。
- **非调参 97 段主要回退**：`unseen:rollerman`（1,113 → 639，-474）、`fresh:bicycle`（889 → 563，-326，找回 -4）、`short:soccer1`（125 → 75，-50）、`short:graduate`（416 → 372，-44）、`short:godfather`（305 → 278，-27）、`davis:bike-packing`（62 → 43，-19）。长视频总缺失误报由 7,232 升至 8,943（主要来自 `volkswagen` +971 与 `liverRun` +685，因死锁解除后长时保持活跃观测，但总误报仍比 ViTTrack 少 1,313 帧、比 NanoTrack V3 少 1,245 帧）。短时 VOT2019 与 DAVIS 上自研与 ViTTrack / NanoTrack V3 仍有约 12–16pp 差距。

## 8 核绑核平衡计时

Windows 11，AMD Ryzen 9 7945HX，Python 3.13.14，OpenCV 4.14.0（单线程），NumPy 2.5.5，ONNX Runtime 1.32.0，`OPENBLAS_NUM_THREADS=1`，`OMP_NUM_THREADS=1`，固定 8 个逻辑处理器（`NATIVE_BENCH_PROCESSORS=8`）。所有验证与测试任务全部退出后独占运行；每轮均核对逐帧记录与检查点 SHA-256 与全量复测一致。

### 短视频四模型对照（`bag` / `frisbee` / `shaking`，809 帧，1 轮预热 + 4 轮平衡顺序，中位数）

| 模型 | 端到端分析秒 | 纯解码秒 | 净跟踪与写库秒 | 进程 CPU 秒 |
| --- | ---: | ---: | ---: | ---: |
| local-v14 | 11.240 | 3.619 | 7.621 | 26.586 |
| **local-v15** | **9.563 (-14.9%)** | 3.548 | **6.015 (-21.1%)** | **23.172 (-12.8%)** |
| vittrack | 11.293 | 3.575 | 7.718 | 11.555 |
| nanotrack-v3 | 9.579 | 3.616 | 5.962 | 9.781 |

v15 端到端墙钟耗时已低于 ViTTrack（快 15.3%）并与 NanoTrack V3 持平；因采用多线程并行，进程 CPU 秒仍高于单线程外部模型。

### 长视频恢复开销对照（`dev:sitcom`，3,898 帧，`v14 / v15 / v15 / v14` 交替两轮，中位数）

| 模型 | 端到端分析秒 | 纯解码秒 | 进程 CPU 秒 |
| --- | ---: | ---: | ---: |
| local-v14 | 35.536 | 2.571 | 94.109 |
| local-v15 | 38.486 (+8.3%) | 2.591 | **89.320 (-5.1%)** |

`sitcom` 上 v15 总 CPU 消耗下降 5.1%，命中提升 +152 帧、多找回 1 次；因死锁解除期间在主线程单线程执行了更多全图重搜，墙钟耗时略增 2.95 秒。

## 暂停续跑、历史兼容与静态审计

- **10 组真实暂停续跑 100% 位一致**：覆盖 **v11**（`wingsuit@694`）、**v12**（`lab-coat@18`）、**v13**（`carchase@1279`）、**v14**（`carchase@1280`、`lab-coat@18`）历史检查点在 v15 代码下续跑，以及 **v15** 自身 5 段真实断点（`bag@90`、`lab-coat@18`、`wingsuit@694`、`carchase@1280`、`sitcom@2869`），全部逐帧 `records_sha256` 与最终 `checkpoint_sha256` 与连续运行完全一致。
- **251 项测试全部通过**：`test_world_video_delivery.py`、`test_world_video_properties.py`、`test_world_video_perception.py`、`test_world_video_approach.py`（171 项），`test_time_core_lint.py` + `test_issue607_time_core_shapes_guard.py`（74 项），独立进程 `test_issue172_module_topology_audit.py`（6 项）。
- **时间核静态审计与 diff 检查通过**：`tools/time_core_lint.py --json` 退出码 0，`new_violations: []`，`stale_baseline_entries: []`，基线条目总数守恒（31 条 = 23 + 8 处既有空间行号同步，无新增豁免）；`git diff --check` 通过。

## 不变量审计与代码精简结论

- **形式化不变量与反例审计**（机读证据见 [verified-v15.json](verified-v15.json) `invariants_audit`）：系统核验 11 项核心不变量，证明并随机检验通过 7 项（`_minimum_extent`、`_crop` 在 OpenCV 5-bit 定点误差界 `1/64 px` 内对中、相关滤波支持翻转精确索引恒等式、`AppearanceMemory` 有界单调与首帧不可变、`_secondary_peaks` 无副作用与 NMS、`VideoWorld` 间隙隔离、`time_core` 收缩与非有限值 fail-closed、CSV 注入防御），定位 4 处反例：
  1. `INV-08` 提交早于核验恢复死锁（已在 v15 彻底修复并通过合成反例与 129 段实测验证）；
  2. `INV-01` `clip_box` 对完全出画框可返回零面积框或 `left > width`（已在 v15 对 `reentry_box`/`contrast_box` 持久化前加 `min(box[2:]) >= 1` 守卫，保留 `clip_box` 历史返回兼容）；
  3. `INV-02` `iou` 对面积 < 1 的亚像素框因 `max(1, union)` 不满足自反性（记录为契约边界）；
  4. 局部尺度向首帧回拉导致的双向尺度锁定（已在 v15 通过解耦输出尺度支路打破）。
- **代码精简审计**：`lingshu/world_video/` 11 个模块均处于活跃调用链并受模块拓扑守卫与 v1–v14 历史位兼容约束，不可粗暴删减 50%；本轮在保持全部测试与历史兼容的前提下完成 `_valid_int_box`、`_Observer._reanchor` 等安全去重，并移除了带精度漂移的 float32 FFT 重复分支。

## 复测命令

```sh
python tools/time_core_lint.py --json
python -m pytest -q tests/test_world_video_delivery.py tests/test_world_video_properties.py tests/test_world_video_perception.py tests/test_world_video_approach.py tests/test_time_core_lint.py tests/test_issue607_time_core_shapes_guard.py
python -m pytest -q tests/test_issue172_module_topology_audit.py
python tools/world_video/benchmark_native.py VOT2018 timings-v15 --mode native-verified --sequences bag frisbee shaking
```
