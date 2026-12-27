# 身体库的感知、物理与行动性能对照

## 十轮优化汇总

从 `02a7b4d4` 到 `879198d6`，9 个提交覆盖 10 轮优化。重点是减少逐帧、逐像素和逐候选的重复计算，并修正连续碰撞后的位移、旧标签读取和长录音的片段计数。跟踪器及相遇策略沿用原有默认值。

下表为 Linux x86-64、Python 3.12.14 下的分项中位数。每行用相同输入比较对应改动前后。视频两步独立计时，不能把两次降幅相加。

| 场景 | 改前 | 改后 |
|---|---:|---:|
| 双核处理随仓 108 帧视频，预取下一帧目标检测 | 9.67 秒 | 5.78 秒 |
| 同一视频，开启预取后再转换 NanoDet 通道重排 | 5.63 秒 | 3.33 秒 |
| 720p 逐像素跨视图核验，第 25 百分位 | 202.72 ms | 142.21 ms |
| 12 个实体、6 次有向包围盒接触，模拟一步 | 5.82 ms | 1.59 ms |
| 128 个实体、512 帧密集历史，统一世界模型推断 | 205.66 ms | 87.50 ms |
| 1080p RGB 统计，不含解码 | 59.43 ms | 7.80 ms |
| 48 × 48 × 3 蜂窝卷积，单次调用 | 0.172 ms | 0.110 ms |
| 5,000 条合成记忆，短查询命中一条原文 | 2.28 ms | 1.52 ms |
| 16 位双声道 PCM，前半段为数字静音 | 40.82 ms | 22.29 ms |

两次视频对照均保留 146 条检测，逐帧记录和检查点一致。预取使进程峰值 RSS 中位数从约 121 MiB 增至 150 MiB。[可选模型转换](../world_video_studio.md#从源码复建)只在准备阶段需要 ONNX。音频对照使用 48 kHz、144,017 帧，前 72,000 帧置零。低音量背景仍逐样本计算，连续随机噪声下 16 位和 32 位用时分别增加 4.0% 和 2.7%。

**正确性核对**　300 个多体场景均与逐对重建几何、接触后刷新位移的参考实现一致。98 个多接触场景中有 67 个纠正了旧结果。936 组检索对照的顺序、分数和访问计数一致。672 组 WAV 的声学特征、分段和周期结果一致。摘要按全部片段计数，明细仍限 128 段。

**联合回归**　29 个文件共 546 项通过。模块连通性、导出清单、时间核、覆盖映射、异常处理和导入方向检查均通过。在仓库根目录用 Bash 复跑，桌面用例需要 Tk 和显示环境。

```bash
python -m pip install -e ".[dev,video,video-prepare,world-reconstruct,core-sparse]"
python tools/world_video/prepare_assets.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD"
python -X utf8 -m pytest -q -n 3 --dist loadfile \
  tests/test_{consolidated_kernel_contract,core_search_discrimination,hex_conv_fusion}.py \
  tests/test_{issue1507_audio_segment_timing,issue707_retrieval_doc_shape_guard,motion_nonfinite_backfill_and_pair_guard}.py \
  tests/test_reconstruct_{alignment_masks,verify_guards}.py tests/test_vision_{image_stats,mask_geometry}.py \
  tests/test_world_{audio_perception,inference_window,sweep_reuse}.py \
  tests/test_world_video_{association,delivery,target_conflicts}.py \
  tests/test_{gate_dependency_closure,issue253_extras_declared_guard,manifest_integrity,structure_anchor}.py \
  tests/test_{issue35_search_pool_order_guard,issue2102_2126_family_guard,issue787_recall_score_determinism_guard}.py \
  tests/test_{audio_adts_aac_demux,hex_conv_fusion_matrix}.py tests/test_fts*.py
```

## 首批对照

以下首批读数以 `ac77c6c45c4322ab03cb96a02f7f4dd24012cdc0` 为基线，测至 `02a7b4d4`。环境为 Linux x86-64、Python 3.12.16、NumPy 2.3.5。每对输入相同，先比输出摘要，再看耗时。下表时间单位均为毫秒，取中位数。共享机器负载、图像尺寸与数据类型都会影响读数。

## 图像进入蜂窝晶格

| 输入 | 列数 | 基线 | 本版 |
|---|---:|---:|---:|
| 48 × 48 RGB uint8 | 16 | 1.46 | 0.13 |
| 32 张 48 × 48 训练预处理 | 16 | 53.92 | 4.48 |
| 96 × 128 场景感知 | 24 | 5.33 | 2.93 |
| 720p RGB uint8 | 48 | 25.18 | 2.27 |
| 1080p RGB uint8 | 48 | 44.31 | 3.95 |
| 720p RGB float64 | 24 | 20.61 | 18.73 |

10 组输出摘要均与基线一致。两轮预热后计时 10 次，包含输出构造。按裁剪后的真实窗宽、窗高分组，沿用同一套网格中心和边界。较大的 uint8 窗在和不溢出的前提下使用两次 uint32 求和再做浮点除法。浮点输入保留原有累加顺序，非连续数组走逐窗路径。

批量处理会增加临时内存。一次复制的像素预算为 1 MiB。单独用 `tracemalloc` 测量时，720p uint8 的峰值从 39,163 增至 1,270,519 字节，1080p 从 60,523 增至 1,210,281 字节。包括输出，不计输入，未测进程 RSS。大幅浮点图像收益较小。

## WAV 分析

| 双声道 PCM | 基线 | 本版 | 基线峰值（字节） | 本版峰值（字节） |
|---|---:|---:|---:|---:|
| 8 位 | 75.53 | 30.01 | 193,488 | 97,592 |
| 16 位 | 77.88 | 24.66 | 4,021,907 | 132,584 |
| 24 位 | 126.68 | 62.16 | 577,336 | 132,568 |
| 32 位 | 107.63 | 29.17 | 4,225,835 | 132,580 |

使用 48 kHz、144,017 帧的内存 WAV。默认 100 ms 窗口测 5 次，4 组完整结果摘要一致。峰值另用 1 秒窗口和 `tracemalloc` 测量，不含输入。每次最多读取 64 KiB 整帧，逐样本累积均方值，只保留输出所需的包络点。读数不包含压缩音频的外部解码步骤。大端字节序用模拟输入核对，未在大端硬件上实测。

## 世界模型与行动

- 128 个目标有 8,128 对组合。相交矩形的中心距不超过两者半对角线之和，必定小于等于两条长边之和的 0.75 倍。因此可以先算距离，再对可能靠近的组合求交并比，输出顺序不变。两轮预热后取 10 次线程 CPU 中位数。稀疏场景的 17 条结果从 10.42 降至 1.31 ms，密集场景的 5,597 条结果从 21.27 降至 16.82 ms，两组输出摘要各自相等。这里只测关系生成，仍枚举所有组合。
- 相机历史中的原生三浮点坐标直接做有限值检查，其他输入保留原转换与拒绝规则。按左右目标、两种策略、有无遮挡，合计每批 192 帧。只切换坐标检查函数，预热后交替测 9 对，线程 CPU 中位数从 358.64 降至 330.63 ms，完整行动记录摘要一致。另一次运行是 323.58 降至 281.66 ms。
- 巡逻目标的四步相遇策略可以通过[身体桥](../../bridges/dsh/README.md)和[工作台](../world_video_studio.md)使用。在 24 帧预算、无外加遮挡的左右巡逻模拟中，当前点追踪第 22 帧相遇，四步规划第 10 帧相遇。这是策略到达帧数，与上面的 CPU 时间分开计。标定平面模拟不能代表实体机器人。

## 深度、三维重建与物理推演

| 输入 | 基线（毫秒） | 本版（毫秒） | 基线峰值（MiB） | 本版峰值（MiB） |
|---|---:|---:|---:|---:|
| 3 视图，1280 × 720，逐像素 | 287.47 | 197.46 | 151.83 | 27.46 |
| 3 视图，641 × 479，逐像素并带掩码 | 111.19 | 50.91 | 34.32 | 9.24 |
| 3 视图，640 × 480，默认步长 8 | 20.81 | 23.99 | 7.90 | 6.80 |
| 单帧 4K 深度 PNG | 272.99 | 156.90 | 89.48 | 64.78 |
| 128 个密集框的深度测量 | 95.01 | 7.37 | — | — |
| 128 个分散框的深度测量 | 17.36 | 9.68 | — | — |
| 12 实体、6 次有向包围盒接触 | 11.66 | 3.30 | — | — |
| 24 实体、轴对齐包围盒无接触 | 9.51 | 5.76 | — | — |

三维和深度测量取 5 次进程 CPU 时间中位数，分开用 `tracemalloc` 记录峰值。深度测量表使用种子 64077，包含输出数组，未计入 Pillow 的原生内存。物理测量用 10 次单步模拟的墙钟时间中位数，包括碰撞报告和运动更新，计时后核对接触顺序、位置及速度。表中三个三维报告、九组深度摘要及四组物理场景摘要均与各自基线一致。

- 跨视图投影保留原始像素中心、遮挡阈值和全局分位数，每批最多 32,768 个有效点。均分可避免剩下单个点时矩阵运算的舍入改变投影列。采样索引、有效掩码与汇总误差仍随图片大小或匹配数增长。默认稀疏步长这轮慢约 3 毫秒。另做 6 轮交替复测，每轮 4 次测量，取各轮中位数的中位数为 18.49 和 18.83 毫秒。主要收益来自稠密核验。
- 深度框使用有序采样轴裁掉被其他框覆盖的区域。少量目标下耗时有正负波动。16 位 PNG 按条带转换，拒绝截断的结尾块与拼接数据。
- 固定姿态的包围盒在单次平移扫掠内复用世界边界或分离轴与投影半径。每次调用重新读取箱体，保持原先的轴序、触碰判据及保守拦截规则。

## 视频与记忆

在 1,800 帧合成记录中，三个目标各连续出现 16 帧、缺失 4 帧。每轮新建内存数据库，分别测首次同步和同一快照重试，计时不含引擎初始化。预热后取 5 次进程 CPU 时间中位数，首次从 142.74 降至 104.90 毫秒，重试从 129.22 降至 0.63 毫秒。首次同步的 `tracemalloc` 峰值从 1,302,625 降到 28,175 字节。去掉新增的分组计数后，校准与事件的内容及坐标摘要相同。重试仍要在记忆库中按标签查找，耗时会受已有节点数量影响。

预测、遮挡事件、半径核验和物理拟合共用一次有序读帧。每个目标只需保留最长连续段、当前段和对应预测时刻的观测。连续无遮挡时，拟合内存仍随轨迹长度增长。跨会话先验的加权口径见[工作台说明](../world_video_studio.md)。

## 复跑

在本版仓库根目录运行以下命令。用同一解释器加载两版源码。工作树目录需事先不存在，结束后可自行清理。

```sh
python -m pip install -e ".[video,dev]"
git worktree add --detach ../lingshu-base ac77c6c45c4322ab03cb96a02f7f4dd24012cdc0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for src in "$PWD/../lingshu-base" "$PWD"; do
  PYTHONPATH="$src" python bench/bench_hex_grid_sampling.py
  PYTHONPATH="$src" python bench/bench_video_pairs.py
  python bench/bench_wav_pcm.py --root "$src" --peak
  python bench/bench_registered_depth_runtime.py --root "$src" --seed 64077
  PYTHONPATH="$src" python bench/bench_reconstruct_projection.py
  PYTHONPATH="$src" python bench/bench_world_sweep.py
  PYTHONPATH="$src" python bench/bench_video_memory.py
done
python bench/bench_visual_motion.py --repeats 9
python -m pytest -q tests/test_hex_grid_sampling.py tests/test_world_audio_perception.py tests/test_issue1117_readings_guard.py tests/test_world_video_target_conflicts.py tests/test_dsh_visual_approach.py
```

[HexTrack 可见性与多目标复核的独立实验](world-video-native/hextrack-visibility.md)

## 第二轮对照 · 多目标视频和跨视图核验

本节从上一轮末尾的 `02a7b4d4459972f57d3f1c90387ec3ffd12e6a01` 起算。Linux x86-64、Python 3.12.14、NumPy 2.3.5，固定在同一逻辑 CPU，交替先后顺序运行五轮。每轮视频预热 2 次后计 10 次线程 CPU 时间，三视图预热 1 次后计 5 次进程 CPU 时间。下表取各轮中位数的中位数。九组输出各自的 SHA-256 在两版、五轮间一致，最后一列列出前 12 位。

| 合成输入 | 上一轮（毫秒） | 本轮（毫秒） | 输出摘要 |
|---|---:|---:|---|
| 128 个分散目标，连续帧匹配 | 37.699 | 4.554 | `1a608c80962d` |
| 128 个分散目标，间隔 4 帧匹配 | 72.119 | 8.451 | `b3286b24c0ee` |
| 128 个分散目标，17 条空间关系 | 1.853 | 0.550 | `08b0d6417e5f` |
| 128 个密集目标，连续帧匹配 | 68.051 | 50.248 | `04c46d71fb2f` |
| 128 个密集目标，5,597 条空间关系 | 24.764 | 17.877 | `63e2e2bf27be` |
| 640 × 480，步长 8，重建流程默认第 0 百分位 | 14.620 | 9.019 | `db69fb01454a` |
| 640 × 480，步长 8，核验函数默认第 25 百分位 | 29.382 | 17.629 | `f7ce93a9d153` |
| 641 × 479，逐像素，带掩码，第 25 百分位 | 60.407 | 34.472 | `b18b5951a8f4` |
| 1280 × 720，逐像素，第 25 百分位 | 202.717 | 142.209 | `12b258d25de2` |

视频测的是单帧匹配或关系计算，不包括解码、检测和世界模型推演。分散和密集两组分别在边长 4,096 和 180 像素的区域内生成框的左上角。相距 4 帧的两个观测之间有 3 帧缺测。候选框按中心分布较宽的轴检索，保留运动、停留与重叠三种可能。逐对核对时保持原顺序，遮挡同分仍取先出现的检测。少于 32 个框、分布集中或一次命中至少半组时直接扫描。密集场景仍可能遍历所有组合。

配准、融合和跨视图核验在深度筛选前共用全图的有效置信度。对于 float32 和 float64，非负置信度在第 0 百分位直接取最小值。有效值有 2 至 4,194,304 个时，第 25、50、75 百分位只需一次分区就能找到两个相邻值，再交给 NumPy 插值。其余情况沿用 NumPy 的百分位计算。投影完成后立即释放临时坐标和索引。另用 `tracemalloc` 测得带掩码组峰值从 9.24 降到 7.34 MiB，720p 组从 27.46 降到 20.96 MiB。该读数不代表进程总内存。

### 复跑第二轮

在本轮代码根目录、同一 Python 环境中运行。下例使用 Linux 的逻辑 CPU 2，可换成可用的核。保留本轮的两份脚本，仅通过 `PYTHONPATH` 切换被测代码。

```bash
git worktree add --detach ../lingshu-round1 02a7b4d4459972f57d3f1c90387ec3ffd12e6a01
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
base="$PWD/../lingshu-round1"
for round in 1 2 3 4 5; do
  sources=("$base" "$PWD")
  if (( round % 2 == 0 )); then sources=("$PWD" "$base"); fi
  for src in "${sources[@]}"; do
    echo "$round $src"
    PYTHONPATH="$src" taskset -c 2 python bench/bench_video_pairs.py
    PYTHONPATH="$src" taskset -c 2 python bench/bench_reconstruct_projection.py --repeats 5
  done
done
python -m pytest -q tests/test_world_video_association.py tests/test_world_video_target_conflicts.py \
  tests/test_reconstruct_alignment_masks.py tests/test_reconstruct_verify_guards.py
```
