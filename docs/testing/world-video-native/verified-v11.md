# v11 遮挡重搜纹理核验与公开数据集复测

2026 年 12 月 6 日。新建 `native-verified` 会话使用 v11。局部跟踪丢失后，亮暗极性重搜的候选须达到相邻两帧 IoU ≥ 0.5，候选图块的亮度高频成分均方根还须达到首帧目标的 50% 才输出。纹理偏弱的候选仍能触发下一帧复核。跟踪使用灵枢自训 ONNX 图。相关滤波的颜色计数和平滑改用 OpenCV 的直方图与空间滤波算子。

[逐段计分、输入与记录指纹、续跑结果和计时](verified-v11.json) · [v10 基线](verified-v10.md)

## 公开数据集

通过产品分析入口复跑 128 段，共计分 123,001 帧。每段用首帧初始化，随后连续运行至片尾，首帧排除在计分外。短时采用外接框 IoU ≥ 0.5，VOT2021 使用预测框与人工掩码的 IoU，DAVIS 将首目标掩码转成外接框。长时在标注目标缺失时将输出框计作误报，并在目标重现到下次消失或片尾之间至少命中一次时计作找回。表中采用仓库的连续跟踪口径。[VOT2018](https://www.votchallenge.net/vot2018/dataset.html) · [VOT2019](https://www.votchallenge.net/vot2019/dataset.html) · [VOT2021](https://www.votchallenge.net/vot2021/) · [DAVIS 2017](https://davischallenge.org/davis2017/code.html)

| 数据集与范围 | 命中 v10 → v11 | 缺失误报 v10 → v11 | 重现后找回 v10 → v11 |
| --- | ---: | ---: | ---: |
| VOT2018 短时全集，60 段 | 10,902 → 10,902 / 21,296 | — | — |
| VOT2019 短时子集，12 段 | 508 → 508 / 1,350 | — | — |
| VOT2021 掩码子集，4 段 | 12 → 12 / 523 | 2 → 2 / 2 | — |
| DAVIS 2017 验证集，29 段 | 1,356 → 1,356 / 1,904 | 19 → 19 / 19 | — |
| VOT-LT2019，v10 评测的 3 段 | 3,885 → 3,885 / 29,789 | 2,091 → 2,086 / 3,916 | 9 → 9 / 35 |
| VOT-LT2019，本轮独立留出 2 段 | 257 → 257 / 5,358 | 171 → 171 / 246 | 1 → 1 / 6 |
| VOT 长时，18 段历史回归 | 18,555 → 18,555 / 47,032 | 4,999 → 4,997 / 11,566 | 131 → 131 / 226 |

128 段的逐段命中和已计分的找回次数相同，124 段的逐帧记录指纹相同。目标缺失误报共减少 7 帧，其中 `wingsuit` 从 13 帧降到 8 帧，`volkswagen` 从 1,397 帧降到 1,395 帧。另有 `rabbit`、`uav1` 和 `volkswagen` 共减少 14 个可见帧上未达到命中阈值的预测框。

独立留出按官方清单排除已评序列名和颜色流 UID，按颜色压缩包从小到大，选取首帧可见且有连续缺失标注的前两段。下载核对官方 SHA-1，封装后逐帧核对 JPEG SHA-256。两段均与 v10 的逐帧记录相同。`group2` 命中 96 帧，缺失误报 133 帧，找回 0 次。`person14` 命中 161 帧，缺失误报 38 帧，找回 1 次。

DAVIS 的 `lab-coat` 首帧框为 8×5，低于 8×8 初始化要求，记作跳过。此前在同一 DAVIS 框命中口径下，ViTTrack 和 NanoTrack V3 分别为 1,593/1,904 与 1,608/1,904，均高于 v11 的 1,356/1,904。

## 暂停与续跑

在 `wingsuit` 上创建两个真实 SQLite 会话。v10 在第 692 帧提交候选后暂停，v11 在第 693 帧登记低纹理候选后暂停，帧号从零开始。两个会话均用 v11 源码续跑到第 2,507 帧。旧会话按 v10 核验规则恢复，新会话按 v11 核验规则恢复，各自的完整逐帧记录和最终检查点与对应版本从首帧连续运行的结果一致。

## CPU 计时

Windows 11，AMD Ryzen 9 7945HX，Python 3.13.14，OpenCV 4.14.0，NumPy 2.5.5，ONNX Runtime 1.32.0。选 VOT2018 的 `bag`、`frisbee`、`shaking`，合计 809 帧。两版各预热一轮，再交替顺序各测四轮，每次通过独立进程创建 SQLite 会话。分析时间包括解码、跟踪和写库。每轮另测一次纯解码时间。两版的逐帧记录指纹一致。

| CPU 调度 | 分析耗时中位数 v10 → v11 | 纯解码中位数 v10 → v11 |
| --- | ---: | ---: |
| 系统默认调度 | 14.11 → 14.78 秒 | 3.82 → 4.31 秒 |
| 两版固定在同一组逻辑处理器 | 14.35 → 14.20 秒 | 4.19 → 3.99 秒 |

51 个合成与实拍图块的相关滤波器数组逐元素相同。同进程交替测量时，单次拟合耗时从 3.49 ms 降到 2.92 ms，下降 16.3%。整段计时随轮次波动，本轮的稳定收益体现在拟合环节。

## 复测命令

```sh
python tools/world_video/acceptance.py tracking --mode native-verified --video VOT2018/bag.avi --truth VOT2018/bag.txt --db bag.sqlite --out bag.json
python tools/world_video/acceptance.py tracking-masks --mode native-verified --video VOT2021/animal.avi --truth VOT2021/animal.txt --db animal.sqlite --out animal.json
python tools/world_video/acceptance.py tracking-longterm --mode native-verified --video VOT-LT2019/wingsuit.avi --truth VOT-LT2019/wingsuit.txt --db wingsuit.sqlite --out wingsuit.json
python tools/world_video/benchmark_native.py VOT2018 timings-v11 --mode native-verified --sequences bag frisbee shaking
```

用 `--implementation` 指向提交 `f9fe39d` 的源码目录可复测 v10，每轮使用独立输出目录。DAVIS 输入转换见 [v10 复测命令](verified-v10.md#计分与复跑)。
