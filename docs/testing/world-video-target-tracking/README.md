# 框选跟踪与下一帧预测

2026-12-03 在 Windows CPU 上，从首帧人工框开始连续跟踪至片尾。两种模型使用同一视频解码、世界模型和 SQLite 写入路径。评分时，预测与下一帧人工标注中心配对，即使下一帧跟踪器没有输出框也计入。VOT 官方挑战采用自己的实验与排名协议，这里的结果用于比较灵枢的实际会话。

## 命中与漏报

命中表示预测框与对应标注的交并比（IoU）至少为 0.5。每段首帧用于初始化，从第二帧计分。VOT2018、2019 同时给出外接框和原始标注区域结果。VOT2021 把预测矩形直接与原始二值掩码求交并，另列空掩码上的误报。

| 数据与指标 | 可计分帧 | ViTTrack（默认） | NanoTrack V3 |
| --- | ---: | ---: | ---: |
| VOT2018 全部 60 段，外接框 | 21,296 | 11,392 | 12,105 |
| 同上，原始标注 | 21,296 | 9,229 | 9,579 |
| VOT2019 新增 12 段，外接框 | 1,350 | 699 | 738 |
| 同上，原始标注 | 1,350 | 549 | 588 |
| VOT2021 四段，可见帧外接框 | 523 | 172 | 201 |
| 同上，原始掩码 | 523 | 10 | 52 |
| 同上，空掩码上的误报 | 2 | 2 | 0 |

按 VOT2018 各段外接框命中数，NanoTrack 28 段提高、30 段下降、2 段持平。`shaking` 多 308 帧，`girl` 少 602 帧。后者在多人遮挡时跟到其他人，后半段还出现框过宽。`drone_flip` 两者均为 0/112。2019 的 12 段分别为 7 段提高、4 段下降、1 段持平。2021 只选了 `animal`、`diver`、`kangaroo`、`snake` 四段。[76 段逐项读数与输入 SHA-256](sequences.csv)

## 同帧预测

位置单位为输入像素。每一行按帧等权计算。是否跟准仅用于事后按发出预测时的人工外接框 IoU 分组。运行时只给跟踪器首帧的目标框，后续预测只读截至当前的观测。

| VOT2018 发出预测的起点 | 帧数 | ViTTrack 误差 | NanoTrack 误差 |
| --- | ---: | ---: | ---: |
| 双方均发出预测 | 19,366 | 67.26 px | 75.55 px |
| 双方均命中 | 9,265 | 9.42 px | 9.13 px |
| 仅 ViTTrack 命中，双方都有预测 | 2,056 | 10.39 px | 106.04 px |
| 仅 NanoTrack 命中，双方都有预测 | 2,482 | 94.11 px | 9.43 px |
| 双方均偏离 | 5,563 | 172.62 px | 204.40 px |
| 仅 ViTTrack 发出预测 | 382 | 169.14 px | |
| 仅 NanoTrack 发出预测 | 1,380 | | 120.32 px |

另有 168 次两者都未发出预测。按各自覆盖计算，ViTTrack 平均 69.23 px（19,748 次），NanoTrack 为 78.53 px（20,746 次）。在相同的各自样本上，沿用前一帧框中心分别为 69.93 和 79.36 px。2019 的 1,202 次双方共有预测中，两者为 57.37 和 64.40 px。两者同时跟准的 571 帧上分别为 13.08 和 12.22 px。`nature` 中两者都会偏离人工目标，NanoTrack 可持续跟住静止背景。仍需要优先改进这类目标身份漂移。

## 耗时与目标消失

同机 AMD Ryzen 9 7945HX，Python 3.12.10、NumPy 2.5.5、OpenCV 4.14.0、ONNX Runtime 1.32.0。`bag`、`frisbee`、`shaking` 合计 809 帧，串行调用 `analyze`，每段新建数据库。计时含模型载入、解码、推理、世界模型更新和提交，排除下载、标注评分和 Python 进程启动。每种模型先预热一轮，随后交替先后顺序各测五轮。

| 秒 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 第 4 轮 | 第 5 轮 | 中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViTTrack | 12.860 | 13.246 | 11.303 | 11.123 | 13.578 | 12.860 |
| NanoTrack V3 | 10.156 | 11.048 | 10.358 | 9.748 | 10.448 | 10.358 |

ViTTrack 和 NanoTrack 在此机器的中位吞吐约为 62.9 和 78.1 帧/秒。NanoTrack 逐帧搜索与跟踪头交给单线程 ONNX Runtime，OpenCV 在打开或恢复会话时提取一次 127 像素的首帧模板。越过画幅边界时直接采样至输出大小。

负例取八段 VOT2016 视频的前 8 帧初始化，每段连续替换 18 帧，每项 144 帧。黑屏、滚动随机噪声、平滑纹理、切换到随仓实拍片段的误报数，ViTTrack 分别为 0、1、18、36，NanoTrack 均为 0。这组人工替换与上表中真实空掩码的 2 帧分别计数。

实验中的固定模板 OpenCV 初稿在 2018 上有 12,008 个外接框命中、9,644 个原始区域命中，预测误差 84.57 px。最终版本改善了外接框和预测误差，原始区域少 65 帧。2019 初稿有 755 个外接框命中，2021 四段为 241 个。对多种模板融合和运动评分做过对照，未发布这些试验。数据用于开发和回归，外推到其他视频仍需另测。

## 复跑

在源码根目录安装 `.[video]` 并运行 `python tools/world_video/prepare_assets.py`。下载官方清单及所选 RGB 和标注包，按清单校验 SHA-1，再用 FFmpeg 将按序 JPEG 原样封装为 AVI。2018 的逐段封装命令和跨年度颜色包校验见[既有基线](../world-video-vot2018/README.md)。本次 2019 的 12 段按与 2018 不同的序列名和颜色通道 UID 选择，2021 四段直接用原始 `groundtruth.txt` 掩码。原始清单见 [VOT2018](https://data.votchallenge.net/vot2018/main/description.json)、[VOT2019](https://data.votchallenge.net/vot2019/main/description.json) 和 [VOT2021](https://data.votchallenge.net/vot2021/shortterm/description.json)。

下面以一段视频为例。每次比较新版本时选用新的结果目录，完整会话会被复用。`paired` 校验两个已完成会话的源视频哈希、首帧 ROI 和帧数，按相同发出帧比较。

```sh
python tools/world_video/acceptance.py tracking --video clip.avi --truth groundtruth.txt --tracker vittrack --db vit.sqlite --out vit.json
python tools/world_video/acceptance.py tracking --video clip.avi --truth groundtruth.txt --tracker nanotrack-v3 --db nano.sqlite --out nano.json
python tools/world_video/acceptance.py paired --truth groundtruth.txt --db vit.sqlite --candidate-db nano.sqlite --out paired.json
```

对 VOT2021 使用掩码评分入口，脚本从首帧可见掩码求最小外接框。已有完整会话时也可省略 `--video` 和 `--tracker` 直接评分。

```sh
python tools/world_video/score_masks.py groundtruth.txt mask-nano.sqlite --video clip.avi --tracker nanotrack-v3 --out mask-nano.json
python tools/world_video/score_masks.py groundtruth.txt mask-vit.sqlite --video clip.avi --tracker vittrack --out mask-vit.json
```

负例素材可用 `tools/world_video/fetch_vot.py` 获取。把下面的 `bag` 换为 `leaves marching fish1 book basketball traffic bag matrix` 中各序列，各跑两个跟踪器，再按条件相加。

```sh
python tools/world_video/fetch_vot.py inputs bag
python tools/world_video/acceptance.py absence --video inputs/bag-vot.mkv --truth inputs/bag-vot.txt --tracker nanotrack-v3 --out bag-nano-absence.json
```
