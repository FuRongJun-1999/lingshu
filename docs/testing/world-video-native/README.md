# 原生框选实验结果

本地分支 `feat/native-visual-tracking` 在 Windows CPU 上实现首帧框选跟踪。安装源自干净 Git 快照的 wheel 后，`python -I -m lingshu.world_video analyze` 使用包内的六个自训 ONNX 文件生成 SQLite 会话。每段只在首帧给一次框，直到片尾均不重置。视频及标注的 SHA-256 与两份参考会话逐段相同。ViTTrack 使用原有灵枢 `target` 实现，NanoTrack V3 使用先前比较实验的实现与权重。当前结果尚未达到超过两份对照的目标。[训练与导出](../../../tools/world_video/training/README.md) · [逐段数据](sequences.jsonl) · [模型指纹及汇总](summary.json)

## 跟踪和预测

表内按帧计数。VOT2018 的全部 60 段曾用于开发选型。VOT2019 为另留的 12 段，VOT2021 为另留的 4 段。首帧均不计分。主指标为轴对齐框与人工标注外接框的 IoU ≥ 0.5。原始四边形及掩码的重合结果另计，均不采用 VOT 官方的失败重置和 EAO 汇总规则。

| 指标 | 计分帧 | 原生 | ViTTrack | NanoTrack V3 |
| --- | ---: | ---: | ---: | ---: |
| VOT2018 外接框命中 | 21,296 | 9,695 | 11,392 | 12,105 |
| VOT2018 原始标注区域命中 | 21,296 | 8,182 | 9,229 | 9,579 |
| VOT2019 外接框命中 | 1,350 | 523 | 699 | 738 |
| VOT2021 可见帧外接框命中 | 523 | 111 | 172 | 201 |
| VOT2021 可见帧中预测框与人工掩码的 IoU ≥ 0.5 | 523 | 26 | 10 | 52 |
| VOT2021 真实缺失时误报 | 2 | 2 | 2 | 0 |

VOT2018 有 13 段原生框命中数超过两份参考实现。`girl` 上原生命中 106/1,499 帧，ViTTrack 为 1,297，NanoTrack V3 为 695。`iceskater1` 为 99/660 帧，两份参考分别为 573 和 579。目标漂移后，观察器可能继续对另一处高纹理区域给出稳定框，拖累后续的位置预测。

对每段相邻的两帧，使用前一帧写入会话的 `next_xy` 预测后一帧人工框中心。在三路均给出预测的同一组帧上，VOT2018 共 19,312 帧，原生、ViTTrack 和 NanoTrack V3 的平均误差依次为 111.43、67.28、75.60 像素。VOT2019 对应 1,197 帧，分别为 76.75、56.40、63.12 像素。若再要求三者在发出预测时的框均命中，VOT2018 剩余 6,289 帧，误差为 9.23、8.93、8.68 像素。

## 缺失与恢复

八段实拍视频各提供 8 帧前缀，再分别接入 18 帧黑屏、平移随机噪声、平移平滑纹理、另一段实拍场景。原生在每类 144 帧中均为零误报。VOT2021 的两次真实缺失误报单独列在上表。

桌面验收通过 Tk 画布拖框，在第 13 帧暂停，重新打开会话后处理至第 195 帧。196 条 SQLite 帧记录与使用同一框连续运行逐条相等，历史 `target` 会话也能重新打开。另有在合成遮挡中暂停的回归用例，验证缺失期记录、恢复后的编号与校准值精度。

## CPU 耗时

在同一台 Windows 主机上交错运行三种实现，每次处理相同的 `bag`、`frisbee` 和 `shaking` 共 809 帧，逐段创建全新 SQLite 会话。从 `analyze` 开始至最终提交结束计时。完成一轮预热后取五轮中位数。原生为 **32.936 秒**，ViTTrack 为 **12.475 秒**，NanoTrack V3 为 **10.708 秒**。同一原生算法串行运行的中位数为 42.898 秒。三路观察器并行后，全部 76 段的 23,247 条会话帧记录与串行版逐条相等。

## 复测

准备 VOT2018 颜色视频和人工标注的方法见[现有评测说明](../world-video-vot2018/README.md)。在仓库根目录安装 `.[video]`，为每个视频使用新数据库。在 Windows 或 Linux 上均可运行下面的命令。

```sh
python tools/world_video/acceptance.py tracking --mode native --video bag.avi --truth bag.txt --db bag.sqlite --out bag.json
python tools/world_video/acceptance.py tracking-masks --mode native --video kangaroo.avi --truth kangaroo.mask --db kangaroo.sqlite --out kangaroo.json
```
