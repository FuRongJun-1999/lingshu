# v10 小目标重现与权威数据集复核

2026 年 12 月 6 日。`native-verified` 在 v9 的连续跟踪基础上增加亮暗极性多尺度候选搜索。连续局部观测丢失超过 6 帧后，每 6 帧搜索一次。候选需通过首帧外观核验，并在相邻两帧位置重合（IoU ≥ 0.5）后才输出。候选不写回三个局部观察器，也不参与外观训练。检查点保存待确认候选和丢失计数，旧模型版本继续按各自状态恢复。

[逐段命中计数、输入/标注指纹、帧记录和检查点指纹](verified-v10.json)

## 公开数据集结果

下表沿用首帧初始化、之后连续处理到片尾的仓库评测入口。计分是本项目的连续跟踪复核，不等同于 VOT 的官方 EAO、重置式短时协议、长时 F-score，也不等同于 DAVIS 官方分割 J&F。VOT 的数据和排名方法由其官方工具链定义，[VOT2018](https://www.votchallenge.net/vot2018/dataset.html)、[VOT2019](https://www.votchallenge.net/vot2019/dataset.html)、[VOT2021](https://www.votchallenge.net/vot2021/)。DAVIS 官方提供逐帧分割掩码和 480p 评测资料，[DAVIS 2017 下载与评测](https://davischallenge.org/davis2017/code.html)。

| 数据集与本次范围 | 计分口径 | v9 | v10 |
| --- | --- | ---: | ---: |
| VOT2018 短时，60 段 | 外接框 IoU ≥ 0.5，21,296 帧 | 10,902 | 10,902 |
| VOT2019 短时，已评 12 段 | 外接框 IoU ≥ 0.5，1,350 帧 | 508 | 508 |
| VOT2021 掩码序列，已评 4 段 | 预测框与人工掩码 IoU ≥ 0.5，523 帧 | 12 | 12 |
| DAVIS 2017 验证集，可初始化 29/30 段 | 首目标掩码转外接框后计 IoU ≥ 0.5，1,904 个可见帧 | 1,356 | 1,356 |
| VOT-LT2019 新留出，3 段 | 可见帧外接框命中，29,789 帧 | 3,871 | 3,885 |

VOT2018、VOT2019、VOT2021 与 DAVIS 的短时结果没有因本次改动变化。DAVIS 的 `lab-coat` 首帧目标框为 8×5 像素，小于该跟踪器支持的 8×8 最小输入，因此两版及外部对照均排除该段。DAVIS 上同一自定义框命中口径下，ViTTrack 为 1,593/1,904，NanoTrack V3 为 1,608/1,904。v10 可见帧输出 1,804 次，缺失标注的 19 帧均输出了框；ViTTrack 与 NanoTrack V3 分别在 8/19、19/19 个缺失帧输出框。这个结果显示 v10 在 DAVIS 子集上没有超过外部对照。

VOT-LT2019 的三个首次留出序列按官方清单的颜色流 UID 与序列名排除既有素材后选出。视频只在第一帧给框，随后无重置连续运行。v10 总命中增加 14 帧，同时缺失帧误报增加 5 帧，35 次重现中找回 9 次，v9 找回 8 次。`deer` 和 `liverRun` 的逐项计数保持不变。`wingsuit` 从 540 增至 554 次命中，误报从 8 增至 13，找回从 3 增至 4。

## 计分与复跑

VOT 短时与 DAVIS 统一采用外接框 IoU ≥ 0.5；VOT2021 另按官方掩码保留掩码重合判定。长时统计将标注缺失时输出框记为误报，并在每次重现后至下一次缺失或片尾前至少命中过一帧时记为找回。所有分数排除初始化帧。VOT 与 DAVIS 的数据许可、标准化参数和官方挑战指标仍以各自项目为准。

评测数据来自官方 VOT toolkit 清单及 DAVIS 2017 验证集。DAVIS 归档清单 SHA-256 为 `e3d0b5b77c3d031b000a19e0e25e3e2cac65d183755601bc2cf066df1a2aa492`。准备工具会核对 AVI 帧率、帧数和 JPEG 包 SHA-256。每段运行另保存输入视频、标注、逐帧结果和最终检查点的 SHA-256。

```sh
python tools/world_video/prepare_davis_tracking.py <DAVIS-2017-trainval-480p.zip> davis-2017-val
python tools/world_video/acceptance.py tracking --mode native-verified --video VOT2018/bag.avi --truth VOT2018/bag.txt --db bag.sqlite --out bag.json
python tools/world_video/acceptance.py tracking-masks --mode native-verified --video VOT2021/animal.avi --truth VOT2021/animal.txt --db animal.sqlite --out animal.json
python tools/world_video/acceptance.py tracking-longterm --mode native-verified --video VOT-LT2019/deer.avi --truth VOT-LT2019/deer.txt --db deer.sqlite --out deer.json
python tools/world_video/acceptance.py tracking --mode native-verified --video davis-2017-val/bike-packing.avi --truth davis-2017-val/bike-packing.txt --db bike-packing.sqlite --out bike-packing.json
```

VOT2018 和 VOT2019 的完整逐段结果及历史协议见本目录的既有报告。VOT-LT2019 和 DAVIS 的逐段原始输出、输入与标注指纹留在本地实验目录，未将公开数据、视频或 SQLite 会话加入仓库。
