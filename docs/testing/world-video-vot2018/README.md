# VOT2018 短时跟踪与动作核验

录像回答两个问题：跟踪框与人工标注重合多少，一步预测能否比沿用上次位置更准。动作的效果在另外的可控场景中测量。录像和 DSH 身体回执共用 `lingshu.world.forecast_evaluation.ForecastComparison` 配对预测与基线，分别保留像素和场景单位。读取既有 SQLite 会话只需安装基础包。

## 人工标注结果

选用 VOT2018 短时单目标的全部 60 段 RGB 序列。每段只在首帧用人工框初始化，此后按帧顺序运行至片尾，丢失后继续计分。四角标注取轴对齐外接框供初始化和中心误差计算，重合度同时保留原始四边形结果。四列标注直接使用原框。全部均值按参与该指标的帧等权。此协议是一次连续运行；VOT 官方 EAO 另有重置与汇总规则。[官方数据与清单](https://www.votchallenge.net/vot2018/dataset.html)

| 指标 | 样本与结果 |
| --- | ---: |
| 总帧数 / 扣除每段首帧 | 21,356 / 21,296 |
| 有跟踪框的计分帧 | 19,745 / 21,296 |
| 外接框 IoU ≥ 0.5 / 平均 IoU | 11,392 / 21,296（53.49%） / 0.4397 |
| 原始标注区域 IoU ≥ 0.5 / 平均 IoU | 9,229 / 21,296（43.34%） / 0.3811 |
| 可与下一帧人工中心配对的预测 | 19,748 |
| 预测 / 沿用上次跟踪框中心的平均误差 | 69.226 / 69.933 px |

缺框帧的两个 IoU 均为零。只要上一帧发出了预测，就用下一帧人工标注评分，包括跟踪器在下一帧丢失目标的情况。产品命令 `forecasts` 使用会话下一帧的**检测**中心，分母和参照点与人工标注评分不同。模型对原地基线的总体误差低 1.01%，逐段为 30 胜、30 负。外接框命中从 `drone_flip` 的 0/112 到 `bag` 的 195/195。四段的遮挡标签缺失或长度不全（`ball1`、`blanket`、`car1`、`graduate`），它们的完整位置标注都参与上表。[逐段原始读数](sequences.csv)

## 数据与复跑

基线为 `5cc8ec9`，Python 3.13.14、NumPy 2.5.5、OpenCV 4.14.0，VitTrack 权重 SHA-256 为 `2990f0b7cd44d92afa48cd97db6de7be113fc1d9594fddb74e2725c10478e91d`。本次下载校验了 60 份 VOT2018 标注包。10 份 RGB 包匹配 2018 清单的 SHA-1，50 份匹配 2016 官方清单中同一颜色通道的 SHA-1，已对齐 UID、URL、图案、未压缩大小、帧数与分辨率。将 JPEG 直接封装进 AVI，并逐帧核对输入 JPEG 与输出包的 SHA-256。两版清单见 [2018](https://data.votchallenge.net/vot2018/main/description.json) 和 [2016](https://data.votchallenge.net/vot2016/main/description.json)。

在仓库根目录安装 `.[video,dev]` 并运行 `python tools/world_video/prepare_assets.py`。以下为 Bash 命令，需要 FFmpeg。将官方清单放在 `VOT2018/description.json`，将各段颜色包中的 JPEG 解压到 `VOT2018/<序列>/color/`，原始 `groundtruth.txt` 放在该序列目录下。运行时新建结果目录，60 段均按清单中的 30 fps 处理。

```sh
set -eu
out=$(mktemp -d)
python -c 'import json; print(*(s["name"] for s in json.load(open("VOT2018/description.json"))["sequences"]), sep="\n")' > "$out/names.txt"
while IFS= read -r seq; do
  ffmpeg -nostdin -v error -framerate 30 -start_number 1 -i "VOT2018/$seq/color/%08d.jpg" -c:v copy "$out/$seq.avi"
  python tools/world_video/acceptance.py tracking --video "$out/$seq.avi" \
    --truth "VOT2018/$seq/groundtruth.txt" --db "$out/$seq.sqlite" --out "$out/$seq.json"
done < "$out/names.txt"
python - "$out" <<'PY'
import json, sys
from pathlib import Path
reports = [json.loads(p.read_bytes()) for p in Path(sys.argv[1]).glob("*.json")]
assert len(reports) == 60
print({k: sum(r[k] for r in reports) for k in ("frames", "scored", "box_hits", "polygon_hits")})
n = sum(r["forecasts_scored"] for r in reports)
for key in ("forecast_error_px", "hold_error_px"):
    print(key, sum(r[key] * r["forecasts_scored"] for r in reports if r["forecasts_scored"]) / n)
PY
```

拆分后从首帧重跑上述 60 段，按 SQLite 帧号逐条比对，21,356 条 `record` 文本全部相同。独立环境只安装新 wheel 后，通过 `python -I -m lingshu.world_video forecasts <旧会话> --track T00001` 读回 60 段旧预测统计，逐段与拆分前保存的结果一致。

在同一台 Windows 机器和同一视频依赖环境，用两个签出分别运行 `python -m lingshu.world_video forecasts ants1-vot.sqlite --track T00001`。每次启动新的 Python 进程，计时包括启动、读取 325 帧会话及写完标准输出。各预热一次，随后交替顺序各测九次。基线中位数为 322.15 ms，拆分后为 224.65 ms，每次输出逐字节一致。这一计时覆盖报告读取，逐帧跟踪吞吐量本轮未计时。

## 预测是否改变动作

PlaNet 在像素输入上用模型预测进行规划。Meta FAIR 的 V-JEPA 2 区分视频预测和在动作条件下规划到视觉目标。这里借用两篇论文的评估思路，把下一帧位置误差和实际动作结果分别测量。灵枢继续使用自己的七层世界图和动作循环。[PlaNet 原文](https://proceedings.mlr.press/v97/hafner19a.html) · [V-JEPA 2 原文](https://arxiv.org/abs/2506.09985)

运行 `python bench/compare_visual_actions.py`。对左右各一个静止和巡逻目标，两个独立模拟器从同一标定画面开始，并逐帧比对历史。第一次两种选择不同，分别执行预测选择和追上次位置的动作，核对动作前身体与目标观测，再从各自的新画面读距离。任一距离缺测时回报 `unobserved`。

| 目标 | 首次分岔 | 预测动作后距离 | 追上次位置后距离 |
| --- | --- | ---: | ---: |
| 左 / 右静止 | 第 6 帧到达，所有选择相同 | — | — |
| 左巡逻 | 第 5 帧，向南 / 向西 | 2.5000 | 2.6926 |
| 右巡逻 | 第 5 帧，向南 / 向东 | 2.5000 | 2.6926 |

单位为标定平面上的场景单位。这两次巡逻是镜像场景，读数仅覆盖首次分岔的一步。另用 DSH Headless 0.2.2-rc.5 通过 stdio MCP 驱动新 wheel。右巡逻在第 22 帧到达，15 次目标预测可核验，7 个动作缺少身体距离反馈。右侧静止目标在第 2、3 帧遮挡，第 8 帧到达，5 次预测可核验。两次运行使用模拟相机。
