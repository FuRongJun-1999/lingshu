# v12 小目标框选与历史会话兼容性

2026 年 12 月 6 日。DAVIS 2017 的 `lab-coat` 首帧目标框只有 8×5 像素，v11 在初始化时拒绝了这段视频。v12 的 `native-verified` 新会话接受宽、高均至少 5 像素的目标框；桌面“遮挡核验”使用相同的限制，并在框过小时提示尺寸要求。局部尺度更新和重新搜索的尺寸下限也随首帧小框调整，避免把 5 像素目标强行放大至原有的 6 像素下限。

本版沿用已有自训模型图。颜色签名改用 OpenCV 三通道直方图；六边形邻域计算预先计算填充边界的固定权重，保持浮点累加和奇数行校正顺序。v11 检查点继续使用 v11 的纹理核验规则。

[逐段计分、源码与输入指纹、断点和计时读数](verified-v12.json) · [v11 基线](verified-v11.md)

## 公开数据集复测

通过产品分析入口完成 129 段视频，共 123,176 帧，其中首帧初始化不计分，计分帧为 123,047。当前包内源码及模型文件与冻结评测副本一致；重新读取 SQLite 后，129 段的记录和检查点指纹均与结果文件一致。

| 数据集与范围 | v11 → v12 命中 | 缺失误报 v11 → v12 | 重现后找回 v11 → v12 |
| --- | ---: | ---: | ---: |
| VOT2018 短时全集，60 段 | 10,902 → 10,902 / 21,296 | — | — |
| VOT2019 短时子集，12 段 | 508 → 508 / 1,350 | — | — |
| VOT2021 掩码子集，4 段 | 12 → 12 / 523 | 2 → 2 / 2 | — |
| DAVIS 2017 验证集，原有 29 段 | 1,356 → 1,356 / 1,904 | 19 → 19 / 19 | — |
| DAVIS `lab-coat`，新增 1 段 | 无法初始化 → 10 / 46 | — | — |
| VOT-LT2019，v10 留出 3 段 | 3,885 → 3,885 / 29,789 | 2,086 → 2,086 / 3,916 | 9 → 9 / 35 |
| VOT-LT2019，v11 留出 2 段 | 257 → 257 / 5,358 | 171 → 171 / 246 | 1 → 1 / 6 |
| VOT 长时，18 段历史回归 | 18,555 → 18,555 / 47,032 | 4,997 → 4,997 / 11,566 | 131 → 131 / 226 |

原有 128 段的逐帧记录指纹全部与 v11 相同。把检查点中的模型版本号统一后，128 段的完整检查点结构也相同。DAVIS 30 段全部跑通后，共命中 1,366/1,950 个可见帧；增加的 10 个命中来自此前未支持的序列。`lab-coat` 在 46 个计分帧中输出了 38 次观测，10 次达到外接框 IoU ≥ 0.5。

这里沿用仓库的连续跟踪计分：首帧给定框，持续运行到片尾，不重置。VOT2021 使用预测框与标注掩码的 IoU，其他表内命中使用外接框 IoU ≥ 0.5。长时目标缺失期间输出框计为误报，重现后至下次消失或片尾至少命中一次计为找回。它们与 VOT 官方挑战协议和 DAVIS 分割指标不同。原有 29 段 DAVIS 的同口径外部对照仍为 ViTTrack 1,593/1,904、NanoTrack V3 1,608/1,904，高于自研版本的 1,356/1,904。本轮新增序列来自已用于开发的验证集，没有新增独立留出集。

## 暂停与续跑

`wingsuit` 分别使用 v11 和 v12 创建会话，处理 694 帧后暂停，此时检查点保留了等待下一帧确认的小目标候选。两份会话均用 v12 源码续跑到片尾：各自 2,508 条记录和最终检查点均与对应版本的连续运行完全相同。旧会话的模型版本号保持 v11。

`lab-coat` 使用 8×5 初始框，处理 18 帧后暂停，用 v12 恢复后，47 条记录和最终检查点与连续运行完全相同。产品回归测试同时覆盖了小框输入、低于下限的拒绝、旧版候选核验和桌面拖框。

视频交付、感知、关系推演及时间核相关测试 188 项通过，模块连通性测试 6 项通过，共 194 项，无跳过。模块台账、时间核静态审计和 `git diff --check` 通过。

## CPU 计时

Windows 11，AMD Ryzen 9 7945HX，Python 3.13.14，OpenCV 4.14.0，NumPy 2.5.5，ONNX Runtime 1.32.0。选取 VOT2018 的 `bag`、`frisbee`、`shaking`，合计 809 帧。两版固定在同一组逻辑处理器，各预热一轮，再交替先后顺序各测四轮，每次通过独立进程新建 SQLite 会话。分析耗时包括解码、跟踪和写库；每轮另外记录纯解码耗时。其他本轮测试结束后再进行最终版本计时。

| 对照 | 分析耗时中位数 v11 → 候选 | 纯解码中位数 v11 → 候选 |
| --- | ---: | ---: |
| 仅改变两处计算热点、保留 v11 版本号 | 14.40 → 14.05 秒 | 4.23 → 4.12 秒 |
| 最终 v12 | 14.51 → 13.91 秒 | 4.50 → 4.12 秒 |

这两组测量的分析耗时中位数分别下降约 2.5% 和 4.1%。纯解码读数也同向变化，因此这些数字只描述本机这三段视频的测量，尚不能分离计算改写和解码波动各自的贡献。每轮输入指纹、逐帧记录及对应模型版本的最终检查点都与计分结果一致。

## 复测命令

```sh
python tools/world_video/acceptance.py tracking-longterm --mode native-verified --video DAVIS/lab-coat.avi --truth DAVIS/lab-coat.txt --db lab-coat.sqlite --out lab-coat.json
python tools/world_video/acceptance.py tracking --mode native-verified --video VOT2018/bag.avi --truth VOT2018/bag.txt --db bag.sqlite --out bag.json
python tools/world_video/acceptance.py tracking-masks --mode native-verified --video VOT2021/animal.avi --truth VOT2021/animal.txt --db animal.sqlite --out animal.json
python tools/world_video/acceptance.py tracking-longterm --mode native-verified --video VOT-LT2019/wingsuit.avi --truth VOT-LT2019/wingsuit.txt --db wingsuit.sqlite --out wingsuit.json
python tools/world_video/benchmark_native.py VOT2018 timings-v12 --mode native-verified --sequences bag frisbee shaking
python -m pytest -q tests/test_world_video_delivery.py tests/test_world_video_perception.py tests/test_world_video_approach.py tests/test_time_core_lint.py tests/test_issue607_time_core_shapes_guard.py
python -m pytest -q tests/test_issue172_module_topology_audit.py
```

计时工具用 `--implementation` 指向提交 `56bdd6d` 的源码目录可复测 v11，每次使用新的输出目录。DAVIS 输入准备和官方数据来源见 [v10 复测命令](verified-v10.md#计分与复跑)，计分方式与 v11 保持一致。续跑时先在相应版本源码目录运行 `python -m lingshu.world_video analyze`，用 `--limit 694` 或 `--limit 18` 暂停，再在 v12 源码目录运行 `python -m lingshu.world_video resume SESSION --source VIDEO`。
