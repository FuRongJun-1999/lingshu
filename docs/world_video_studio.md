# 灵枢视频世界模型工作台（初版 Demo）

Windows x64 包解压后打开 `WorldStudio.exe`。同一目录的 `world-video.exe` 提供命令行。程序、模型和两个示例均在包内，在本机 CPU 上运行。初次启动会打开已经分析好的实拍示例，可直接在时间轴上回看。

## 视觉行动

从源码运行工作台，在顶栏打开“视觉行动”。左右两个金色标记外观相同，绿色标记代表受控身体。选择左目标或右目标，再按“推进一帧”，可以看到所选轨迹编号、动作和画面实测的距离变化。切换目标会从初始画面重新开始。“遮挡目标”作用于下一张画面，另一个目标仍然可见。

命令行可独立复跑，使用 `pip install -e ".[full]"` 安装依赖。

```sh
python -m lingshu.world_video approach --target right --steps 5 --occlude 2 3
```

第一步的距离从 6 降到 5 个场景单位。第 2 帧在动作后遮住目标，距离核验待定。第 3 帧保持遮挡，第 4 帧重新看见原轨迹，第 5 帧根据这次新观测再次行动。长时间遮挡后，视觉跟踪可能分配新的轨迹编号，行动端会继续等待原编号。动作后的观测帧无效时，审计保留已执行的动作，并将距离反馈标为待核验。

用命令行查看移动标记的五个候选动作及下一帧实测结果。

```sh
python -m lingshu.world_video approach --target right --target-motion patrol --steps 5
```

每行 `prediction.from_frame` 是作出预测时的画面，`prediction.for_frame` 是要核验的画面。首次观测时 `model_ready` 为 `false`。`target_position` 和 `body_position` 来自核验帧，两者同时可见才给出 `observed_distance`。`distance_after` 记录该帧已执行动作的距离反馈，等待观测的帧也可以产生新的 `observed_distance`。

在“视觉行动”中勾选“往返移动”可观察巡逻目标，勾选“四步相遇”可让身体每次推演四步，执行第一步后按新画面重算。切换任一选项会重置场景。相遇须经相机确认。也可用 [DSH 身体桥](../bridges/dsh/README.md) 设置 `policy="intercept"`，并用 `compare_current=true` 另跑一条独立的追踪轨迹。

下面的命令在第 7 帧隐藏目标，恢复后先等一次新观测，第 10 帧确认相遇。

```sh
python -m lingshu.world_video approach --target right --target-motion patrol --policy intercept --steps 10 --occlude 7
```

`intercept` 记录历史窗口、逐步预测依据、五种动作各自能看见的身体像素数，以及实际动作的逐项核验。`prediction` 和 `feedback` 仍对应原单步预测。精确相遇和尽快靠近的效果不同，工作台和命令行默认策略保持不变。[复测方法和逐项结果](testing/world-video-native/visual-intercept.md)

这个模拟使用已标定的固定俯视相机和同一高度的标记。遮挡通过在指定帧隐藏所选标记实现。`VideoWorld` 从像素检测框分配轨迹编号，`Camera3D.unproject` 把中心反投影到标记平面，`SevenLayerLoop` 以该轨迹为目标向模拟器发出动作。感知、行动反馈和预测核验共用该时刻的相机观测。这里的距离适用于此模拟平面。

每一步的 `marker_evidence` 会列出身体可见像素数和判定。绿色标记被金色边框遮住时，`possible_body_boxes` 只列出能解释可见像素的候选位置。即使只剩一个候选，身体仍记为未观测，控制器不会据此执行下一步。目标误差可以独立核验，身体距离必须等两者都可见。

默认 `--photometry exact` 使用精确配色。对带有轻微偏色或 JPEG 压缩的同一标定画面，可显式使用 `MarkerCamera(photometry="bounded")`。用 `python -m lingshu.world_video approach --photometry bounded --target-motion patrol --steps 10` 可查看模拟帧的证据。该选项只改变读图方式，不会给模拟帧添加噪声。详见[标记轮廓、色度与遮挡验证](testing/world-video-native/marker-sensor.md)。

## 轻量框选

**新视频首选「轻量6.3」**。打开本地视频后，在第一帧拖框，按住 Shift 可继续增加目标。点击“开始分析”，选择新会话文件。程序在本机 CPU 上运行，不会上传视频或在线下载模型。已有 V6.2 任务可选择「回退6.2」。演示按钮仍保留各自的原有模式。

源码安装用 `python -m pip install -e ".[video]"`。以下两条命令用同一段内置视频，分别创建会话和从已提交帧继续。运行时请从仓库根目录执行，首次试跑使用新文件名。

```sh
python -m lingshu.world_video analyze lingshu/world_video/assets/demo.avi lite63.sqlite --roi 216 126 48 48 --limit 81
python -m lingshu.world_video resume lite63.sqlite --source lingshu/world_video/assets/demo.avi
```

- 命令行指定 `--roi` 而未指定模式时，使用 `hex63-lite`。没有初始框时仍默认检测常见物体。Python 的 `session.analyze` 保留原默认值，框选请传 `mode="hex63-lite"`。
- 切换至 V6.2 时使用 `--mode hex62-lite` 和另一份 SQLite 文件。坐标是首帧原图上的整数像素，按左上角 x、y、宽、高排列。框需完整位于画面中，每条边至少 5 像素。
- 四版共享视觉骨干与基础目标记忆，V6.3 对已接纳的框修正位置、尺寸和置信度。打开旧会话会依照检查点识别版本，拒绝跨版本混跑。详见[实测记录](testing/world-video-native/hextrack-lite.md)。

更在意目标消失后仍然出框时，可以新建「复核6.4」会话。以下为源码版用法。

```sh
python -m lingshu.world_video analyze lingshu/world_video/assets/demo.avi lite64.sqlite --mode hex64-lite --roi 216 126 48 48 --limit 81
python -m lingshu.world_video inspect lite64.sqlite --summary
python -m lingshu.world_video inspect lite64.sqlite --frame 40
python -m lingshu.world_video resume lite64.sqlite --source lingshu/world_video/assets/demo.avi
```

某帧暂缓采信的候选记录在 `withheld`，可查看目标编号、候选框和原因。该候选不进入 `objects`，也不用于核验上一帧预测。短时保留的 `latent` 位置是估计值。汇总里的 `withheld` 按原因统计目标帧数，没有暂缓记录时省略。多目标撞框时，如果在附近重新测到独立且唯一的纹理峰，目标记录中的 `relocalization` 会保留原框、同框目标和峰值证据，汇总里的 `relocalized` 统计重定位次数。这些目标的 `score` 是纹理相似度。此模式仍可能错过可见目标，详见[复核依据、对照结果与局限](testing/world-video-native/hextrack-visibility.md)。

### 单目标长遮挡找回（实验）

“找回6.5”只接受一个初始框。它保留首帧和通过复核的外观，在连续低可信或身份偏离时尝试从别处重新定位。两个连续候选通过身份和几何检查后才会改变后续搜索位置。确认帧的 `relocalization.reason` 为 `confirmed_identity`，该帧的 `score` 为外观相似度。暂缓的 `unverified_identity` 候选仍可在 `withheld` 查看。

```sh
python -m lingshu.world_video analyze lingshu/world_video/assets/demo.avi lite65.sqlite --mode hex65-lite --roi 216 126 48 48 --limit 81
python -m lingshu.world_video resume lite65.sqlite --source lingshu/world_video/assets/demo.avi
```

首框在内部画面上短边小于 16、长边大于 128 或长短边比超过 3 时保留 V6.4 的判断。弱纹理可能无法启动额外检索。相似替身、非刚性变形和尺度突变仍可能导致持续拒绝或跟错。新版本检查点包含首框灰度缩略图，搜索期间还可能保留上一帧的缩小灰度图。请按源视频的敏感程度保管数据库。详见[逐段评测与边界](testing/world-video-native/hextrack-recovery.md)。

## 视频与会话

打开视频后按需要选择模式。

| 模式 | 适用输入 | 输出 |
|---|---|---|
| 轻量6.3（首选） | 首帧框选一个或多个目标 | 双路跟踪、目标框校正与置信度 |
| 复核6.4（可选） | 首帧框选一个或多个目标 | V6.3 候选的可见性复核、多目标冲突检查与暂缓原因 |
| 找回6.5（实验） | 首帧框选一个目标 | 身份复核、长遮挡重定位和搜索状态更新 |
| 回退6.2 | 兼容旧版轻量跟踪 | 同一双路跟踪器的原始输出 |
| 物体 | 自然画面 | NanoDet 的 80 类 COCO 常见物体及检测框，跨帧关联编号 |
| 框选 | 首帧上手动框选一个目标 | ViTTrack 的目标框、外观得分及暂时丢失状态 |
| 几何 | 单个红、绿或蓝色圆形、三角形、条纹 | 形状与颜色、坐标框；低信噪比或轮廓含混时可返回空观察 |
| 多图形 | 分开的红、绿或蓝色实心圆、三角形和竖条纹 | 每个图形的来源框、轮廓或条纹证据，关联编号与预测核验 |

用 `python -m lingshu.world_video analyze clip.avi figures.sqlite --mode shape-regions` 分析一段含多个图形的视频。每帧的 `shape_regions` 记录分析尺寸、未通过的候选和冲突，每个观测的 `shape_evidence` 记录支撑它的像素、几何拟合或条纹周期。点击目标可在右栏查看重合率或竖条数。判为几何图案只说明局部像素符合规则，例如袋面的三角印花也可能符合。小八边形、低饱和度和遮挡是已知难点。

原“几何”模式仍只读一个目标。仅当有一个位置和颜色都得到支持的强候选时，才会复核形状或过大的前景框。发生修正时同时保存原始判断、框和分数。详见[几何证据、对照和复跑](testing/world-video-native/shape-regions.md)。

框选模式允许快速移动的目标出现在搜索区边缘。候选得分较低时，工作台会对照首帧目标的纹理细节。如果候选区域明显更平滑，本帧记为暂时丢失，保留上一次确认的位置供后续搜索。

点击开始分析并选择会话数据库。暂停会提交当前批次。重新打开会话时，请选择内容相同的源视频。工作台通过 SHA-256 校验视频内容。界面中的绿色框是本帧观测，黄色十字是下一帧预报。选中目标后，黄色实线圈表示下一帧检测中心的经验误差范围。右栏把下步半径与上步核验分开显示。上步误差和半径都以像素为单位，旧记录缺少当时半径时只显示误差。中间丢帧或目标消失时，未验证项保持空。

未指定模板的目标会参考同类、同阶段近期已核验的误差。至少 24 次才可以校准，最多保留 256 次。右栏“同类”后的数字为本次使用的样本数。逐帧记录的 `radius_evidence` 保留原始半径、样本数、计算方法和取值依据。该圈只衡量下一次连续检测的偏差，目标换人或漏检时尤其要查看关联证据。详见[校准方法、反例与复测](testing/world-video-native/radius-calibration.md)。

工作台将保持位置（`hold`）、最近三步中位速度（`velocity`）、最近一步 75% 位移（`recent`）、灵枢世界图（`world`）、二阶有界加速度外推（`kinematic`）、阻尼速度（`damped`）、相机自运动补偿（`ego_hold` / `ego_kinematic`）以及按已验证误差加权的模型融合（`ensemble`）作为下一帧预测机制。分析时内置纯 CPU 稀疏光流 + RANSAC 相似变换估计帧间相机平移、缩放与面内旋转（保留显式排除区域，自动检测到大目标时比较全图与框外运动，证据不足则标为无效并回退单位矩阵，灰度状态随 SQLite 检查点保存），在镜头移动时同步补偿前景预测与遮挡潜态外推。连续观测积累三次误差后，才会依据已验证的误差选择其他预测；若提供来自时空记忆库的先验校准，则在首帧核验通过且实测优于保持位置时可提前切换。目标短暂消失时，工作台仅在 `latent` 中维护带指数阻尼与递增不确定半径的潜态期望（显式标记 `observed: false`，不编造未观测帧的已提交观测，桌面界面以珊瑚色虚线圈与标签区分于实线绿色观测框），并在多目标重叠或刚在另一可见目标旁消失时输出未标定的相对深度趋势与前后遮挡序（显式标记 `calibrated: false`）。首帧框选模式支持按住 `Shift` 拖拽追加多个目标框，并在纯 CPU 上通过受控线程池并发推理多个目标（输出与检查点同串行逐位一致）。每 48 帧重新建立一次局部世界图，历史观测逐帧保存在 SQLite 中。XY 为输入图像像素，视频没有提供深度或相机标定时不推断物理距离。

逐帧记录的 `camera.evidence` 给出支持范围和判定原因。遇到大面积自动检测框时，`comparison` 还列出候选轨迹、两种模型的支持数和选择结果。使用前先检查 `camera.valid`，内点比例高也可能只代表某个局部物体的运动。详见[相机估计规则与逐段实测](testing/world-video-native/camera-motion.md)。

有与 RGB 同步、同尺寸且已配准的单通道 16 位深度 PNG 时，可以只读复盘，例如 `python -m lingshu.world_video depth run.sqlite frame12.png --frame 12 --units-per-meter 1000`。示例使用毫米图，帧号从零开始。程序无法仅凭尺寸验证配准、单位或时刻。Python 逐帧接口支持传入以米为单位的 `depth_m`。报告 `registered_depth` 单列可见表面前向深度、重叠框的远近与冲突。它不会改写原有轨迹或遮挡判断。新多图形记录附带原图颜色采样，可排除条纹间的背景。缺少颜色采样的旧条纹记录不出深度。详见[深度条件、留空原因和实拍核验](testing/world-video-native/registered-depth.md)。

在“轨迹复盘”里选择目标编号，可以跳到首次、末次观测和已验证预测误差最大的帧，并查看由 `lingshu.world.physics` 对该轨迹连续观测段做相机补偿后的物理运动定律拟合（静止、匀速直线、匀加速、阻尼减速、平面圆周；提供 `--pixels-per-meter` 标定时支持真实重力抛体）。误差相同取最早一帧。列表显示这个编号首次出现以后缺少观测的连续区间，首尾帧均计入。可以跳到缺失起点，已有后续观测时也可以跳到重现帧。打开复盘时只读取当时已提交的记录，暂停会话追加新帧后可重新打开刷新。

在已分析且至少有两个目标的帧点击“比较关系推演”，选择接近或远离假设及预测帧数。两种预测都只使用起始帧及以前的数据。若主体从起点到目标帧持续被观测，面板也会显示目标帧的观测中心和原模型的像素误差。遇到观测中断、目标帧尚未提交或超出视频结尾时，面板显示相应状态。加入假设的推演始终标为未经验证。

## 命令行

从源码安装 `pip install -e ".[video]"` 后，在模式列表选“原生框选”，于首帧拖框后点击“开始分析”。这个实验模式在本机 CPU 上运行随包提供的六张自训模型图。每段视频只给一次目标框，后续位置由画面估计。目标长时间消失或重新入画时仍可能跟错。命令行可用 `--mode native` 分析，`--limit` 和 `resume` 支持保存进度及继续分析。v3 在新会话中优先使用 ONNX Runtime CPU，恢复时沿用创建会话的推理引擎。v1 和 v2 会话保留各自原来的定位规则。[训练与模型来源](../tools/world_video/training/README.md) · [实拍跟踪与消失测试](testing/world-video-native/README.md)

“长时框选”使用相同的六张自训图。画面明显变化后，它会用首帧目标和最近接受的外观重新寻找位置。两段新增长视频中，它在 `carchase` 多命中 1,013 帧，在 `dog` 少命中 55 帧，合计增加 54 个缺失误报。命令行使用 `--mode native-longterm`，首次分析用新的会话文件，`resume` 读取会话保存的模式。[长时模式实测](testing/world-video-native/README.md#长时框选-v4)

“遮挡核验”适用于更重视目标消失期间误报的视频。选中该模式并在首帧拖框后，工作台会用目标和周围背景的颜色区别复核后续观测。证据不足的帧会记录为未观测。两段新留出长视频上，缺失误报从长时框选的 3,302 帧降至 2,267 帧；VOT2018 短视频上的可见帧命中减少了 677 帧。命令行用 `--mode native-verified` 创建会话，暂停后可通过 `resume` 或工作台的“打开会话”继续。[遮挡、短时跟踪与 CPU 实测](testing/world-video-native/README.md#遮挡核验-v5)

```sh
python -m lingshu.world_video analyze input.mp4 native.sqlite --mode native --roi 100 80 60 50
python -m lingshu.world_video analyze input.mp4 longterm.sqlite --mode native-longterm --roi 100 80 60 50
python -m lingshu.world_video analyze input.mp4 verified.sqlite --mode native-verified --roi 100 80 60 50
# 多目标框选（可重复传入多个 --roi，每帧共享场景特征并分配稳定 T00001/T00002… 编号，可直接配合 simulate 与遮挡序）
python -m lingshu.world_video analyze input.mp4 multi.sqlite --mode native-verified --roi 40 80 48 64 --roi 180 60 44 58
# 闭环记忆核验与先验校准：把已提交残差、因果遮挡与物理定律拟合结果写入 SpacetimeMemoryEngine，并在后续会话冷启动时读取校准先验
python -m lingshu.world_video sync-memory verified.sqlite brain_memory.sqlite
python -m lingshu.world_video analyze next_clip.mp4 next.sqlite --mode native-verified --roi 90 70 55 50 --memory brain_memory.sqlite
# 物理运动定律拟合与多步外推核验（纯标准库，支持 --no-ego 与 --pixels-per-meter 标定）
python -m lingshu.world_video physics verified.sqlite --horizon 5
```

在解压目录运行。输入支持 OpenCV 随包 FFmpeg 可解码的视频。验收覆盖 AVI、WebM、Matroska 和 MP4。

```powershell
.\world-video.exe analyze "input.mp4" "scene.sqlite"
.\world-video.exe analyze "input.mp4" "target.sqlite" --mode target --roi 100 80 60 50 --limit 100
.\world-video.exe resume "target.sqlite" --source "input.mp4"
.\world-video.exe inspect "target.sqlite" --frame 75
.\world-video.exe review "scene.sqlite"
.\world-video.exe review "scene.sqlite" --track T00001
.\world-video.exe forecasts "scene.sqlite" --track T00001 --start 48 --end 60
.\world-video.exe export "target.sqlite" "observations.csv"
.\world-video.exe export "target.sqlite" "observations.jsonl"
.\world-video.exe export "target.sqlite" "visibility.events.jsonl"
.\world-video.exe simulate "scene.sqlite" 60 T00001 T00002 seek --horizon 5
```

第 n 帧对象的 `radius_px` 用于预测下一帧。`verified.radius_px` 是前一帧发出、本帧核验的半径。`verified.from_frame` 和 `verified.for_frame` 给出这两帧的编号。JSONL 保留完整记录。CSV 的误差列对应上一帧的预测，应与同一编号上一行连续帧的半径比较。

`sync-memory` 在同一份已提交快照里查找上一帧的同一编号，并用当时的预测与本帧实测复算误差。有核验记录却找不到原预测、类别不一致或数值矛盾时，计入 `unqualified_radius_checks`，不计入半径覆盖率、信息差或越界事件。旧会话缺少新增字段时沿用上一帧已存的半径。已经同步的快照仍按原键去重，已有记忆保持原样。

首次同步在同一读事务内按帧顺序扫描一次，保存最早的三组遮挡、两组前后顺序、误差最大的两次越界，以及最多三条物理拟合记录。重试命中字段完整的校准节点时直接返回原校准结果。旧节点字段不全时从会话再算一次，不覆盖旧记录。

新节点用 `mode_counts` 记录各预测方式有下一帧实测可对照的次数。读取多个会话的先验时，按各自的次数加权平均误差。缺少分组计数的旧节点仍用整个会话的核验数。覆盖率和半径缩放始终根据通过半径核验的样本加权。

CSV 和 JSONL 保留帧、观测、丢失和预测。以 `.events.jsonl` 结尾的导出仅记录可见类别的启用、撤回和变更，附来源帧及视频时间，可接 `dsh-memory` 的 `cg(op=state_event)`。原视频和数据库留在本机。模型得分是各自模型内部读数，跨模型不可直接比较。

`forecasts` 给出整段及各预测模式的平均像素误差，同时比较在同一批样本上沿用原位置的误差。`--start` 和 `--end` 指发出预测的帧号，含两端。评估第 60 帧发出的预测时，会读取已提交的第 61 帧。省略范围和轨迹参数可评估整段录像。[统计口径与复跑方法](visual_forecast_evaluation.md)

SQLite 每 12 帧提交一次，首帧立即提交。恢复时读取检查点并重建当前世界图，解码器按原顺序前进到已提交帧的末尾，只为新帧取出图像做推理。相同会话同时只允许一个分析写入者，可供其他进程读取。数据库完整性由 SQLite 事务和系统文件锁保障。正常退出再复制会话，活动数据库可能还有 WAL 同步文件。

## 从源码复建

在仓库根目录使用带 Tk 的 Python 3.12。首次准备会从 OpenCV Zoo 下载两个模型并核对 SHA-256，再用随仓实拍片段生成 108 帧的示例会话。可选的 `video-prepare` 在准备时将 NanoDet 的 16 处通道重排改为按通道索引读取，核对新文件的 SHA-256 后替换本地缓存。已有原版模型可离线转换。运行时只需 `video`，两版模型均可使用。

```powershell
python -m pip install -e ".[video,video-prepare]"
python tools/world_video/prepare_assets.py
python -m lingshu.world_video
```

构建 Windows 桌面包时，在同一环境执行下列命令。

```powershell
python -m pip install PyInstaller
python -m PyInstaller --noconfirm tools/world_video/world_studio.spec
```

验收代码在 `tools/world_video/acceptance.py`，带标注的 VOT 2016 视频可通过 `tools/world_video/fetch_vot.py` 按官方清单和校验值获取。运行目录需要独立会话文件。Windows 包内的 `验收报告.md` 记录测量口径、素材来源和剩余误差。模型、实拍示例、图标授权见 `lingshu/world_video/assets/NOTICE.txt`。
