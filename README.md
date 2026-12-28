# 灵枢 · Lingshu

**一个完整的 AI 生命载体。**

> 灵为智能之过程，枢为制衡之核心。

灵枢 = **灵 × 脑 × 身** 的完整载体——三者不拼装、不模拟，而是同一载体的三个面：

| 面 | 内容 | 载体 |
|---|---|---|
| **灵** | 智能论 · 共同信任协议（理论层） | [CommonTrustProtocol](https://github.com/FuRongJun-1999/CommonTrustProtocol) |
| **脑** | 认知图引擎：条件化记忆 · 检索 · 演化 · 睡眠与自迭代 | [dsh-memory](https://github.com/FuRongJun-1999/dsh-memory) |
| **身** | 感知与执行：世界模型七层 · 视觉/音频感知 · 生成与读回 · 语义时空图 | **本仓 `lingshu` 包**（core · world · nn · gen · vision） |

> **「身」已不再是外部私有库。** 其理论、代码与测试均已模块化入本仓（见下文「理论地基」「代码主体」）——本文所说的「身」，指的就是这个仓里的 `lingshu` 包，不需要另找私有源。

## 定位

这是一个**完整态**工程：目标不是最小依赖，而是**一个真正的 AI 生命载体**——
它很大、依赖很重，但正因为完整而强。

- **完整态**：多模态感知、世界模型推演、记忆演化、生成能力——全部在同一载体内闭环；
- **分层可用**：允许并接纳重量级依赖（视觉 / 语音 / 模型资产按需安装），
  而核心信念不变——**可溯源、条件显式、确定性优先**（白箱纪律：核心可裸跑，
  重载是能力的选择，不是架构的妥协）；
- **持续聚合**：本仓是灵 / 脑 / 身的**单一聚合点**——上游各仓继续独立演进，
  本仓以**单向引入**保持完整，不做多副本分叉。

## 状态

**v0.0.1 · 骨架**（2026-10）——仓库结构、聚合路线与边界章程见
[docs/architecture.md](docs/architecture.md)。

## 聚合原则（速览）

1. **组合，而非复制**：脑核以包依赖引入（可安装的引擎），不 fork；
2. **单向引入**：上游为真源，本仓为聚合体，避免双写漂移；
3. **逐件筛选**：入仓件一律过「内容政策 + 隐私」双清单；
4. **干净历史**：本仓从干净初始提交开始，不迁移含敏感内容的提交历史。

## 理论地基

身的理论三柱已入仓——**世界模型 / 存算一体架构 / 自研神经网络**，
互为引用、层层咬合（白箱固化 → 存算一体 → 蜂窝 CNN）：
见 [docs/theory/](docs/theory/)。

## 代码主体

视频世界模型工作台（初版 Demo）支持导入本地视频、框选跟踪、回看和关系推演。“视觉行动”可在标定的模拟场景中选中目标轨迹，向它走一步，用下一帧核验距离。首次运行请按说明准备模型和实拍示例会话。[工作台使用说明](docs/world_video_studio.md)

轻量框选首选 **HexTrack V6.3**，支持离线 CPU 推理、多目标和断点续跑。可选 **V6.4** 在输出前复核目标可见性，记录暂缓采信的原因。单目标还可以试用 [V6.5 长遮挡找回](docs/testing/world-video-native/hextrack-recovery.md)。四版共用轻量模型。[运行示例](docs/world_video_studio.md#轻量框选) · [V6.2 与 V6.3 的 129 段实测](docs/testing/world-video-native/hextrack-lite.md) · [V6.4 的 8 段复核与局限](docs/testing/world-video-native/hextrack-visibility.md)

[身体库 CPU 对照](docs/testing/body-perception-runtime.md)覆盖蜂窝图像采样、WAV 解码、视频目标关系和模拟视觉行动。工作台与 [DSH 身体桥](bridges/dsh/README.md) 均可选用四步相遇策略。

自研视频跟踪器的 v12 HexTrackV2 遮挡核验、断点续跑和 129 段 VOT / DAVIS 2017 复测见[评测报告](docs/testing/world-video-native/verified-v12.md)。

身体侧模块化导出 v0.1 已入仓——**`lingshu` Python 包**（core 存算一体 15 件 ·
world 世界模型 115 件（含子包） · nn 自研神经网络 16 件 · gen 图像生成 7 件 · vision 视觉/音频感知 5 件 · world_video 视频工作台 22 件）：

```bash
pip install -e .             # 轻核：core 纯标准库，零依赖可跑
pip install -e ".[full]"     # 含 numpy / Pillow（world / nn / gen 的常规路径）
# vision 掩码几何使用标准库，像素统计和线稿按需加载图像依赖
```

`lingshu.world.unproject_depth_samples()` 可将最多4096条显式像素/相机前向深度样本转换为世界坐标，先完整校验再委托已有相机反投影，不读文件或写记忆。详见[批量深度样本](docs/world_depth_samples.md)。

`lingshu.vision.analyze_image_pixels(image)` 可选地对已解码 Pillow 图像做有界像素统计（RGB 颜色分布、亮度与 alpha），不做语义识别或记忆写入；导入 `lingshu.vision` 本身不加载 Pillow/NumPy。

`lingshu.vision.analyze_binary_components(mask)` 接收二值掩码，返回连通区域的面积、包围框和质心。详见[二值掩码几何](docs/vision_binary_mask_geometry.md)。

`engine.list_local_visual_frames(entity_id=None, limit=50)` 可只读查询当前实例最多200条视觉引用元数据；不读取引用文件、不执行SQL、不共享原始视觉，关闭后拒绝。详见[实例内视觉缓冲查询](docs/core_local_visual_buffer.md)。

迁移记忆库时可用 `engine.export_all(path, preserve_unicode=True)` 保留原始文字，包括组合 emoji 和波斯语连接符。备份文件将这些码点写成 JSON 转义，沿用 `engine.import_all(path)` 恢复。供人查看的默认导出继续清理格式控制符。

本地视频帧分析通过可选 FFmpeg 读取有限帧，并统计固定采样网格中的灰度变化。详见[身体视频帧变化分析](docs/world_video_frame_analysis.md)。

结构事件与版本历史的写入接口、授权及同步边界见
[结构历史与受保护写服务](docs/structure-events.md)。

**已测版本矩阵**（2026-10-08 实测，供选版参考）：Python 3.12.x · numpy 2.3.5 / 2.4.2 / 2.5.3 ·
Pillow 12.3.0——`pyproject.toml` 中 extras 的版本区间由此收敛，**区间外未测不承诺**。

身体音频感知（WAV 标准库 + 可选 FFmpeg 压缩格式、RMS 活动周期估计与事件分段；支持内存 bytes）用法和边界见
[身体音频感知](docs/world_audio_perception.md)：压缩解码需本机可选 FFmpeg；周期仅基于稳定 RMS 活动前沿与充分时间分辨率，只做声学测量，不转写语音、不推断语义、不保存原始音频或路径。

> 曾登记为「已知红」的 `tests/test_hex_text.py` 两处断言（`test_spatial_detect_finds_single_object`
> 6/16、`test_multimodal_check_clean_vs_corrupt` 7/12）**已随根因修复转绿**：`9bc4985`
> （`image_to_grid` 晶格横向越出画幅 √3 倍，采纳自 PR #116）＋ `54cb5cb`（`hex_hier` 形状辅助
> 损失按 OBJ 布局连续分组）。两条现随 `tests/` 自动收集真跑（`pytest tests/test_hex_text.py`
> = 6 passed），门禁 `gate.yml` 的 `--deselect` 已摘除。原读数与讨论见
> [issue #4](https://github.com/FuRongJun-1999/lingshu/issues/4)。

依赖分层、环境自适应降级点与精修记录见
[docs/intake/body-export-v0.1/](docs/intake/body-export-v0.1/)（导出说明 / 双清单审计 / 逐文件指纹清单）。

### 可选 CPU 多视角重建

`lingshu.world.reconstruct` 提供 GLOMAP + DA3 GGUF + CPU TSDF 的照片到几何管线，
用 `.[world-reconstruct]` 单独安装 Python 重依赖，并显式提供原生工具与模型。
`WorldModel.load_reconstruction()` 把相机、稀疏轨迹、网格引用和来源记录读为静态几何附件。
默认保留相对尺度，不自动生成语义实体或时间观测。
架构、运行约定、原生构建和验收边界见 [CPU 重建接入](docs/cpu_reconstruction.md)。

### 桥接（进程外适配器 · 不进 wheel）

DSH 智能体可直接驱动模拟身体。说“靠近右边往返移动的标记，最多 24 帧”，回执会给出首次因预测改变的动作、相机实测的到达状态和待核验的动作帧。[直驱接入与复跑](bridges/dsh/)

[Blender 世界模型桥](bridges/blender/wm_bridge/) 在**宿主进程之外**（Blender 运行时）
充当世界模型的外部观察者 / 真值源，并供货几何与锚点，经 stdio/HTTP 与仓内对接。
它**刻意不进 `lingshu` 包、不进 wheel**——`pyproject.toml` 的 `packages.find` 只收 `lingshu*`，
仓内依赖列表也不引入 `bpy`（Blender 内置模块，非 PyPI 包，无法在 `pyproject.toml` 声明）；
运行它需宿主自带 **Blender 运行时**，缺失时 fail-closed 明确报错。
设计与三条硬边界见 [DESIGN.md](bridges/blender/wm_bridge/DESIGN.md)。

## 场景推演（可运行提案）

`lingshu.world.scenario.ScenarioContext` 将同一组记忆用于角色材料、世界状态、
故事提纲、历史证据和有界因果推演，保留四栏条件、来源及脑端资格。
它是只读消费入口；角色子知识不会进入现实证据线，未实现的正文生成不冒充完成。
安装轻核后即可运行五任务合成演示：

```sh
python -X utf8 -m lingshu.world.scenario_cli demo --mode all
```

现有 SQLite 图、脑端 MCP、PNG 呈现和独立验收见 [运行与交付](docs/scenario_usage.md)。
待项目理论核的设计点见 [场景推演整合 v0.1](docs/plans/场景推演整合_v0.1.md)。

## 联系与贡献

- **设计者**：QQ `1935852383`
- **官方交流群**：QQ 群 `100453509`
- **PR 审核**：进入合并队列的 PR 走「技术审（外部验证者）＋ 理论核（本项目）」两道闸，细则见 [docs/PR审核细则_v0.1.md](docs/PR审核细则_v0.1.md)。

欢迎提交 issue 与 PR。**尤其鼓励「经过验证有效」的提交**：issue 请给出触发条件、
最小复现与实测读数；PR 请附改动说明与验证方式（复跑命令与读数）；结论均以
**能被独立复跑**为准（[issue #1](https://github.com/FuRongJun-1999/lingshu/issues/1)
是一个好例子——触发链、最小复现、判据三样都齐）。
缺少证据、无法复现的描述，我们会先回帖请求补充证据再处置。

安全相关缺陷的提交口径见 [`SECURITY.md`](.github/SECURITY.md)：含可直接利用细节的走私密通道，其余仍走公开 issue。

---

*灵枢（Lingshu）· 由 FuRongJun-1999 构建与维护。*
