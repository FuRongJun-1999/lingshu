# 身体音频感知 v0.5 · 活动周期估计

lingshu.vision.audio 提供 PCM WAV 声学分析、可选 FFmpeg 压缩音频适配和保守的声学活动周期估计，属于身体侧感知模块。它不转写内容、不推断说话人，也不把原始音频或输入路径写入灵枢记忆。

## Python 接入

SpacetimeMemoryEngine.perceive_audio 支持 WAV 文件路径或 WAV bytes-like 缓冲，无需临时文件；它也可通过可选 FFmpeg 解码常见压缩文件/bytes。perceive_audio_file(engine, source, ffmpeg="ffmpeg", ...) 显式调用统一入口。WAV 不需 FFmpeg；压缩输入在 FFmpeg 不可用时抛 AudioCodecUnavailable。

    from lingshu.core.core import SpacetimeMemoryEngine
    engine = SpacetimeMemoryEngine(":memory:")
    result = engine.perceive_audio("sample.wav")
    # Optional local FFmpeg for compressed formats: engine.perceive_audio("sample.mp3")
    assert result["raw_audio_stored"] is False

结果包含时长、采样率、声道、位深、RMS/峰值 dBFS、活动比例、削波比例、有界能量包络、静音区间、事件画像、activity_period 估计及摘要节点 id。摘要以 audio 模态、audio_summary 标签写入既有感知入口。

segment_audio_events(features, silence_dbfs=-45) 将能量包络分为按时间排序的活动和静音片段，每段附起止秒数和平均 dBFS。超过 1200 窗时，approximate=true 和 resolution_s 提示降采样后的时间精度。列表只保留前 128 段，超出时标记 segments_truncated=true。摘要按完整分段结果统计两类段数，列出前 8 段时间线和省略段数。

infer_audio_activity_period(features, silence_dbfs=-45, tolerance=0.2, min_fronts=4) 与分段共用录音范围内的分析窗，优先按帧数和采样率定位，保留末尾不足一窗的真实采样。它按窗数比较静音转为活动的间隔，偏差恰好等于容差时计入支持。默认至少需要 4 个上升沿、3 个稳定间隔，周期至少为 4 窗。证据不足或包络已降采样时，返回 period_s=null 和具体 reason。周期只描述声学活动的重复间隔，不能据此识别说话人、语义事件或音乐节拍。

## 支持和边界

- WAV：支持 8/16/24/32-bit、1–8 声道未压缩 PCM，无外部依赖；
- 可选压缩输入：MP3、M4A/MP4、AAC、OGG/Opus、FLAC、AIFF、WMA、WebM；需本机 FFmpeg；
- 默认最多分析 300 秒、64 MiB PCM 数据；时长上限可由调用方调整，最大 3600 秒；
- window_ms 范围为 10–1000；silence_dbfs 范围为 -120–0；
- FFmpeg 输入仅接受本地文件或 bytes-like 数据，使用已识别容器的 demuxer，经 stdin pipe 解码；不启用网络协议、不使用 shell、不写临时文件；
- 压缩输入与解码 PCM 均最多 64 MiB，默认最多 300 秒（可调至 3600 秒），解码超时默认 90 秒（最高 600 秒）；
- 损坏/截断数据、空音频、未知格式、超预算或不可用 FFmpeg 都显式失败；
- 失败发生在 add_perception 之前，不留下半截记忆节点；
- FFmpeg 解码为单声道 8 kHz、16-bit PCM；结果标记 source_audio_format 与 decoded_from_compressed；原始压缩字节和 PCM 不落盘；
- 原始音频不持久化，结果只包含确定性声学特征；
- 能量包络最多 1200 个窗口点，静音区间最多返回 64 段，超限明确标记截断。

## 复跑

    python -X utf8 -m pytest tests/test_world_audio_perception.py -q --no-header  # 含真实 FFmpeg MP3 往返；FFmpeg 缺失时跳过

测试使用合成 WAV 覆盖声学边界与记忆闭环、稳定/不规则/不足活动周期及 11,025 Hz 实际窗时长换算；另有真实 FFmpeg MP3 往返与 mock 解码失败路径。
