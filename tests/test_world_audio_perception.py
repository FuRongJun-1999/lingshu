# -*- coding: utf-8 -*-
"""身体 WAV 感知：PCM 解析、静音分段、资源界限与 audio 模态闭环。"""
from __future__ import annotations

import math
import os
import subprocess
import struct
import sys
import wave

import pytest

from lingshu.core.core import SpacetimeMemoryEngine
from lingshu.vision import (
    AudioCodecUnavailable, AudioPerceptionError, analyze_audio, analyze_wav,
    ffmpeg_available, infer_audio_activity_period, perceive_wav, segment_audio_events,
)
from lingshu.vision import audio as audio_module


def _encode_sample(value: int, width: int) -> bytes:
    if width == 1:
        return bytes((value + 128,))
    return int(value).to_bytes(width, "little", signed=True)


def _write_wav(path, values, *, width=2, channels=1, rate=8000):
    """values 是逐帧 signed integer；每帧恰含 channels 个样本。"""
    data = b"".join(b"".join(_encode_sample(x, width) for x in frame) for frame in values)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(width)
        out.setframerate(rate)
        out.writeframes(data)
    return path


def _tone_and_silence(path):
    rate = 8000
    silence = [(0,)] * (rate // 5)
    tone = [(8192,)] * (rate * 3 // 5)
    tail = [(0,)] * (rate // 5)
    return _write_wav(path, silence + tone + tail, rate=rate)


def test_wav_features_include_rms_peak_activity_and_two_silence_intervals(tmp_path):
    path = _tone_and_silence(tmp_path / "source.wav")
    got = analyze_wav(path, window_ms=100, silence_dbfs=-45)

    assert got["format"] == "wav-pcm"
    assert got["duration_s"] == pytest.approx(1.0)
    assert got["sample_rate_hz"] == 8000 and got["channels"] == 1
    assert got["sample_width_bits"] == 16 and got["frames"] == 8000
    assert got["peak_dbfs"] == pytest.approx(-12.04, abs=0.03)
    assert got["rms_dbfs"] == pytest.approx(-14.26, abs=0.08)
    assert got["silence_ratio"] == pytest.approx(0.4)
    assert got["activity_ratio"] == pytest.approx(0.6)
    assert got["silence_interval_count"] == 2
    assert got["silence_intervals"] == [
        {"start_s": 0.0, "end_s": 0.2},
        {"start_s": 0.8, "end_s": 1.0},
    ]
    assert len(got["energy_envelope_dbfs"]) == 10
    assert not got["silence_intervals_truncated"]


def test_event_profile_turns_envelope_into_explainable_segments(tmp_path):
    path = _tone_and_silence(tmp_path / "profile.wav")
    features = analyze_wav(path, window_ms=100, silence_dbfs=-45)
    profile = segment_audio_events(features, silence_dbfs=-45)

    assert profile["segment_count"] == 3
    assert profile["segments"] == [
        {"kind": "silence", "start_s": 0.0, "end_s": 0.2, "mean_dbfs": -120.0},
        {"kind": "activity", "start_s": 0.2, "end_s": 0.8, "mean_dbfs": -12.04},
        {"kind": "silence", "start_s": 0.8, "end_s": 1.0, "mean_dbfs": -120.0},
    ]
    assert profile["resolution_s"] == pytest.approx(0.1)
    assert profile["approximate"] is False
    assert profile["segments_truncated"] is False




def _period_features(fronts, *, window_s=0.01, stride=1, duration_s=2.0, pulse_windows=2):
    size = int(math.ceil(duration_s / (window_s * stride)))
    envelope = [-120.0] * size
    for front in fronts:
        for pulse_index in range(front, min(front + pulse_windows, size)):
            envelope[pulse_index] = -10.0
    return {
        "duration_s": duration_s,
        "analysis_window_s": window_s,
        "energy_envelope_stride_windows": stride,
        "energy_envelope_dbfs": envelope,
    }


def test_activity_period_detects_stable_silence_to_activity_fronts():
    result = infer_audio_activity_period(_period_features([10, 60, 110, 160]))
    assert result["status"] == "periodic"
    assert result["period_s"] == pytest.approx(0.5)
    assert result["front_count"] == 4
    assert result["support_interval_count"] == 3
    assert result["support_ratio"] == 1.0
    assert result["resolution_s"] == pytest.approx(0.01)
    assert result["approximate"] is False


@pytest.mark.parametrize("window_s", [0.01, 0.1])
def test_period_accepts_exact_tolerance_in_window_units(window_s):
    features = _period_features([1, 6, 12, 17], window_s=window_s, pulse_windows=1)
    result = infer_audio_activity_period(features, tolerance=0.2)
    assert result["period_s"] == pytest.approx(5 * window_s)
    assert result["support_interval_count"] == 3
    assert infer_audio_activity_period(features, tolerance=0.199)["status"] == "not_periodic"


def test_period_ignores_activity_outside_recording():
    features = _period_features([4, 9, 14, 19], pulse_windows=1)
    features.update(duration_s=0.14, window_ms=10)  # 浮点除法 0.14 / 0.01 略大于 14
    result = infer_audio_activity_period(features)
    assert result["front_count"] == 2 and result["period_s"] is None
    assert segment_audio_events(features)["segment_count"] == 5


def test_activity_period_returns_reasons_for_insufficient_or_unstable_evidence():
    quiet = infer_audio_activity_period(_period_features([]))
    assert quiet["period_s"] is None and quiet["reason"] == "no_activity"
    sustained = _period_features([])
    sustained["energy_envelope_dbfs"] = [-10.0] * len(sustained["energy_envelope_dbfs"])
    no_front = infer_audio_activity_period(sustained)
    assert no_front["period_s"] is None and no_front["reason"] == "no_observed_fronts"
    leading_activity = _period_features([0, 50, 100, 150])
    leading_activity["energy_envelope_dbfs"][0] = -10.0
    sustained_start = infer_audio_activity_period(leading_activity)
    assert sustained_start["period_s"] is None
    assert sustained_start["front_count"] == 3, "录音首窗已活动时不得伪造 t=0 上升沿"
    two_fronts = infer_audio_activity_period(_period_features([10, 60]))
    assert two_fronts["period_s"] is None
    assert two_fronts["reason"] == "too_few_activity_fronts"
    irregular = infer_audio_activity_period(_period_features([10, 60, 110, 180]))
    assert irregular["status"] == "not_periodic"
    assert irregular["period_s"] is None
    assert irregular["reason"] == "intervals_not_stable"


def test_activity_period_rejects_downsampled_and_unresolvable_envelopes():
    coarse = infer_audio_activity_period(_period_features([10, 60, 110, 160], stride=2, duration_s=4.0))
    assert coarse["status"] == "insufficient_resolution"
    assert coarse["period_s"] is None
    short_period = infer_audio_activity_period(
        _period_features([1, 3, 5, 7], window_s=0.05, duration_s=0.6,
                         pulse_windows=1))
    assert short_period["reason"] == "period_below_four_windows"
    assert short_period["period_s"] is None


def test_activity_period_uses_actual_frame_aligned_window_seconds(tmp_path):
    rate = 11025
    pulse = 220
    samples = [0] * (rate * 2)
    for start in (rate // 10, rate // 10 + 5512, rate // 10 + 11024, rate // 10 + 16536):
        for index in range(start, min(start + pulse, len(samples))):
            samples[index] = 12000
    path = _write_wav(tmp_path / "period-11025.wav", [(v,) for v in samples], rate=rate)
    features = analyze_wav(path, window_ms=10, silence_dbfs=-45)
    assert features["analysis_window_frames"] == 110
    expected_window = 110 / rate
    assert features["analysis_window_s"] == pytest.approx(expected_window)
    result = infer_audio_activity_period(features)
    assert result["status"] == "periodic"
    assert result["period_s"] == pytest.approx(50 * expected_window, abs=expected_window)
    features["event_profile"] = segment_audio_events(features)
    features["activity_period"] = result
    assert "声学活动重复间隔约" in audio_module.format_audio_summary(features)


def test_perceive_audio_includes_only_stable_acoustic_period_in_summary(tmp_path):
    rate = 8000
    samples = [0] * (rate * 2)
    pulse_width = rate // 25
    for start_s in (0.1, 0.6, 1.1, 1.6):
        start = int(start_s * rate)
        for index in range(start, start + pulse_width):
            samples[index] = 12000
    path = _write_wav(tmp_path / "periodic-activity.wav", [(value,) for value in samples], rate=rate)
    engine = SpacetimeMemoryEngine(":memory:")
    result = engine.perceive_audio(path, window_ms=10, max_duration_s=3.0)
    period = result["features"]["activity_period"]
    assert period["status"] == "periodic"
    assert period["period_s"] == pytest.approx(0.5, abs=0.01)
    assert period["front_count"] == 4
    assert "声学活动重复间隔约 0.500 秒" in result["summary"]
    node = engine.store.get_node(result["node_id"])
    assert node.content == result["summary"]


def test_activity_period_rejects_real_downsampled_long_recording(tmp_path):
    rate = 8000
    zero_frames = b"\x00\x00" * (rate * 38 // 100)
    active_frames = struct.pack("<h", 12000) * (rate * 12 // 100)
    path = tmp_path / "long-periodic.wav"
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        for _ in range(242):
            writer.writeframesraw(zero_frames)
            writer.writeframesraw(active_frames)
    features = analyze_wav(path, window_ms=100)
    assert len(features["energy_envelope_dbfs"]) <= 1200
    assert features["energy_envelope_stride_windows"] > 1
    period = infer_audio_activity_period(features)
    assert period["status"] == "insufficient_resolution"
    assert period["period_s"] is None
    assert period["approximate"] is True


def test_activity_period_rejects_malformed_feature_mappings():
    with pytest.raises(ValueError, match="缺少字段"):
        infer_audio_activity_period({})
    bad = _period_features([10, 60, 110, 160])
    bad["energy_envelope_dbfs"][0] = float("nan")
    with pytest.raises(ValueError, match="有限实数"):
        infer_audio_activity_period(bad)


def test_event_profile_marks_downsampled_resolution_as_approximate(tmp_path):
    features = analyze_wav(_tone_and_silence(tmp_path / "coarse.wav"), window_ms=100)
    features["energy_envelope_stride_windows"] = 4
    profile = segment_audio_events(features)
    assert profile["resolution_s"] == pytest.approx(0.4)
    assert profile["approximate"] is True


def test_event_profile_validates_input_and_bounds_segments():
    with pytest.raises(ValueError, match="缺少字段"):
        segment_audio_events({})

    malformed = {
        "duration_s": 3.0,
        "window_ms": 10,
        "energy_envelope_stride_windows": 1,
        "energy_envelope_dbfs": [-120.0, float("nan")],
    }
    with pytest.raises(ValueError, match="有限实数"):
        segment_audio_events(malformed)

    noisy = {
        "duration_s": 3.0,
        "window_ms": 10,
        "energy_envelope_stride_windows": 1,
        "energy_envelope_dbfs": [-120.0 if i % 2 else 0.0 for i in range(200)],
    }
    profile = segment_audio_events(noisy)
    assert profile["segment_count"] == 200
    assert len(profile["segments"]) == 128
    assert profile["segments_truncated"] is True
    features = {
        "duration_s": 3.0, "sample_rate_hz": 8000, "channels": 1,
        "sample_width_bits": 16, "rms_dbfs": -20.0, "peak_dbfs": -12.0,
        "activity_ratio": 0.5, "silence_interval_count": 100,
        "event_profile": profile,
    }
    from lingshu.vision import format_audio_summary
    summary = format_audio_summary(features)
    assert "活动片段 100 段、静音片段 100 段" in summary
    assert "片段序列：" in summary
    assert "其余 192 段省略" in summary
    noisy["energy_envelope_dbfs"].append(0.0)
    features["event_profile"] = segment_audio_events(noisy)
    assert "活动片段 101 段、静音片段 100 段" in format_audio_summary(features)


def test_unsigned_pcm8_maps_every_code_to_signed_value():
    assert list(audio_module._pcm_samples(bytes(range(256)), 1)) == list(range(-128, 128))


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_supported_pcm_widths_are_decoded(width, tmp_path):
    scale = 1 << (8 * width - 1)
    sample = max(1, scale // 4)
    path = _write_wav(tmp_path / ("pcm-%d.wav" % width), [(sample,)] * 800,
                      width=width, rate=8000)
    got = analyze_wav(path)
    assert got["sample_width_bits"] == width * 8
    assert got["peak_dbfs"] == pytest.approx(-12.04, abs=0.04)
    assert got["rms_dbfs"] == pytest.approx(got["peak_dbfs"], abs=0.02)


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_pcm_extremes_in_short_final_stereo_window(width, tmp_path):
    limit = 1 << (8 * width - 1)
    tail = [(-limit, limit - 1), (-limit + 1, limit - 2), (-1, 1)]
    path = _write_wav(tmp_path / "tail.wav", [(0, 0)] * 10 + tail,
                      width=width, channels=2, rate=1000)
    features = analyze_wav(path, window_ms=10)
    energy = sum((x / limit) ** 2 for frame in tail for x in frame)
    assert features["energy_envelope_dbfs"] == [-120.0, round(10 * math.log10(energy / 6), 2)]
    assert features["rms_dbfs"] == round(10 * math.log10(energy / 26), 2)
    assert features["peak_dbfs"] == 0.0
    assert features["clipped_sample_ratio"] == round(2 / 26, 8)
    assert features["silence_intervals"] == [{"start_s": 0.0, "end_s": 0.01}]


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_silent_pcm_blocks_keep_last_sample_and_frame_count(width, tmp_path, monkeypatch):
    limit = 1 << (8 * width - 1)
    path = _write_wav(tmp_path / "impulse.wav", [(0,)] * 99 + [(-limit,)], width=width, rate=1000)
    monkeypatch.setattr(audio_module, "_PCM_BLOCK_BYTES", 25 * width)
    result = analyze_wav(path, window_ms=100)
    assert result["frames"] == 100 and result["rms_dbfs"] == -20.0
    assert result["clipped_sample_ratio"] == 0.01
    with pytest.raises(AudioPerceptionError, match="截断"):
        analyze_wav(path.read_bytes()[:-width])


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_pcm_native_byte_order_and_block_boundaries(width, tmp_path, monkeypatch):
    from types import SimpleNamespace

    limit = 1 << (8 * width - 1)
    values = [(-limit, limit - 1), (limit // 3, -1), (-limit // 7, 0)] * 37
    path = _write_wav(tmp_path / "blocks.wav", values, width=width, channels=2, rate=100)
    expected = analyze_wav(path, window_ms=1000)
    # Force many non-window-aligned blocks and a short final window.
    monkeypatch.setattr(audio_module, "_PCM_BLOCK_BYTES", 43)
    assert analyze_wav(path, window_ms=1000) == expected

    # wave.readframes swaps multi-byte samples on a big-endian host.
    big = SimpleNamespace(byteorder="big")
    monkeypatch.setattr(audio_module, "sys", big)
    monkeypatch.setattr(wave, "sys", big)
    assert analyze_wav(path, window_ms=1000) == expected
    with pytest.raises(AudioPerceptionError, match="截断"):
        analyze_wav(path.read_bytes()[:-1], window_ms=1000)


def test_stereo_clipping_is_reported_without_leaking_file_path(tmp_path):
    path = _write_wav(tmp_path / "private-name.wav", [(32767, -32768)] * 80,
                      width=2, channels=2, rate=8000)
    got = analyze_wav(path)
    assert got["channels"] == 2
    assert got["clipped_sample_ratio"] == 1.0
    assert "private-name.wav" not in repr(got)


def test_invalid_or_over_budget_wav_fails_before_memory_write(tmp_path):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not a wave file")
    with pytest.raises(AudioPerceptionError, match="WAV"):
        analyze_wav(bad)

    truncated = _tone_and_silence(tmp_path / "truncated.wav")
    truncated.write_bytes(truncated.read_bytes()[:-4])
    with pytest.raises(AudioPerceptionError, match="截断"):
        analyze_wav(truncated)

    short = _tone_and_silence(tmp_path / "long-enough.wav")
    engine = SpacetimeMemoryEngine(":memory:")
    before = engine.store.conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
    with pytest.raises(AudioPerceptionError, match="时长"):
        perceive_wav(engine, short, max_duration_s=0.5)
    after = engine.store.conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
    assert after == before, "资源预算拒绝前不应写入摘要节点"
    with pytest.raises(ValueError, match="silence_dbfs"):
        analyze_wav(short, silence_dbfs=1.0)


def test_perceive_wav_adds_only_audio_summary_to_memory(tmp_path):
    path = _tone_and_silence(tmp_path / "do-not-store-this-name.wav")
    engine = SpacetimeMemoryEngine(":memory:")
    result = engine.perceive_audio(path, importance=0.4)

    caps = engine.get_body_capabilities()
    assert caps["modalities"]["audio"] is True
    assert caps["audio"]["available"] is True
    assert caps["audio"]["compressed_decode"] == "ffmpeg-optional"
    assert caps["audio"]["transcription"] is False
    assert caps["audio"]["raw_audio_persisted"] is False
    assert "perceive_audio" in caps["tools"]
    assert result["status"] == "ok"
    assert result["raw_audio_stored"] is False
    assert result["node_id"]
    assert "do-not-store-this-name.wav" not in repr(result)
    node = engine.store.get_node(result["node_id"])
    assert node is not None and node.modality == "audio"
    assert "WAV 声学摘要" in node.content
    assert node.content == result["summary"]
    assert "活动片段 1 段、静音片段 2 段" in node.content
    assert "片段序列：静音 0.00–0.20秒" in node.content
    profile = result["features"]["event_profile"]
    assert profile["segment_count"] == 3
    assert profile["resolution_s"] == pytest.approx(0.1)
    assert profile["approximate"] is False
    assert "audio_summary" in node.tags




def test_empty_or_oversized_memory_wav_bytes_fail_closed():
    from lingshu.vision import AudioPerceptionError

    with pytest.raises(ValueError, match="bytes 不能为空"):
        analyze_wav(b"")
    with pytest.raises(AudioPerceptionError, match="64 MiB"):
        analyze_wav(bytes(64 * 1024 * 1024 + 1))


def test_memory_wav_bytes_match_file_analysis_and_reach_memory(tmp_path):
    wav_path = _tone_and_silence(tmp_path / "buffer-source.wav")
    payload = wav_path.read_bytes()
    from_path = analyze_wav(wav_path)
    from_bytes = analyze_wav(payload)
    from_view = analyze_wav(memoryview(payload))
    assert from_bytes == from_path == from_view

    engine = SpacetimeMemoryEngine(":memory:")
    result = engine.perceive_audio(payload)
    assert result["status"] == "ok"
    assert result["features"]["duration_s"] == pytest.approx(1.0)
    assert "buffer-source.wav" not in result["summary"]
    assert engine.store.get_node(result["node_id"]).modality == "audio"


def test_wav_stays_on_standard_library_path_without_ffmpeg(tmp_path, monkeypatch):
    wav_path = _tone_and_silence(tmp_path / "standard.wav")

    def forbidden(*args, **kwargs):
        pytest.fail("WAV input must not start the optional FFmpeg process")

    monkeypatch.setattr(audio_module.shutil, "which", lambda _: None)
    monkeypatch.setattr(audio_module.subprocess, "run", forbidden)
    features = analyze_audio(wav_path.read_bytes())
    assert features["decoded_from_compressed"] is False
    assert features["source_audio_format"] == "wav"


def test_compressed_audio_input_budget_and_path_policy_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(audio_module, "_MAX_COMPRESSED_INPUT_BYTES", 8)
    with pytest.raises(AudioPerceptionError, match="64 MiB"):
        analyze_audio(b"ID3" + b"oversized")
    with pytest.raises(AudioPerceptionError, match="本地文件"):
        analyze_audio("https://example.invalid/audio.mp3")
    with pytest.raises(AudioPerceptionError, match="扩展名"):
        analyze_audio(tmp_path / "playlist.m3u")


def test_compressed_audio_uses_bounded_ffmpeg_pipe_and_reaches_memory(tmp_path, monkeypatch):
    wav_path = _tone_and_silence(tmp_path / "decoded.wav")
    with wave.open(str(wav_path), "rb") as reader:
        decoded_pcm = reader.readframes(reader.getnframes())
    commands = []

    def fake_run(command, **kwargs):
        commands.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, stdout=decoded_pcm, stderr=b"")

    monkeypatch.setattr(audio_module.shutil, "which", lambda _: "ffmpeg-test")
    monkeypatch.setattr(audio_module.subprocess, "run", fake_run)
    compressed = b"ID3" + b"synthetic compressed payload"
    engine = SpacetimeMemoryEngine(":memory:")
    before = engine.store.conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
    result = engine.perceive_audio(compressed, max_duration_s=2.0, timeout_s=3.0)

    assert result["status"] == "ok"
    assert result["raw_audio_stored"] is False
    assert result["features"]["decoded_from_compressed"] is True
    assert result["features"]["decode_output_sample_rate_hz"] == 8000
    assert result["features"]["duration_s"] == pytest.approx(1.0)
    assert "压缩音频(mp3) 声学摘要" in result["summary"]
    assert engine.store.conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0] == before + 1
    command, kwargs = commands[0]
    assert command[command.index("-protocol_whitelist") + 1] == "pipe"
    assert command[command.index("-f") + 1] == "mp3"
    assert command[command.index("-t") + 1] == "2.000000"
    assert int(command[command.index("-fs") + 1]) <= 64 * 1024 * 1024
    assert kwargs["input"] == compressed and kwargs["timeout"] == 3.0
    assert kwargs["shell"] is False and kwargs["stderr"] == subprocess.DEVNULL
    assert "synthetic compressed payload" not in result["summary"]


def test_compressed_audio_missing_ffmpeg_fails_before_memory_write(monkeypatch):
    monkeypatch.setattr(audio_module.shutil, "which", lambda _: None)
    engine = SpacetimeMemoryEngine(":memory:")
    before = engine.store.conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
    with pytest.raises(AudioCodecUnavailable, match="可选 FFmpeg"):
        engine.perceive_audio(b"ID3synthetic")
    assert engine.store.conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0] == before
    with pytest.raises(AudioPerceptionError, match="识别"):
        analyze_audio(b"not a supported audio signature")


def test_compressed_audio_decoded_pcm_limit_fails_before_memory_write(monkeypatch):
    monkeypatch.setattr(audio_module.shutil, "which", lambda _: "ffmpeg-test")
    monkeypatch.setattr(audio_module, "_MAX_DECODED_PCM_BYTES", 2)
    monkeypatch.setattr(
        audio_module.subprocess, "run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 0, stdout=b"\x00\x00\x00\x00", stderr=b""),
    )
    engine = SpacetimeMemoryEngine(":memory:")
    before = engine.store.conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
    with pytest.raises(AudioPerceptionError, match="超过 64 MiB"):
        engine.perceive_audio(b"ID3synthetic")
    assert engine.store.conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0] == before


def test_compressed_audio_timeout_is_reported_without_memory_write(monkeypatch):
    monkeypatch.setattr(audio_module.shutil, "which", lambda _: "ffmpeg-test")

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(audio_module.subprocess, "run", timeout)
    with pytest.raises(AudioPerceptionError, match="超过时间限制"):
        analyze_audio(b"ID3synthetic", timeout_s=0.2)


@pytest.mark.skipif(not ffmpeg_available(), reason="optional FFmpeg is not installed")
def test_real_ffmpeg_mp3_round_trip_to_audio_memory(tmp_path):
    wav_path = _tone_and_silence(tmp_path / "input.wav")
    mp3_path = tmp_path / "input.mp3"
    encoded = subprocess.run(
        [audio_module.shutil.which("ffmpeg"), "-nostdin", "-hide_banner", "-loglevel", "error",
         "-y", "-i", str(wav_path), "-t", "1", "-c:a", "libmp3lame", "-b:a", "64k", str(mp3_path)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30, check=False, shell=False)
    if encoded.returncode != 0:
        pytest.skip("installed FFmpeg does not provide the test MP3 encoder")
    engine = SpacetimeMemoryEngine(":memory:")
    result = engine.perceive_audio(mp3_path, max_duration_s=2)
    assert result["status"] == "ok"
    assert result["features"]["decoded_from_compressed"] is True
    assert result["features"]["channels"] == 1
    assert result["features"]["sample_rate_hz"] == 8000
    assert mp3_path.name not in repr(result)
    assert engine.store.get_node(result["node_id"]).modality == "audio"


def test_perceive_wav_rejects_invalid_engine_before_reading(tmp_path):
    with pytest.raises(TypeError, match="add_perception"):
        perceive_wav(object(), tmp_path / "missing.wav")


def test_audio_public_import_does_not_load_numpy_or_pillow():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = r"""
import sys
sys.path.insert(0, sys.argv[1])
class DenyOptional:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "numpy" or fullname.startswith("numpy.") or fullname == "PIL" or fullname.startswith("PIL."):
            raise RuntimeError("optional image dependency was imported: " + fullname)
sys.meta_path.insert(0, DenyOptional())
from lingshu.vision import (analyze_wav, analyze_audio, decode_compressed_audio,
    ffmpeg_available, infer_audio_activity_period, perceive_audio_file, perceive_wav, segment_audio_events)
assert all(callable(item) for item in (analyze_wav, analyze_audio, decode_compressed_audio, infer_audio_activity_period, ffmpeg_available,
    perceive_audio_file, perceive_wav, segment_audio_events))
assert "numpy" not in sys.modules and "PIL" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-S", "-c", script, repo],
        cwd=repo, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
