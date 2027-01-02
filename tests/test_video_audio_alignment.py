"""Time alignment of real file formats, with deterministic synthetic sensor readings."""

from contextlib import closing
import hashlib
import json
import wave

import pytest

from lingshu.vision.audio import TimedAudio
from lingshu.world_video import session
from lingshu.world_video.__main__ import main


def pcm(path, samples):
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(8000)
        target.writeframes(samples)
    return path


def test_same_committed_rgb_depth_and_audio_timestamp_without_rewriting(tmp_path, capsys):
    np = pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")
    db = tmp_path / "record.sqlite"
    depth = tmp_path / "depth.png"
    image.fromarray(np.full((30, 40), 1750, np.uint16)).save(depth)
    wav = pcm(tmp_path / "sensor.wav", b"\0\0" * 1600 + b"\x00\x40" * 160)
    with closing(session.connect(db)) as con, con:
        meta = {"width": 40, "height": 30, "sha256": "a" * 64}
        con.execute("INSERT INTO session VALUES(1,?,2,'{}',1)", (session.encode(meta),))
        for n, stamp in enumerate((0.29999, 0.3, 0.32)):
            record = {"n": n, "time": stamp, "objects": [{"id": "chair", "box": [5, 5, 20, 15]}]}
            con.execute("INSERT INTO frames VALUES(?,?)", (n, session.encode(record)))
    before = db.read_bytes()
    cmd = ["depth", str(db), str(depth), "--frame", "1", "--units-per-meter", "1000"]
    assert main(cmd + ["--audio", str(wav), "--audio-start", "0.1"]) == 0
    result = json.loads(capsys.readouterr().out)
    audio = result.pop("audio")
    assert result == session.review_depth(db, 1, depth, 1000)
    assert result["surfaces"]["chair"]["z_m"] == 1.75
    assert audio["sha256"] == hashlib.sha256(wav.read_bytes()).hexdigest()
    assert audio["activity"] and (audio["first_sample"], audio["end_sample"]) == (1600, 1760)
    track = TimedAudio(wav, 0.1)
    assert not session.review_depth(db, 0, depth, 1000, audio=track)["audio"]["activity"]
    assert session.review_depth(db, 2, depth, 1000, audio=track)["audio"]["status"] == "outside_audio"
    assert main(cmd + ["--audio", str(wav)]) == 1
    assert main(cmd + ["--audio-start", "0.1"]) == 1
    assert db.read_bytes() == before


def test_missing_windows_and_unusable_timestamps_are_not_silence(tmp_path):
    wav = pcm(tmp_path / "long.wav", b"\x00\x40" * (8000 * 25))
    assert TimedAudio(wav, 1).at(0)["status"] == "outside_audio"
    assert TimedAudio(wav, 0).at(0.025)["status"] == "not_sampled"
    assert TimedAudio(wav, -0.04).at(0)["status"] == "measured"
    for bad in (float("nan"), float("inf"), True, None):
        with pytest.raises(ValueError):
            TimedAudio(wav, bad)
