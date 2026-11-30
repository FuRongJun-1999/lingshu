"""Fetch pinned OpenCV Zoo weights and build the portable demo session."""

import json
import shutil
import sqlite3
import sys
import tempfile
import urllib.request
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from lingshu.world_video.perception import ASSETS
from lingshu.world_video.session import analyze, encode, file_hash


MODEL_ROOT = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
    "48b10fa505aeb51fbd127fc60a5c660040e823b7/models/"
)
MODELS = (
    (
        "nanodet.onnx",
        "object_detection_nanodet/object_detection_nanodet_2022nov.onnx",
        "4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186",
    ),
    (
        "vittrack.onnx",
        "object_tracking_vittrack/object_tracking_vittrack_2023sep.onnx",
        "2990f0b7cd44d92afa48cd97db6de7be113fc1d9594fddb74e2725c10478e91d",
    ),
)


def main():
    with tempfile.TemporaryDirectory(dir=ASSETS) as staging:
        temp = Path(staging)
        for filename, upstream, expected in MODELS:
            target = ASSETS / filename
            if target.is_file() and file_hash(target) == expected:
                continue
            pending = temp / filename
            with urllib.request.urlopen(MODEL_ROOT + upstream, timeout=90) as response:
                with pending.open("wb") as output:
                    shutil.copyfileobj(response, output)
            if file_hash(pending) != expected:
                raise ValueError(f"SHA-256 mismatch for {filename}")
            pending.replace(target)

        source = ASSETS / "real-demo.avi"
        pending_db = temp / "example.sqlite"
        info = analyze(source, pending_db)
        if not info["complete"] or info["last_frame"] + 1 != info["advertised_frames"]:
            raise ValueError("Incomplete demo session")
        with closing(sqlite3.connect(pending_db)) as con:
            con.execute("PRAGMA journal_mode=DELETE")
            # Keep the bundled session usable after copying the assets to another machine.
            meta = json.loads(con.execute("SELECT info FROM session WHERE id=1").fetchone()[0])
            meta["source"] = source.name
            with con:
                con.execute("UPDATE session SET info=? WHERE id=1", (encode(meta),))
            con.execute("VACUUM")
        pending_db.replace(ASSETS / "example.sqlite")
        print(f"Models verified; prepared {info['last_frame'] + 1} demo frames.")


if __name__ == "__main__":
    main()
