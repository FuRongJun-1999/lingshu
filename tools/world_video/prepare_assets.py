"""Fetch pinned OpenCV Zoo weights and build the portable demo session."""

import json
import shutil
import sqlite3
import sys
import tempfile
import urllib.request
from contextlib import closing
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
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
GATHER_SHA256 = "2a0be76aa72b09b20e56480df2d4a3ebfad871954cd421ab659647b2ac65f99d"


def _fold_channel_shuffles(graph):
    """Collapse the pinned graph's channel shuffles into whole-plane gathers."""
    import numpy as np
    import onnx

    tensors = {t.name: t for t in graph.initializer}
    for i in reversed(range(len(graph.node))):
        node = graph.node[i]
        if node.op_type != "Transpose" or list(node.attribute[0].ints) != [0, 2, 1, 3, 4]:
            continue
        before, after = graph.node[i - 1], graph.node[i + 1]
        shape = before.input[1]
        name = f"shuffle_{shape}"
        if name not in tensors:
            _, groups, channels, _, _ = onnx.numpy_helper.to_array(tensors[shape])
            order = np.arange(groups * channels, dtype=np.int64).reshape(groups, channels).T.ravel()
            tensors[name] = onnx.numpy_helper.from_array(order, name)
            graph.initializer.append(tensors[name])
        gather = onnx.helper.make_node("Gather", [before.input[0], name], after.output, axis=1)
        del graph.node[i - 1 : i + 2]
        graph.node.insert(i - 1, gather)


def _optimize_nanodet(source, output):
    import onnx

    model = onnx.load(source)
    _fold_channel_shuffles(model.graph)
    model.doc_string = "Lingshu replaced 16 Reshape-Transpose-Reshape channel shuffles with Gather."
    onnx.checker.check_model(model)
    onnx.save(model, output)
    if file_hash(output) != GATHER_SHA256:
        raise ValueError("SHA-256 mismatch for optimized NanoDet")


def main():
    with tempfile.TemporaryDirectory(dir=ASSETS) as staging:
        temp = Path(staging)
        for filename, upstream, expected in MODELS:
            target = ASSETS / filename
            cached = file_hash(target) if target.is_file() else None
            if filename == "nanodet.onnx" and cached == GATHER_SHA256:
                continue
            source = target
            if cached != expected:
                source = temp / filename
                with urllib.request.urlopen(MODEL_ROOT + upstream, timeout=90) as response:
                    with source.open("wb") as output:
                        shutil.copyfileobj(response, output)
                if file_hash(source) != expected:
                    raise ValueError(f"SHA-256 mismatch for {filename}")
            if filename == "nanodet.onnx" and find_spec("onnx") is not None:
                optimized = temp / "gather.onnx"
                _optimize_nanodet(source, optimized)
                source = optimized
            if source != target:
                source.replace(target)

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
