"""Compare new-session video sync with each checkout on PYTHONPATH."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
from statistics import median
import tempfile
import time
import tracemalloc

from lingshu.core.core import SpacetimeMemoryEngine
from lingshu.world_video import session


def make_clip(db, frames=1800):
    info = dict(schema=1, sha256="0" * 64, mode="objects", roi=None, source="fixture.avi",
                fps=30, width=320, height=240, advertised_frames=frames)
    with closing(session.connect(db)) as con, con:
        con.execute("INSERT INTO session VALUES(1,?,?,'{}',1)", (session.encode(info), frames - 1))
        for n in range(frames):
            objects = []
            for index in range(3):
                step = (n + index) % 20
                if step >= 16:
                    continue
                x = step * 4
                objects.append(dict(id=str(index), label="block", box=[x, 20 * index, 10, 10],
                                    mode="hold", next_xy=[x + 5, 20 * index + 5], radius_px=3,
                                    verified={"error_px": 4, "inside": False} if step and n else None))
            row = dict(n=n, time=n / 30, objects=objects)
            con.execute("INSERT INTO frames VALUES(?,?)", (n, session.encode(row)))


def measure(db, trace=False):
    with closing(SpacetimeMemoryEngine(":memory:")) as memory:
        if trace:
            tracemalloc.start()
        try:
            start = time.process_time_ns()
            receipt = session.sync_memory(db, memory)
            ms = (time.process_time_ns() - start) / 1e6
            peak = tracemalloc.get_traced_memory()[1] if trace else None
        finally:
            if trace:
                tracemalloc.stop()
        if receipt["skipped_duplicate"]:
            raise RuntimeError("expected a fresh memory store")
        start = time.process_time_ns()
        duplicate = session.sync_memory(db, memory)
        retry_ms = (time.process_time_ns() - start) / 1e6
        if not duplicate["skipped_duplicate"] or duplicate["calibration_node_id"] != receipt["calibration_node_id"]:
            raise RuntimeError("duplicate did not return the original calibration")
        nodes = memory.store.get_nodes_by_tag(receipt["session_key"], limit=50)
        by_id = {node.id: node for node in nodes}
        records = []
        for key in [receipt["calibration_node_id"], *receipt["episode_nodes"]]:
            node = by_id[key]
            coords = dict(node.spatial_coordinates)
            coords.pop("mode_counts", None)  # Additional metadata on new receipts.
            records.append([node.content, coords])
        data = json.dumps(records, sort_keys=True, allow_nan=False).encode()
        return ms, peak, hashlib.sha256(data).hexdigest(), retry_ms


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "session.sqlite"
        make_clip(db)
        _, _, expected, _ = measure(db)
        runs = [measure(db) for _ in range(5)]
        traced = measure(db, trace=True)
        if any(run[2] != expected for run in [*runs, traced]):
            raise RuntimeError("inconsistent memory outputs")
        print(json.dumps(dict(median_cpu_ms=round(median(run[0] for run in runs), 3),
                              retry_cpu_ms=round(median(run[3] for run in runs), 3),
                              peak_traced_bytes=traced[1], records_sha256=expected)))
