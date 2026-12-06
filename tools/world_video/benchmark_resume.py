"""Time a saved video session from resume to its first new observation and to EOF."""

import argparse
import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("paused", type=Path, help="existing paused session")
    parser.add_argument("output", type=Path, help="new database for this run")
    parser.add_argument("--implementation", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    implementation = args.implementation.resolve()
    sys.path.insert(0, str(implementation))
    from lingshu.world_video import session

    if Path(session.__file__).resolve().parents[2] != implementation:
        parser.error("imported lingshu from a different implementation")
    with closing(sqlite3.connect(args.paused.resolve().as_uri() + "?mode=ro", uri=True)) as source:
        args.output.touch(exist_ok=False)
        with closing(sqlite3.connect(args.output)) as target:
            source.backup(target)

    info = session.session_info(args.output)
    if info["last_frame"] < 0 or info["complete"]:
        parser.error("the snapshot must contain a paused, initialized session")
    first_seconds = None

    def progress(record, frame, total):
        nonlocal first_seconds
        if first_seconds is None:
            first_seconds = perf_counter() - start
            if record["n"] != info["last_frame"] + 1:
                raise RuntimeError("resume skipped or repeated a frame")

    start = perf_counter()
    finished = session.analyze(args.source, args.output, info["mode"], info["roi"], progress=progress)
    total_seconds = perf_counter() - start
    if not finished["complete"]:
        raise RuntimeError("session did not finish")
    records = hashlib.sha256()
    with closing(sqlite3.connect(args.output)) as con:
        count = 0
        for number, record in con.execute("SELECT n,record FROM frames ORDER BY n"):
            if number != count:
                raise RuntimeError(f"missing frame {count}")
            count += 1
            records.update(record.encode("utf-8") + b"\n")
        if count != finished["last_frame"] + 1:
            raise RuntimeError("frame count does not match the completed session")
        checkpoint = con.execute("SELECT checkpoint FROM session WHERE id=1").fetchone()[0]
    print(json.dumps(dict(mode=info["mode"], paused_after=info["last_frame"] + 1,
                          frames=finished["last_frame"] + 1, source_sha256=info["sha256"],
                          first_seconds=first_seconds, total_seconds=total_seconds,
                          records_sha256=records.hexdigest(),
                          checkpoint_sha256=hashlib.sha256(checkpoint.encode("utf-8")).hexdigest()), indent=2))


if __name__ == "__main__":
    main()
