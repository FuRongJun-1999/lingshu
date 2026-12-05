"""Time a fresh native tracking session and verify it against VOT annotations."""

import argparse
import hashlib
import json
import runpy
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data", type=Path, help="directory with video/ and acceptance-reports/"
    )
    parser.add_argument(
        "output", type=Path, help="new directory for databases and report.json"
    )
    parser.add_argument(
        "--implementation",
        type=Path,
        default=ROOT,
        help="checkout or site-packages containing lingshu",
    )
    parser.add_argument(
        "--mode",
        choices=("native", "native-longterm", "native-verified", "vittrack", "nanotrack-v3"),
        default="native-longterm",
    )
    parser.add_argument("--sequences", nargs="+", default=["bag", "frisbee", "shaking"])
    args = parser.parse_args()
    if not (args.implementation / "lingshu" / "world_video").is_dir():
        parser.error("implementation must contain lingshu/world_video")
    names = [Path(name) for name in args.sequences]
    if len(set(names)) != len(names) or any(
        p.name != name or name in (".", "..", "")
        for p, name in zip(names, args.sequences, strict=True)
    ):
        parser.error("each sequence must be a unique file stem")
    implementation = args.implementation.resolve()
    sys.path.insert(0, str(implementation))
    import cv2

    from lingshu.world_video.geometry import iou
    from lingshu.world_video import session

    # Use the same scoring code even when timing a separately installed tracker.
    scoring = runpy.run_path(str(Path(__file__).with_name("acceptance.py")))
    read_annotations = scoring["_annotations"]
    polygon_iou = scoring["_polygon_iou"]

    if Path(session.__file__).resolve().parents[2] != implementation:
        parser.error("imported lingshu from a different implementation")
    external = args.mode in ("vittrack", "nanotrack-v3")
    options = {"tracker": args.mode} if external else {}
    mode = "target" if external else args.mode
    if external:
        from inspect import signature

        if "tracker" not in signature(session.analyze).parameters:
            parser.error(
                "the external comparison requires a checkout that provides the selected tracker"
            )
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    sequences = {}
    for name in args.sequences:
        video = args.data / "video" / (name + ".avi")
        labels = args.data / "acceptance-reports" / (name + ".txt")
        truth, polygons = read_annotations(labels)
        db = args.output / (name + ".sqlite")
        roi = truth[0].astype(int).tolist()

        start = perf_counter()
        decoded = 0
        with session.video_reader(video) as cap:
            while cap.read()[0]:
                decoded += 1
        decode_seconds = perf_counter() - start
        start = perf_counter()
        info = session.analyze(video, db, mode, roi, **options)
        seconds = perf_counter() - start
        if info["mode"] != mode or (external and info.get("tracker") != args.mode):
            raise RuntimeError(f"{name}: incorrect tracker")
        if (
            not info["complete"]
            or decoded != len(truth)
            or info["last_frame"] + 1 != decoded
        ):
            raise RuntimeError(
                f"{name}: incomplete session or annotation count mismatch"
            )

        records = hashlib.sha256()
        box_hits = polygon_hits = 0
        with closing(sqlite3.connect(db)) as con:
            count = 0
            for index, record in con.execute("SELECT n,record FROM frames ORDER BY n"):
                if index != count:
                    raise ValueError(f"{name}: missing frame {count}")
                count += 1
                records.update(record.encode("utf-8") + b"\n")
                objects = json.loads(record)["objects"]
                if index and objects:
                    box = objects[0]["box"]
                    box_hits += int(iou(box, truth[index]) >= 0.5)
                    if polygons is not None:
                        polygon_hits += int(polygon_iou(box, polygons[index]) >= 0.5)
            if count != decoded:
                raise ValueError(
                    f"{name}: frame record count differs from decoded count"
                )
            state = con.execute("SELECT checkpoint FROM session WHERE id=1").fetchone()[
                0
            ]
        sequences[name] = dict(
            frames=decoded,
            seconds=seconds,
            decode_seconds=decode_seconds,
            box_hits=box_hits,
            polygon_hits=polygon_hits if polygons is not None else None,
            video_sha256=info["sha256"],
            annotation_sha256=session.file_hash(labels),
            records_sha256=records.hexdigest(),
            checkpoint_sha256=hashlib.sha256(state.encode("utf-8")).hexdigest(),
        )
    result = dict(
        mode=args.mode,
        sequences=sequences,
        frames=sum(row["frames"] for row in sequences.values()),
        seconds=sum(row["seconds"] for row in sequences.values()),
        decode_seconds=sum(row["decode_seconds"] for row in sequences.values()),
    )
    (args.output / "report.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
