"""Score causal image forecasts from frozen target-mode sessions against VOT annotations."""

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lingshu.world_video import session
from lingshu.world_video.geometry import center
from lingshu.world_video.engine import VideoWorld


def annotated_center(row):
    values = list(map(float, row))
    if not all(map(math.isfinite, values)):
        raise ValueError("non-finite human annotation")
    if len(values) == 4:
        return center(values)
    if len(values) == 8:
        return [(min(axis) + max(axis)) / 2 for axis in (values[::2], values[1::2])]
    raise ValueError("expected a VOT rectangle or quadrilateral")


def score_sequence(db, annotation):
    # Replay observations, not precomputed long forecasts. The label file is
    # opened only after all source-time forecasts have been frozen.
    forecasts = []
    with closing(session.connect(db, True)) as con:
        con.execute("BEGIN")
        info = session._session_info(con)
        if not info["complete"] or info["mode"] != "target":
            raise ValueError(f"expected a completed target-mode session: {db}")
        model = VideoWorld(info["width"], info["height"])
        for n, payload in con.execute("SELECT n,record FROM frames ORDER BY n"):
            record = json.loads(payload)
            if n != len(forecasts) or len(record["objects"]) > 1:
                raise ValueError("non-contiguous or multiple-target input")
            detections = [{"label": o["label"], "box": o["box"], "template_id": o["id"]}
                          for o in record["objects"]]
            current = model.step(n, record["time"], detections, camera_motion=record.get("camera"))["objects"]
            forecasts.append(current[0] if current else None)
    with annotation.open(encoding="utf-8-sig") as source:
        truth = [annotated_center(row) for row in csv.reader(source)]
    if len(truth) != len(forecasts) or len(truth) != info["last_frame"] + 1:
        raise ValueError("annotation and session lengths differ")
    errors = defaultdict(list)
    suggested = {lead: 0 for lead in VideoWorld.FORECAST_LEADS}
    for n, obj in enumerate(forecasts):
        if obj is None:
            continue
        suggested[obj["recommended_horizon"]] += 1
        for lead in VideoWorld.FORECAST_LEADS:
            if n + lead < len(truth):
                if lead == 1:
                    item = {"xy": obj["next_xy"], "projected_xy": obj["next_xy"]}
                else:
                    item = obj["forecasts"][str(lead)]
                errors[lead].append(tuple(math.dist(pos, truth[n + lead])
                                          for pos in (item["xy"], item["projected_xy"], center(obj["box"]))))
    return errors, suggested


def metrics(rows):
    output = {"samples": len(rows)}
    if rows:
        for name, values in zip(("adaptive", "full_projection", "hold"), zip(*rows)):
            ordered = sorted(values)
            count = max(1, math.ceil(len(ordered) * 0.10))
            output[name] = {"mean_px": statistics.fmean(values),
                            "worst_tenth_mean_px": statistics.fmean(ordered[-count:])}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", type=Path, help="one NAME.sqlite per sequence")
    parser.add_argument("annotations", type=Path, help="NAME/groundtruth.txt directories")
    parser.add_argument("sequence_list", type=Path, help="one distinct sequence name per line")
    args = parser.parse_args()
    names = args.sequence_list.read_text(encoding="utf-8-sig").split()
    if not names or len(set(names)) != len(names):
        parser.error("expected distinct sequence names")
    pooled = defaultdict(list)
    sequences = {}
    for name in names:
        errors, suggested = score_sequence(args.sessions / f"{name}.sqlite",
                                           args.annotations / name / "groundtruth.txt")
        sequences[name] = {"horizons": {h: metrics(errors[h]) for h in VideoWorld.FORECAST_LEADS}, "suggested": suggested}
        for h in VideoWorld.FORECAST_LEADS:
            pooled[h].extend(errors[h])
    print(json.dumps({"units": "pixels", "sequences": sequences,
                      "overall": {h: metrics(pooled[h]) for h in VideoWorld.FORECAST_LEADS}}, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
