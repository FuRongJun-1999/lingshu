"""Score the camera used by objects mode on local TUM fr3 MCAP recordings.

Read Voxel51/TUM-RGBD .fo.mcap files (H.264 in display order, uint16 depth).
Prepare the usual video assets first. Offline dependencies in addition to the
video stack are mcap, mcap-protobuf-support and SciPy. No data downloads.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lingshu.world_video import session
from lingshu.world_video.engine import VideoWorld
from lingshu.world_video.perception import CameraMotionEstimator, ObjectDetector

WIDTH, HEIGHT = 640, 480
Y, X = np.mgrid[12:HEIGHT:24, 16:WIDTH:24]
PIXELS = np.stack([X.ravel(), Y.ravel()], axis=-1).astype(float)
POINTS = np.column_stack((PIXELS, np.ones(len(PIXELS))))


def _nearest(times, stamp):
    i = np.searchsorted(times, stamp)
    return min(range(max(0, i - 1), min(len(times), i + 1)), key=lambda j: abs(times[j] - stamp))


def _unpack(path, stream):
    from mcap.reader import make_reader
    from mcap_protobuf.decoder import DecoderFactory
    from scipy.spatial.transform import Rotation

    stamps, times, poses, depth_times, depths = [], [], [], [], []
    calibration = None
    topics = ["/rgb", "/depth", "/ground-truth", "/rgb-calibration"]
    with path.open("rb") as src, stream.open("wb") as dst:
        reader = make_reader(src, decoder_factories=[DecoderFactory()])
        for _, channel, message, value in reader.iter_decoded_messages(topics=topics):
            stamp = message.log_time / 1e9
            if channel.topic == "/rgb":
                if value.format != "h264":
                    raise ValueError("expected H.264")
                stamps.append(stamp)
                dst.write(value.data)
            elif channel.topic == "/rgb-calibration":
                if any(value.D) or (value.width, value.height) != (WIDTH, HEIGHT):
                    raise ValueError("expected undistorted 640 x 480 RGB")
                calibration = np.array(value.K).reshape(3, 3)
            elif channel.topic == "/depth":
                img = cv2.imdecode(np.frombuffer(value.data, np.uint8), cv2.IMREAD_UNCHANGED)
                if img is None or img.shape != (HEIGHT, WIDTH) or img.dtype != np.uint16:
                    raise ValueError("expected a 16-bit depth image")
                depth_times.append(stamp)
                depths.append(img[Y, X].ravel() / 5000.0)
            elif channel.topic == "/ground-truth":
                p, q = value.pose.position, value.pose.orientation
                poses.append((Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(), np.array([p.x, p.y, p.z])))
                times.append(stamp)
    if calibration is None or not stamps or not depths or not poses:
        raise ValueError("incomplete recording")
    return stamps, calibration, np.array(times), poses, np.array(depth_times), depths


def _projections(data):
    """Transport previous depth samples as static points. No input to the tracker."""
    stamps, k, times, poses, depth_times, depths = data
    rays = POINTS @ np.linalg.inv(k).T
    for i in range(1, len(stamps)):
        prev, now = stamps[i - 1], stamps[i]
        first, second = _nearest(times, prev), _nearest(times, now)
        depth = _nearest(depth_times, prev)
        if not 0 < now - prev <= 0.08 or abs(prev - depth_times[depth]) > 0.02:
            continue
        if max(abs(prev - times[first]), abs(now - times[second])) > 0.01:
            continue
        z = depths[depth]
        r0, p0 = poses[first]
        r1, p1 = poses[second]
        xyz = ((rays * z[:, None]) @ r0.T + (p0 - p1)) @ r1
        proj = xyz @ k.T
        uv = proj[:, :2] / np.where(proj[:, 2:] > 0.1, proj[:, 2:], 1.0)
        valid = (z > 0.4) & (z < 8) & (xyz[:, 2] > 0.4)
        valid &= (uv >= 0).all(axis=1) & (uv < [WIDTH, HEIGHT]).all(axis=1)
        if valid.sum() >= 40:
            yield i, valid, uv[valid].astype(np.float32)


def _observe(stream, frame_count, policy, *, on_objects=None):
    """Feed every decoded RGB frame in order, including unscorable pairs."""
    camera = CameraMotionEstimator()
    detector = ObjectDetector()
    world = VideoWorld(WIDTH, HEIGHT)
    cap = cv2.VideoCapture(str(stream))
    motions = []
    try:
        for i in range(frame_count):
            ok, frame = cap.read()
            if not ok or frame.shape != (HEIGHT, WIDTH, 3):
                raise ValueError(f"missing or invalid RGB frame {i}")
            if policy == "session":
                motion = session._camera_motion(camera, frame, world.tracks, i, "objects")
            else:
                boxes = [t["box"] for t in world.tracks.values() if "box" in t] if policy == "all" else []
                motion = camera.update(frame, exclude_boxes=boxes)
            row = world.step(i, i / 30.0, detector(frame), camera_motion=motion)
            if on_objects is not None:
                on_objects(row["objects"])
            motions.append(motion)
        if cap.read()[0]:
            raise ValueError("RGB has extra frames")
    finally:
        cap.release()
    return motions


def evaluate(path, policy):
    with tempfile.TemporaryDirectory() as folder:
        stream = Path(folder) / "rgb.h264"
        data = _unpack(path, stream)
        motions = _observe(stream, len(data[0]), policy)
    rows = []
    for i, valid, reference in _projections(data):
        motion = motions[i]
        projected = POINTS[valid] @ np.asarray(motion["matrix"]).reshape(2, 3).T
        err = np.median(np.linalg.norm(projected - reference, axis=1))
        hold = np.median(np.linalg.norm(PIXELS[valid] - reference, axis=1))
        rows.append((i, int(motion["valid"]), float(err), float(hold)))
    if not rows:
        raise ValueError(f"no scorable pairs in {path}")
    return rows


def summary(rows):
    _, valid, err, hold = np.asarray(rows).T
    return {
        "pairs": len(rows),
        "valid": int(valid.sum()),
        "mean_px": round(float(err.mean()), 5),
        "p95_px": round(float(np.percentile(err, 95)), 5),
        "over_3px": int((err > 3).sum()),
        "worse_than_hold_by_1px": int((err > hold + 1).sum()),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", type=Path, nargs="+")
    ap.add_argument("--policy", choices=("session", "all", "none"), default="session")
    ap.add_argument("--rows", action="store_true", help="include frame, valid, error and hold error")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    all_rows = []
    for item in args.inputs:
        samples = evaluate(item, args.policy)
        row = {"file": item.name, "policy": args.policy, **summary(samples)}
        if args.rows:
            row["rows"] = samples
        print(json.dumps(row, allow_nan=False), flush=True)
        all_rows.extend(samples)
    print(json.dumps({"file": "total", "policy": args.policy, **summary(all_rows)}, allow_nan=False))
