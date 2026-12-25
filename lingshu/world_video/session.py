"""Streaming video sessions with atomic SQLite frame/checkpoint commits."""

import csv
import hashlib
import heapq
import json
import math
import os
import sqlite3
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path

from lingshu.world import physics as world_physics
from lingshu.world.forecast_evaluation import ForecastComparison
from .engine import FORECAST_MODES, VideoWorld
from .geometry import MIN_TARGET_SIDE, MIN_VERIFIED_TARGET_SIDE, center

SCHEMA = 1
NATIVE_MODES = ("native", "native-longterm", "native-verified")
LITE_MODES = ("hex63-lite", "hex62-lite", "hex64-lite")
REGION_MODES = ("target", *NATIVE_MODES, *LITE_MODES)
MIN_INDEXED_RESUME = 96


def minimum_roi_side(mode):
    """新会话的框选下限与实际跟踪后端一致。"""
    if mode in LITE_MODES:
        return MIN_VERIFIED_TARGET_SIDE
    if mode == "native-verified":
        from .native_tracker import verified_v12_available

        if verified_v12_available():
            return MIN_VERIFIED_TARGET_SIDE
    return MIN_TARGET_SIDE


def __getattr__(name):
    # Preserve historical session imports without loading the camera stack for readers.
    if name in ("ObjectDetector", "RegionTracker", "shape_observations"):
        from . import perception

        return getattr(perception, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def file_hash(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


@contextmanager
def video_reader(path):
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"无法打开视频 {path}")
        yield cap
    finally:
        cap.release()


def connect(db, readonly=False):
    path = Path(db).resolve()
    if readonly:
        return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), timeout=10)
    # Refuse unrelated files before enabling WAL or creating application tables.
    names = {
        r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    if names and names != {"session", "frames"}:
        con.close()
        raise ValueError("所选数据库不是世界模型会话")
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=FULL")
    con.execute(
        "CREATE TABLE IF NOT EXISTS session(id INTEGER PRIMARY KEY CHECK(id=1),info TEXT NOT NULL,last_frame INTEGER NOT NULL,checkpoint TEXT NOT NULL,complete INTEGER NOT NULL DEFAULT 0)"
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS frames(n INTEGER PRIMARY KEY, record TEXT NOT NULL)"
    )
    con.commit()
    return con


def _lite_mode(checkpoint):
    """Both standalone releases used hex62-lite. Their checkpoint versions differ."""
    states = checkpoint.get("regions", [checkpoint.get("region")])
    if isinstance(states, list) and states and all(
        isinstance(item, dict) and item.get("version") == "hextrack-v63-kd63-b61cc6987c21"
        for item in states
    ):
        return "hex63-lite"
    return "hex62-lite"


def _session_info(con):
    row = con.execute("SELECT info,last_frame,complete FROM session WHERE id=1").fetchone()
    if not row:
        raise ValueError("会话尚无元数据")
    info = json.loads(row[0])
    if info.get("mode") == "hex62-lite" and row[1] >= 0:
        state = con.execute("SELECT checkpoint FROM session WHERE id=1").fetchone()[0]
        info["mode"] = _lite_mode(json.loads(state))
    return dict(info, last_frame=row[1], complete=bool(row[2]))


def session_info(db):
    with closing(connect(db, True)) as con:
        return _session_info(con)


def get_frame(db, number):
    with closing(connect(db, True)) as con:
        row = con.execute("SELECT record FROM frames WHERE n=?", (number,)).fetchone()
        return json.loads(row[0]) if row else None


def review_depth(db, number, image, units_per_meter):
    """Audit one committed frame with caller-aligned depth without modifying the session."""
    from .registered_depth import depth_report, measure_observations, read_depth_png

    if isinstance(number, bool) or not isinstance(number, int) or not 0 <= number < 2**63:
        raise ValueError("帧号须为非负整数")
    with closing(connect(db, True)) as con:
        con.execute("BEGIN")
        info = _session_info(con)
        row = con.execute("SELECT record FROM frames WHERE n=?", (number,)).fetchone()
        if not row:
            raise ValueError("该帧尚无记录")
        record = json.loads(row[0])
    if record["n"] != number:
        raise ValueError("帧号与记录不符")
    width, height = info["width"], info["height"]
    depth, digest = read_depth_png(image, width, height, units_per_meter)
    measured = measure_observations(depth, record["objects"], width, height)
    result = depth_report(record, measured)
    result.update(video_sha256=info["sha256"], depth_sha256=digest, units_per_meter=units_per_meter)
    return result


def get_frames(db, start, count):
    with closing(connect(db, True)) as con:
        rows = con.execute(
            "SELECT n,record FROM frames WHERE n>=? AND n<? ORDER BY n", (start, start + count)
        )
        return {n: json.loads(record) for n, record in rows}


def summary(db):
    frames=observed=unseen=verified=covered=0
    error=stationary_error=0.
    ids=set()
    withheld = {}
    relocalized = 0
    with closing(connect(db,True)) as con:
        for (line,) in con.execute("SELECT record FROM frames ORDER BY n"):
            row=json.loads(line)
            frames+=1
            observed+=len(row["objects"])
            for item in row.get("withheld", ()):
                reason = item["reason"]
                withheld[reason] = withheld.get(reason, 0) + 1
            unseen+=len(row["unseen"])
            for obj in row["objects"]:
                ids.add(obj["id"])
                if "relocalization" in obj:
                    relocalized += 1
                v=obj["verified"]
                if v:
                    verified+=1
                    covered+=int(v["inside"])
                    error+=v["error_px"]
                    stationary_error+=v["hold_error_px"]
    return dict(frames=frames,tracks=len(ids),observations=observed,unseen_track_frames=unseen,
                verified=verified,mean_error_px=error/verified if verified else None,
                mean_hold_error_px=stationary_error/verified if verified else None,
                empirical_coverage=covered/verified if verified else None,
                **({"withheld": withheld} if withheld else {}),
                **({"relocalized": relocalized} if relocalized else {}))


def review_tracks(db, track_id=None, *, stop=None):
    """Index observation gaps and verified one-frame errors in one committed snapshot."""
    with closing(connect(db, True)) as con:
        return _review_tracks(con, track_id, stop=stop)


def _review_tracks(con, track_id=None, *, stop=None):
    tracks = {}
    last_frame = -1
    for n, record in con.execute("SELECT n,record FROM frames ORDER BY n"):
        if stop and stop():
            raise InterruptedError("轨迹复盘已关闭")
        last_frame = n
        for obj in json.loads(record)["objects"]:
            eid = obj["id"]
            if track_id is not None and eid != track_id:
                continue
            if eid not in tracks:
                tracks[eid] = dict(label=obj["label"], first_frame=n, last_frame=n,
                                   observations=0, gaps=[], peak_error=None)
            track = tracks[eid]
            previous = track["last_frame"]
            if previous + 1 < n:
                track["gaps"].append(dict(start=previous + 1, end=n - 1, reappeared=n))
            track["last_frame"] = n
            track["observations"] += 1
            verified = obj["verified"]
            peak = track["peak_error"]
            if verified and (peak is None or verified["error_px"] > peak["error_px"]):
                track["peak_error"] = dict(frame=n, error_px=verified["error_px"])
    if track_id is not None and track_id not in tracks:
        raise ValueError(f"会话中没有目标 {track_id}")
    for track in tracks.values():
        if track["last_frame"] < last_frame:
            track["gaps"].append(dict(start=track["last_frame"] + 1, end=last_frame, reappeared=None))
    return dict(last_frame=last_frame, tracks=tracks)


def review_forecasts(db, track_id=None, *, start=0, end=None):
    """Compare stored forecasts issued in [start, end] to the next committed exposure."""
    if type(start) is not int or start < 0 or (end is not None and (type(end) is not int or end < start)):
        raise ValueError("预测起止帧必须是递增或相等的非负整数")
    with closing(connect(db, True)) as con:
        con.execute("BEGIN")
        return _review_forecasts(con, _session_info(con), track_id, start=start, end=end)


def _score_previous(scores, previous, objects, consecutive):
    for eid, forecast in previous.items():
        if consecutive and eid in objects:
            scores.verify(forecast["mode"], forecast["next_xy"],
                          center(forecast["box"]), center(objects[eid]["box"]))
        else:
            scores.miss(forecast["mode"], "unobserved")


def _review_forecasts(con, info, track_id=None, *, start=0, end=None):
    scores = ForecastComparison("pixels")
    last = info["last_frame"]
    if end is None:
        end = last
    if end > last or (start > last and not (start == 0 and last == -1)):
        raise ValueError("预测区间超出已提交的视频帧")

    previous = {}
    previous_frame = None
    for n, record in con.execute("SELECT n,record FROM frames WHERE n BETWEEN ? AND ? ORDER BY n",
                                 (start, min(end + 1, last))):
        objects = {o["id"]: o for o in json.loads(record)["objects"]
                   if track_id is None or o["id"] == track_id}
        _score_previous(scores, previous, objects, previous_frame == n - 1)
        previous = objects if n <= end else {}
        previous_frame = n

    # An exposure at the end of the requested window can still use its next frame.
    if previous:
        if previous_frame < last:
            reason = "unobserved"
        else:
            reason = "beyond_end" if info["complete"] else "pending"
        for forecast in previous.values():
            scores.miss(forecast["mode"], reason)


    if track_id is not None and not scores.groups:
        raise ValueError(f"指定预测区间内没有目标 {track_id}")
    return {"start_frame": start, "end_frame": end, "last_frame": last, "complete": info["complete"],
            "track": track_id, "group_by": "forecast_mode", **scores.report()}


def _invert_affine_2x3(mat):
    """Exact inverse of a 2D affine matrix [m00, m01, m02, m10, m11, m12]."""
    m00, m01, m02, m10, m11, m12 = [float(v) for v in mat]
    det = m00 * m11 - m01 * m10
    if not math.isfinite(det) or abs(det) < 1e-9:
        return None
    inv_det = 1.0 / det
    i00 = m11 * inv_det
    i01 = -m01 * inv_det
    i10 = -m10 * inv_det
    i11 = m00 * inv_det
    i02 = -(i00 * m02 + i01 * m12)
    i12 = -(i10 * m02 + i11 * m12)
    out = [i00, i01, i02, i10, i11, i12]
    return out if all(math.isfinite(v) for v in out) else None


def _compose_affine_2x3(a, b):
    """Return affine composition A(B(x)) for 6-element 2x3 matrices."""
    return [
        a[0] * b[0] + a[1] * b[3],
        a[0] * b[1] + a[1] * b[4],
        a[0] * b[2] + a[1] * b[5] + a[2],
        a[3] * b[0] + a[4] * b[3],
        a[3] * b[1] + a[4] * b[4],
        a[3] * b[2] + a[4] * b[5] + a[5],
    ]


def _apply_affine_2x3(mat, pt):
    x, y = float(pt[0]), float(pt[1])
    return (mat[0] * x + mat[1] * y + mat[2], mat[3] * x + mat[4] * y + mat[5])


def _fit_track_physics(segment, height, fps, *, horizon=5, pixels_per_meter=None):
    """Fit lingshu.world.physics motion laws to a contiguous track segment (fail-closed)."""
    n_pts = len(segment)
    first_n, last_n = segment[0][0], segment[-1][0]
    if n_pts < 4:
        return {
            "kind": "insufficient_samples",
            "reason": f"连续观测仅 {n_pts} 帧（至少需要 4 帧才做物理定律拟合）",
            "segment_frames": [first_n, last_n],
            "n_samples": n_pts,
            "calibrated": pixels_per_meter is not None,
            "units": "meters" if pixels_per_meter is not None else "pixels",
            "residual_rms": None,
            "residuals": {},
            "parameters": {},
            "ballistic_like": False,
            "predicted_world_xy": None,
        }

    scale_inv = (1.0 / float(pixels_per_meter)) if pixels_per_meter is not None else 1.0
    dt_fallback = 1.0 / max(1.0, float(fps))
    samples_y_up = []
    prev_t = None
    for idx, (fn, pts, wx, wy) in enumerate(segment):
        t = float(pts) if isinstance(pts, (int, float)) and math.isfinite(float(pts)) else fn * dt_fallback
        if prev_t is not None and t <= prev_t:
            t = prev_t + dt_fallback
        prev_t = t
        samples_y_up.append((t, (wx * scale_inv, (height - wy) * scale_inv, 0.0)))

    rel_gain = 1.6
    abs_tol = 1e-9
    calibrated = pixels_per_meter is not None
    if calibrated:
        cls = world_physics.classify(samples_y_up, gravity=world_physics.DEFAULT_G, up=1, rel_gain=rel_gain, abs_tol=abs_tol)
        best_kind = cls["kind"]
        best_model = cls["model"]
        reason = cls["reason"]
        residuals = {k: round(float(v), 6) for k, v in cls["residuals"].items()}
        best_r = float(best_model["residual_rms"])
    else:
        # Uncalibrated pixel trajectories: never assert metric g = 9.80665 m/s^2!
        models = {}
        raw_res = {}
        for kind in ("static", "uniform", "accelerated", "damped"):
            try:
                m = world_physics.fit_model(kind, samples_y_up, up=1)
                models[kind] = m
                raw_res[kind] = float(m["residual_rms"])
            except world_physics.PhysicsError:
                continue
        best_kind = "static"
        best_model = models["static"]
        best_r = raw_res["static"]
        reason = f"无标定像素轨迹：静止基线 rms={best_r:.4g}"
        if best_r > abs_tol:
            for kind in ("uniform", "accelerated"):
                if kind in raw_res and best_r > abs_tol and raw_res[kind] * rel_gain <= best_r:
                    best_kind, best_model, best_r = kind, models[kind], raw_res[kind]
                    reason = f"无标定像素轨迹：{kind} 残差 rms={best_r:.4g} 显著优于更简模型（>={rel_gain}x）"
                else:
                    break
            if "damped" in raw_res and best_r > abs_tol and raw_res["damped"] * rel_gain <= best_r:
                prev_kind = best_kind
                best_kind, best_model, best_r = "damped", models["damped"], raw_res["damped"]
                reason = f"无标定像素轨迹：阻尼减速 rms={best_r:.4g} 显著优于 {prev_kind}（>={rel_gain}x）"
        residuals = {k: round(float(v), 6) for k, v in raw_res.items()}

    # Also test 2D image-plane circular orbit (up=2 -> XY plane perpendicular to Z).
    try:
        circ = world_physics.fit_circular(samples_y_up, up=2)
        circ_r = float(circ["residual_rms"])
        residuals["circular"] = round(circ_r, 6)
        if best_r > abs_tol and circ_r * rel_gain <= best_r and abs(float(circ["omega"])) > 1e-3:
            best_kind = "circular"
            best_model = circ
            best_r = circ_r
            reason = f"平面圆周运动拟合 rms={circ_r:.4g} 显著优于直线/抛物模型（>={rel_gain}x）"
    except world_physics.PhysicsError:
        pass

    ballistic_like = best_kind == "projectile"
    if not calibrated and best_kind == "accelerated":
        ax, ay = float(best_model["a"][0]), float(best_model["a"][1])
        # In Y-up world coordinates, downward gravity means ay < 0 with small horizontal acceleration.
        if ay < -1.0 and abs(ax) <= 0.25 * abs(ay):
            ballistic_like = True

    params = {}
    for key in ("v0", "a", "k", "radius", "omega"):
        if key in best_model:
            val = best_model[key]
            if isinstance(val, (tuple, list)):
                params[key] = [round(float(x), 5) for x in val[:2]]
            else:
                params[key] = round(float(val), 5)

    t_last = samples_y_up[-1][0]
    t_future = t_last + float(horizon) * dt_fallback
    pred_world_xy = None
    try:
        pos_f, _ = world_physics.predict_at(best_model, t_future)
        pred_world_xy = [
            round(float(pos_f[0]) / scale_inv, 4),
            round(height - float(pos_f[1]) / scale_inv, 4),
        ]
    except world_physics.PhysicsError:
        pred_world_xy = None

    return {
        "kind": best_kind,
        "reason": reason,
        "segment_frames": [first_n, last_n],
        "n_samples": n_pts,
        "calibrated": calibrated,
        "units": "meters" if calibrated else "pixels",
        "residual_rms": round(best_r, 6),
        "residuals": residuals,
        "parameters": params,
        "ballistic_like": ballistic_like,
        "predicted_world_xy": pred_world_xy,
    }


def review_physics(
    db,
    track_id=None,
    *,
    ego_compensated=True,
    start=0,
    end=None,
    horizon=5,
    pixels_per_meter=None,
):
    """Fit lingshu.world.physics laws to committed video trajectories in one snapshot."""
    if type(start) is not int or start < 0 or (end is not None and (type(end) is not int or end < start)):
        raise ValueError("物理分析起止帧必须是递增或相等的非负整数")
    if type(horizon) is not int or not 1 <= horizon <= 60:
        raise ValueError("物理预测步数 horizon 必须在 1..60 之间")
    if pixels_per_meter is not None:
        if (
            type(pixels_per_meter) is bool
            or not isinstance(pixels_per_meter, (int, float))
            or not math.isfinite(float(pixels_per_meter))
            or float(pixels_per_meter) <= 0.0
        ):
            raise ValueError("pixels_per_meter 必须为有限正数")
    with closing(connect(db, True)) as con:
        con.execute("BEGIN")
        return _review_physics(
            con,
            _session_info(con),
            track_id,
            ego_compensated=ego_compensated,
            start=start,
            end=end,
            horizon=horizon,
            pixels_per_meter=pixels_per_meter,
        )


def _review_physics(
    con,
    info,
    track_id=None,
    *,
    ego_compensated=True,
    start=0,
    end=None,
    horizon=5,
    pixels_per_meter=None,
    on_frame=None,
):
    last = info["last_frame"]
    if end is None:
        end = last
    if end > last or (start > last and not (start == 0 and last == -1)):
        raise ValueError("物理分析区间超出已提交的视频帧")

    height = float(info.get("height", 1.0))
    fps = float(info.get("fps", 25.0))
    identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    world_from_frame = identity
    ego_active = False
    cam_epoch = 0
    ego_frames_used = 0
    current_segments = {}
    best_segments = {}
    labels_by_track = {}
    future_obs = {}

    query_end = min(end + horizon, last)
    for n, line in con.execute(
        "SELECT n, record FROM frames WHERE n BETWEEN ? AND ? ORDER BY n", (start, query_end)
    ):
        row = json.loads(line)
        if on_frame is not None:
            on_frame(n, row)
        pts = row.get("time")
        cam = row.get("camera") if ego_compensated else None
        broke_camera = False
        if ego_compensated and n > start:
            if isinstance(cam, dict) and cam.get("valid") and isinstance(cam.get("matrix"), list) and len(cam["matrix"]) == 6:
                inv = _invert_affine_2x3(cam["matrix"])
                if inv is not None:
                    world_from_frame = _compose_affine_2x3(world_from_frame, inv)
                    ego_frames_used += 1
                    ego_active = True
                elif ego_active:
                    world_from_frame = identity
                    ego_active = False
                    broke_camera = True
                    cam_epoch += 1
            elif isinstance(cam, dict) and ego_active:
                # Only split segments when valid camera tracking actually drops out (e.g. shot cut),
                # not when every frame is continuously unestimated (e.g. static featureless scenes).
                world_from_frame = identity
                ego_active = False
                broke_camera = True
                cam_epoch += 1

        for obj in row.get("objects", []):
            eid = obj["id"]
            if track_id is not None and eid != track_id:
                continue
            loc = center(obj["box"])
            wx, wy = _apply_affine_2x3(world_from_frame, loc)
            # The winning segment can end inside the fit window. Remember
            # its horizon sample even if the next segment is shorter.
            best = best_segments.get(eid)
            if best is not None and n == best[1][-1][0] + horizon:
                future_obs[eid] = (cam_epoch, wx, wy)
            if n > end:
                continue
            labels_by_track[eid] = obj["label"]
            segment = current_segments.get(eid)
            if segment is None or broke_camera or segment[-1][0] != n - 1:
                segment = current_segments[eid] = []
            segment.append((n, pts, wx, wy))
            # Longest wins, latest wins ties. A new end invalidates the
            # previous horizon sample, including when a segment grows.
            if best is None or len(segment) >= len(best[1]):
                best_segments[eid] = (cam_epoch, segment)
                future_obs.pop(eid, None)

    if track_id is not None and track_id not in labels_by_track:
        raise ValueError(f"指定区间内没有目标 {track_id}")

    tracks_out = {}
    for eid in sorted(labels_by_track):
        best_epoch, best_seg = best_segments[eid]
        fit = _fit_track_physics(
            best_seg, height, fps, horizon=horizon, pixels_per_meter=pixels_per_meter
        )
        target_frame = (best_seg[-1][0] + horizon) if best_seg else None
        future_check = None
        if target_frame is not None and fit["predicted_world_xy"] is not None:
            if target_frame > last:
                future_check = {"status": "beyond_end" if info["complete"] else "pending", "target_frame": target_frame}
            elif eid in future_obs:
                obs_epoch, obs_wx, obs_wy = future_obs[eid]
                if obs_epoch != best_epoch:
                    future_check = {"status": "camera_break", "target_frame": target_frame}
                else:
                    obs_w = (obs_wx, obs_wy)
                    err_px = math.dist(fit["predicted_world_xy"], obs_w)
                    hold_err_px = math.dist((best_seg[-1][2], best_seg[-1][3]), obs_w)
                    future_check = {
                        "status": "observed",
                        "target_frame": target_frame,
                        "error_px": round(err_px, 4),
                        "hold_error_px": round(hold_err_px, 4),
                    }
            else:
                future_check = {"status": "unobserved", "target_frame": target_frame}
        tracks_out[eid] = dict(
            label=labels_by_track[eid],
            horizon=horizon,
            future_check=future_check,
            **fit,
        )

    return {
        "start_frame": start,
        "end_frame": end,
        "last_frame": last,
        "complete": info["complete"],
        "track": track_id,
        "ego_compensated": bool(ego_compensated),
        "ego_frames_used": ego_frames_used,
        "calibrated": pixels_per_meter is not None,
        "units": "meters" if pixels_per_meter is not None else "pixels",
        "tracks": tracks_out,
    }


def _future_observation(con, number, end, source_id, info):
    if end > info["last_frame"]:
        return {"status": "beyond_end" if info["complete"] else "pending"}
    # A gap breaks the observed identity chain even if the ID reappears at the horizon.
    expected = number + 1
    for n, record in con.execute("SELECT n,record FROM frames WHERE n>? AND n<=? ORDER BY n", (number, end)):
        actor = next((o for o in json.loads(record)["objects"] if o["id"] == source_id), None)
        if n != expected or actor is None:
            break
        if n == end:
            return {"status": "observed", "observed_xy": center(actor["box"])}
        expected += 1
    return {"status": "unobserved", "missing_frame": expected}


def simulate(db, number, source_id, target_id, relation, horizon=5):
    if source_id == target_id or relation not in ("seek", "flee"):
        raise ValueError("请选择两个不同的目标和一种关系")
    with closing(connect(db, True)) as con:
        con.execute("BEGIN")
        info = _session_info(con)
        if number < 0 or number > info["last_frame"]:
            raise ValueError("推演起点必须是已提交的视频帧")
        model = VideoWorld(info["width"], info["height"])
        start = number - number % model.EPOCH
        last_projected = None
        for last_projected, line in con.execute(
            "SELECT n,record FROM frames WHERE n BETWEEN ? AND ? ORDER BY n",
            (start, number),
        ):
            obs = json.loads(line)["objects"]
            model.project(last_projected, obs)
        if last_projected != number:
            raise ValueError("起始帧缺少已提交的记录")
        if not {source_id, target_id} <= {r["id"] for r in obs}:
            raise ValueError("两个目标须在起始帧都有观测")
        hypothesis = {"source": source_id, "relation": relation, "target": target_id}
        response = model.graph.counterfactual(horizon=horizon, relations=[hypothesis])
        check = _future_observation(con, number, number + horizon, source_id, info)

    def xy(result):
        p = result["predictions"][source_id]["predicted"]
        return [round((p[0] - 1) / model.units, 3), round((p[2] - 1) / model.units, 3)]

    baseline = xy(response["baseline"])
    if check["status"] == "observed":
        check["error_px"] = math.dist(baseline, check["observed_xy"])
    return {
        "frame": number,
        "target_frame": number + horizon,
        "hypothesis": hypothesis,
        "baseline_xy": baseline,
        "baseline_check": check,
        "alternative_xy": xy(response["alternative"]),
        "verification": "unverified",
        "committed": False,
    }


def timestamp(cap, n, fps, previous):
    import cv2

    value = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
    if math.isfinite(value) and value >= 0 and (previous is None or value > previous):
        return value
    return 0.0 if previous is None else previous + 1 / fps


def _seek_checkpoint(cap, number, pts, digest):
    """Leave the decoder immediately after a verified intra-frame checkpoint."""
    import cv2

    try:
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, number):
            return False
        ok, frame = cap.read()
        return (
            ok
            and cap.get(cv2.CAP_PROP_POS_FRAMES) == number + 1
            and cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 == pts
            and hashlib.sha256(frame).hexdigest() == digest
        )
    except cv2.error:
        return False


@contextmanager
def writer_lock(db):
    path = Path(db).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path) + ".lock", "a+b") as handle:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("此会话已有分析任务") from exc
        else:
            import fcntl

            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("此会话已有分析任务") from exc
        yield


def _valid_box(box):
    if isinstance(box, (str, bytes)) or not hasattr(box, "__len__") or len(box) != 4:
        return False
    return all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
        for v in box
    )


def _normalize_rois(roi):
    """Normalize a single [x,y,w,h] box or a sequence of boxes for multi-target tracking."""
    if roi is None:
        return None, None, False
    if _valid_box(roi):
        box = list(roi)
        return [box], box, False
    if isinstance(roi, (list, tuple)) and roi and all(_valid_box(b) for b in roi):
        boxes = [list(b) for b in roi]
        if len(boxes) == 1:
            return boxes, boxes[0], False
        return boxes, boxes, True
    raise ValueError("框选模式需要 x,y,宽,高")


def _resolve_memory_engine(memory):
    """Accept an active SpacetimeMemoryEngine or open a SQLite path cleanly."""
    if isinstance(memory, (str, Path)):
        from lingshu.core.core import SpacetimeMemoryEngine

        return SpacetimeMemoryEngine(str(Path(memory).resolve())), True
    if hasattr(memory, "add_perception") and hasattr(memory, "store"):
        return memory, False
    raise TypeError("memory 必须是 SpacetimeMemoryEngine 实例或数据库路径")


def _sample_count(value):
    if type(value) is int and value > 0:
        return value
    if type(value) is float and value.is_integer() and value > 0:
        return int(value)
    return 0


def _recommended_mode(errors):
    motion = {k: v for k, v in errors.items() if k in FORECAST_MODES and k not in ("hold", "ensemble")}
    if "hold" in errors and motion:
        best = min(motion, key=motion.get)
        if motion[best] + 0.15 < 0.92 * errors["hold"]:
            return best
    return "hold"


def load_memory_priors(memory, *, mode=None):
    """Read verified forecast calibration priors from SpacetimeMemoryEngine."""
    engine, owned = _resolve_memory_engine(memory)
    try:
        nodes = engine.store.get_nodes_by_tag("forecast_calibration", limit=50)
        if not nodes:
            return None
        if mode:
            mode_tag = f"mode:{mode}"
            matched = [n for n in nodes if mode_tag in (n.tags or [])]
            if matched:
                nodes = matched
        means, counts = {}, {}
        coverage_mean = 0.0
        coverage_count = 0
        used = 0
        for node in nodes:
            coords = node.spatial_coordinates
            if not isinstance(coords, dict):
                continue
            verified = _sample_count(coords.get("verified"))
            if not verified:
                continue
            contributed = False
            errors = coords.get("mode_errors")
            # Pre-count receipts only recorded one weight for the entire session.
            samples = coords.get("mode_counts")
            if isinstance(errors, dict) and (samples is None or isinstance(samples, dict)):
                for name, value in errors.items():
                    if name not in FORECAST_MODES or type(value) not in (int, float):
                        continue
                    if not 0 <= value <= sys.float_info.max:
                        continue
                    count = verified if samples is None else _sample_count(samples.get(name))
                    if not count:
                        continue
                    # Weight each predictor by its own paired observations.
                    # The running mean avoids multiplying a large error by a count.
                    total = counts.get(name, 0) + count
                    old = means.get(name, 0.0)
                    means[name] = old + (value - old) * (count / total)
                    counts[name] = total
                    contributed = True
            cov = coords.get("empirical_coverage")
            if type(cov) in (int, float) and 0 <= cov <= 1:
                coverage_count += verified
                coverage_mean += (cov - coverage_mean) * (verified / coverage_count)
                contributed = True
            used += int(contributed)
        if not used:
            return None
        mode_errors = {k: round(means[k], 5) for k in sorted(means)}
        radius_scale = 1.0
        if coverage_count:
            radius_scale = round(max(0.80, min(1.45, 1.0 + 0.5 * (0.85 - coverage_mean))), 4)
        recommended = _recommended_mode(mode_errors)
        return {
            "mode_errors": mode_errors,
            "recommended_mode": recommended,
            "radius_scale": radius_scale,
            "sessions_used": used,
            "source": "spacetime_memory",
        }
    finally:
        if owned and hasattr(engine, "close"):
            engine.close()


def _checked_radius(previous, obj, frame):
    """Bind a verification to the radius issued before this observation, including old sessions."""
    evidence = obj["verified"]
    if not isinstance(evidence, dict) or previous is None or previous["label"] != obj["label"]:
        return None
    radius = previous.get("radius_px")
    recorded = evidence.get("error_px")
    for value in (radius, recorded):
        if type(value) not in (int, float) or not 0 <= value <= sys.float_info.max:
            return None
    # Older frames lack the three explicit receipt fields. Their same-track
    # predecessor still holds the original forecast and radius.
    for key, expected in (("from_frame", frame - 1), ("for_frame", frame),
                          ("previous_mode", previous["mode"]), ("radius_px", radius)):
        if key in evidence and (isinstance(evidence[key], bool) or evidence[key] != expected):
            return None
    error = math.dist(previous["next_xy"], center(obj["box"]))
    if not math.isclose(error, recorded, rel_tol=1e-12, abs_tol=1e-12):
        return None
    if evidence.get("inside") is not (error <= radius):
        return None
    return error, radius


def _memory_snapshot(con, info, session_key):
    """Score one ordered pass, retaining only the episodes that will be written."""
    verified = covered = unqualified = 0
    surprises = []
    occlusions = []
    overlaps = []
    seen_occ_pairs = set()
    seen_ov_pairs = set()
    scores = ForecastComparison("pixels")
    previous, last_frame = {}, None

    def collect(n, row):
        nonlocal previous, last_frame, verified, covered, unqualified
        objects = row["objects"]
        current = {obj["id"]: obj for obj in objects}
        consecutive = last_frame == n - 1
        _score_previous(scores, previous, current, consecutive)
        for obj in objects:
            if obj.get("verified") is None:
                continue
            issued = previous.get(obj["id"]) if consecutive else None
            pair = _checked_radius(issued, obj, n)
            if pair is None:
                unqualified += 1
                continue
            error, radius = pair
            verified += 1
            if error <= radius:
                covered += 1
            else:
                event = (error, n, obj["id"], obj["label"], radius)
                if len(surprises) < 2:
                    heapq.heappush(surprises, event)
                else:
                    heapq.heappushpop(surprises, event)
        previous, last_frame = current, n
        for eid, lat in (row.get("latent") or {}).items():
            if len(occlusions) == 3:
                break
            occ_by = lat.get("occluded_by")
            if occ_by and (occ_by, eid) not in seen_occ_pairs:
                seen_occ_pairs.add((occ_by, eid))
                occlusions.append((n, occ_by, eid, lat.get("gap_frames", 1)))
        for inter in row.get("interactions") or []:
            if len(overlaps) == 2:
                break
            if inter.get("relation") == "overlapping" and inter.get("front_id"):
                key = (inter["front_id"], inter["back_id"])
                if key not in seen_ov_pairs:
                    seen_ov_pairs.add(key)
                    overlaps.append((n, inter["front_id"], inter["back_id"], inter.get("overlap_iou", 0.0)))

    # Share a single ordered decode across physics, forecasts and events.
    phys = _review_physics(con, info, on_frame=collect)
    tracks = phys["tracks"]
    for forecast in previous.values():
        scores.miss(forecast["mode"], "beyond_end" if info["complete"] else "pending")

    fc = scores.report()
    overall = fc["overall"]
    coverage = (covered / verified) if verified else None
    mode_errors = {
        m: round(stats["mean_error"], 5)
        for m, stats in fc["by_group"].items()
        if stats["verified"] > 0 and stats["mean_error"] is not None
    }
    mode_counts = {m: fc["by_group"][m]["verified"] for m in mode_errors}
    if "hold" not in mode_errors and overall["mean_hold_error"] is not None:
        mode_errors["hold"] = round(overall["mean_hold_error"], 5)
        mode_counts["hold"] = overall["verified"]
    recommended = _recommended_mode(mode_errors)
    radius_scale = (
        round(max(0.80, min(1.45, 1.0 + 0.5 * (0.85 - coverage))), 4)
        if coverage is not None
        else 1.0
    )

    cal_coords = {
        "session_key": session_key,
        "mode": info["mode"],
        "frames": info["last_frame"] + 1,
        "tracks": len(tracks),
        "verified": verified,
        "mean_error_px": overall["mean_error"],
        "mean_hold_error_px": overall["mean_hold_error"],
        "skill_vs_hold": overall["skill_vs_hold"],
        "empirical_coverage": coverage,
        "unqualified_radius_checks": unqualified,
        "mode_counts": mode_counts,
        "mode_errors": mode_errors,
        "recommended_mode": recommended,
        "radius_scale": radius_scale,
    }
    return cal_coords, phys, occlusions, overlaps, surprises


def _calibration(engine, key):
    # Episodes share the key and their importance can change after recall.
    return next((node for node in engine.store.get_nodes_by_tag(key, limit=50)
                 if "forecast_calibration" in (node.tags or ())), None)


def _duplicate_receipt(key, node, coords):
    return {
        "session_key": key,
        "skipped_duplicate": True,
        "calibration_node_id": node.id,
        "episode_nodes": [],
        "info_gap_recorded": None,
        "empirical_coverage": coords["empirical_coverage"],
        "unqualified_radius_checks": coords["unqualified_radius_checks"],
        "recommended_mode": coords["recommended_mode"],
        "radius_scale": coords["radius_scale"],
    }


def sync_memory(db, memory, *, source="world_video"):
    """Commit verified video forecast residuals, causal occlusions, and surprise gap into SpacetimeMemoryEngine."""
    from lingshu.core.core import ConditionSpace

    db_path = Path(db).resolve()
    with ExitStack() as resources:
        with closing(connect(db_path, True)) as con:
            con.execute("BEGIN")
            info = _session_info(con)
            # 使用会话设置而不是文件名；复制或重试同一快照仍命中同一键。
            identity = {key: info.get(key) for key in
                        ("schema", "sha256", "mode", "roi", "priors", "last_frame")}
            encoded = json.dumps(identity, sort_keys=True, allow_nan=False, separators=(",", ":"))
            session_key = "wv2:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()
            engine, owned = _resolve_memory_engine(memory)
            if owned:
                resources.callback(engine.close)
            existing = _calibration(engine, session_key)
            if existing is not None:
                saved = existing.spatial_coordinates
                fields = ("empirical_coverage", "unqualified_radius_checks", "recommended_mode", "radius_scale")
                if isinstance(saved, dict) and all(k in saved for k in fields):
                    return _duplicate_receipt(session_key, existing, saved)

            # Keep metadata, forecast pairs and fitted tracks in the same read snapshot.
            cal_coords, phys, occlusions, overlaps, surprises = _memory_snapshot(con, info, session_key)

        # A different process may have synced during a long read. Old receipts
        # without all fields are reported from the snapshot, never rewritten.
        if existing is None:
            existing = _calibration(engine, session_key)
        if existing is not None:
            return _duplicate_receipt(session_key, existing, cal_coords)

        tracks = phys["tracks"]
        verified = cal_coords["verified"]
        coverage = cal_coords["empirical_coverage"]
        recommended = cal_coords["recommended_mode"]
        t_end = float(info["last_frame"]) / max(1.0, float(info.get("fps", 25.0)))
        cs = ConditionSpace(
            observation_position="world_video",
            observation_tool=f"world_video:{info['mode']}",
            time_window=(0.0, max(1.0, t_end)),
            existence_constraint=f"committed_frames<=0..{info['last_frame']}",
        )
        cal_text = (
            f"视频世界模型核验校准({info['mode']}, 帧数={info['last_frame'] + 1}, "
            f"已核验={verified}, 均误差={cal_coords['mean_error_px']}, "
            f"覆盖率={coverage}, 推荐模式={recommended})"
        )
        cal_node = engine.add_perception(
            content=cal_text,
            modality="text",
            spatial_coordinates=cal_coords,
            condition_space=cs,
            importance=0.8,
            tags=["world_video", "forecast_calibration", f"mode:{info['mode']}", session_key],
            entities=sorted(tracks)[:12] or None,
            skip_dedup=True,
            source=source,
        )
        episode_ids = []
        for n, front_id, back_id, gap_n in occlusions:
            ep = engine.add_perception(
                content=f"视频因果遮挡: 帧{n} {front_id} 遮挡 {back_id} (缺测={gap_n}帧)",
                modality="text",
                spatial_coordinates={"frame": n, "front_id": front_id, "back_id": back_id, "gap_frames": gap_n},
                condition_space=cs,
                importance=0.75,
                tags=["world_video", "video_episode", "occlusion", f"mode:{info['mode']}", session_key],
                entities=[front_id, back_id],
                skip_dedup=True,
                source=source,
            )
            episode_ids.append(ep.id)
        for n, front_id, back_id, ov_iou in overlaps:
            ep = engine.add_perception(
                content=f"视频前后遮挡序: 帧{n} {front_id} 位于 {back_id} 之前 (IoU={ov_iou:.3f}, uncalibrated)",
                modality="text",
                spatial_coordinates={"frame": n, "front_id": front_id, "back_id": back_id, "overlap_iou": ov_iou, "calibrated": False},
                condition_space=cs,
                importance=0.65,
                tags=["world_video", "video_episode", "depth_order", f"mode:{info['mode']}", session_key],
                entities=[front_id, back_id],
                skip_dedup=True,
                source=source,
            )
            episode_ids.append(ep.id)
        surprises.sort(reverse=True)
        for err_px, n, eid, label, rad_px in surprises:
            ep = engine.add_perception(
                content=f"视频预测越界异常，帧{n} 目标{eid}({label}) 误差={err_px}px > 帧{n - 1}发出的半径={rad_px}px",
                modality="text",
                spatial_coordinates={"frame": n, "from_frame": n - 1, "track_id": eid,
                                     "error_px": err_px, "radius_px": rad_px},
                condition_space=cs,
                importance=0.7,
                tags=["world_video", "video_episode", "forecast_surprise", f"mode:{info['mode']}", session_key],
                entities=[eid],
                skip_dedup=True,
                source=source,
            )
            episode_ids.append(ep.id)

        physics_laws = {}
        for eid, pinfo in sorted((phys.get("tracks") or {}).items()):
            kind = pinfo.get("kind")
            if not kind or kind == "insufficient_samples" or pinfo.get("n_samples", 0) < 6:
                continue
            physics_laws[eid] = kind
            if len(physics_laws) <= 3:
                ep = engine.add_perception(
                    content=(
                        f"视频物理规律拟合: 目标{eid}({pinfo['label']}) "
                        f"模型={kind} rms={pinfo['residual_rms']} "
                        f"(连续{pinfo['n_samples']}帧, ego_compensated={phys.get('ego_compensated')}, calibrated={pinfo['calibrated']})"
                    ),
                    modality="text",
                    spatial_coordinates={
                        "track_id": eid,
                        "kind": kind,
                        "residual_rms": pinfo["residual_rms"],
                        "n_samples": pinfo["n_samples"],
                        "parameters": pinfo["parameters"],
                        "ballistic_like": pinfo["ballistic_like"],
                        "calibrated": pinfo["calibrated"],
                        "ego_compensated": bool(phys.get("ego_compensated")),
                    },
                    condition_space=cs,
                    importance=0.72,
                    tags=["world_video", "video_episode", "physics_law", f"law:{kind}", f"mode:{info['mode']}", session_key],
                    entities=[eid],
                    skip_dedup=True,
                    source=source,
                )
                episode_ids.append(ep.id)

        gap_recorded = None
        if verified > 0 and coverage is not None:
            surprise_rate = max(0.0, min(1.0, 1.0 - coverage))
            gap_recorded = engine.record_info_gap(d_norm=round(surprise_rate, 6))
        return {
            "session_key": session_key,
            "skipped_duplicate": False,
            "calibration_node_id": cal_node.id,
            "episode_nodes": episode_ids,
            "info_gap_recorded": gap_recorded,
            "empirical_coverage": coverage,
            "unqualified_radius_checks": cal_coords["unqualified_radius_checks"],
            "recommended_mode": recommended,
            "radius_scale": cal_coords["radius_scale"],
            "physics_laws": physics_laws,
        }


def _camera_motion(camera, frame, tracks, number, mode):
    """Compare a fresh, dominant detection against the rest of the image."""
    if mode != "objects":
        boxes = [t["box"] for t in tracks.values() if "box" in t]
        return camera.update(frame, exclude_boxes=boxes)
    # A detection can be a static surface. Never mask the union of automatic
    # detections or use a latent (currently unobserved) box as a measurement.
    fresh = (
        (eid, t["box"])
        for eid, t in tracks.items()
        if "box" in t and t["path"] and t["path"][-1][0] == number - 1
    )
    eid, box = max(fresh, key=lambda pair: pair[1][2] * pair[1][3], default=(None, None))
    motion = camera.update(frame, foreground_box=box)
    if "comparison" in motion["evidence"]:
        motion["evidence"]["comparison"]["track"] = eid
    return motion


def analyze(source, db, mode="objects", roi=None, stop=None, progress=None, limit=None, *, priors=None, memory=None):
    with writer_lock(db):
        return _analyze(source, db, mode, roi, stop, progress, limit, priors=priors, memory=memory)


def _analyze(source, db, mode, roi, stop, progress, limit, *, priors=None, memory=None):
    import cv2
    from .perception import CameraMotionEstimator, ObjectDetector, RegionTracker, shape_observations

    source, db = Path(source).resolve(), Path(db).resolve()
    if mode not in ("objects", "shapes", "shape-regions", *REGION_MODES) or source == db:
        raise ValueError("无效的分析模式或会话路径")
    if mode in REGION_MODES:
        roi_boxes, stored_roi, is_multi = _normalize_rois(roi)
        if not roi_boxes:
            raise ValueError("框选模式需要 x,y,宽,高")
    else:
        roi_boxes, stored_roi, is_multi = None, (list(roi) if roi is not None else None), False
    if memory is not None and priors is None:
        priors = load_memory_priors(memory, mode=mode)
    settings = {
        "schema": SCHEMA,
        "sha256": file_hash(source),
        "mode": mode,
        "roi": stored_roi,
    }
    if priors is not None:
        settings["priors"] = priors
    cv2.setNumThreads(1)
    native = mode in NATIVE_MODES
    with ExitStack() as resources:
        readers = resources.enter_context(ExitStack())
        cap = readers.enter_context(video_reader(source))
        con = resources.enter_context(closing(connect(db)))
        decoder = resources.enter_context(
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="world-video-decode")
        ) if native else None
        total = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("无法读取视频帧率")
        ok, first = cap.read()
        if not ok:
            raise ValueError("没有可解码的视频帧")
        h, w = first.shape[:2]
        if mode in LITE_MODES:
            for x, y, width, height in roi_boxes:
                if (
                    any(int(v) != v for v in (x, y, width, height))
                    or min(x, y) < 0
                    or min(width, height) < minimum_roi_side(mode)
                    or x + width > w
                    or y + height > h
                ):
                    raise ValueError("轻量跟踪需要画面内的整数框，宽高至少 5 像素")
        indexed_mjpeg = (
            source.suffix.lower() == ".avi"
            and cap.get(cv2.CAP_PROP_BACKEND) == cv2.CAP_FFMPEG
            and cap.get(cv2.CAP_PROP_FOURCC) == cv2.VideoWriter_fourcc(*"MJPG")
        )
        info = dict(
            settings,
            source=str(source),
            fps=fps,
            width=w,
            height=h,
            advertised_frames=total,
        )
        with con:
            con.execute(
                "INSERT OR IGNORE INTO session VALUES(1,?,-1,'{}',0)", (encode(info),)
            )
        row = con.execute(
            "SELECT info,last_frame,checkpoint,complete FROM session"
        ).fetchone()
        stored, last, data, done = (
            json.loads(row[0]),
            row[1],
            json.loads(row[2]),
            row[3],
        )
        if stored.get("mode") == "hex62-lite" and last >= 0:
            stored["mode"] = _lite_mode(data)
        if any(stored.get(k) != v for k, v in settings.items()):
            raise ValueError("视频内容或分析设置与此会话不符，请选择新会话")
        if done:
            return session_info(db)
        world = VideoWorld(w, h, data.get("world"), priors=stored.get("priors"))
        camera = CameraMotionEstimator(data.get("camera"))
        target = None
        targets = None
        if mode == "target":
            if is_multi:
                saved_regions = data.get("regions")
                if saved_regions is not None and (
                    not isinstance(saved_regions, list) or len(saved_regions) != len(roi_boxes)
                ):
                    raise ValueError("多目标框选检查点与目标数量不符")
                targets = [
                    RegionTracker(box, saved_regions[idx] if saved_regions else None)
                    for idx, box in enumerate(roi_boxes)
                ]
            else:
                target = RegionTracker(roi_boxes[0], data.get("region"))
        if mode in LITE_MODES:
            from .hextrack import LiteTracker
            if mode == "hex64-lite" and is_multi:
                from .target_conflicts import resolve_conflicts, separate_targets

            prior = data.get("regions") if is_multi else [data.get("region")]
            if last < 0:
                prior = [None] * len(roi_boxes)
            elif (
                not isinstance(prior, list)
                or len(prior) != len(roi_boxes)
                or any(not isinstance(part, dict) or part.get("step") != last for part in prior)
            ):
                raise ValueError("轻量跟踪检查点与帧号或目标数量不符")
            active = [LiteTracker(box, mode, state) for box, state in zip(roi_boxes, prior, strict=True)]
            if mode == "hex64-lite":
                by_template = {f"T{i:05d}": tracker for i, tracker in enumerate(active, 1)}
            if is_multi:
                targets = active
            else:
                target = active[0]
        if native:
            from .native_tracker import NativeTracker, scene_features, scene_features_fast

            if is_multi:
                saved_regions = data.get("regions")
                if saved_regions is not None and (
                    not isinstance(saved_regions, list) or len(saved_regions) != len(roi_boxes)
                ):
                    raise ValueError("多目标原生跟踪检查点与目标数量不符")
                targets = [
                    NativeTracker(
                        box,
                        saved_regions[idx] if saved_regions else None,
                        longterm=mode == "native-longterm",
                        verify_identity=mode == "native-verified",
                    )
                    for idx, box in enumerate(roi_boxes)
                ]
            else:
                target = NativeTracker(
                    roi_boxes[0],
                    data.get("region"),
                    longterm=mode == "native-longterm",
                    verify_identity=mode == "native-verified",
                )

            # 同类跟踪器共享一份帧特征；历史检查点可能混用后端。
            tracker_group = targets if targets is not None else [target]
            needs_fast = any(tracker._v2 is not None for tracker in tracker_group)
            needs_legacy = any(tracker._v2 is None for tracker in tracker_group)

            def extract_native_features(frame):
                features = {}
                if needs_fast:
                    features[True] = scene_features_fast(frame)
                if needs_legacy:
                    features[False] = scene_features(frame)
                return features

            def read_native():
                ok, frame = cap.read()
                return ok, frame, extract_native_features(frame) if ok else None

        detector = ObjectDetector() if mode == "objects" else None
        if mode == "shape-regions":
            from .shape_regions import detect_shape_regions
        parallel_targets = (
            targets is not None
            and len(targets) >= 2
            and (
                (native and all(tracker._v2 is not None for tracker in targets))
                or mode in ("target", "hex64-lite")
            )
        )
        target_pool = (
            resources.enter_context(
                ThreadPoolExecutor(
                    max_workers=min(len(targets), 4),
                    thread_name_prefix="world-video-targets",
                )
            )
            if parallel_targets
            else None
        )
        if last >= 0:
            epoch = last - last % world.EPOCH
            for number, rec in con.execute(
                "SELECT n,record FROM frames WHERE n>=? AND n<=? ORDER BY n",
                (epoch, last),
            ):
                world.project(number, json.loads(rec)["objects"])
            remaining = last  # The initial read already consumed frame zero.
            digest = data.get("resume_frame_sha256")
            if indexed_mjpeg and last >= MIN_INDEXED_RESUME and isinstance(digest, str):
                if _seek_checkpoint(cap, last, data["time"], digest):
                    remaining = 0
                else:
                    # A failed seek may still move the decoder. Replay from a fresh reader.
                    readers.close()
                    cap = readers.enter_context(video_reader(source))
                    remaining = last + 1
            for _ in range(remaining):
                if stop and stop():
                    return session_info(db)
                if not cap.grab():
                    raise ValueError("视频提前结束，无法恢复此会话")
        n = last + 1
        saved = last
        previous = data.get("time")
        count = 0
        upcoming = None

        def flush(resume_frame=None):
            nonlocal saved
            state = {
                "world": world.state(),
                "region": target.state() if target else None,
                "camera": camera.state(),
                "time": previous,
            }
            if targets is not None:
                state["regions"] = [tracker.state() for tracker in targets]
            if resume_frame is not None:
                state["resume_frame_sha256"] = hashlib.sha256(resume_frame).hexdigest()
            changed = con.execute(
                "UPDATE session SET last_frame=?,checkpoint=? WHERE id=1 AND last_frame=?",
                (n - 1, encode(state), saved),
            )
            if changed.rowcount != 1:
                raise RuntimeError("另一进程已更新会话，请重新打开")
            con.commit()
            saved = n - 1

        while limit is None or count < limit:
            if stop and stop():
                break
            features = None
            if n == 0:
                frame = first
            else:
                if upcoming is None:
                    ok, frame = cap.read()
                else:
                    ok, frame, features = upcoming.result()
                if not ok:
                    if total and n < total:
                        raise ValueError(f"视频在第 {n} 帧中断，预期 {total} 帧")
                    if saved < n - 1 or (count == 0 and "resume_frame_sha256" in data):
                        flush()
                    with con:
                        con.execute(
                            "UPDATE session SET complete=1 WHERE last_frame=?", (n - 1,)
                        )
                    return session_info(db)
            if frame.shape[:2] != (h, w):
                raise ValueError("视频中途改变画幅")
            previous = timestamp(cap, n, fps, previous)
            # Capture belongs to the decoder only between submit and result.
            # Sample this frame's PTS first and join the reader before releasing it.
            if decoder is not None and (limit is None or count + 1 < limit):
                upcoming = decoder.submit(read_native)
            cam_motion = _camera_motion(camera, frame, world.tracks, n, mode)
            if native:
                if targets is not None:
                    shared_features = features if features is not None else extract_native_features(frame)
                    if target_pool is not None:
                        futures = [
                            target_pool.submit(
                                tracker.observe,
                                frame,
                                features=shared_features[tracker._v2 is not None],
                            )
                            for tracker in targets
                        ]
                        per_target = [fut.result() for fut in futures]
                    else:
                        per_target = [
                            tracker.observe(frame, features=shared_features[tracker._v2 is not None])
                            for tracker in targets
                        ]
                    readings = []
                    for idx, items in enumerate(per_target):
                        tid = f"T{idx + 1:05d}"
                        for item in items:
                            readings.append(dict(item, template_id=tid))
                else:
                    target_features = None if features is None else features[target._v2 is not None]
                    readings = target.observe(frame, features=target_features)
            elif targets is not None:
                if target_pool is not None:
                    futures = [target_pool.submit(tracker.observe, frame) for tracker in targets]
                    per_target = [fut.result() for fut in futures]
                else:
                    per_target = [tracker.observe(frame) for tracker in targets]
                readings = []
                for idx, items in enumerate(per_target):
                    tid = f"T{idx + 1:05d}"
                    for item in items:
                        readings.append(dict(item, template_id=tid))
            elif target:
                readings = target.observe(frame)
            elif detector:
                readings = detector(frame)
            elif mode == "shape-regions":
                readings, shape_audit = detect_shape_regions(frame)
            else:
                readings = shape_observations(frame)
            # A withheld hypothesis is auditable, but cannot verify a forecast,
            # update a trajectory, or masquerade as a measurement after resume.
            withheld = []
            if mode == "hex64-lite":
                if is_multi:
                    readings, duplicates = separate_targets(frame, readings, world.tracks, n, by_template)
                    readings, conflicts = resolve_conflicts(readings, world.tracks, n, roi_boxes)
                    withheld.extend(duplicates)
                    withheld.extend(conflicts)
                    for item in withheld:
                        by_template[item["suppressed"]].visibility.discard_conflict()
                measured = {r["template_id"] for r in readings}
                withheld.extend(
                    dict(tracker.rejection, suppressed=tid)
                    for tid, tracker in by_template.items()
                    if tracker.rejection is not None and tid not in measured
                )
            rec = world.step(n, previous, readings, camera_motion=cam_motion)
            if withheld:
                rec["withheld"] = withheld
            if mode == "shape-regions":
                rec["shape_regions"] = shape_audit
            con.execute("INSERT INTO frames VALUES(?,?)", (n, encode(rec)))
            n += 1
            count += 1
            if n % 12 == 0 or n == 1:
                flush()
            if progress:
                progress(rec, frame, total)
        if count and indexed_mjpeg and n - 1 >= MIN_INDEXED_RESUME:
            flush(frame)
        elif saved < n - 1:
            flush()
        return session_info(db)


def _csv_cell(value):
    """Keep session text literal when a spreadsheet opens the export."""
    if isinstance(value, str) and (
        value.startswith(("\t", "\r", "\n"))
        or value.lstrip().startswith(("=", "+", "-", "@", "＝", "＋", "－", "＠"))
    ):
        return "'" + value
    return value


def export(db, destination):
    db, destination = Path(db).resolve(), Path(destination).resolve()
    if db == destination or destination.suffix.lower() not in (".jsonl", ".csv"):
        raise ValueError("导出文件应为新的 CSV 或 JSONL 路径")
    info = session_info(db)
    # The stored path is provenance from the input database. Never resolve it.
    if Path(info["source"]) == destination:
        raise ValueError("导出路径与输入视频相同")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=destination.parent, prefix=".video-export-")
    try:
        with (
            os.fdopen(
                fd,
                "w",
                encoding="utf-8-sig"
                if destination.suffix.lower() == ".csv"
                else "utf-8",
                newline="",
            ) as out,
            closing(connect(db, True)) as con,
        ):
            csvout = csv.writer(out) if destination.suffix.lower() == ".csv" else None
            brain_events = destination.name.lower().endswith(".events.jsonl")
            visible = {}
            if brain_events:
                namespace = (
                    "video-"
                    + info["sha256"]
                    + "-"
                    + info["mode"]
                    + "-"
                    + str(info["roi"])
                )
            if csvout:
                csvout.writerow(
                    (
                        "frame",
                        "seconds",
                        "state",
                        "id",
                        "label",
                        "x",
                        "y",
                        "width",
                        "height",
                        "score",
                        "next_x",
                        "next_y",
                        "radius_px",
                        "mode",
                        "previous_error_px",
                    )
                )
            for (line,) in con.execute("SELECT record FROM frames ORDER BY n"):
                if brain_events:
                    frame = json.loads(line)
                    current = {obj["id"]: obj["label"] for obj in frame["objects"]}
                    for eid in sorted(visible.keys() | current.keys()):
                        before, after = visible.get(eid), current.get(eid)
                        if before != after:
                            event = {
                                "subject": namespace + "-" + eid,
                                "slot": "视频可见类别",
                                "old": before,
                                "new": after,
                                "kind": "retraction"
                                if after is None
                                else "enablement"
                                if before is None
                                else "migration",
                                "seq": frame["n"] + 1,
                                "evidence": f"frame {frame['n']}, t={frame['time']:.6f}s",
                            }
                            out.write(encode(event) + "\n")
                    visible = current
                    continue
                if not csvout:
                    out.write(line + "\n")
                    continue
                f = json.loads(line)
                prefix = [f["n"], f["time"]]
                for o in f["objects"]:
                    cells = prefix + [
                        "observed",
                        o["id"],
                        o["label"],
                        *o["box"],
                        o["score"],
                        *o["next_xy"],
                        o["radius_px"],
                        o["mode"],
                        (o["verified"] or {}).get("error_px"),
                    ]
                    csvout.writerow(map(_csv_cell, cells))
                for eid in f["unseen"]:
                    csvout.writerow(map(_csv_cell, prefix + ["unseen", eid]))
                if not f["objects"] and not f["unseen"]:
                    csvout.writerow(prefix + ["empty"])
        os.replace(name, destination)
    finally:
        Path(name).unlink(missing_ok=True)
