"""Streaming video sessions with atomic SQLite frame/checkpoint commits."""

import csv
import hashlib
import json
import math
import os
import sqlite3
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path

from lingshu.world.forecast_evaluation import ForecastComparison
from .engine import VideoWorld
from .geometry import MIN_TARGET_SIDE, MIN_VERIFIED_TARGET_SIDE, center

SCHEMA = 1
NATIVE_MODES = ("native", "native-longterm", "native-verified")
REGION_MODES = ("target", *NATIVE_MODES)
MIN_INDEXED_RESUME = 96


def minimum_roi_side(mode):
    """新会话的框选下限与实际跟踪后端一致。"""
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


def _session_info(con):
    row = con.execute("SELECT info,last_frame,complete FROM session WHERE id=1").fetchone()
    if not row:
        raise ValueError("会话尚无元数据")
    return dict(json.loads(row[0]), last_frame=row[1], complete=bool(row[2]))


def session_info(db):
    with closing(connect(db, True)) as con:
        return _session_info(con)


def get_frame(db, number):
    with closing(connect(db, True)) as con:
        row = con.execute("SELECT record FROM frames WHERE n=?", (number,)).fetchone()
        return json.loads(row[0]) if row else None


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
    with closing(connect(db,True)) as con:
        for (line,) in con.execute("SELECT record FROM frames ORDER BY n"):
            row=json.loads(line)
            frames+=1
            observed+=len(row["objects"])
            unseen+=len(row["unseen"])
            for obj in row["objects"]:
                ids.add(obj["id"])
                v=obj["verified"]
                if v:
                    verified+=1
                    covered+=int(v["inside"])
                    error+=v["error_px"]
                    stationary_error+=v["hold_error_px"]
    return dict(frames=frames,tracks=len(ids),observations=observed,unseen_track_frames=unseen,
                verified=verified,mean_error_px=error/verified if verified else None,
                mean_hold_error_px=stationary_error/verified if verified else None,
                empirical_coverage=covered/verified if verified else None)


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
        for eid, forecast in previous.items():
            if n == previous_frame + 1 and eid in objects:
                scores.verify(forecast["mode"], forecast["next_xy"],
                              center(forecast["box"]), center(objects[eid]["box"]))
            else:
                scores.miss(forecast["mode"], "unobserved")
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
        mode_weighted = {}
        mode_counts = {}
        cov_sum = 0.0
        cov_weight = 0.0
        used = 0
        for node in nodes:
            coords = node.spatial_coordinates if isinstance(node.spatial_coordinates, dict) else None
            if not coords:
                continue
            verified = coords.get("verified", 0)
            if not isinstance(verified, (int, float)) or verified <= 0:
                continue
            used += 1
            m_err = coords.get("mode_errors")
            if isinstance(m_err, dict):
                for m_name, val in m_err.items():
                    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) and float(val) >= 0:
                        mode_weighted[m_name] = mode_weighted.get(m_name, 0.0) + float(val) * verified
                        mode_counts[m_name] = mode_counts.get(m_name, 0.0) + verified
            cov = coords.get("empirical_coverage")
            if isinstance(cov, (int, float)) and not isinstance(cov, bool) and math.isfinite(float(cov)):
                cov_sum += float(cov) * verified
                cov_weight += verified
        if used == 0:
            return None
        mode_errors = {
            k: round(mode_weighted[k] / mode_counts[k], 5)
            for k in sorted(mode_weighted)
            if mode_counts.get(k, 0) > 0
        }
        radius_scale = 1.0
        if cov_weight > 0:
            avg_cov = cov_sum / cov_weight
            radius_scale = round(max(0.80, min(1.45, 1.0 + 0.5 * (0.85 - avg_cov))), 4)
        recommended = "hold"
        if "hold" in mode_errors:
            motion = {k: v for k, v in mode_errors.items() if k not in ("hold", "ensemble")}
            if motion:
                best = min(motion, key=motion.get)
                if motion[best] + 0.15 < 0.92 * mode_errors["hold"]:
                    recommended = best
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


def sync_memory(db, memory, *, source="world_video"):
    """Commit verified video forecast residuals, causal occlusions, and surprise gap into SpacetimeMemoryEngine."""
    from lingshu.core.core import ConditionSpace

    db_path = Path(db).resolve()
    verified = covered = 0
    surprises = []
    occlusions = []
    overlaps = []
    seen_occ_pairs = set()
    seen_ov_pairs = set()
    with closing(connect(db_path, True)) as con:
        # 同一读事务固定元数据、复盘及统计，避免并行续跑混入新帧。
        con.execute("BEGIN")
        info = _session_info(con)
        fc = _review_forecasts(con, info)
        trk = _review_tracks(con)
        for n, line in con.execute("SELECT n, record FROM frames ORDER BY n"):
            row = json.loads(line)
            for obj in row.get("objects", []):
                v = obj.get("verified")
                if v:
                    verified += 1
                    covered += int(bool(v.get("inside")))
                    if not v.get("inside"):
                        surprises.append((float(v["error_px"]), n, obj["id"], obj["label"], obj.get("radius_px")))
            for eid, lat in (row.get("latent") or {}).items():
                occ_by = lat.get("occluded_by")
                if occ_by and (occ_by, eid) not in seen_occ_pairs:
                    seen_occ_pairs.add((occ_by, eid))
                    occlusions.append((n, occ_by, eid, lat.get("gap_frames", 1)))
            for inter in row.get("interactions") or []:
                if inter.get("relation") == "overlapping" and inter.get("front_id"):
                    key = (inter["front_id"], inter["back_id"])
                    if key not in seen_ov_pairs:
                        seen_ov_pairs.add(key)
                        overlaps.append((n, inter["front_id"], inter["back_id"], inter.get("overlap_iou", 0.0)))

    overall = fc["overall"]
    coverage = (covered / verified) if verified else None
    mode_errors = {
        m: round(stats["mean_error"], 5)
        for m, stats in fc["by_group"].items()
        if stats["verified"] > 0 and stats["mean_error"] is not None
    }
    if "hold" not in mode_errors and overall["mean_hold_error"] is not None:
        mode_errors["hold"] = round(overall["mean_hold_error"], 5)
    recommended = "hold"
    if "hold" in mode_errors:
        motion = {k: v for k, v in mode_errors.items() if k not in ("hold", "ensemble")}
        if motion:
            best = min(motion, key=motion.get)
            if motion[best] + 0.15 < 0.92 * mode_errors["hold"]:
                recommended = best
    radius_scale = (
        round(max(0.80, min(1.45, 1.0 + 0.5 * (0.85 - coverage))), 4)
        if coverage is not None
        else 1.0
    )

    # 使用会话设置而不是文件名；复制或重试同一快照仍命中同一键。
    identity = {key: info.get(key) for key in
                ("schema", "sha256", "mode", "roi", "priors", "last_frame")}
    encoded = json.dumps(identity, sort_keys=True, allow_nan=False, separators=(",", ":"))
    session_key = "wv2:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    engine, owned = _resolve_memory_engine(memory)
    try:
        existing = engine.store.get_nodes_by_tag(session_key, limit=1)
        if existing:
            return {
                "session_key": session_key,
                "skipped_duplicate": True,
                "calibration_node_id": existing[0].id,
                "episode_nodes": [],
                "info_gap_recorded": None,
                "empirical_coverage": coverage,
                "recommended_mode": recommended,
                "radius_scale": radius_scale,
            }
        t_end = float(info["last_frame"]) / max(1.0, float(info.get("fps", 25.0)))
        cs = ConditionSpace(
            observation_position="world_video",
            observation_tool=f"world_video:{info['mode']}",
            time_window=(0.0, max(1.0, t_end)),
            existence_constraint=f"committed_frames<=0..{info['last_frame']}",
        )
        cal_coords = {
            "session_key": session_key,
            "mode": info["mode"],
            "frames": info["last_frame"] + 1,
            "tracks": len(trk["tracks"]),
            "verified": verified,
            "mean_error_px": overall["mean_error"],
            "mean_hold_error_px": overall["mean_hold_error"],
            "skill_vs_hold": overall["skill_vs_hold"],
            "empirical_coverage": coverage,
            "mode_errors": mode_errors,
            "recommended_mode": recommended,
            "radius_scale": radius_scale,
        }
        cal_text = (
            f"视频世界模型核验校准({info['mode']}, 帧数={info['last_frame'] + 1}, "
            f"已核验={verified}, 均误差={overall['mean_error']}, "
            f"覆盖率={coverage}, 推荐模式={recommended})"
        )
        cal_node = engine.add_perception(
            content=cal_text,
            modality="text",
            spatial_coordinates=cal_coords,
            condition_space=cs,
            importance=0.8,
            tags=["world_video", "forecast_calibration", f"mode:{info['mode']}", session_key],
            entities=sorted(trk["tracks"])[:12] or None,
            skip_dedup=True,
            source=source,
        )
        episode_ids = []
        for n, front_id, back_id, gap_n in occlusions[:3]:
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
        for n, front_id, back_id, ov_iou in overlaps[:2]:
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
        for err_px, n, eid, label, rad_px in surprises[:2]:
            ep = engine.add_perception(
                content=f"视频预测越界异常: 帧{n} 目标{eid}({label}) 误差={err_px:.2f}px > 半径={rad_px}px",
                modality="text",
                spatial_coordinates={"frame": n, "track_id": eid, "error_px": round(err_px, 4), "radius_px": rad_px},
                condition_space=cs,
                importance=0.7,
                tags=["world_video", "video_episode", "forecast_surprise", f"mode:{info['mode']}", session_key],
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
            "recommended_mode": recommended,
            "radius_scale": radius_scale,
        }
    finally:
        if owned and hasattr(engine, "close"):
            engine.close()


def analyze(source, db, mode="objects", roi=None, stop=None, progress=None, limit=None, *, priors=None, memory=None):
    with writer_lock(db):
        return _analyze(source, db, mode, roi, stop, progress, limit, priors=priors, memory=memory)


def _analyze(source, db, mode, roi, stop, progress, limit, *, priors=None, memory=None):
    import cv2
    from .perception import ObjectDetector, RegionTracker, shape_observations

    source, db = Path(source).resolve(), Path(db).resolve()
    if mode not in ("objects", "shapes", *REGION_MODES) or source == db:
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
        if any(stored.get(k) != v for k, v in settings.items()):
            raise ValueError("视频内容或分析设置与此会话不符，请选择新会话")
        if done:
            return session_info(db)
        world = VideoWorld(w, h, data.get("world"), priors=stored.get("priors"))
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
            if native:
                if targets is not None:
                    shared_features = features if features is not None else extract_native_features(frame)
                    readings = []
                    for idx, tracker in enumerate(targets):
                        tid = f"T{idx + 1:05d}"
                        for item in tracker.observe(frame, features=shared_features[tracker._v2 is not None]):
                            readings.append(dict(item, template_id=tid))
                else:
                    target_features = None if features is None else features[target._v2 is not None]
                    readings = target.observe(frame, features=target_features)
            elif targets is not None:
                readings = []
                for idx, tracker in enumerate(targets):
                    tid = f"T{idx + 1:05d}"
                    for item in tracker.observe(frame):
                        readings.append(dict(item, template_id=tid))
            elif target:
                readings = target.observe(frame)
            elif detector:
                readings = detector(frame)
            else:
                readings = shape_observations(frame)
            rec = world.step(n, previous, readings)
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
