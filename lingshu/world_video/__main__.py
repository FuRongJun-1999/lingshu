"""Command-line and desktop entry points for the offline world-model player."""

import argparse
import json
import sqlite3
import sys
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(prog="world-video", description="灵枢视频世界模型")
    sub = p.add_subparsers(dest="command")
    sub.add_parser("gui", help="打开桌面工作台")
    practice = sub.add_parser("practice", help="在标定模拟平面记录策略对照，或按前两步观测复用经验")
    practice.add_argument("memory", type=Path, help="本地时空记忆库")
    practice.add_argument("--learn", action="store_true", help="独立实跑两种策略，记录到达帧数不同的有效对照")
    practice.add_argument("--target", choices=("left", "right"), default="right")
    practice.add_argument("--target-motion", choices=("stationary", "patrol"), default="stationary")
    practice.add_argument("--steps", type=int, default=24)
    practice.add_argument("--occlude", type=int, nargs="+", default=[], metavar="FRAME")
    run = sub.add_parser("analyze", help="分析视频或继续已有会话")
    run.add_argument("source", type=Path)
    run.add_argument("session", type=Path)
    run.add_argument(
        "--mode", choices=("objects", "target", "native", "native-longterm", "native-verified", "shapes", "shape-regions",
                           "hex63-lite", "hex62-lite"),
        help="指定 --roi 时默认轻量 V6.3，hex62-lite 回退至 V6.2。未框选时默认物体检测。shape-regions 识别相互分开的彩色几何图形。native 为自研框选，native-longterm 支持切镜重定位，native-verified 还核验目标与背景的外观",
    )
    run.add_argument(
        "--roi", nargs=4, type=int, action="append", metavar=("X", "Y", "WIDTH", "HEIGHT"),
        help="目标框（可重复多次以同时跟踪多个目标）",
    )
    run.add_argument("--limit", type=int, help="处理指定帧数后暂停")
    run.add_argument("--memory", type=Path, help="从时空记忆库读取校准先验（完成后不自动覆写，需显式 sync-memory）")
    resume = sub.add_parser("resume", help="从已提交帧继续")
    resume.add_argument("session", type=Path)
    resume.add_argument("--source", type=Path, required=True, help="与会话对应的源视频")
    see = sub.add_parser("inspect", help="读取会话或指定帧")
    see.add_argument("session", type=Path)
    see.add_argument("--frame", type=int)
    see.add_argument("--summary", action="store_true")
    depth = sub.add_parser("depth", help="用已对齐的 16 位深度图复核单帧表面远近，只读会话")
    depth.add_argument("session", type=Path)
    depth.add_argument("image", type=Path, help="与本帧同尺寸、已配准的单通道 16 位 PNG")
    depth.add_argument("--frame", type=int, required=True, help="对应视频帧，从 0 开始")
    depth.add_argument("--units-per-meter", type=float, required=True, help="一米对应的像素值，如毫米图填 1000")
    review = sub.add_parser("review", help="按目标复盘未观测区间和最大预测误差")
    review.add_argument("session", type=Path)
    review.add_argument("--track", help="仅查看指定目标编号")
    forecasts = sub.add_parser("forecasts", help="按预测模式比较下一帧误差和原地基线")
    forecasts.add_argument("session", type=Path)
    forecasts.add_argument("--track", help="仅评估指定目标编号")
    forecasts.add_argument("--start", type=int, default=0, help="首个发出预测的帧号")
    forecasts.add_argument("--end", type=int, help="最后一个发出预测的帧号，含该帧")
    phys = sub.add_parser("physics", help="使用 lingshu.world.physics 对视频轨迹做相机补偿物理定律拟合与外推")
    phys.add_argument("session", type=Path)
    phys.add_argument("--track", help="仅分析指定目标编号")
    phys.add_argument("--start", type=int, default=0, help="起始帧号")
    phys.add_argument("--end", type=int, help="结束帧号（含）")
    phys.add_argument("--horizon", type=int, default=5, help="向后外推验证步数（默认 5）")
    phys.add_argument("--no-ego", action="store_true", help="禁用相机自运动补偿，直接使用像素轨迹")
    phys.add_argument("--pixels-per-meter", type=float, help="可选标定比例（像素/米），提供后启用真实重力抛体判别")
    exp = sub.add_parser("export", help="导出 CSV 或 JSONL")
    exp.add_argument("session", type=Path)
    exp.add_argument("destination", type=Path)
    mem = sub.add_parser("sync-memory", help="将已提交视频核验残差与因果遮挡同步到时空记忆库")
    mem.add_argument("session", type=Path)
    mem.add_argument("memory", type=Path)
    what = sub.add_parser("simulate", help="从已观测的两目标开始进行关系推演")
    what.add_argument("session", type=Path)
    what.add_argument("frame", type=int)
    what.add_argument("actor")
    what.add_argument("target")
    what.add_argument("relation", choices=("seek", "flee"))
    what.add_argument("--horizon", type=int, default=5)
    approach = sub.add_parser("approach", help="在标定平面模拟里向视觉目标走一步")
    approach.add_argument("--target", choices=("left", "right"), default="right")
    approach.add_argument("--target-motion", choices=("stationary", "patrol"), default="stationary",
                          help="所选标记静止或在模拟平面往返")
    approach.add_argument("--photometry", choices=("exact", "bounded"), default="exact",
                          help="精确配色，或用背景和标记对比度范围校验像素")
    approach.add_argument("--policy", choices=("predictive", "intercept"), default="predictive",
                          help="默认单步预测，intercept 按近期实测规划相遇并核验可见像素")
    approach.add_argument("--steps", type=int, default=1)
    approach.add_argument("--occlude", type=int, nargs="+", default=[], metavar="FRAME",
                          help="遮挡所选目标的动作后帧号，从 1 开始")
    args = p.parse_args(argv)
    if args.command in (None, "gui"):
        from .gui import main as desktop

        desktop()
        return 0
    from .session import analyze, export, get_frame, session_info

    try:
        if args.command == "approach":
            from .approach import run_approach

            result = run_approach(args.target, args.steps, args.occlude,
                                  target_motion=args.target_motion, photometry=args.photometry,
                                  policy=args.policy)
        elif args.command == "practice":
            from .approach import approach_with_experience
            from .session import ApproachMemory

            result = approach_with_experience(ApproachMemory(args.memory), args.target, args.steps, args.occlude,
                                              target_motion=args.target_motion, learn=args.learn)
        elif args.command == "analyze":
            if args.limit is not None and args.limit < 1:
                p.error("--limit 至少为 1")
            roi_arg = None
            if args.roi is not None:
                roi_arg = args.roi[0] if len(args.roi) == 1 else args.roi
            if args.mode is None:
                args.mode = "hex63-lite" if args.roi else "objects"
            analyze_kw = {"limit": args.limit}
            if args.memory is not None:
                analyze_kw["memory"] = args.memory
            result = analyze(args.source, args.session, args.mode, roi_arg, **analyze_kw)
        elif args.command == "resume":
            meta = session_info(args.session)
            resume_kw = {"priors": meta["priors"]} if "priors" in meta else {}
            result = analyze(args.source, args.session, meta["mode"], meta["roi"], **resume_kw)
        elif args.command == "sync-memory":
            from .session import sync_memory

            result = sync_memory(args.session, args.memory)
        elif args.command == "inspect":
            if args.summary:
                from .session import summary
                result=summary(args.session)
            else:
                result=session_info(args.session) if args.frame is None else get_frame(args.session,args.frame)
            if result is None:
                raise ValueError("该帧尚无记录")
        elif args.command == "depth":
            from .session import review_depth

            result = review_depth(args.session, args.frame, args.image, args.units_per_meter)
        elif args.command == "review":
            from .session import review_tracks

            result = review_tracks(args.session, args.track)
        elif args.command == "forecasts":
            from .session import review_forecasts

            result = review_forecasts(args.session, args.track, start=args.start, end=args.end)
        elif args.command == "physics":
            from .session import review_physics

            result = review_physics(
                args.session,
                args.track,
                ego_compensated=not args.no_ego,
                start=args.start,
                end=args.end,
                horizon=args.horizon,
                pixels_per_meter=args.pixels_per_meter,
            )
        elif args.command == "simulate":
            from .session import simulate

            result = simulate(
                args.session,
                args.frame,
                args.actor,
                args.target,
                args.relation,
                args.horizon,
            )
        else:
            export(args.session, args.destination)
            result = {"file": str(args.destination.resolve())}
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("已停止，可从最近一次提交继续。", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
