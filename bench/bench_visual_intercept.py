"""Matched pixel-in-the-loop trials for the calibrated marker plane."""

import argparse
import json
import math
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lingshu.world.scene_simulator import ACTION_NAMES
from lingshu.world.seven_layer_loop import ActionDecision
from lingshu.world_video.approach import PLANE_Y, VisualApproach
from lingshu.world_video.marker_sensor import BODY_SIZE

LIMIT = 24
POLICIES = ("predictive", "current", "velocity", "intercept")


@dataclass(frozen=True)
class Case:
    speed: float
    span: float
    direction: int
    distance: int
    offset: int
    side: str = "right"
    horizontal: bool = False
    hide: int = 0
    change: int = 0
    new_speed: float = 0.0
    reactive: bool = False


def cases(group, seed=16372, count=512):
    if group == "development":
        for args in product((.25, .5, .75, 1.), range(2, 7), (1, -1), range(3, 10), (-1, 0, 1)):
            yield Case(*args)
        for args in product((.125, .375, .625, .875), (2.5, 3.5, 4.5, 5.5), (1, -1), (4, 7), (-2, 2)):
            yield Case(*args)
        return
    rng = random.Random(seed)
    for _ in range(count):
        speed = rng.randint(13, 100) / 100
        span = rng.randint(17, 41) / 8
        direction = rng.choice((-1, 1))
        distance = rng.randint(3, 8)
        offset = rng.randint(-3, 3)
        side = rng.choice(("left", "right"))
        horizontal = rng.choice((False, True))
        hide = rng.randint(2, 10)
        change = rng.randint(3, 9)
        new_speed = rng.choice((.25, .5, .75, 1.))
        yield Case(speed, span, direction, distance, offset, side, horizontal,
                   hide if group == "gap" else 0, change if group == "change" else 0, new_speed,
                   group == "response")


class Trial(VisualApproach):
    """Set up the scene before frame zero. Only the environment sees the case."""

    def __init__(self, case, policy):
        x = 6 if case.side == "left" else 18
        sign = 1 if case.side == "left" else -1
        dx, dz = (case.offset, case.distance * case.direction) if case.horizontal else (
            sign * case.distance, case.offset)
        self.start = (x + dx, PLANE_Y, 12 + dz)
        super().__init__(case.side, target_motion="patrol",
                         policy="intercept" if policy == "intercept" else "predictive")
        entity = self.world.entities[self.targets[case.side]]
        entity.speed = case.speed
        ends = [case.direction * case.span, -case.direction * case.span]
        self.world.add_path("marker_patrol", [
            (x + d, PLANE_Y, 12) if case.horizontal else (x, PLANE_Y, 12 + d) for d in ends])
        if policy in ("current", "velocity"):
            self.loop.configure_action(self.body, self.target_track, policy="fixed",
                                       fixed_action="stay", feedback_policy="qualified")

    def _observe(self, tick):
        if tick == 0:
            self.world.entities[self.body].pos = self.start
        return super()._observe(tick)


def audit_actions(snapshot, view, hidden):
    """Replay all five commands on copies of one pre-action scene, after choosing."""
    stats = Counter(branch_points=1)
    plan = view["intercept"]
    for action in ACTION_NAMES:
        fork = deepcopy(snapshot)
        fork.loop.set_fixed_action(action)
        fork.occluded_tick = view["frame"] if hidden else None
        trace = fork.loop.step()["L7_action"]
        pixels = fork.camera.evidence.get("body_pixels")
        if trace["chosen_action"] != action or fork.camera.evidence["frame"] != view["frame"]:
            raise ValueError("command or exposure did not match the branch")
        observation = fork._goal_observation()
        if action == view["action"]:
            if (any(view[k] != v for k, v in observation.items())
                    or pixels != view["marker_evidence"].get("body_pixels")):
                raise ValueError("selected action must reproduce the executed observation")
        predicted = plan["body_pixels_by_action"][action]
        if predicted is None or pixels is None or observation["target_position"] is None:
            stats["branch_unknown"] += 1
            continue
        stats["branch_checked"] += 1
        stats["branch_correct"] += predicted == pixels
        stats["branch_partial"] += pixels < BODY_SIZE ** 2
        stats["branch_partial_predicted"] += predicted < BODY_SIZE ** 2
        stats["branch_partial_both"] += max(pixels, predicted) < BODY_SIZE ** 2
        if pixels < BODY_SIZE ** 2:
            stats["branch_selected_partial"] += action == view["action"]
            stats["branch_current_partial"] += action == trace["greedy_current_choice"]
            stats["branch_model_partial"] += action == trace["model_choice"]
    return stats


def trial(case, policy, audit=False):
    demo = Trial(case, policy)
    view = demo._goal_observation()
    start = view["body_position"]
    last = None
    stats = Counter()
    for frame in range(1, LIMIT + 1):
        body, target = view["body_position"], view["target_position"]
        if policy in ("current", "velocity") and body and target:
            point = target if policy == "current" or last is None else [
                2 * x - y for x, y in zip(target, last)]
            action = min(ACTION_NAMES, key=lambda a: round(math.dist(
                ActionDecision.predict_self(body, a, 1.0, demo.loop.explorer.size), point), 4))
            demo.loop.set_fixed_action(action)
        last = target
        # Only the simulated target can use its distance to the actual body.
        # Reactive trials may follow different paths under different actions.
        respond = False
        if case.reactive and not stats["changed"]:
            positions = demo.world.entity_positions()
            respond = math.dist(positions[demo.body], positions[demo.targets[case.side]]) <= 2
        if frame == case.change or respond:
            stats["changed"] = 1
            actor = demo.world.entities[demo.targets[case.side]]
            actor.speed = case.new_speed
            demo.world.add_path("marker_patrol", list(reversed(demo.world.paths["marker_patrol"])))
        branch = (audit and policy == "intercept" and not stats["branch_points"]
                  and view["observed_distance"] is not None and view["observed_distance"] <= 1.5)
        if branch:
            snapshot = deepcopy(demo)
        view = demo.step(occlude=frame == case.hide)
        if branch:
            stats.update(audit_actions(snapshot, view, frame == case.hide))
        stats["frames"] += 1
        stats["movement"] += view["action"] not in (None, "stay")
        stats["body_missing"] += view["body_position"] is None
        stats["target_missing"] += view["target_position"] is None
        pos = view["target_position"]
        if start and pos:
            diff = [abs(x - y) for x, y in zip(start, pos)]
            if sum(diff) <= frame and all(d.is_integer() for d in diff):
                stats["observed_grid_opportunity"] = 1
        if view["observed_distance"] is not None and view["observed_distance"] <= 1:
            stats["near"] = 1
        if plan := view.get("intercept"):
            stats["plans"] += 1
            stats["visibility_overrides"] += plan["rule"] == "preserve_visibility"
            feedback = plan["verification"]
            if feedback["pixel_error"] is not None:
                stats["pixel_checked"] += 1
                stats["pixel_correct"] += feedback["pixel_error"] == 0
                stats["pixel_abs_error"] += abs(feedback["pixel_error"])
            if feedback["target_error"] is not None:
                stats["target_checked"] += 1
                stats["target_abs_error"] += feedback["target_error"]
        if view["at_goal"]:
            stats["reached"] = 1
            break
    return dict(stats)


def matched(args):
    case, policies, audit = args
    return {"case": asdict(case), "trials": {p: trial(case, p, audit) for p in policies}}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--group", choices=("development", "novel", "change", "gap", "response"), default="novel")
    cli.add_argument("--seed", type=int, default=16372)
    cli.add_argument("--count", type=int, default=512)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    cli.add_argument("--audit-branches", action="store_true", help="replay all commands near the target")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.count < 1 or args.workers < 1:
        cli.error("count and workers must be positive")
    jobs = [(c, args.policies, args.audit_branches) for c in cases(args.group, args.seed, args.count)]
    if args.workers == 1:
        rows = list(map(matched, jobs))
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(matched, jobs, chunksize=4))
    totals = {p: Counter() for p in args.policies}
    for row in rows:
        for policy, values in row["trials"].items():
            totals[policy].update(values)
    result = {"group": args.group, "seed": args.seed, "count": len(rows),
              "audit_branches": args.audit_branches, "totals": totals}
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.output:
        args.output.write_text(json.dumps({**result, "rows": rows}, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
