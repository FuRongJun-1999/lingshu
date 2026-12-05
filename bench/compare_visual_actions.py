"""Measure the first forecast-dependent action against chasing the last camera position."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lingshu.world_video.approach import VisualApproach, compare_approach_goals


def compare(side, motion, budget=24):
    model = VisualApproach(side, target_motion=motion)
    replay = VisualApproach(side, target_motion=motion)
    for frame in range(1, budget + 1):
        actual = model.step()
        prediction = actual["prediction"]
        if prediction and actual["action"] != prediction["greedy_current_choice"]:
            alternative = prediction["greedy_current_choice"]
            replay.loop.configure_action(replay.body, replay.target_track, policy="fixed",
                                         fixed_action=alternative, feedback_policy="qualified")
            other = replay.step()
            origin = ("from_frame", "for_frame", "observed_body", "observed_target", "greedy_current_choice")
            if (other["action"] != alternative or not other["prediction"]
                    or any(other["prediction"][key] != prediction[key] for key in origin)):
                raise ValueError("the alternate action must start from the same camera evidence")
            distances = actual["observed_distance"], other["observed_distance"]
            return {
                "frame": frame,
                "status": "unobserved" if None in distances else "compared",
                "predictive_action": actual["action"], "predictive_distance": distances[0],
                "greedy_action": alternative, "greedy_distance": distances[1],
            }
        if replay.step() != actual:
            raise ValueError("the two camera histories diverged before the first different action")
        if actual["at_goal"]:
            break
    return {"frame": frame, "status": "same_choices"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="run independent policies to camera-confirmed arrival")
    args = parser.parse_args()
    cases = {side: {motion: (compare_approach_goals(side, target_motion=motion) if args.full else compare(side, motion))
                    for motion in ("stationary", "patrol")}
             for side in ("left", "right")}
    print(json.dumps({"units": "scene_units", "cases": cases}, indent=2, allow_nan=False))
