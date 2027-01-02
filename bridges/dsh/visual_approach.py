"""Expose the calibrated visual approach simulation as a local stdio MCP tool."""

from typing import Annotated, Any, Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

from lingshu.world_video.approach import compare_approach_goals, run_approach_goal


server = FastMCP("Lingshu visual action")
Frame = Annotated[int, Field(strict=True, ge=1, le=120)]


@server.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
def approach_target(
    target: Literal["left", "right"],
    max_steps: Frame = 12,
    occluded_frames: Annotated[list[Frame], Field(max_length=120)] | None = None,
    target_motion: Literal["stationary", "patrol"] = "stationary",
    compare_current: bool = False,
) -> dict[str, Any]:
    """Approach the left or right visual target in a fresh simulated scene, without a GUI.

    The body chooses its own actions. max_steps limits camera frames. To test loss of
    sight, occluded_frames specifies post-action frames (1-based) in which to hide the
    selected target. Use patrol for a marker moving back and forth. The receipt gives
    the latest same-frame body/target distance and any unverified actions. unobserved_frames
    lists missing target readings; body_unobserved_frames lists missing body readings.
    first_action_changed_by_forecast gives the earliest choice that differs from aiming
    at the current target position, with the candidate scores and next camera reading.
    forecast_quality compares one-step target predictions with holding the last measured
    target position on the same exposures. It also counts frames without an action forecast.
    Set compare_current to run both the predictive and current-position policies to arrival
    or max_steps, returning each trajectory's actions and observed distances in trials.
    """
    run = compare_approach_goals if compare_current else run_approach_goal
    return run(target, max_steps, occluded_frames or (), target_motion=target_motion)


def enable_experience(memory):
    """Bind one operator-selected memory path. MCP clients cannot choose files or teach."""
    from lingshu.world_video.approach import approach_with_experience
    from lingshu.world_video.session import ApproachMemory

    history = ApproachMemory(memory)

    @server.tool(annotations=ToolAnnotations(openWorldHint=False))
    def approach_from_experience(
        target: Literal["left", "right"],
        max_steps: Frame = 24,
        occluded_frames: Annotated[list[Frame], Field(max_length=120)] | None = None,
        target_motion: Literal["stationary", "patrol"] = "stationary",
    ) -> dict[str, Any]:
        """Run a simulated approach using prior camera-confirmed comparisons after two observed steps."""
        return approach_with_experience(history, target, max_steps, occluded_frames or (),
                                        target_motion=target_motion)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experience", type=Path, help="本地模拟策略记忆库")
    options = parser.parse_args()
    if options.experience is not None:
        if not options.experience.is_file():
            parser.error("请先用 practice --learn 生成策略记忆库")
        enable_experience(options.experience.resolve())
    server.run(transport="stdio")
