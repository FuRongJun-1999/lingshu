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


if __name__ == "__main__":
    server.run(transport="stdio")
