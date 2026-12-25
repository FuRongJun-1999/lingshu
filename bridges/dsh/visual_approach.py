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
    policy: Literal["predictive", "intercept"] = "predictive",
) -> dict[str, Any]:
    """Approach the left or right visual target in a fresh simulated scene, without a GUI.

    The body chooses its own actions. max_steps limits camera frames. To test loss of
    sight, occluded_frames specifies post-action frames (1-based) in which to hide the
    selected target. Use patrol for a marker moving back and forth. The receipt gives
    the latest same-frame body/target distance and any unverified actions. unobserved_frames
    lists missing target readings; body_unobserved_frames lists missing body readings.
    The default predictive policy reports first_action_changed_by_forecast when a
    model forecast changes the action. Use intercept to plan four steps, execute one
    and reobserve. Its intercept_steps show the decision and first-step verification.
    forecast_quality compares one-step target predictions with holding the last measured
    target position on the same exposures. It also counts frames without an action forecast.
    Set compare_current to run the selected policy and a current-position baseline
    independently to arrival or max_steps. trials contains each policy's actions and
    observed distances under its own name.
    """
    run = compare_approach_goals if compare_current else run_approach_goal
    return run(target, max_steps, occluded_frames or (), target_motion=target_motion, policy=policy)


if __name__ == "__main__":
    server.run(transport="stdio")
