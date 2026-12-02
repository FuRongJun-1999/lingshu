"""Expose the calibrated visual approach simulation as a local stdio MCP tool."""

from typing import Annotated, Any, Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

from lingshu.world_video.approach import run_approach_goal


server = FastMCP("Lingshu visual action")
Frame = Annotated[int, Field(strict=True, ge=1, le=120)]


@server.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
def approach_target(
    target: Literal["left", "right"],
    max_steps: Frame = 12,
    occluded_frames: Annotated[list[Frame], Field(max_length=120)] | None = None,
) -> dict[str, Any]:
    """Approach the left or right visual target in a fresh simulated scene, without a GUI.

    The body chooses its own actions. max_steps limits camera frames. To test loss of
    sight, occluded_frames specifies post-action frames (1-based) in which to hide the
    selected target. The receipt reports measured arrival or budget exhaustion, moves,
    the last observed target position, and frames with unverified action feedback.
    """
    return run_approach_goal(target, max_steps, occluded_frames or ())


if __name__ == "__main__":
    server.run(transport="stdio")
