import asyncio
import sys
from pathlib import Path

import pytest


def test_stdio_tool_returns_fresh_goals_and_rejects_invalid_arguments():
    pytest.importorskip("mcp.server.fastmcp")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def exercise():
        server = StdioServerParameters(
            command=sys.executable,
            args=["-X", "utf8", "-m", "bridges.dsh.visual_approach"],
            cwd=Path(__file__).resolve().parents[1],
        )
        async with stdio_client(server) as (reader, writer):
            async with ClientSession(reader, writer) as client:
                await client.initialize()
                tools = await client.list_tools()
                assert [tool.name for tool in tools.tools] == ["approach_target"]
                policy = tools.tools[0].inputSchema["properties"]["policy"]
                assert policy["default"] == "predictive" and policy["enum"] == ["predictive", "intercept"]

                for side, x in (("right", 18), ("left", 6)):
                    reply = await client.call_tool("approach_target", {"target": side})
                    assert not reply.isError
                    result = reply.structuredContent
                    assert result["status"] == "reached" and result["frames"] == 6
                    assert result["last_observation"]["position"] == [x, 1.5, 12]

                patrol = await client.call_tool("approach_target", {
                    "target": "right", "target_motion": "patrol", "max_steps": 24})
                assert not patrol.isError
                result = patrol.structuredContent
                assert result["target_motion"] == "patrol" and result["status"] == "reached"
                assert result["last_measured_distance"] == {"frame": 22, "distance": 0}
                assert result["unobserved_frames"] == []
                assert result["body_unobserved_frames"] == result["unverified_action_frames"] == list(range(9, 22, 2))
                change = result["first_action_changed_by_forecast"]
                assert change["frame"] == 5 and change["action"] != change["prediction"]["greedy_current_choice"]
                quality = result["forecast_quality"]
                assert quality["overall"]["verified"] == quality["overall"]["issued"] == 15
                assert quality["frames_without_action_forecast"] == 7
                assert quality["overall"]["mean_error"] < quality["overall"]["mean_hold_error"]

                comparison = await client.call_tool("approach_target", {
                    "target": "right", "target_motion": "patrol", "max_steps": 24, "compare_current": True})
                assert not comparison.isError
                trials = comparison.structuredContent["trials"]
                assert trials["predictive"]["frames"] == trials["current_position"]["frames"] == 22
                assert trials["predictive"]["actions"][4] != trials["current_position"]["actions"][4]

                args = {"target": "right", "target_motion": "patrol", "max_steps": 24, "policy": "intercept"}
                paired = await client.call_tool("approach_target", {**args, "compare_current": True})
                assert not paired.isError
                pair = paired.structuredContent["trials"]
                assert set(pair) == {"intercept", "current_position"}
                assert pair["current_position"] == trials["current_position"]
                assert pair["intercept"]["frames"] == 10 and pair["intercept"]["status"] == "reached"
                assert pair["intercept"]["observed_distances"][-1] == 0

                hidden = await client.call_tool("approach_target", {**args, "occluded_frames": [7]})
                assert not hidden.isError
                receipt = hidden.structuredContent
                assert receipt["policy"] == "intercept" and receipt["unverified_action_frames"] == [7]
                assert receipt["last_measured_distance"] == {"frame": 10, "distance": 0}
                steps = receipt["intercept_steps"]
                assert steps[6]["target_position"] is steps[6]["plan"]["verification"]["target_error"] is None
                assert steps[7]["plan"] is steps[7]["action"] is None
                assert steps[8]["plan"]["rule"] == "reobserve" and steps[8]["action"] == "stay"
                assert steps[9]["plan"]["rule"] == "meet" and steps[9]["action"] == "east"
                assert receipt["forecast_quality"]["group_by"] == "forecast_basis"

                invalid_policy = await client.call_tool("approach_target", {**args, "policy": "future"})
                assert invalid_policy.isError
                invalid_motion = await client.call_tool("approach_target", {"target": "right", "target_motion": "random"})
                assert invalid_motion.isError
                invalid = await client.call_tool("approach_target", {"target": "right", "max_steps": True})
                assert invalid.isError

    asyncio.run(exercise())
