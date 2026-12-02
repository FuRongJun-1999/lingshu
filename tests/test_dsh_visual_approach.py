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

                for side, x in (("right", 18), ("left", 6)):
                    reply = await client.call_tool("approach_target", {"target": side})
                    assert not reply.isError
                    result = reply.structuredContent
                    assert result["status"] == "reached" and result["frames"] == 6
                    assert result["last_observation"]["position"] == [x, 1.5, 12]

                invalid = await client.call_tool("approach_target", {"target": "right", "max_steps": True})
                assert invalid.isError

    asyncio.run(exercise())
