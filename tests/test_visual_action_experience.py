import asyncio
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from lingshu.world_video.approach import _policy_votes, approach_with_experience
from lingshu.world_video.session import ApproachMemory


def test_reopen_uses_only_paired_camera_results_and_does_not_double_count(tmp_path):
    db = ApproachMemory(tmp_path / "experience.sqlite")
    cold = approach_with_experience(db, "left", target_motion="patrol")
    assert cold["reason"] == "no_evidence" and not db.path.exists()
    assert cold["trial"]["frames"] == 22
    pair = approach_with_experience(db, "right", target_motion="patrol", learn=True)
    assert pair["reason"] == "recorded"
    assert [row["frames"] for row in pair["trials"]] == [22, 10]
    replay = approach_with_experience(db, "right", target_motion="patrol", learn=True)
    assert replay["reason"] == "already_recorded" and replay["node_id"] == pair["node_id"]
    warm = approach_with_experience(db, "left", target_motion="patrol")
    assert warm["trial"]["policy"] == "intercept"
    assert warm["trial"]["actions"][:2] == cold["trial"]["actions"][:2]
    assert warm["trial"]["frames"] == 10 and warm["trial"]["observed_distances"][-1] == 0
    assert warm["evidence"] == {pair["node_id"]: "intercept"}
    stationary = approach_with_experience(db, "left")
    assert stationary["reason"] == "no_evidence" and stationary["trial"]["frames"] == 6
    assert approach_with_experience(db, "left", 8, target_motion="patrol")["reason"] == "no_evidence"


def test_missing_observations_ties_and_budget_exhaustion_are_not_training_evidence(tmp_path):
    db = ApproachMemory(tmp_path / "no-data.sqlite")
    occluded = approach_with_experience(db, "left", 5, [1, 2], learn=True)
    assert occluded["reason"] == "insufficient_observation"
    assert occluded["trial"]["actions"][1:3] == [None, None]
    tie = approach_with_experience(db, "right", learn=True)
    assert tie["reason"] == "tie"
    failed = approach_with_experience(db, "right", 12, target_motion="patrol", learn=True)
    assert failed["reason"] == "unconfirmed_arrival"
    assert not db.path.exists()


def test_unsupported_or_wrong_context_records_do_not_select_a_policy():
    records = [None, {}, {"context": "other", "predictive": 21, "intercept": 12},
               {"context": "test", "predictive": True, "intercept": 15},
               {"context": "test", "predictive": 27, "intercept": 15}]
    nodes = [SimpleNamespace(id=str(i), spatial_coordinates=record) for i, record in enumerate(records)]
    assert not _policy_votes(nodes, "test", 24)


def test_cli_training_and_new_mcp_process(tmp_path):
    mcp = pytest.importorskip("mcp")
    from mcp.client.stdio import stdio_client

    db = tmp_path / "practice.sqlite"
    root = Path(__file__).resolve().parents[1]
    run = subprocess.run([sys.executable, "-X", "utf8", "-m", "lingshu.world_video", "practice",
                          str(db), "--learn", "--target-motion", "patrol"], cwd=root,
                         check=True, capture_output=True, timeout=60)
    node = json.loads(run.stdout)["node_id"]

    async def run():
        params = mcp.StdioServerParameters(
            command=sys.executable, cwd=root,
            args=["-X", "utf8", "-m", "bridges.dsh.visual_approach", "--experience", str(db)])
        async with stdio_client(params) as (reader, writer):
            async with mcp.ClientSession(reader, writer) as client:
                await client.initialize()
                reply = await client.call_tool("approach_from_experience", {"target": "left", "target_motion": "patrol"})
                assert not reply.isError
                assert reply.structuredContent["evidence"] == {node: "intercept"}
                assert reply.structuredContent["trial"]["frames"] == 10

    asyncio.run(run())
