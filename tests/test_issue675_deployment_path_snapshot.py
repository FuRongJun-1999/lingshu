"""验证部署配置的初始化边界和合法根内的输出。"""
import os
from contextlib import closing

from lingshu.core.core import SpacetimeMemoryEngine


def test_output_roots_and_default_wal_are_bound_during_construction(tmp_path, monkeypatch):
    first_dir, later_dir = tmp_path / "first", tmp_path / "later"
    for directory in (first_dir, later_dir):
        for child in ("renders", "reports", "data", "memory"):
            (directory / child).mkdir(parents=True)

    monkeypatch.chdir(first_dir)
    monkeypatch.setenv("LINGSHU_WORLD3D_OUT_ROOT", "renders")
    monkeypatch.setenv("LINGSHU_SIMLOOP_OUT_ROOT", "reports")
    monkeypatch.setenv("LINGSHU_DATA_ROOT", "data")
    monkeypatch.setenv("MDCG_ROOT", "memory")
    with closing(SpacetimeMemoryEngine()) as first:
        monkeypatch.chdir(later_dir)
        monkeypatch.setenv("LINGSHU_WORLD3D_OUT_ROOT", str(later_dir / "renders"))
        monkeypatch.setenv("LINGSHU_SIMLOOP_OUT_ROOT", str(later_dir / "reports"))
        monkeypatch.setenv("LINGSHU_DATA_ROOT", str(later_dir / "data"))
        monkeypatch.setenv("MDCG_ROOT", str(later_dir / "memory"))
        with closing(SpacetimeMemoryEngine()) as later:
            for engine, directory in ((first, first_dir), (later, later_dir)):
                render = directory / "renders/shot.png"
                report = directory / "reports/report.md"
                assert engine._confine_world3d_out_path(str(render)) == os.path.realpath(render)
                assert engine._confine_simloop_out_path(str(report)) == os.path.realpath(report)
                assert engine._protected_mdcg_root == os.path.normcase(
                    os.path.realpath(directory / "memory"))
                setup = engine.wm_simloop("setup", {"size": 12, "trees": 0})
                assert setup["status"] == "ok"
                assert setup["wal_path"] == os.path.realpath(directory / "data/wm_simloop_wal.jsonl")
