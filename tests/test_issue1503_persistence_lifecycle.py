"""Issue #1503 (Slices 1 & 2): Persistence inventory & committed runtime-state lifecycle.

Converts the three empirical probes from `docs/plans/持久化恢复与治理边界_设计_v0.2.md`
into deterministic regression assertions:
  1. EvidenceLedger & TMS tables live outside M13 and are reported explicitly by
     `persistence_inventory()` as authoritative tables requiring physical backup.
  2. StructureWriter tables + `structure_writer_schema` marker remain complete in
     SQLite physical backup, whereas an M13-only restore leaves a marker-only
     partial state detected both by `persistence_inventory()` and `StructureWriter`.
  3. Committed runtime-state visibility for `gap_history` and `context_max`:
     - Rolling back an outer transaction around `import_all()` or `record_info_gap()`
       never leaves stale values in memory.
     - Committing `import_all()`, `record_info_gap()`, or `set_context_cap()` is
       immediately visible to another already-open `SpacetimeMemoryEngine` instance
       without reopening the database.
"""
from __future__ import annotations

import json

import pytest

from lingshu.core.core import LayeredStore, SpacetimeMemoryEngine
from lingshu.core.longterm_gate import LongTermMemoryGate
from lingshu.core.structure_writer import StructureWriter, WriteError


def _make_engine(path, monkeypatch):
    for key in ("LINGSHU_EVIDENCE_LEDGER", "LINGSHU_TMS"):
        monkeypatch.delenv(key, raising=False)
    return SpacetimeMemoryEngine(str(path))


def test_probe1_evidence_and_tms_tables_reported_outside_m13(tmp_path, monkeypatch):
    eng = _make_engine(tmp_path / "ev_tms.db", monkeypatch)
    try:
        eng.enable_evidence_ledger()
        eng.enable_tms()
        n1 = eng.add_perception("前提节点", skip_dedup=True)
        n2 = eng.add_perception("结论节点", skip_dedup=True)
        eng.add_evidence(n1.id, "test-source", supports=True, note="evidence body")
        eng.add_justification(n2.id, [n1.id], source="probe")

        out = tmp_path / "m13.json"
        eng.export_all(str(out), preserve_unicode=True)
        exported = json.loads(out.read_text(encoding="utf-8"))

        inv = eng.persistence_inventory()
        expected = ["evidence", "justification_premises", "justifications"]
        for table in expected:
            assert table not in exported
            assert table in inv["tables_by_owner"]["evidence_tms"]
            assert table in inv["m13_excluded_authoritative"]
        assert inv["unregistered_tables"] == []
        assert inv["requires_physical_backup"] is True
    finally:
        eng.close()


def test_probe2_structure_writer_physical_backup_vs_m13_marker_only(tmp_path, monkeypatch):
    monkeypatch.setenv("AEIS_DESIGNER_KEY", "probe-1503-key")
    eng = _make_engine(tmp_path / "sw_live.db", monkeypatch)
    try:
        sw = StructureWriter(eng)
        live_inv = eng.persistence_inventory()
        assert live_inv["structure_writer"]["schema_marker"] == "1"
        assert live_inv["structure_writer"]["complete"] is True
        assert live_inv["structure_writer"]["missing_tables"] == []
        assert len(live_inv["structure_writer"]["present_tables"]) == 5
        assert live_inv["unregistered_tables"] == []
        assert live_inv["requires_physical_backup"] is True

        # SQLite Online Backup carries the full atomic governance unit.
        phys_path = tmp_path / "sw_physical.db"
        sw.backup(str(phys_path))
        phys_eng = _make_engine(phys_path, monkeypatch)
        try:
            phys_inv = phys_eng.persistence_inventory()
            assert phys_inv["structure_writer"]["complete"] is True
            assert len(phys_inv["structure_writer"]["present_tables"]) == 5
            StructureWriter(phys_eng)
        finally:
            phys_eng.close()

        # M13 JSON carries only engine_meta['structure_writer_schema'] without the 5 tables.
        m13_path = tmp_path / "sw_m13.json"
        eng.export_all(str(m13_path), preserve_unicode=True)
        m13_eng = _make_engine(tmp_path / "sw_from_m13.db", monkeypatch)
        try:
            m13_eng.import_all(str(m13_path), designer_key="probe-1503-key")
            m13_inv = m13_eng.persistence_inventory()
            assert m13_inv["structure_writer"]["schema_marker"] == "1"
            assert m13_inv["structure_writer"]["complete"] is False
            assert len(m13_inv["structure_writer"]["missing_tables"]) == 5
            assert m13_inv["requires_physical_backup"] is True
            with pytest.raises(WriteError, match="incomplete governance database"):
                StructureWriter(m13_eng)
        finally:
            m13_eng.close()
    finally:
        eng.close()


def test_probe3_outer_tx_import_rollback_leaves_zero_stale_gap_and_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("AEIS_DESIGNER_KEY", "probe-1503-key")
    src = _make_engine(tmp_path / "src.db", monkeypatch)
    try:
        src.set_context_cap(37)
        for val in (0.2, 0.4, 0.6):
            src.record_info_gap(val)
        backup = tmp_path / "backup.json"
        src.export_all(str(backup), preserve_unicode=True)
    finally:
        src.close()

    dst = _make_engine(tmp_path / "dst.db", monkeypatch)
    try:
        assert dst._context_max == SpacetimeMemoryEngine.DEFAULT_CONTEXT_MAX
        assert dst.get_gap_trend()["current"] is None

        # Caller-owned outer transaction wraps import_all, then rolls back.
        dst.store.conn.execute("BEGIN IMMEDIATE")
        dst.import_all(str(backup), designer_key="probe-1503-key")
        assert dst.store.conn.in_transaction, "import_all must not commit a caller outer transaction"
        # Uncommitted values must not leak into shared runtime views before commit.
        assert dst._gap_history == []
        assert dst.get_gap_trend()["current"] is None
        assert dst._context_max == SpacetimeMemoryEngine.DEFAULT_CONTEXT_MAX

        dst.store.conn.rollback()
        assert not dst.store.conn.in_transaction
        assert dst.store.conn.execute("SELECT COUNT(*) FROM gap_history").fetchone()[0] == 0
        assert dst._gap_history == []
        assert dst.get_gap_trend()["current"] is None
        assert dst.get_gap_trend()["trend"] == "insufficient"
        assert dst._context_max == SpacetimeMemoryEngine.DEFAULT_CONTEXT_MAX
    finally:
        dst.close()


def test_probe3_committed_import_visible_to_already_open_sibling_instance(tmp_path, monkeypatch):
    monkeypatch.setenv("AEIS_DESIGNER_KEY", "probe-1503-key")
    src = _make_engine(tmp_path / "src2.db", monkeypatch)
    try:
        src.set_context_cap(37)
        for val in (0.2, 0.4, 0.6):
            src.record_info_gap(val)
        backup = tmp_path / "backup2.json"
        src.export_all(str(backup), preserve_unicode=True)
    finally:
        src.close()

    db_file = tmp_path / "shared.db"
    writer = _make_engine(db_file, monkeypatch)
    reader = _make_engine(db_file, monkeypatch)
    try:
        assert reader.get_gap_trend()["current"] is None
        assert reader._context_max == SpacetimeMemoryEngine.DEFAULT_CONTEXT_MAX

        # Commit inside a caller-owned outer transaction.
        writer.store.conn.execute("BEGIN IMMEDIATE")
        writer.import_all(str(backup), designer_key="probe-1503-key")
        assert reader.get_gap_trend()["current"] is None
        writer.store.conn.commit()

        # Both writer and already-open sibling reader immediately observe committed state.
        assert writer.get_gap_trend()["current"] == 0.6
        assert reader.get_gap_trend()["current"] == 0.6
        assert writer._context_max == 37
        assert reader._context_max == 37
        assert len(reader._gap_history) == 3

        reopened = _make_engine(db_file, monkeypatch)
        try:
            assert reader.get_gap_trend() == reopened.get_gap_trend()
            assert writer.get_gap_trend() == reopened.get_gap_trend()
            gate_open = LongTermMemoryGate(reader).evaluate("跨实例读面核验")["features"]
            gate_reopen = LongTermMemoryGate(reopened).evaluate("跨实例读面核验")["features"]
            assert gate_open["d2"] == gate_reopen["d2"]
        finally:
            reopened.close()
    finally:
        reader.close()
        writer.close()


def test_record_info_gap_and_context_cap_tx_isolation_and_cross_instance(tmp_path, monkeypatch):
    db_file = tmp_path / "live_sync.db"
    eng_a = _make_engine(db_file, monkeypatch)
    eng_b = _make_engine(db_file, monkeypatch)
    try:
        # Outer rollback on record_info_gap must not pollute eng_a or eng_b.
        eng_a.store.conn.execute("BEGIN IMMEDIATE")
        eng_a.record_info_gap(0.85)
        assert eng_a._gap_history == []
        eng_a.store.conn.rollback()
        assert eng_a.get_gap_trend()["current"] is None
        assert eng_b.get_gap_trend()["current"] is None

        # Committed record_info_gap & set_context_cap propagate immediately to eng_b.
        eng_a.record_info_gap(0.25)
        eng_a.record_info_gap(0.55)
        eng_a.set_context_cap(19)
        assert eng_b.get_gap_trend()["current"] == 0.55
        assert len(eng_b._gap_history) == 2
        assert eng_b._context_max == 19
    finally:
        eng_b.close()
        eng_a.close()


def test_persistence_inventory_base_combined_legacy_and_unregistered(tmp_path, monkeypatch):
    # 1. Base DB: fully covered by M13, zero unregistered tables.
    base = _make_engine(tmp_path / "base.db", monkeypatch)
    try:
        inv = base.persistence_inventory()
        assert inv["m13_missing_from_db"] == []
        assert inv["m13_excluded_authoritative"] == []
        assert inv["unregistered_tables"] == []
        assert inv["requires_physical_backup"] is False
    finally:
        base.close()

    # 2. Combined DB (Evidence + TMS + StructureWriter + FTS): zero unregistered tables.
    comb = _make_engine(tmp_path / "combined.db", monkeypatch)
    try:
        comb.enable_evidence_ledger()
        comb.enable_tms()
        StructureWriter(comb)
        comb.add_perception("组合配置全文检索探针", skip_dedup=True)
        comb.recall("组合配置")
        inv = comb.persistence_inventory()
        assert inv["unregistered_tables"] == []
        assert inv["structure_writer"]["complete"] is True
        assert inv["requires_physical_backup"] is True

        # 3. Unregistered custom table is flagged cleanly.
        comb.store.conn.execute("CREATE TABLE rogue_sidecar (id TEXT PRIMARY KEY)")
        comb.store.conn.commit()
        inv2 = comb.persistence_inventory()
        assert inv2["unregistered_tables"] == ["rogue_sidecar"]
        assert inv2["requires_physical_backup"] is True
    finally:
        comb.close()

    # 4. Partial / historical DB lacking newer tables reports m13_missing_from_db cleanly.
    leg = _make_engine(tmp_path / "legacy.db", monkeypatch)
    try:
        leg.store.conn.execute("DROP TABLE flywheel_reuse")
        leg.store.conn.execute("UPDATE engine_meta SET value='4' WHERE key='_schema_version'")
        leg.store.conn.commit()
        inv_leg = leg.persistence_inventory()
        assert inv_leg["schema_version"] == "4"
        assert "flywheel_reuse" in inv_leg["m13_missing_from_db"]
        assert inv_leg["unregistered_tables"] == []
        assert set(LayeredStore._SCHEMA_TABLES) <= set(SpacetimeMemoryEngine.M13_TABLES)
    finally:
        leg.close()



def test_context_cap_cache_does_not_pin_value_before_sibling_commit(tmp_path, monkeypatch):
    from contextlib import contextmanager

    path = tmp_path / "cap-interleave.db"
    writer = _make_engine(path, monkeypatch)
    sibling = _make_engine(path, monkeypatch)
    original = writer.store._structure_event_transaction

    @contextmanager
    def interleave_after_commit():
        with original():
            yield
        sibling.set_context_cap(29)

    try:
        monkeypatch.setattr(writer.store, "_structure_event_transaction", interleave_after_commit)
        writer.set_context_cap(37)
        assert sibling._context_max == 29
        assert writer._load_context_max() == 29
        assert (writer._context_max, writer._context_max) == (29, 29)
    finally:
        sibling.close()
        writer.close()


def test_gap_history_cache_does_not_pin_snapshot_before_sibling_commit(tmp_path, monkeypatch):
    path = tmp_path / "gap-interleave.db"
    writer = _make_engine(path, monkeypatch)
    sibling = _make_engine(path, monkeypatch)
    original = writer._load_gap_history
    interleaved = False

    def read_then_interleave():
        nonlocal interleaved
        rows = original()
        if not interleaved:
            interleaved = True
            sibling.record_info_gap(0.7)
        return rows

    try:
        monkeypatch.setattr(writer, "_load_gap_history", read_then_interleave)
        writer.record_info_gap(0.2)
        assert interleaved and sibling.get_gap_trend()["current"] == 0.7
        assert writer.get_gap_trend()["current"] == 0.7
    finally:
        sibling.close()
        writer.close()
