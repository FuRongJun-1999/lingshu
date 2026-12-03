"""Public M13 backups preserve text and graph identity over successive restores."""

from contextlib import ExitStack, closing
import json

from lingshu.core.core import SpacetimeMemoryEngine


def test_unicode_backup_survives_two_restores_and_a_reimport(tmp_path):
    text = "家人 👩\u200d👧 · می\u200cروم · e\u0301 · abc\u200f"
    tag = "开发者 👩\u200d💻"
    with ExitStack() as stack:
        def database(name):
            return stack.enter_context(closing(SpacetimeMemoryEngine(str(tmp_path / name))))

        src = database("A.db")
        first = src.add_perception(text, tags=[tag], skip_dedup=True)
        second = src.add_perception("另一段记忆", skip_dedup=True)
        edge = src.add_edge(first.id, second.id, confidence=0.75)
        src.store.set_meta("roundtrip", text)
        for gap in (0.75, 0.5, 0.25):
            src.record_info_gap(gap)
        trend = src.get_gap_trend()

        baseline = None
        for name in ("A", "B", "C"):
            backup = tmp_path / (name + ".json")
            src.export_all(backup, preserve_unicode=True)
            raw = backup.read_bytes()
            assert raw.isascii() and b"\\u200d" in raw and b"\\u200c" in raw
            snapshot = json.loads(raw)
            assert snapshot["meta"]["text_encoding"] == "unicode-escaped"
            tables = {key: sorted(snapshot[key], key=lambda row: row["id"])
                      for key in ("nodes", "edges", "gap_history")}
            if baseline is None:
                baseline = tables
            assert tables == baseline
            nodes = {node["id"]: node for node in tables["nodes"]}
            assert nodes[first.id]["content"] == text
            assert json.loads(nodes[first.id]["tags"]) == [tag]
            assert len(tables["edges"]) == 1
            assert (tables["edges"][0]["id"], tables["edges"][0]["source_id"],
                    tables["edges"][0]["target_id"]) == (edge.id, first.id, second.id)
            assert src.store.get_meta("roundtrip")["roundtrip"] == text
            assert src.get_gap_trend() == trend
            if name != "C":
                dest = database("B.db" if name == "A" else "C.db")
                assert dest.import_all(backup)["integrity_ok"]
                if name == "B":
                    assert dest.import_all(backup)["integrity_ok"]
                src = dest
