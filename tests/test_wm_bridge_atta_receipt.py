# -*- coding: utf-8 -*-
"""Strict, dependency-free tests for the Atta delivery receipt adapter."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

import pytest

BRIDGE_ROOT = str(Path(__file__).resolve().parents[1] / "bridges" / "blender")
if BRIDGE_ROOT not in sys.path:
    sys.path.insert(0, BRIDGE_ROOT)

from wm_bridge.atta_receipt import (  # noqa: E402
    AttaEvidenceError,
    load_strict_json,
    resolve_relative,
    sha256_file,
    validate_manifest,
    verify_atta_bundle,
    verify_atta_receipt,
    verify_file_record,
)


def _file_record(root, name="model.obj", content=b"mesh"):
    path = root / name
    path.write_bytes(content)
    return {
        "format": path.suffix.lstrip("."),
        "path": name,
        "bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def _manifest(files, *, verdict="pass", method="atta.deliver/v3", errors=None):
    """Build a receipt shaped like Atta's real output.

    ``verify.verdict`` is the geometry gate and ``errors`` is the *export*
    outcome (``engine.py`` derives ``status`` from ``errors``).  They are
    independent: a manifest can have ``verdict=pass`` with export errors, and
    that combination is exactly what Atta reports as ``status=partial``.
    """
    return {
        "schema": "atta.deliver/v3",
        "method": method,
        "model_id": "model-001",
        "spec_hash": "a" * 64,
        "mesh_hash": "b" * 64,
        "units": "mm",
        "verify": {
            "verdict": verdict,
            "level": "standard",
            "receipt": "verify.json",
        },
        "files": files,
        "errors": [] if errors is None else errors,
    }


def _write_manifest(root, doc, name="model_manifest.json"):
    path = root / name
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def test_pass_receipt_verifies_file_hash_and_returns_provenance(tmp_path):
    record = _file_record(tmp_path)
    manifest = _manifest([record])
    path = _write_manifest(tmp_path, manifest)
    result = verify_atta_receipt(tmp_path, manifest_path=path)
    assert result["verdict"] == "pass"
    assert result["model_id"] == "model-001"
    assert result["file_count"] == 1
    assert result["files"][0]["sha256"] == record["sha256"]
    assert result["synthetic_ground_truth"] is True
    assert "visual files" in result["geometry_proof"]


def test_degraded_receipt_requires_explicit_opt_in(tmp_path):
    record = _file_record(tmp_path)
    doc = _manifest([record], verdict="degraded")
    with pytest.raises(AttaEvidenceError, match="verdict"):
        validate_manifest(doc)
    result = verify_atta_receipt(
        tmp_path,
        manifest_path=_write_manifest(tmp_path, doc),
        allow_degraded=True,
    )
    assert result["verdict"] == "degraded"


@pytest.mark.parametrize("verdict", ["fail", "unknown", None, [], {}])
def test_nonpass_verdicts_are_rejected(tmp_path, verdict):
    record = _file_record(tmp_path)
    doc = _manifest([record], verdict=verdict)
    with pytest.raises(AttaEvidenceError):
        validate_manifest(doc)


def test_wrong_schema_method_and_required_hashes_fail_closed(tmp_path):
    record = _file_record(tmp_path)
    for key, value in (("schema", "other/1"), ("method", "other/v1"),
                       ("spec_hash", ""), ("mesh_hash", None)):
        doc = _manifest([record])
        doc[key] = value
        with pytest.raises(AttaEvidenceError):
            validate_manifest(doc)


def test_repeated_format_across_parts_is_accepted(tmp_path):
    """Atta exports one file per part, so ``format`` legitimately repeats.

    ``atta/assembly.py:1534-1544`` writes ``<stem>_<part>.obj`` for every part,
    producing many rows with ``format="obj"``.  Rejecting that shape made the
    adapter unusable on real assembly deliveries.
    """
    parts = []
    for name in ("envelope", "fins", "gondola"):
        rec = _file_record(tmp_path, "%s.obj" % name, ("mesh-" + name).encode())
        rec["part"] = name
        parts.append(rec)
    doc = _manifest(parts)
    summary = validate_manifest(doc)
    assert summary["file_count"] == 3
    assert summary["status"] == "ok"
    result = verify_atta_receipt(
        tmp_path, manifest_path=_write_manifest(tmp_path, doc))
    assert {row["part"] for row in result["files"]} == {"envelope", "fins", "gondola"}


def test_same_format_and_part_twice_is_rejected(tmp_path):
    """Two rows for the same (format, part) make provenance ambiguous."""
    a = _file_record(tmp_path, "a.obj", b"a")
    b = _file_record(tmp_path, "b.obj", b"b")
    a["part"] = b["part"] = "envelope"
    with pytest.raises(AttaEvidenceError, match="format, part"):
        validate_manifest(_manifest([a, b]))


def test_duplicate_path_is_rejected(tmp_path):
    a = _file_record(tmp_path, "a.obj", b"a")
    b = _file_record(tmp_path, "b.obj", b"b")
    b["path"] = "a.obj"
    with pytest.raises(AttaEvidenceError, match="path"):
        validate_manifest(_manifest([a, b]))


def test_path_alias_is_rejected_by_file_identity(tmp_path):
    record = _file_record(tmp_path, "model.obj", b"mesh")
    alias = dict(record, part="other", path="./model.obj")
    doc = _manifest([dict(record, part="main"), alias])
    manifest = _write_manifest(tmp_path, doc)
    with pytest.raises(AttaEvidenceError, match="重复规范化 path"):
        verify_atta_receipt(tmp_path, manifest_path=manifest)

def test_hardlink_distinct_paths_are_accepted(tmp_path):
    record = _file_record(tmp_path, "model.obj", b"mesh")
    linked = tmp_path / "linked.obj"
    try:
        os.link(tmp_path / "model.obj", linked)
    except (OSError, NotImplementedError) as exc:
        pytest.skip("hard links unavailable: %s" % exc)
    alias = dict(record, part="other", path="linked.obj")
    manifest = _write_manifest(tmp_path, _manifest([dict(record, part="main"), alias]))
    result = verify_atta_receipt(tmp_path, manifest_path=manifest)
    assert result["verified_file_count"] == 2
    assert result["files"][0]["path"] != result["files"][1]["path"]


def test_same_content_distinct_files_are_accepted(tmp_path):
    a = _file_record(tmp_path, "a.obj", b"mesh")
    b = _file_record(tmp_path, "b.obj", b"mesh")
    a["part"], b["part"] = "a", "b"
    manifest = _write_manifest(tmp_path, _manifest([a, b]))
    result = verify_atta_receipt(tmp_path, manifest_path=manifest)
    assert result["verified_file_count"] == 2
    assert result["files"][0]["path"] != result["files"][1]["path"]


def test_case_distinct_files_follow_filesystem_identity(tmp_path):
    a = _file_record(tmp_path, "mesh.obj", b"mesh")
    upper = tmp_path / "MESH.obj"
    try:
        upper.write_bytes(b"mesh")
    except OSError as exc:
        pytest.skip("cannot create case-distinct path: %s" % exc)
    if os.path.samefile(tmp_path / "mesh.obj", upper):
        pytest.skip("filesystem treats case-distinct spellings as the same file")
    b = dict(a, part="upper", path="MESH.obj")
    manifest = _write_manifest(tmp_path, _manifest([dict(a, part="lower"), b]))
    result = verify_atta_receipt(tmp_path, manifest_path=manifest)
    assert result["verified_file_count"] == 2

def test_failed_export_row_is_not_hashed_and_needs_partial_opt_in(tmp_path):
    """A row with ``ok: false`` is a declared failure, not a corrupt receipt.

    Atta writes such rows without ``path``/``bytes``/``sha256``
    (``engine.py:2125-2130`` for a failed STEP, and the ``blender_unavailable``
    shape at ``engine.py:2090-2100`` which has no ``path`` at all).
    """
    good = _file_record(tmp_path, "model.glb", b"mesh")
    failed = {
        "format": "step",
        "ok": False,
        "error": {"code": "brep_unsupported", "message": "no B-rep backend"},
    }
    doc = _manifest([good, failed], errors=[failed["error"]])
    # Rejected by default: a partial delivery is not complete evidence.
    with pytest.raises(AttaEvidenceError, match="partial|不完整"):
        verify_atta_receipt(tmp_path, manifest_path=_write_manifest(tmp_path, doc))
    # ...but the failure is reported as "incomplete", never as "file missing".
    result = verify_atta_receipt(
        tmp_path, manifest_path=_write_manifest(tmp_path, doc, "m2_manifest.json"),
        allow_partial=True)
    assert result["status"] == "partial"
    assert result["file_count"] == 2
    assert result["verified_file_count"] == 1
    assert result["failed_file_count"] == 1
    assert [row["ok"] for row in result["files"]] == [True, False]
    assert result["files"][1]["path"] is None


def test_non_empty_errors_without_failed_rows_is_still_partial(tmp_path):
    """Atta's ``status`` is ``partial`` whenever ``errors`` is non-empty.

    Real case: ``kernel_showcase`` omits two STEP parts and reports
    ``brep_unsupported`` in ``errors`` while every file row stays ``ok``.
    """
    record = _file_record(tmp_path, "model.glb", b"mesh")
    doc = _manifest([record], errors=[{"code": "brep_unsupported"}])
    with pytest.raises(AttaEvidenceError, match="partial|不完整"):
        validate_manifest(doc)
    summary = validate_manifest(doc, allow_partial=True)
    assert summary["status"] == "partial"
    assert summary["errors"] == [{"code": "brep_unsupported"}]


def test_errors_must_be_a_list(tmp_path):
    record = _file_record(tmp_path)
    doc = _manifest([record])
    doc["errors"] = "not-a-list"
    with pytest.raises(AttaEvidenceError, match="errors"):
        validate_manifest(doc)


def test_missing_or_changed_file_fails_hash_gate(tmp_path):
    record = _file_record(tmp_path)
    path = _write_manifest(tmp_path, _manifest([record]))
    (tmp_path / "model.obj").write_bytes(b"changed")
    with pytest.raises(AttaEvidenceError, match="sha256|bytes"):
        verify_atta_receipt(tmp_path, manifest_path=path)
    (tmp_path / "model.obj").unlink()
    with pytest.raises(AttaEvidenceError, match="不存在"):
        verify_atta_receipt(tmp_path, manifest_path=path)


@pytest.mark.parametrize("bad", ["../secret", "/tmp/secret", "", 1])
def test_path_traversal_and_invalid_paths_are_rejected(tmp_path, bad):
    record = _file_record(tmp_path)
    record["path"] = bad
    with pytest.raises(AttaEvidenceError):
        verify_atta_receipt(
            tmp_path,
            manifest_path=_write_manifest(tmp_path, _manifest([record]), "bad-path.json"),
        )
    if isinstance(bad, str):
        with pytest.raises(AttaEvidenceError):
            resolve_relative(tmp_path, bad)


def test_absolute_path_inside_explicit_root_is_allowed_but_outside_is_not(tmp_path):
    record = _file_record(tmp_path)
    record["path"] = str(tmp_path / "model.obj")
    doc = _manifest([record])
    result = verify_atta_receipt(tmp_path, manifest_path=_write_manifest(tmp_path, doc))
    assert result["files"][0]["path"] == str((tmp_path / "model.obj").resolve())
    record["path"] = str(tmp_path.parent / "outside.obj")
    with pytest.raises(AttaEvidenceError):
        verify_atta_receipt(tmp_path, manifest_path=_write_manifest(tmp_path, _manifest([record]), "bad_manifest.json"))


def test_cli_exit_codes_follow_the_gate(tmp_path, capsys):
    """The CLI must exit 2 unless the delivery is accepted as complete evidence."""
    from wm_bridge import cli

    good = _file_record(tmp_path, "model.glb", b"mesh")
    _write_manifest(tmp_path, _manifest([good]))
    assert cli.main(["validate-atta", str(tmp_path)]) == 0

    partial = _manifest([good], errors=[{"code": "brep_unsupported"}])
    _write_manifest(tmp_path, partial)
    assert cli.main(["validate-atta", str(tmp_path)]) == 2
    assert cli.main(["validate-atta", str(tmp_path), "--allow-partial"]) == 0


def test_bad_hash_shape_and_file_record_types_are_rejected(tmp_path):
    record = _file_record(tmp_path)
    for value in ["short", "g" * 64, None, 3]:
        doc = _manifest([dict(record, sha256=value)])
        with pytest.raises(AttaEvidenceError):
            verify_atta_receipt(tmp_path, manifest_path=_write_manifest(tmp_path, doc, "bad.json"))
    doc = _manifest([dict(record, bytes=True)])
    with pytest.raises(AttaEvidenceError, match="bytes"):
        verify_atta_receipt(tmp_path, manifest_path=_write_manifest(tmp_path, doc, "bad-bytes.json"))


def test_duplicate_json_keys_and_nonfinite_json_are_rejected(tmp_path):
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"schema":"atta.deliver/v3","schema":"other"}', encoding="utf-8")
    with pytest.raises(AttaEvidenceError, match="重复键"):
        load_strict_json(duplicate)
    nonfinite = tmp_path / "nonfinite.json"
    nonfinite.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(AttaEvidenceError, match="非有限"):
        load_strict_json(nonfinite)


def test_no_atta_or_blender_runtime_dependency():
    """The adapter must remain usable on a plain Python bridge worker."""
    source = os.path.join(BRIDGE_ROOT, "wm_bridge", "atta_receipt.py")
    text = open(source, encoding="utf-8").read()
    assert "import atta" not in text
    assert "import bpy" not in text
    assert "numpy" not in text


@pytest.mark.parametrize("receipt", ["  ", False, {}])
def test_verify_receipt_requires_a_nonblank_path(tmp_path, receipt):
    doc = _manifest([_file_record(tmp_path)])
    doc["verify"]["receipt"] = receipt

    with pytest.raises(AttaEvidenceError, match=r"verify\.receipt"):
        validate_manifest(doc)


def test_partial_receipt_reports_text_codes_when_other_details_are_not_text(tmp_path):
    errors = [{"format": 7, "code": "export_unavailable"}, {"code": []}]
    doc = _manifest([_file_record(tmp_path)], errors=errors)

    with pytest.raises(AttaEvidenceError, match="export_unavailable"):
        validate_manifest(doc)
    assert validate_manifest(doc, allow_partial=True)["errors"] == errors


def test_loader_reports_invalid_utf8_as_evidence_error(tmp_path):
    manifest = tmp_path / "bad_manifest.json"
    manifest.write_bytes(bytes([0x80]))

    with pytest.raises(AttaEvidenceError, match="UTF-8"):
        load_strict_json(manifest)


def test_validate_atta_cli_emits_a_structured_error_for_wrong_verdict_type(tmp_path, capsys):
    from wm_bridge import cli

    doc = _manifest([_file_record(tmp_path)], verdict=[])
    _write_manifest(tmp_path, doc)

    assert cli.main(["validate-atta", str(tmp_path)]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    assert "verify.verdict" in report["error"]



def test_payload_size_comes_from_the_handle_used_for_hashing(tmp_path, monkeypatch):
    record = _file_record(tmp_path)
    payload = tmp_path / record["path"]
    path_stat = Path.stat

    def stat_with_unrelated_size(path, *args, **kwargs):
        metadata = path_stat(path, *args, **kwargs)
        if path == payload:
            fields = list(metadata)
            fields[6] += 1
            return os.stat_result(fields)
        return metadata

    monkeypatch.setattr(Path, "stat", stat_with_unrelated_size)
    result = verify_atta_receipt(tmp_path, manifest_path=_write_manifest(tmp_path, _manifest([record])))

    assert result["files"][0]["bytes"] == record["bytes"]
    assert result["files"][0]["sha256"] == record["sha256"]


def test_manifest_parse_uses_the_verified_binary_reader(tmp_path, monkeypatch):
    path = _write_manifest(tmp_path, {"schema": "atta.deliver/v3"})
    original_read_text = Path.read_text

    def require_binary_reader(candidate, *args, **kwargs):
        if candidate == path:
            pytest.fail("The manifest must use the verified binary reader")
        return original_read_text(candidate, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", require_binary_reader)
    assert load_strict_json(path) == {"schema": "atta.deliver/v3"}



def test_bridge_verifier_runs_with_only_the_bridge_on_its_import_path(tmp_path):
    import subprocess

    _write_manifest(tmp_path, _manifest([_file_record(tmp_path)]))
    command = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from wm_bridge.atta_receipt import verify_atta_receipt; "
        "assert verify_atta_receipt(sys.argv[2])['verified_file_count'] == 1"
    )
    subprocess.run([sys.executable, "-I", "-B", "-c", command, BRIDGE_ROOT, str(tmp_path)],
                   encoding="utf-8", check=True)


def _gauss_core_manifest(files, *, version="1.3.5beta", codename="gauss-core",
                         units="mm", bevel_policy=None, errors=None, verdict="pass"):
    doc = {
        "schema": "atta.deliver/v3",
        "version": version,
        "codename": codename,
        "model_id": "mdl_46341ef951",
        "spec_hash": "a" * 64,
        "mesh_hash": "b" * 64,
        "units": units,
        "bevel_policy": {
            "has_mesh_bevel": False,
            "bevel_mm": 0.0,
            "policy": "no_generic_mesh_bevel",
            "action": "clean",
        } if bevel_policy is None else bevel_policy,
        "verify": {
            "verdict": verdict,
            "level": "standard",
            "receipt": "verify.json",
        },
        "files": files,
        "errors": [] if errors is None else errors,
    }
    return doc


def test_gauss_core_135beta_manifest_and_cli_accepted(tmp_path, capsys):
    from wm_bridge import cli

    rows = []
    for name, fmt, unit, backend, extra in [
        ("bracket.glb", "glb", "m", "trimesh", {"n_parts": 1, "n_tris": 532}),
        ("bracket.3mf", "3mf", "mm", "native_3mf", {"n_parts": 1, "n_tris": 532}),
        ("bracket.stl", "stl", "mm", "trimesh", {"n_parts": 1, "n_tris": 532}),
        ("bracket.obj", "obj", "mm", "trimesh", {"n_parts": 1, "n_tris": 532}),
        ("bracket.step", "step", "mm", "brep", {"parts": ["base", "pin"]}),
        ("bracket.dxf", "dxf", "mm", "occt_hlr", {}),
        ("bracket_drawing.svg", "svg_drawing", "mm", "mesh_hlr", {}),
    ]:
        rec = _file_record(tmp_path, name, ("data-" + fmt).encode())
        rec["format"] = fmt
        rec["units"] = unit
        rec["backend"] = backend
        rec.update(extra)
        rows.append(rec)

    doc = _gauss_core_manifest(rows)
    mpath = _write_manifest(tmp_path, doc, "bracket_manifest.json")
    summary = verify_atta_receipt(tmp_path, manifest_path=mpath)

    assert summary["method"] is None
    assert summary["version"] == "1.3.5beta"
    assert summary["codename"] == "gauss-core"
    assert summary["units"] == "mm"
    assert summary["bevel_policy"]["action"] == "clean"
    assert summary["verified_file_count"] == 7
    assert summary["files"][0]["units"] == "m"
    assert summary["files"][0]["backend"] == "trimesh"
    assert summary["files"][0]["n_parts"] == 1
    assert summary["files"][0]["n_tris"] == 532
    assert summary["files"][4]["parts"] == ["base", "pin"]

    assert cli.main(["validate-atta", str(tmp_path)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["report"]["version"] == "1.3.5beta"


@pytest.mark.parametrize("bad_version", [None, "", "   ", True, 135])
def test_missing_method_requires_nonempty_version(tmp_path, bad_version):
    doc = _gauss_core_manifest([_file_record(tmp_path)], version=bad_version)
    with pytest.raises(AttaEvidenceError, match="producer"):
        validate_manifest(doc)
    doc_no_ver = _gauss_core_manifest([_file_record(tmp_path)])
    doc_no_ver.pop("version")
    with pytest.raises(AttaEvidenceError, match="producer"):
        validate_manifest(doc_no_ver)


def test_wrong_or_null_method_still_rejected_even_with_version(tmp_path):
    for bad_method in (None, "", "other/v1"):
        doc = _gauss_core_manifest([_file_record(tmp_path)])
        doc["method"] = bad_method
        with pytest.raises(AttaEvidenceError, match="method"):
            validate_manifest(doc)


def test_custom_require_method_rejects_omitted_method(tmp_path):
    doc = _gauss_core_manifest([_file_record(tmp_path)])
    with pytest.raises(AttaEvidenceError, match="method"):
        validate_manifest(doc, require_method="custom.deliver/v1")


def test_gauss_core_invalid_metadata_fields_fail_closed(tmp_path):
    rec = _file_record(tmp_path)

    for bad_codename in ("", "  ", True, 123):
        doc = _gauss_core_manifest([dict(rec)], codename=bad_codename)
        with pytest.raises(AttaEvidenceError, match="codename"):
            validate_manifest(doc)

    for bad_units in ("", "  ", True, 100):
        doc = _gauss_core_manifest([dict(rec)], units=bad_units)
        with pytest.raises(AttaEvidenceError, match="units"):
            validate_manifest(doc)

    for bad_bp in (
        "clean",
        {"has_mesh_bevel": "yes"},
        {"has_mesh_bevel": False, "action": ""},
        {"has_mesh_bevel": True, "bevel_mm": True},
        {"has_mesh_bevel": True, "bevel_mm": -0.5},
    ):
        doc = _gauss_core_manifest([dict(rec)], bevel_policy=bad_bp)
        with pytest.raises(AttaEvidenceError, match="bevel_policy"):
            validate_manifest(doc)


@pytest.mark.parametrize("bad_fields", [
    {"units": "cm"},
    {"units": True},
    {"units": ""},
    {"backend": ""},
    {"backend": 42},
    {"n_parts": True},
    {"n_parts": -1},
    {"n_tris": False},
    {"n_tris": -3},
    {"parts": "base"},
    {"parts": ["base", ""]},
    {"parts": [123]},
])
def test_gauss_core_invalid_per_file_fields_fail_closed(tmp_path, bad_fields):
    rec = _file_record(tmp_path)
    rec.update(bad_fields)
    doc = _gauss_core_manifest([rec])
    with pytest.raises(AttaEvidenceError):
        validate_manifest(doc)
    with pytest.raises(AttaEvidenceError):
        verify_file_record(tmp_path, rec)


def test_gauss_core_partial_blender_unavailable_receipt(tmp_path, capsys):
    from wm_bridge import cli

    obj_rec = _file_record(tmp_path, "bracket.obj", b"solid")
    obj_rec["units"] = "mm"
    obj_rec["backend"] = "trimesh"
    errors = [{
        "format": "blend",
        "ok": False,
        "code": "blender_studio_unavailable",
        "error": "Blender executable is not installed",
    }]
    doc = _gauss_core_manifest([obj_rec], errors=errors)
    _write_manifest(tmp_path, doc, "bracket_manifest.json")

    assert cli.main(["validate-atta", str(tmp_path)]) == 2
    err_payload = json.loads(capsys.readouterr().out)
    assert err_payload["ok"] is False
    assert "blend" in err_payload["error"]

    assert cli.main(["validate-atta", str(tmp_path), "--allow-partial"]) == 0
    ok_payload = json.loads(capsys.readouterr().out)
    assert ok_payload["ok"] is True
    assert ok_payload["report"]["status"] == "partial"
    assert ok_payload["report"]["verified_file_count"] == 1
    assert ok_payload["report"]["errors"] == errors


def _json_bytes(doc):
    return json.dumps(doc, ensure_ascii=False, indent=2).encode("utf-8")


def _bundle_members(*, verdict="pass"):
    mesh = b"v 0 0 0\nv 0 1 0\nv 1 0 0\nf 1 2 3\n"
    name = "Test plate.obj"
    manifest = _gauss_core_manifest([{
        "format": "obj", "path": name, "bytes": len(mesh), "units": "mm", "ok": True,
        "sha256": hashlib.sha256(mesh).hexdigest(),
    }], version="1.4.0beta", codename="forma-hands", verdict=verdict)
    manifest["verify"]["receipt"] = "verify_receipt.json"
    receipt = {
        "method": "atta.verify/v3", "verdict": verdict, "pass": verdict == "pass",
        "level": "standard", "intent": "asset", "receipt_path": "verify_receipt.json",
        "model_id": manifest["model_id"], "spec_hash": manifest["spec_hash"],
        "mesh_hash": manifest["mesh_hash"],
    }
    return {
        name: mesh,
        "spec.json": _json_bytes({"schema": "atta.spec/v3", "name": "支架"}),
        "verify_receipt.json": _json_bytes(receipt),
        "manifest.json": _json_bytes(manifest),
    }


def _checksums(members):
    return "".join(
        "%s  %s\n" % (hashlib.sha256(data).hexdigest(), name)
        for name, data in members.items()
    ).encode("utf-8")


def _bundle(tmp_path, members, *, checksums=None, extra=None):
    bundle = tmp_path / "plate.atta-bundle.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            with archive.open(name, "w", force_zip64=True) as dst:
                dst.write(data)
        if checksums is not False:
            archive.writestr("CHECKSUMS.sha256", _checksums(members) if checksums is None else checksums)
        if extra is not None:
            archive.writestr(extra, b"extra")
    return bundle


def test_bundle_verifies_exact_bytes_and_keeps_paths_portable(tmp_path, monkeypatch):
    members = _bundle_members()
    bundle = _bundle(tmp_path, members)
    before = bundle.read_bytes()

    def no_extract(*args, **kwargs):
        pytest.fail("verification must never extract ZIP members")

    monkeypatch.setattr(zipfile.ZipFile, "extract", no_extract)
    monkeypatch.setattr(zipfile.ZipFile, "extractall", no_extract)
    report = verify_atta_bundle(bundle)
    assert report["ok"] and report["synthetic_ground_truth"]
    assert report["version"] == "1.4.0beta"
    assert report["status"] == "ok" and report["verdict"] == "pass"
    assert report["verified_file_count"] == 1
    assert report["member_count"] == len(members) + 1
    assert report["files"][0]["path"] == "Test plate.obj"
    assert report["checksums"] == {
        name: hashlib.sha256(data).hexdigest() for name, data in members.items()
    }
    assert report["verify_receipt"]["intent"] == "asset"
    assert report["verify_receipt"]["sha256"] == report["checksums"]["verify_receipt.json"]
    assert tmp_path.name not in json.dumps(report)
    assert list(tmp_path.iterdir()) == [bundle] and bundle.read_bytes() == before


@pytest.mark.parametrize("name", ["Test plate.obj", "spec.json", "manifest.json", "verify_receipt.json"])
def test_bundle_rejects_tampered_members_even_when_json_remains_valid(tmp_path, name):
    members = _bundle_members()
    sums = _checksums(members)
    members[name] += b" "
    with pytest.raises(AttaEvidenceError, match="sha256|bytes"):
        verify_atta_bundle(_bundle(tmp_path, members, checksums=sums))


def test_bundle_rejects_missing_malformed_or_inexact_checksums(tmp_path):
    members = _bundle_members()
    sums = _checksums(members)
    first, rest = sums.split(b"\n", 1)
    for invalid in (False, b"", b"\xff", rest, sums + first, sums + b"\n",
                    sums + b"0" * 64 + b"  absent.obj\n",
                    sums + b"0" * 64 + b"  CHECKSUMS.sha256\n",
                    b"g" + sums[1:], sums[1:], sums.replace(b"  ", b" ", 1),
                    sums.replace(b"  ", b"   ", 1), sums.replace(b"  ", b"\t", 1)):
        with pytest.raises(AttaEvidenceError):
            verify_atta_bundle(_bundle(tmp_path, members, checksums=invalid))


@pytest.mark.parametrize("name", [
    "../evil", "a/../evil", "/etc/passwd", "C:foo", "X:/file", "\\evil", "a\\file",
    "a//b", "a/./b", "a/.", "trailing.", "a:stream", "NUL.txt", "folder/", "a\x00b",
    "MANIFEST.json", "test PLATE.obj", "Test plate.obj/child",
])
def test_bundle_rejects_unsafe_zip_names_before_any_read(tmp_path, monkeypatch, name):
    # The ZIP writer normalizes separators and truncates NULs on some platforms.
    marker = "q" * len(name)
    bundle = _bundle(tmp_path, _bundle_members(), extra=marker)
    raw = bundle.read_bytes()
    assert raw.count(marker.encode()) == 2
    bundle.write_bytes(raw.replace(marker.encode(), name.encode()))
    monkeypatch.setattr(zipfile.ZipFile, "open", lambda *a, **kw: pytest.fail("read before index check"))
    with pytest.raises(AttaEvidenceError):
        verify_atta_bundle(bundle)


@pytest.mark.parametrize("attributes", [0o120777 << 16, 0o040755 << 16, 0o010644 << 16, 0x400, 0x10])
def test_bundle_rejects_nonregular_zip_members(tmp_path, attributes):
    info = zipfile.ZipInfo("link")
    info.create_system = 3
    info.external_attr = attributes
    with pytest.raises(AttaEvidenceError, match="non-regular"):
        verify_atta_bundle(_bundle(tmp_path, _bundle_members(), extra=info))


def test_bundle_rejects_duplicate_zip_member_and_oversized_payload(tmp_path, monkeypatch):
    from wm_bridge import atta_receipt

    with pytest.warns(UserWarning, match="Duplicate"):
        bundle = _bundle(tmp_path, _bundle_members(), extra="manifest.json")
    with pytest.raises(AttaEvidenceError, match="duplicate"):
        verify_atta_bundle(bundle)
    monkeypatch.setattr(atta_receipt, "_MAX_UNPACKED", 128)
    with pytest.raises(AttaEvidenceError, match="size"):
        verify_atta_bundle(_bundle(tmp_path, _bundle_members()))


@pytest.mark.parametrize("name", ["manifest.json", "verify_receipt.json"])
@pytest.mark.parametrize("raw", [
    None, b"\xff", b"[]", b'{"verdict":"fail","verdict":"pass"}',
    b'{"verdict":"pass","data":[1e999]}', b'{"verdict":"pass","data":[NaN]}',
    b'{"verdict":"pass","data":[Infinity]}',
])
def test_bundle_missing_or_malformed_control_documents(tmp_path, name, raw):
    members = _bundle_members()
    if raw is None:
        del members[name]
    else:
        members[name] = raw
    with pytest.raises(AttaEvidenceError):
        verify_atta_bundle(_bundle(tmp_path, members))


@pytest.mark.parametrize("changes", [
    {"bytes": True}, {"bytes": 1}, {"sha256": "0" * 64}, {"sha256": None},
    {"path": "../bad.obj"}, {"path": "X:bad.obj"}, {"path": "missing.obj"},
    {"path": "/Test plate.obj"}, {"path": "spec.json"}, {"units": "in"},
])
def test_bundle_checks_manifest_file_claims_against_payload(tmp_path, changes):
    members = _bundle_members()
    manifest = json.loads(members["manifest.json"])
    manifest["files"][0].update(changes)
    members["manifest.json"] = _json_bytes(manifest)
    with pytest.raises(AttaEvidenceError):
        verify_atta_bundle(_bundle(tmp_path, members), allow_partial=True)


@pytest.mark.parametrize("changes", [
    {"verdict": "fail"}, {"verdict": "degraded", "pass": False}, {"verdict": []},
    {"pass": False}, {"model_id": "other"}, {"receipt_path": "../bad"},
    {"mesh_hash": "0" * 64}, {"spec_hash": "0" * 64}, {"method": "other"},
])
def test_bundle_checks_verdict_and_identity_even_with_recomputed_hashes(tmp_path, changes):
    members = _bundle_members()
    receipt = json.loads(members["verify_receipt.json"])
    receipt.update(changes)
    members["verify_receipt.json"] = _json_bytes(receipt)
    with pytest.raises(AttaEvidenceError):
        verify_atta_bundle(_bundle(tmp_path, members), allow_degraded=True)


@pytest.mark.parametrize("changes", [
    {"schema": "other"}, {"status": "failed"}, {"status": "unknown"}, {"status": None},
    {"verify": {"verdict": "fail", "receipt": "verify_receipt.json"}},
    {"verify": {"verdict": "pass", "receipt": "../verify_receipt.json"}},
    {"verify": {"verdict": "pass", "receipt": "verify_receipt.json", "sha256": "0" * 64}},
])
def test_bundle_never_overrides_invalid_manifest(tmp_path, changes):
    members = _bundle_members()
    manifest = json.loads(members["manifest.json"])
    manifest.update(changes)
    members["manifest.json"] = _json_bytes(manifest)
    with pytest.raises(AttaEvidenceError):
        verify_atta_bundle(_bundle(tmp_path, members), allow_partial=True, allow_degraded=True)


@pytest.mark.parametrize("partial", ["status", "errors", "failed_row"])
def test_bundle_partial_and_degraded_are_independent(tmp_path, partial):
    members = _bundle_members(verdict="degraded")
    manifest = json.loads(members["manifest.json"])
    if partial == "status":
        manifest["status"] = "partial"
    elif partial == "errors":
        manifest["errors"] = [{"format": "step", "error": "unavailable"}]
    else:
        manifest["files"].append({"format": "step", "ok": False})
    members["manifest.json"] = _json_bytes(manifest)
    bundle = _bundle(tmp_path, members)
    with pytest.raises(AttaEvidenceError, match="verdict"):
        verify_atta_bundle(bundle, allow_partial=True)
    with pytest.raises(AttaEvidenceError, match="partial"):
        verify_atta_bundle(bundle, allow_degraded=True)
    report = verify_atta_bundle(bundle, allow_degraded=True, allow_partial=True)
    assert report["verdict"] == report["verify_receipt"]["verdict"] == "degraded"
    assert report["status"] == "partial" and report["verified_file_count"] == 1
    assert report["failed_file_count"] == int(partial == "failed_row")
    # Equal-length changes must still trip the stream digest check.
    sums = _checksums(members)
    members["Test plate.obj"] = members["Test plate.obj"].replace(b"v 1", b"v 2")
    with pytest.raises(AttaEvidenceError, match="sha256"):
        verify_atta_bundle(_bundle(tmp_path, members, checksums=sums),
                           allow_partial=True, allow_degraded=True)


def test_bundle_rejects_missing_nonzip_and_directory(tmp_path):
    invalid = tmp_path / "bad.zip"
    invalid.write_bytes(b"not a ZIP file")
    for path in (tmp_path / "missing.zip", invalid, tmp_path):
        with pytest.raises(AttaEvidenceError):
            verify_atta_bundle(path)


def test_bundle_rejects_symlink_input(tmp_path):
    link = tmp_path / "link.zip"
    try:
        link.symlink_to(_bundle(tmp_path, _bundle_members()))
    except (OSError, NotImplementedError) as exc:
        pytest.skip("symlinks unavailable: %s" % exc)
    with pytest.raises(AttaEvidenceError):
        verify_atta_bundle(link)
