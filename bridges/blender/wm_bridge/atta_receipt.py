# -*- coding: utf-8 -*-
"""Read-only verification for Atta delivery manifests and in-memory ZIP members.

This module is an external bridge adapter, not an Atta runtime dependency.  It
checks the documented ``atta.deliver/v3`` file receipt before a downstream
world-model tool is allowed to treat an exported asset as a geometry input.
It deliberately does not inspect GLB pixels, rebuild Atta meshes, or write
scene/memory state.

The verifier accepts relative file names.  An absolute file name is accepted
only when the caller supplies an explicit scene root and the resolved file is
inside that root; this accommodates Atta's local delivery output while keeping
path traversal fail-closed.  Callers that want a portable receipt should
rewrite file paths to relative names before sharing it.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import struct
import unicodedata
import zipfile
import zlib
from contextlib import contextmanager
from functools import cache
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any, Dict, Optional

SCHEMA = "atta.deliver/v3"
METHOD = "atta.deliver/v3"
_SHA256_LEN = 64
_FILE_UNITS = ("mm", "m")
_CHECKSUMS = "CHECKSUMS.sha256"
_MAX_MEMBERS = 4096
_MAX_UNPACKED = 1 << 30
_MAX_DOCUMENT = 16 << 20
_MAX_CHECKSUMS = 2 << 20
_RESERVED_STEM = re.compile(r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³]", re.I)


class AttaEvidenceError(ValueError):
    """The manifest is malformed or its evidence cannot be verified."""


def _reject_constant(value: str):
    raise AttaEvidenceError("JSON 含非有限常量：%s" % value)


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise AttaEvidenceError("JSON 含非有限数值：%s" % value)
    return parsed


def _reject_duplicate(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise AttaEvidenceError("JSON 含重复键：%r" % key)
        out[key] = value
    return out


@cache
def _local_file_helper():
    try:
        return import_module("lingshu._local_file")
    except ModuleNotFoundError as exc:
        if exc.name not in ("lingshu", "lingshu._local_file"):
            raise
        # The checkout's bridge CLI also runs with only bridges/blender on sys.path.
        helper = Path(__file__).resolve().parents[3] / "lingshu" / "_local_file.py"
        spec = spec_from_file_location("_wm_bridge_local_file", helper)
        if spec is None or spec.loader is None or not helper.is_file():
            raise AttaEvidenceError("The Atta verifier requires the lingshu checkout or package") from exc
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


@contextmanager
def _open_receipt_file(path):
    helper = _local_file_helper()
    try:
        with helper.open_regular_file(os.fspath(path)) as stream:
            yield stream
    except (helper.LocalFileError, OSError) as exc:
        raise AttaEvidenceError("文件读取失败：%s" % exc) from exc


def load_strict_json(path: os.PathLike[str] | str) -> Dict[str, Any]:
    """Load one JSON object with duplicate-key and NaN/Inf rejection."""
    with _open_receipt_file(path) as stream:
        return _parse_strict_json(stream.read())


def _parse_strict_json(data: bytes) -> Dict[str, Any]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AttaEvidenceError("JSON 必须使用 UTF-8 编码") from exc
    try:
        doc = json.loads(
            text,
            object_pairs_hook=_reject_duplicate,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except AttaEvidenceError:
        raise
    except (TypeError, ValueError, RecursionError) as exc:
        raise AttaEvidenceError("JSON 非法：%s" % exc) from exc
    if not isinstance(doc, dict):
        raise AttaEvidenceError("JSON 顶层必须是对象")
    return doc


def _inside(root: Path, path: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def resolve_relative(root: os.PathLike[str] | str, rel: str) -> Path:
    """Resolve a manifest path below ``root`` without allowing traversal.

    Relative paths are preferred.  Absolute paths are allowed only when they
    remain inside the explicit root; this makes local Atta output usable while
    preventing a manifest from reading arbitrary host files.
    """
    root_path = Path(root).expanduser().resolve()
    if not root_path.is_dir():
        raise AttaEvidenceError("scene root 不是目录：%s" % root)
    if not isinstance(rel, str) or not rel.strip():
        raise AttaEvidenceError("文件 path 必须是非空字符串")
    raw = Path(rel)
    if any(part == ".." for part in raw.parts):
        raise AttaEvidenceError("文件 path 禁止 '..'：%r" % rel)
    candidate = raw.resolve() if raw.is_absolute() else (root_path / raw).resolve()
    if not _inside(root_path, candidate):
        raise AttaEvidenceError("文件 path 越出 scene root：%r" % rel)
    if not candidate.is_file():
        raise AttaEvidenceError("文件不存在或不是普通文件：%s" % candidate)
    return candidate


def _hash_stream(stream, *, max_bytes=None):
    digest = hashlib.sha256()
    count = 0
    while True:
        chunk_size = 1 << 20 if max_bytes is None else min(1 << 20, max_bytes - count + 1)
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        count += len(chunk)
        if max_bytes is not None and count > max_bytes:
            break
        digest.update(chunk)
    return count, digest.hexdigest()


def sha256_file(path: os.PathLike[str] | str) -> str:
    """Return the raw SHA-256 of one regular file."""
    with _open_receipt_file(path) as stream:
        return _hash_stream(stream)[1]


def _hex_sha(value: Any, where: str) -> str:
    if not isinstance(value, str) or len(value) != _SHA256_LEN:
        raise AttaEvidenceError("%s.sha256 必须是 64 位十六进制字符串" % where)
    lowered = value.lower()
    if any(ch not in "0123456789abcdef" for ch in lowered):
        raise AttaEvidenceError("%s.sha256 不是十六进制：%r" % (where, value))
    return lowered


def _file_claims(record: Dict[str, Any], where: str) -> tuple[int, str]:
    digest = _hex_sha(record.get("sha256"), where)
    size = record.get("bytes")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise AttaEvidenceError("%s.bytes 必须是非负整数" % where)
    return size, digest


def _optional_nonempty_str(mapping: Dict[str, Any], key: str, where: str) -> Optional[str]:
    if key not in mapping or mapping[key] is None:
        return None
    value = mapping[key]
    if not isinstance(value, str) or not value.strip():
        raise AttaEvidenceError("%s.%s 必须是非空字符串（收到 %r）" % (where, key, value))
    return value.strip()


def _validate_bevel_policy(raw: Any) -> Optional[Dict[str, Any]]:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise AttaEvidenceError("bevel_policy 必须是对象")
    if "has_mesh_bevel" in raw and not isinstance(raw["has_mesh_bevel"], bool):
        raise AttaEvidenceError("bevel_policy.has_mesh_bevel 必须是布尔值（收到 %r）" % (raw["has_mesh_bevel"],))
    if "action" in raw and raw["action"] is not None:
        act = raw["action"]
        if not isinstance(act, str) or not act.strip():
            raise AttaEvidenceError("bevel_policy.action 必须是非空字符串（收到 %r）" % (act,))
    if "bevel_mm" in raw and raw["bevel_mm"] is not None:
        bmm = raw["bevel_mm"]
        if isinstance(bmm, bool) or not isinstance(bmm, (int, float)) or not math.isfinite(float(bmm)) or float(bmm) < 0.0:
            raise AttaEvidenceError("bevel_policy.bevel_mm 必须是非负有限数值（收到 %r）" % (bmm,))
    return dict(raw)


def _validate_optional_file_fields(record: Dict[str, Any], *, where: str) -> Dict[str, Any]:
    extra: Dict[str, Any] = {}
    backend = _optional_nonempty_str(record, "backend", where)
    if backend is not None:
        extra["backend"] = backend
    if "units" in record and record["units"] is not None:
        units_raw = record["units"]
        if not isinstance(units_raw, str) or not units_raw.strip():
            raise AttaEvidenceError("%s.units 必须是非空字符串（收到 %r）" % (where, units_raw))
        units_norm = units_raw.strip().lower()
        if units_norm not in _FILE_UNITS:
            raise AttaEvidenceError("%s.units 不在允许单位 %s 中：%r" % (where, _FILE_UNITS, units_raw))
        extra["units"] = units_norm
    for count_key in ("n_parts", "n_tris"):
        if count_key in record and record[count_key] is not None:
            val = record[count_key]
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise AttaEvidenceError("%s.%s 必须是非负整数（收到 %r）" % (where, count_key, val))
            extra[count_key] = val
    if "parts" in record and record["parts"] is not None:
        parts = record["parts"]
        if not isinstance(parts, list):
            raise AttaEvidenceError("%s.parts 必须是列表（收到 %r）" % (where, parts))
        norm_parts = []
        for idx, item in enumerate(parts):
            if not isinstance(item, str) or not item.strip():
                raise AttaEvidenceError("%s.parts[%d] 必须是非空字符串（收到 %r）" % (where, idx, item))
            norm_parts.append(item.strip())
        extra["parts"] = norm_parts
    return extra


def verify_file_record(root: os.PathLike[str] | str, record: Dict[str, Any], *, where: str = "files[]") -> Dict[str, Any]:
    """Verify one Atta delivery file record and return a normalized copy.

    Atta writes one row per *file*, and a failed export is still a row: it
    carries ``ok: false`` plus an ``error`` object and (depending on the
    failure) may omit ``path``, ``bytes`` and ``sha256`` entirely.  Such a row
    is a declared failure, not a corrupt receipt — it is returned with
    ``ok: False`` and no hash verification, and the caller decides whether an
    incomplete delivery is acceptable.  Trying to hash it would report a
    misleading "file missing"/"bad sha256" for a manifest that is perfectly
    well formed.
    """
    if not isinstance(record, dict):
        raise AttaEvidenceError("%s 必须是对象" % where)
    fmt = record.get("format")
    if not isinstance(fmt, str) or not fmt.strip():
        raise AttaEvidenceError("%s.format 必须是非空字符串" % where)
    fmt = fmt.strip().lower()
    ok_flag = record.get("ok", True)
    if not isinstance(ok_flag, bool):
        raise AttaEvidenceError("%s.ok 必须是布尔值（收到 %r）" % (where, ok_flag))
    part = record.get("part")
    if part is not None and not isinstance(part, str):
        raise AttaEvidenceError("%s.part 必须是字符串（收到 %r）" % (where, part))
    extra = _validate_optional_file_fields(record, where=where)
    if not ok_flag:
        error = record.get("error")
        row = {"format": fmt, "part": part, "ok": False, "error": error,
               "path": None, "sha256": None, "bytes": None}
        row.update(extra)
        return row
    # ``ok`` is absent on older/simpler receipts; treat that as a success row.
    rel = record.get("path")
    path = resolve_relative(root, rel)
    size, digest = _file_claims(record, where)
    with _open_receipt_file(path) as stream:
        actual_size = os.fstat(stream.fileno()).st_size
        if actual_size != size:
            raise AttaEvidenceError("%s.bytes 不符：receipt=%d disk=%d" % (where, size, actual_size))
        bytes_read, actual_hash = _hash_stream(stream, max_bytes=size)
    if bytes_read != size:
        raise AttaEvidenceError("%s.bytes 不符：receipt=%d read=%d" % (where, size, bytes_read))
    if actual_hash != digest:
        raise AttaEvidenceError("%s.sha256 不符：receipt=%s disk=%s" % (where, digest[:12], actual_hash[:12]))
    row = {"format": fmt, "part": part, "ok": True, "error": None,
           "path": str(path), "sha256": digest, "bytes": size}
    row.update(extra)
    return row


def _nonempty_text(doc: Dict[str, Any], key: str) -> str:
    value = doc.get(key)
    if not isinstance(value, str) or not value.strip():
        raise AttaEvidenceError("缺少非空字段：%s" % key)
    return value


def _verdict(doc: Dict[str, Any], allow_degraded: bool) -> str:
    verdict = doc.get("verdict")
    allowed = ("pass", "degraded") if allow_degraded else ("pass",)
    if not isinstance(verdict, str) or verdict not in allowed:
        raise AttaEvidenceError("verify.verdict 不可作为证据：%r" % verdict)
    return verdict


def validate_manifest(doc: Dict[str, Any], *, allow_degraded: bool = False,
                      allow_partial: bool = False,
                      require_method: str = METHOD) -> Dict[str, Any]:
    """Validate receipt structure without touching any referenced files.

    ``files[]`` is one row per *file*, not per format: an assembly delivery
    exports each part separately (``<stem>_<part>.obj``), so the same ``format``
    legitimately repeats.  The uniqueness key is therefore ``(format, part)``.
    Duplicate ``path`` values are still rejected — one file must not
    be registered twice.

    ``allow_partial`` exists because Atta's own ``status`` is ``partial``
    whenever ``errors`` is non-empty (``engine.py``: ``status = "ok" if files
    and not errors else ("partial" if files else "failed")``).  A partial
    delivery is not the same evidence as a complete one, so it is rejected by
    default; callers must opt in explicitly.  The adapter also treats any
    ``ok: false`` row as partial, even if the producer omitted its errors.
    """
    if not isinstance(doc, dict):
        raise AttaEvidenceError("manifest 顶层必须是对象")
    if doc.get("schema") != SCHEMA:
        raise AttaEvidenceError("schema 不符：期望 %s，收到 %r" % (SCHEMA, doc.get("schema")))
    if "method" in doc:
        method = doc.get("method")
        if method != require_method:
            raise AttaEvidenceError("method 不符：期望 %s，收到 %r" % (require_method, method))
        version = _optional_nonempty_str(doc, "version", "manifest")
    else:
        if require_method != METHOD:
            raise AttaEvidenceError("method 不符：期望 %s，收到 None" % require_method)
        version = doc.get("version")
        if not isinstance(version, str) or not version.strip():
            raise AttaEvidenceError("缺少有效 producer 标识：需要 method=%s 或非空 version" % require_method)
        version = version.strip()
        method = None
    codename = _optional_nonempty_str(doc, "codename", "manifest")
    units = _optional_nonempty_str(doc, "units", "manifest")
    bevel_policy = _validate_bevel_policy(doc.get("bevel_policy")) if "bevel_policy" in doc else None
    model_id = _nonempty_text(doc, "model_id")
    spec_hash = _hex_sha(doc.get("spec_hash"), "spec_hash")
    mesh_hash = _hex_sha(doc.get("mesh_hash"), "mesh_hash")
    verify = doc.get("verify")
    if not isinstance(verify, dict):
        raise AttaEvidenceError("缺 verify 对象")
    verdict = _verdict(verify, allow_degraded)
    receipt = verify.get("receipt")
    if not isinstance(receipt, str) or not receipt.strip():
        raise AttaEvidenceError("verify.receipt 必须是非空路径字符串")
    files = doc.get("files")
    if not isinstance(files, list) or not files:
        raise AttaEvidenceError("files 必须是非空列表")
    errors = doc.get("errors")
    if errors is None:
        errors = []
    if not isinstance(errors, list):
        raise AttaEvidenceError("errors 必须是列表")
    failed_rows = 0
    seen_keys = set()
    seen_paths = set()
    for i, record in enumerate(files):
        if not isinstance(record, dict):
            raise AttaEvidenceError("files[%d] 必须是对象" % i)
        fmt = record.get("format")
        if not isinstance(fmt, str) or not fmt.strip():
            raise AttaEvidenceError("files[%d].format 非法" % i)
        fmt = fmt.strip().lower()
        part = record.get("part")
        if part is not None and not isinstance(part, str):
            raise AttaEvidenceError("files[%d].part 必须是字符串" % i)
        _validate_optional_file_fields(record, where="files[%d]" % i)
        path = record.get("path")
        # A failed export row may legitimately omit ``path``; only success rows
        # are required to name a file.
        ok_flag = record.get("ok", True)
        if not isinstance(ok_flag, bool):
            raise AttaEvidenceError("files[%d].ok 必须是布尔值" % i)
        if not ok_flag:
            failed_rows += 1
        elif not isinstance(path, str) or not path.strip():
            raise AttaEvidenceError("files[%d].path 非法" % i)
        key = (fmt, part)
        if isinstance(path, str) and path.strip():
            if path in seen_paths:
                raise AttaEvidenceError("files 重复 path：%s" % path)
            seen_paths.add(path)
        if ok_flag and key in seen_keys:
            raise AttaEvidenceError(
                "files 重复 (format, part)：%r——同一格式的多个文件必须带 part 区分"
                % (key,))
        seen_keys.add(key)
    # Completeness requires both no export errors and no declared failed rows;
    # a geometry verdict of `pass` alone cannot make a partial delivery whole.
    declared = doc.get("status", "ok")
    if declared not in ("ok", "partial"):
        raise AttaEvidenceError("manifest.status 不可作为证据：%r" % (declared,))
    status = "partial" if errors or failed_rows or declared == "partial" else "ok"
    if status != "ok" and not allow_partial:
        codes = []
        for error in errors:
            if not isinstance(error, dict):
                continue
            label = error.get("format")
            if not isinstance(label, str) or not label.strip():
                label = error.get("code")
            codes.append(label if isinstance(label, str) and label.strip() else "?")
            if len(codes) == 6:
                break
        raise AttaEvidenceError(
            "交付不完整（adapter status=%s，failed_rows=%d，errors=%d 条：%s）——partial 交付不是完整证据，"
            "确需接受请显式传 allow_partial=True"
            % (status, failed_rows, len(errors), ", ".join(codes) or "无错误详情"))
    return {
        "schema": SCHEMA,
        "method": method,
        "version": version,
        "codename": codename,
        "model_id": model_id,
        "spec_hash": spec_hash,
        "mesh_hash": mesh_hash,
        "verdict": verdict,
        "units": units,
        "bevel_policy": bevel_policy,
        "status": status,
        "file_count": len(files),
        "verified_file_count": len(files) - failed_rows,
        "failed_file_count": failed_rows,
        "errors": errors,
    }


def verify_atta_receipt(scene_dir: os.PathLike[str] | str, *, manifest_path: Optional[os.PathLike[str] | str] = None,
                        allow_degraded: bool = False, allow_partial: bool = False,
                        require_method: str = METHOD) -> Dict[str, Any]:
    """Validate an Atta delivery manifest and every referenced file.

    The returned value is a provenance summary.  No file is copied and no
    world-model state is mutated.  ``scene_dir`` is always the containment root.

    Only rows that Atta marked as successful are hash-verified: a row with
    ``ok: false`` is a declared failure and carries no ``bytes``/``sha256``.
    Accepting such a delivery requires ``allow_partial=True``.
    """
    root = Path(scene_dir).expanduser().resolve()
    path = Path(manifest_path).expanduser() if manifest_path is not None else None
    if path is None:
        candidates = sorted(root.glob("*_manifest.json")) if root.is_dir() else []
        if len(candidates) != 1:
            raise AttaEvidenceError("scene root 必须恰好有一个 *_manifest.json，得到 %d" % len(candidates))
        path = candidates[0]
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if not _inside(root, path):
        raise AttaEvidenceError("manifest path 越出 scene root：%s" % path)
    doc = load_strict_json(path)
    summary = validate_manifest(doc, allow_degraded=allow_degraded,
                                allow_partial=allow_partial,
                                require_method=require_method)
    normalized_files = []
    canonical_paths = set()
    for i, record in enumerate(doc["files"]):
        normalized = verify_file_record(root, record, where="files[%d]" % i)
        if normalized["ok"]:
            canonical = os.path.normpath(normalized["path"])
            if canonical in canonical_paths:
                raise AttaEvidenceError("files 重复规范化 path：%s" % normalized["path"])
            canonical_paths.add(canonical)
        normalized_files.append(normalized)
    summary.update({
        "manifest_path": str(path),
        "scene_root": str(root),
        "files": normalized_files,
        "synthetic_ground_truth": True,
        "geometry_proof": "verify receipt only; visual files are tessellated derivatives",
    })
    return summary


def require_portable_path(name: Any) -> str:
    """Check a literal relative archive path before any host normalization."""
    if (not isinstance(name, str) or not name or len(name) > 1024
            or re.search(r'[\\:*?"<>|\x00-\x1f\x7f]', name)):
        raise AttaEvidenceError("unsafe portable path: %r" % (name,))
    for part in name.split("/"):
        if (not part or len(part) > 255 or part != part.strip() or part.endswith(".")
                or _RESERVED_STEM.fullmatch(part.partition(".")[0].rstrip())):
            raise AttaEvidenceError("unsafe portable path: %r" % name)
    return name


def _bundle_index(archive: zipfile.ZipFile) -> Dict[str, zipfile.ZipInfo]:
    """Atta writes regular files only. Inspect the entire index before opening a member."""
    infos = archive.infolist()
    if len(infos) > _MAX_MEMBERS:
        raise AttaEvidenceError("too many ZIP members")
    entries = {}
    folded = set()
    total = 0
    for info in infos:
        # ZipInfo.filename can already have lost a NUL suffix or had separators rewritten.
        name = require_portable_path(info.orig_filename)
        if name != info.filename:
            raise AttaEvidenceError("ambiguous ZIP member name")
        key = unicodedata.normalize("NFC", name).casefold()
        if key in folded:
            raise AttaEvidenceError("duplicate ZIP member: %r" % name)
        folded.add(key)
        mode = stat.S_IFMT(info.external_attr >> 16)
        # DOS volume label, directory and reparse point flags are also unsafe.
        if mode not in (0, stat.S_IFREG) or info.external_attr & 0x418 or info.is_dir():
            raise AttaEvidenceError("non-regular ZIP member: %r" % name)
        if info.flag_bits & 0x41 or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise AttaEvidenceError("encrypted or unsupported ZIP member: %r" % name)
        total += info.file_size
        if (total > _MAX_UNPACKED or info.file_size > 1000 * info.compress_size
                or (info.compress_type == zipfile.ZIP_STORED and info.file_size != info.compress_size)):
            raise AttaEvidenceError("unsafe ZIP size or compression ratio: %r" % name)
        entries[name] = info
    for key in folded:
        prefix, _, _ = key.rpartition("/")
        while prefix:
            if prefix in folded:
                raise AttaEvidenceError("ZIP member also used as directory: %r" % prefix)
            prefix, _, _ = prefix.rpartition("/")
    for required in (_CHECKSUMS, "manifest.json"):
        if required not in entries:
            raise AttaEvidenceError("missing ZIP member: %s" % required)
    return entries


def _bundle_checksums(archive: zipfile.ZipFile, entries: Dict[str, zipfile.ZipInfo]) -> Dict[str, str]:
    info = entries[_CHECKSUMS]
    if info.file_size > _MAX_CHECKSUMS:
        raise AttaEvidenceError("CHECKSUMS.sha256 is too large")
    try:
        text = archive.read(info).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AttaEvidenceError("CHECKSUMS.sha256 must be UTF-8") from exc
    sums = {}
    for line in text.replace("\r\n", "\n").removesuffix("\n").split("\n"):
        if line[64:66] != "  ":
            raise AttaEvidenceError("invalid CHECKSUMS.sha256 line")
        name = require_portable_path(line[66:])
        if name in sums:
            raise AttaEvidenceError("duplicate CHECKSUMS.sha256 entry: %r" % name)
        sums[name] = _hex_sha(line[:64], "CHECKSUMS")
    if set(sums) != set(entries) - {_CHECKSUMS}:
        raise AttaEvidenceError("CHECKSUMS.sha256 must cover exactly all other ZIP members")
    return sums


def _bundle_json(archive: zipfile.ZipFile, info: zipfile.ZipInfo, digest: str) -> Dict[str, Any]:
    if info.file_size > _MAX_DOCUMENT:
        raise AttaEvidenceError("bundle document too large: %s" % info.filename)
    data = archive.read(info)
    if len(data) != info.file_size or hashlib.sha256(data).hexdigest() != digest:
        raise AttaEvidenceError("ZIP sha256 mismatch: %s" % info.filename)
    return _parse_strict_json(data)


def _check_bundle_receipt(receipt: Dict[str, Any], manifest: Dict[str, Any],
                          digest: str, allow_degraded: bool) -> Dict[str, Any]:
    verify = manifest["verify"]
    path = verify["receipt"]
    verdict = _verdict(receipt, allow_degraded)
    if verdict != verify["verdict"] or ("pass" in receipt and receipt["pass"] is not (verdict == "pass")):
        raise AttaEvidenceError("inconsistent verification verdict")
    if receipt.get("receipt_path", path) != path:
        raise AttaEvidenceError("inconsistent verification receipt_path")
    if "method" in receipt and receipt["method"] not in ("atta.verify/v3", "atta.assembly.verify/v1"):
        raise AttaEvidenceError("invalid verification method")
    if receipt.get("model_id", manifest["model_id"]) != manifest["model_id"]:
        raise AttaEvidenceError("inconsistent verification model_id")
    for key in ("mesh_hash", "spec_hash"):
        if key in receipt and _hex_sha(receipt[key], key) != manifest[key].lower():
            raise AttaEvidenceError("inconsistent verification %s" % key)
    for key in ("sha256", "receipt_sha256"):
        if key in verify and _hex_sha(verify[key], "verify") != digest:
            raise AttaEvidenceError("verification receipt sha256 mismatch")
    result = {"path": path, "sha256": digest, "verdict": verdict}
    if "intent" in receipt:
        if receipt["intent"] not in ("manufacture", "asset", "scene", "concept"):
            raise AttaEvidenceError("invalid verification intent")
        result["intent"] = receipt["intent"]
    return result


def _verify_bundle(archive: zipfile.ZipFile, *, allow_degraded: bool, allow_partial: bool,
                   require_method: str) -> Dict[str, Any]:
    entries = _bundle_index(archive)
    sums = _bundle_checksums(archive, entries)
    manifest = _bundle_json(archive, entries["manifest.json"], sums["manifest.json"])
    summary = validate_manifest(manifest, allow_degraded=allow_degraded, allow_partial=allow_partial,
                                require_method=require_method)
    receipt_name = require_portable_path(manifest["verify"]["receipt"])
    if (receipt_name not in sums or receipt_name in ("manifest.json", "spec.json")
            or ("verify_receipt.json" in sums and receipt_name != "verify_receipt.json")):
        raise AttaEvidenceError("missing or ambiguous verify.receipt member")
    receipt = _bundle_json(archive, entries[receipt_name], sums[receipt_name])
    verification = _check_bundle_receipt(receipt, manifest, sums[receipt_name], allow_degraded)

    documents = {"manifest.json", receipt_name, "spec.json"}
    payloads = set(sums) - documents
    files = []
    for i, record in enumerate(manifest["files"]):
        where = "files[%d]" % i
        ok = record.get("ok", True)
        if "path" in record and record["path"] is not None:
            require_portable_path(record["path"])
        row = {"format": record["format"].strip().lower(), "part": record.get("part"), "ok": ok}
        if ok:
            name = record["path"]
            if name not in payloads:
                raise AttaEvidenceError("%s.path does not name a bundle payload" % where)
            size, digest = _file_claims(record, where)
            if size != entries[name].file_size or digest != sums[name]:
                raise AttaEvidenceError("%s.bytes or sha256 disagrees with ZIP" % where)
            payloads.remove(name)
            row.update(path=name, bytes=size, sha256=digest)
            row.update(_validate_optional_file_fields(record, where=where))
        files.append(row)
    if payloads or not summary["verified_file_count"]:
        raise AttaEvidenceError("manifest files must describe all bundle payloads")

    # Control documents have already been hashed over the bytes we parsed.
    # Stream the remaining members, including spec.json, without extracting.
    for name, digest in sums.items():
        if name in ("manifest.json", receipt_name):
            continue
        info = entries[name]
        with archive.open(info) as stream:
            count, actual = _hash_stream(stream, max_bytes=info.file_size)
        if count != info.file_size or actual != digest:
            raise AttaEvidenceError("ZIP sha256 mismatch: %s" % name)

    # Omit free-form diagnostic details, which may contain producer-local paths.
    error_count = len(summary.pop("errors"))
    summary.pop("bevel_policy")
    return {
        **summary, "ok": True, "error_count": error_count, "files": files,
        "member_count": len(entries), "checksums": sums, "verify_receipt": verification,
        "synthetic_ground_truth": True,
        "geometry_proof": "verified bundle integrity and producer verdict only",
    }


def verify_atta_bundle(bundle_path: os.PathLike[str] | str, *, allow_degraded: bool = False,
                       allow_partial: bool = False, require_method: str = METHOD) -> Dict[str, Any]:
    """Validate an Atta bundle on a single regular-file handle without extracting it."""
    try:
        with _open_receipt_file(bundle_path) as stream:
            with zipfile.ZipFile(stream, mode="r") as archive:
                return _verify_bundle(archive, allow_degraded=allow_degraded, allow_partial=allow_partial,
                                      require_method=require_method)
    except AttaEvidenceError:
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error, struct.error, EOFError,
            RuntimeError, ValueError, OverflowError, TypeError) as exc:
        raise AttaEvidenceError("invalid Atta ZIP bundle: %s" % exc) from exc
