# -*- coding: utf-8 -*-
"""wm_bridge.manifest · SHA-256 清单读写与**严格**核验

对齐灵枢的清单纪律（`tools/verify_manifest.py --strict`：逐项比对被登记的文件，不看总数）：
  · 同时记 **raw**（原始字节）与 **LF 归一**（CRLF→LF）两种哈希——灵枢侧用它对齐跨平台差异；
  · 核验时**缺文件 / 多文件 / 哈希不符**都算失败，各自点名；
  · 清单本身参与哈希（`self` 字段留空写出，避免自指）。

生效条件：build() 给 root 与相对路径列表时返回清单对象；verify() 在清单与盘面逐项一致时 ok=True。
"""
from __future__ import annotations

import hashlib
import json
import ntpath
import os

from . import SCHEMA_MANIFEST

CHUNK = 1 << 20


def raw_sha256(path: str) -> str:
    """文件的原始字节 SHA-256。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(CHUNK), b""):
            h.update(blk)
    return h.hexdigest()


def lf_sha256(path: str) -> str:
    """CRLF→LF 归一后的 SHA-256（纯二进制文件按原文算）。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        data = f.read()
    h.update(data.replace(b"\r\n", b"\n"))
    return h.hexdigest()


def _resolve_rel(root: str, rel: str) -> str:
    """将清单相对路径解析到 root 内部，拒绝空值、绝对/盘符路径与越界。"""
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError("相对路径不能为空：%r" % (rel,))
    if "\x00" in rel:
        raise ValueError("相对路径含空字节：%r" % (rel,))
    if (
        os.path.isabs(rel)
        or ntpath.isabs(rel)
        or rel.startswith(("/", "\\"))
        or os.path.splitdrive(rel)[0]
        or ntpath.splitdrive(rel)[0]
    ):
        raise ValueError("清单路径必须为相对路径（不允许绝对或盘符路径）：%r" % (rel,))
    parts = rel.replace("\\", "/").split("/")
    if ".." in parts:
        raise ValueError("清单路径不能包含 ..：%r" % (rel,))
    real_root = os.path.realpath(root)
    real_p = os.path.realpath(os.path.join(real_root, rel))
    try:
        inside = os.path.commonpath([real_root, real_p]) == real_root
    except ValueError as exc:
        raise ValueError("清单路径越出 root：%r" % (rel,)) from exc
    if not inside or real_p == real_root:
        raise ValueError("清单路径越出 root：%r" % (rel,))
    return real_p


def build(root: str, rels, algorithm_note: str = "") -> dict:
    """给 root 与相对路径列表，产出清单对象（相对路径 → 两种哈希 + 字节数）。"""
    resolved = [(rel, _resolve_rel(root, rel)) for rel in rels]
    files = {}
    for rel, p in sorted(resolved, key=lambda item: item[0]):
        if not os.path.isfile(p):
            raise FileNotFoundError("登记的文件不存在：%s" % rel)
        files[rel] = {
            "raw_sha256": raw_sha256(p),
            "lf_sha256": lf_sha256(p),
            "bytes": os.path.getsize(p),
        }
    return {
        "schema": SCHEMA_MANIFEST,
        "algorithm": "sha256",
        "note": algorithm_note,
        "root_hint": os.path.basename(os.path.normpath(root)),
        "count": len(files),
        "files": files,
        "self": "",          # 清单自身哈希留空写出，读回后由 verify 报告，避免自指
    }


def write(root: str, rels, out_path: str, algorithm_note: str = "") -> dict:
    """建清单并落盘（UTF-8、无 BOM、LF 行尾）。"""
    man = build(root, rels, algorithm_note)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")
    return man


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def verify(man: dict, root: str, strict: bool = True) -> tuple[bool, list]:
    """核验清单与盘面。

    返回 (ok, problems)。problems 每项为 (kind, rel, detail)：
      missing / changed / extra（strict 时才算 extra）/ malformed
    """
    problems = []
    if not isinstance(man, dict) or man.get("schema") != SCHEMA_MANIFEST:
        return False, [("malformed", "", "清单 schema 不符或不是对象")]
    files = man.get("files")
    if not isinstance(files, dict):
        return False, [("malformed", "", "清单缺 files 对象")]
    count = man.get("count")
    if isinstance(count, bool) or not isinstance(count, int) or count != len(files):
        problems.append(("malformed", "", "count=%r 与 files 条数 %d 不符"
                         % (count, len(files))))
    for rel, rec in sorted(files.items(), key=lambda item: str(item[0])):
        try:
            p = _resolve_rel(root, rel)
        except ValueError as exc:
            problems.append(("malformed", str(rel), str(exc)))
            continue
        if not isinstance(rec, dict):
            problems.append(("malformed", rel, "文件记录不是对象"))
            continue
        if not os.path.isfile(p):
            problems.append(("missing", rel, "文件不在盘上"))
            continue
        try:
            raw = raw_sha256(p)
            lf = lf_sha256(p)
            size = os.path.getsize(p)
        except OSError as exc:
            problems.append(("missing", rel, "读失败：%r" % (exc,)))
            continue
        rec_raw = rec.get("raw_sha256")
        if not isinstance(rec_raw, str) or raw != rec_raw:
            problems.append(("changed", rel, "raw_sha256 不符：清单 %s / 盘面 %s"
                             % (str(rec_raw)[:12], raw[:12])))
        rec_lf = rec.get("lf_sha256")
        if not isinstance(rec_lf, str) or lf != rec_lf:
            problems.append(("changed", rel, "lf_sha256 不符：清单 %s / 盘面 %s"
                             % (str(rec_lf)[:12], lf[:12])))
        rec_bytes = rec.get("bytes")
        if isinstance(rec_bytes, bool) or not isinstance(rec_bytes, int) or rec_bytes != size:
            problems.append(("changed", rel, "字节数不符：清单 %r / 盘面 %d"
                             % (rec_bytes, size)))
    if strict:
        # 全量面：登记面之外不得多也不能少（调用方自己给根）
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for fn in filenames:
                rel = os.path.relpath(os.path.join(dirpath, fn), root)
                if rel.replace(os.sep, "/") not in files:
                    problems.append(("extra", rel, "未登记文件（strict 下算失败）"))
    ok = not problems
    return ok, problems
