# -*- coding: utf-8 -*-
"""Tests for fail-closed config/port handling in wm_bridge.probe and wm_bridge.cli."""
from __future__ import annotations

import builtins
import contextlib
import gc
import json
import os
import socket
import sys
import warnings

import pytest

BRIDGE_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "bridges",
    "blender",
)
if BRIDGE_ROOT not in sys.path:
    sys.path.insert(0, BRIDGE_ROOT)

from wm_bridge import SCHEMA_ORACLE  # noqa: E402
from wm_bridge import cli as CLI  # noqa: E402
from wm_bridge import probe as P  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_probe_env(monkeypatch):
    monkeypatch.delenv("DSH_BLENDER_WM_ADDON_PORT", raising=False)
    monkeypatch.delenv("DSH_BLENDER_WM_HTTP_PORT", raising=False)


def _unused_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextlib.contextmanager
def _listening_socket():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        yield int(sock.getsockname()[1])


# ---------------------------------------------------------------------------
# _parse_port
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("raw, expected", [(1, 1), (9886, 9886), (65535, 65535), ("9887", 9887), (" 80 ", 80)])
def test_parse_port_accepts_valid_ports(raw, expected):
    assert P._parse_port(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [True, False, 0, -1, 65536, "0", "-1", "65536", "+80", "80.0", "", "  ", "abc", "true", "٢", 9886.0, None, [], {}],
)
def test_parse_port_rejects_invalid_values(raw):
    with pytest.raises(ValueError):
        P._parse_port(raw)


# ---------------------------------------------------------------------------
# load_ports & probe fail-closed config-error cases
# ---------------------------------------------------------------------------
def test_probe_missing_explicit_config_fails_closed_without_tcp(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(P, "tcp_alive", lambda *a, **k: called.append((a, k)) or True)
    missing = tmp_path / "does_not_exist.json"

    assert P.load_ports(str(missing)) == (P.DEFAULT_ADDON_PORT, P.DEFAULT_HTTP_PORT, "config-error:missing")
    res = P.probe(host="127.0.0.1", config_path=str(missing))
    assert res["ok"] is False
    assert res["kind"] == "config-error"
    assert res["ports"] == {"addon": P.DEFAULT_ADDON_PORT, "http": P.DEFAULT_HTTP_PORT, "source": "config-error:missing"}
    assert res["summary"]
    assert res["fix"]
    assert called == []


def test_probe_malformed_json_config_fails_closed_without_tcp(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(P, "tcp_alive", lambda *a, **k: called.append((a, k)) or True)
    bad = tmp_path / "bad.json"
    bad.write_text("{not-json", encoding="utf-8")

    assert P.load_ports(str(bad)) == (P.DEFAULT_ADDON_PORT, P.DEFAULT_HTTP_PORT, "config-error:unreadable")
    res = P.probe(host="127.0.0.1", config_path=str(bad))
    assert res["ok"] is False
    assert res["kind"] == "config-error"
    assert res["ports"]["source"] == "config-error:unreadable"
    assert res["summary"]
    assert res["fix"]
    assert called == []


@pytest.mark.parametrize("payload", ["[]", '"hello"', "123", "true", "null"])
def test_probe_non_dict_json_config_fails_closed(tmp_path, monkeypatch, payload):
    called = []
    monkeypatch.setattr(P, "tcp_alive", lambda *a, **k: called.append((a, k)) or True)
    cfg = tmp_path / "nondict.json"
    cfg.write_text(payload, encoding="utf-8")

    assert P.load_ports(str(cfg)) == (P.DEFAULT_ADDON_PORT, P.DEFAULT_HTTP_PORT, "config-error:unreadable")
    res = P.probe(host="127.0.0.1", config_path=str(cfg))
    assert res["ok"] is False
    assert res["kind"] == "config-error"
    assert res["ports"]["source"] == "config-error:unreadable"
    assert called == []


@pytest.mark.parametrize("key", ["addonPort", "httpPort"])
@pytest.mark.parametrize("bad_port", [True, False, 0, -1, 65536, "abc", "", "65536", 1.5, []])
def test_probe_invalid_port_in_config_fails_closed(tmp_path, monkeypatch, key, bad_port):
    called = []
    monkeypatch.setattr(P, "tcp_alive", lambda *a, **k: called.append((a, k)) or True)
    cfg = tmp_path / "invalid_port.json"
    doc = {"addonPort": 9886, "httpPort": 9887}
    doc[key] = bad_port
    cfg.write_text(json.dumps(doc), encoding="utf-8")

    assert P.load_ports(str(cfg)) == (P.DEFAULT_ADDON_PORT, P.DEFAULT_HTTP_PORT, "config-error:invalid-port")
    res = P.probe(host="127.0.0.1", config_path=str(cfg))
    assert res["ok"] is False
    assert res["kind"] == "config-error"
    assert res["ports"]["source"] == "config-error:invalid-port"
    assert called == []


@pytest.mark.parametrize("env_key", ["DSH_BLENDER_WM_ADDON_PORT", "DSH_BLENDER_WM_HTTP_PORT"])
@pytest.mark.parametrize("bad_env", ["", "0", "-5", "65536", "true", "abc", "80.5"])
def test_probe_invalid_port_in_env_fails_closed(monkeypatch, env_key, bad_env):
    called = []
    monkeypatch.setattr(P, "tcp_alive", lambda *a, **k: called.append((a, k)) or True)
    monkeypatch.setenv(env_key, bad_env)

    assert P.load_ports() == (P.DEFAULT_ADDON_PORT, P.DEFAULT_HTTP_PORT, "config-error:env-invalid")
    res = P.probe(host="127.0.0.1")
    assert res["ok"] is False
    assert res["kind"] == "config-error"
    assert res["ports"]["source"] == "config-error:env-invalid"
    assert called == []


def test_load_ports_default_when_no_config_or_env(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "PKG_ROOT", str(tmp_path))
    assert P.load_ports() == (P.DEFAULT_ADDON_PORT, P.DEFAULT_HTTP_PORT, "default")


# ---------------------------------------------------------------------------
# Valid probe: closed vs open ports
# ---------------------------------------------------------------------------
def test_probe_valid_config_closed_ports_returns_blender_unreachable(tmp_path):
    p_addon = _unused_port()
    p_http = _unused_port()
    cfg = tmp_path / "ports.json"
    cfg.write_text(json.dumps({"addonPort": p_addon, "httpPort": p_http}), encoding="utf-8")

    res = P.probe(host="127.0.0.1", config_path=str(cfg))
    assert res["ok"] is False
    assert res["kind"] == "blender-unreachable"
    assert res["ports"] == {"addon": p_addon, "http": p_http, "source": "config:ports.json"}
    assert res["fix"]


def test_probe_valid_config_open_ports_returns_ok(tmp_path):
    with _listening_socket() as p_addon, _listening_socket() as p_http:
        cfg = tmp_path / "ports.json"
        cfg.write_text(json.dumps({"addonPort": p_addon, "httpPort": p_http}), encoding="utf-8")

        res = P.probe(host="127.0.0.1", config_path=str(cfg))
        assert res["ok"] is True
        assert res["kind"] == "ok"
        assert res["ports"] == {"addon": p_addon, "http": p_http, "source": "config:ports.json"}
        assert res["fix"] == ""


# ---------------------------------------------------------------------------
# CLI probe & validate
# ---------------------------------------------------------------------------
def test_cli_probe_config_error_returns_exit_2(tmp_path, capsys):
    missing = tmp_path / "missing.json"
    rc = CLI.main(["probe", "--host", "127.0.0.1", "--config", str(missing)])
    out = json.loads(capsys.readouterr().out)
    assert rc == 2
    assert out["ok"] is False
    assert out["kind"] == "config-error"
    assert out["ports"]["source"] == "config-error:missing"


def test_cli_probe_open_ports_returns_exit_0(tmp_path, capsys):
    with _listening_socket() as p_addon, _listening_socket() as p_http:
        cfg = tmp_path / "ports.json"
        cfg.write_text(json.dumps({"addonPort": p_addon, "httpPort": p_http}), encoding="utf-8")

        rc = CLI.main(["probe", "--host", "127.0.0.1", "--config", str(cfg)])
        out = json.loads(capsys.readouterr().out)
        assert rc == 0
        assert out["ok"] is True
        assert out["kind"] == "ok"


def test_cli_validate_closes_file_handle_cleanly(tmp_path, monkeypatch, capsys):
    doc_path = tmp_path / "oracle.json"
    doc = {
        "schema": SCHEMA_ORACLE,
        "scene": {"name": "s", "seed": 1, "tick_hz": 30, "world_size": 10, "units": "m"},
        "tracks": [{"entity": "e", "tick": 0, "pos": {"x": 0.0, "y": 0.0, "z": 0.0}}],
    }
    doc_path.write_text(json.dumps(doc), encoding="utf-8")

    opened = []
    real_open = builtins.open

    def tracking_open(file, *args, **kwargs):
        handle = real_open(file, *args, **kwargs)
        if os.fspath(file) == str(doc_path):
            opened.append(handle)
        return handle

    monkeypatch.setattr(builtins, "open", tracking_open)
    try:
        rc = CLI.main(["validate", str(doc_path)])
        assert len(opened) == 1
        was_closed = opened[0].closed
    finally:
        for handle in opened:
            if not handle.closed:
                handle.close()

    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["ok"] is True
    assert was_closed is True

    monkeypatch.undo()
    gc.collect()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        rc2 = CLI.main(["validate", str(doc_path)])
        gc.collect()

    out2 = json.loads(capsys.readouterr().out)
    assert rc2 == 0
    assert out2["ok"] is True
    cli_warnings = [
        w for w in caught
        if issubclass(w.category, ResourceWarning)
        and (
            str(doc_path) in str(w.message)
            or "oracle.json" in str(w.message)
            or w.filename.replace("\\", "/").endswith("wm_bridge/cli.py")
        )
    ]
    assert not cli_warnings
    doc_path.unlink()
    assert not doc_path.exists()
