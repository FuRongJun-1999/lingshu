# -*- coding: utf-8 -*-
"""Out-of-wheel pure-stdlib Atta MCP & P4/P5 geometry prior adapter.

This package intentionally uses only the Python standard library (zero
``atta``, ``bpy``, ``numpy``, ``scipy``, ``trimesh``, or ``lingshu.world``
imports) so it can run safely both inside the lingshu repo and under
isolated ``python -I`` bridge environments.

Contract schemas produced by this adapter:
- ``SCHEMA_ENTITY = "entity/1"`` (P4 world entity with ``evidence.kind = "prior"``)
- ``SCHEMA_WORLDSTATE = "worldstate/1"`` (P5 canonical hashed world snapshot)
"""
from __future__ import annotations

SCHEMA_ENTITY = "entity/1"
SCHEMA_WORLDSTATE = "worldstate/1"

__all__ = [
    "SCHEMA_ENTITY",
    "SCHEMA_WORLDSTATE",
]
