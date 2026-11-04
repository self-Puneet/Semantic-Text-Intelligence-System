"""Pickle-based persistence for a System's tenant state.

Ingesting ~1000+ real documents per tenant through the real embedding
model takes minutes; nothing about a FastAPI dev-server restart should
force redoing that. `save_tenants`/`load_tenants` (de)serialise
`System.tenants` -- plain dataclasses, dicts, sets and numpy arrays
throughout, so this is safe with the standard `pickle` module. The
embedder itself is never part of this: `System.embedder` holds the live
(possibly GPU-backed) model object and is recreated fresh on load.

Note: if `hnswlib` is ever installed on this machine, `TenantIndex.dense`
would be `_HNSWDense`, which wraps a native `hnswlib.Index` that may not
pickle; this module doesn't special-case that today because the fallback
`_BruteForceDense` (plain numpy) is what's actually in use here (see
NOTES.md).
"""
from __future__ import annotations

import pickle
from pathlib import Path

from .pipeline import TenantState


def save_tenants(tenants: dict[str, TenantState], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        pickle.dump(tenants, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_path.replace(path)  # atomic on POSIX: never leaves a half-written file at `path`


def load_tenants(path: str | Path) -> dict[str, TenantState] | None:
    path = Path(path)
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)
