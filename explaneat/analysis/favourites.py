"""Favourite experiments: experiments bookmarked in the explorer (a star in the experiment list).

A favourite marks an experiment worth coming back to, optionally naming the genome to open (the
explained genome, which need not be the experiment's best) and a short label, note and tags
(e.g. ``exp1``). Favourites are a file, not database rows, like the feature pins
(``feature_pins.py``): ``$EXPLANEAT_FAVOURITES_FILE`` or, by default,
``$EXPLANEAT_HOME/favourites.json`` (``~/.explaneat/favourites.json``)::

    {"schema": "explaneat.favourites/1",
     "favourites": {"<experiment id>": {"experiment_id", "experiment_name", "genome_id", "label",
                                        "note", "tags", "added_at", "updated_at"}}}

Keyed by experiment id, so one favourite per experiment; setting it again updates it. Experiment
ids are the same in every database cloned from the same source (explaneat_dev, explaneat_v4), so
one file serves both.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .. import settings

SCHEMA = "explaneat.favourites/1"
FIELDS = ("experiment_name", "genome_id", "label", "note", "tags")


class FavouriteError(ValueError):
    """Invalid favourite content."""


def store_path() -> Path:
    env = os.environ.get("EXPLANEAT_FAVOURITES_FILE")
    if env:
        return Path(env).expanduser().resolve()
    return settings.data_dir() / "favourites.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _uuid(value: Optional[str], what: str) -> Optional[str]:
    if value in (None, ""):
        return None
    try:
        return str(uuid.UUID(str(value)))
    except ValueError as e:
        raise FavouriteError(f"{what} is not a UUID: {value!r}") from e


def _clean_tags(tags: Iterable[Any]) -> List[str]:
    out: List[str] = []
    for t in tags or []:
        s = str(t).strip().lower().replace(" ", "-")
        if s and s not in out:
            out.append(s)
    return out


def _read(path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    p = path or store_path()
    if not p.exists():
        return {}
    data = json.loads(p.read_text())
    if data.get("schema") != SCHEMA:
        raise FavouriteError(f"{p}: not a favourites file (schema {data.get('schema')!r})")
    return dict(data.get("favourites") or {})


def _write(favs: Dict[str, Dict[str, Any]], path: Optional[Path] = None) -> None:
    p = path or store_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps({"schema": SCHEMA, "favourites": dict(sorted(favs.items()))}, indent=1, sort_keys=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.", suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        f.write(body + "\n")
    os.replace(tmp, p)


def list_favourites(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Every favourite, most recently added first."""
    return sorted(_read(path).values(), key=lambda f: f.get("added_at") or "", reverse=True)


def get_favourite(experiment_id: str, path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    return _read(path).get(_uuid(experiment_id, "experiment_id"))


def set_favourite(experiment_id: str, path: Optional[Path] = None, **fields: Any) -> Dict[str, Any]:
    """Add or update the favourite of one experiment. Fields left out keep their stored value."""
    eid = _uuid(experiment_id, "experiment_id")
    unknown = set(fields) - set(FIELDS)
    if unknown:
        raise FavouriteError(f"unknown field(s): {sorted(unknown)}")
    favs = _read(path)
    now = _now()
    fav = dict(favs.get(eid) or {"experiment_id": eid, "experiment_name": None, "genome_id": None,
                                  "label": None, "note": "", "tags": [], "added_at": now})
    for k, v in fields.items():
        if v is None:
            continue
        if k == "genome_id":
            v = _uuid(v, "genome_id")
        elif k == "tags":
            v = _clean_tags(v)
        elif k in ("label", "experiment_name"):
            v = str(v).strip() or None
        else:
            v = str(v)
        fav[k] = v
    fav["updated_at"] = now
    favs[eid] = fav
    _write(favs, path)
    return fav


def remove_favourite(experiment_id: str, path: Optional[Path] = None) -> bool:
    """Remove one experiment's favourite; False when it was not a favourite."""
    eid = _uuid(experiment_id, "experiment_id")
    favs = _read(path)
    if eid not in favs:
        return False
    del favs[eid]
    _write(favs, path)
    return True
