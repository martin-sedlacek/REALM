"""The collider gate: per engine, which movable assets passed the drop / settle / push probe (host-safe: JSON only).

Written by ``tooling/physics/settle_probe.py --verdicts``, keyed by the asset's geometry hash; only a current,
matching ``pass`` establishes compatibility (``inconclusive``: buffer exhaustion, no asset blamed).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

#: The gate file shipped with the repository.
GATE_PATH = Path(__file__).resolve().parents[1] / "config" / "objects" / "collider_gate.json"


def load_gate(path=GATE_PATH) -> dict:
    """{engine: {asset: {"verdict", "causes", "geometry"}}}; empty when there is no gate file yet."""
    try:
        return json.loads(Path(path).read_text()).get("engines", {})
    except (OSError, ValueError):
        return {}


def write_gate_entries(path, engine: str, entries: dict) -> None:
    "Merge ``entries`` ({asset: record}) into the gate file's ``engine`` table (atomic rewrite)."
    path = Path(path)
    engines = load_gate(path)
    engines.setdefault(engine, {}).update(entries)
    data = dict(doc="REALM collider gate; see realm/assets/collider_gate.py", engines={
        e: dict(sorted(t.items())) for e, t in sorted(engines.items())})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=False) + "\n")
    os.replace(tmp, path)


def failing_assets(engine: str, path=GATE_PATH) -> dict:
    "{asset: causes} of the assets that failed the gate on ``engine`` (``newton`` / ``physx``)."
    return {a: r.get("causes", []) for a, r in load_gate(path).get(engine, {}).items() if r.get("verdict") == "fail"}
