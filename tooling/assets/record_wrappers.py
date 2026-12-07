"""Rebuild object-list wrappers in source axes and write their measured fields back (container, or usd-core).

    uv run --with usd-core python -m tooling.assets.record_wrappers [KEY ...] [--root BIMANUAL_ROOT]

A wrapper is built from its row's inputs (realm.assets.wrappers.INPUTS) at the size its object spawns at; the
fields this writes (realm.assets.wrappers.MEASURED) are measured on a build at no size (the source's own axes),
and the host derives what a size changes (realm.assets.wrappers.axes / extent). Run it after adding a row or
changing a row's inputs; tests/test_wrappers.py fails while a recorded field disagrees.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from realm.assets.wrappers import MEASURED, REGISTRY_FILE, is_built, load_registry  # noqa: E402
from realm.paths import DATA_ROOT  # noqa: E402


def measured(key, row, root=None) -> dict:
    "The measured fields of a fresh build of ``key`` in source axes (in a temporary folder, deleted afterwards)."
    from realm.sim.wrapper_usd import build

    with tempfile.TemporaryDirectory() as tmp:
        return build(key, row, Path(tmp) / key / "model.usda", root=root)


def record(keys=None, root=None, path=REGISTRY_FILE):
    """Rebuild ``keys`` (default: every built row) and write their measured fields into the object list."""
    path = Path(path)
    text = path.read_text()
    header = "".join(line + "\n" for line in text.splitlines() if line.startswith("#"))
    reg = load_registry(path)
    for key in keys or [k for k, row in reg.items() if is_built(row)]:
        facts = measured(key, reg[key], root)
        for field in MEASURED:
            if field not in facts:
                continue
            if facts[field] is None:
                reg[key].pop(field, None)
            else:
                reg[key][field] = facts[field]
        print(f"OK {key}: {facts['native_extent']}")
    path.write_text(header + yaml.safe_dump(reg, sort_keys=True, width=120))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("keys", nargs="*", help="row keys (default: every built row)")
    parser.add_argument("--root", default=str(DATA_ROOT), help="asset root holding the sources (REALM_BIMANUAL_ROOT)")
    args = parser.parse_args(argv)
    record(args.keys or None, args.root)


if __name__ == "__main__":
    main()
