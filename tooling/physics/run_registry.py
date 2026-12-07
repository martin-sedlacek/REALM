"""A51.7: which object registry each stored shared-engine run planned with; refuses to compare across registries.

    uv run python -m tooling.physics.run_registry <run root> [<run root> ...]

Reads every ``*.run.json`` manifest under the roots (``realm.run_state.prepare_cell`` writes one per cell; its
``registry_sha256`` is the object registry the run planned with) and prints one line per sha
with its manifest count. Exit status 1 when the roots mix registries (``realm.run_state.require_one_registry``):
their V-SC plans differ, so their results are not comparable. Resume already refuses a different sha
(``prepare_cell``: the manifest is the run's identity).
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path


def manifests(roots) -> list:
    return sorted(p for root in roots for p in Path(root).rglob("*.run.json"))


def main(argv=None) -> int:
    from realm.run_state import registry_shas, require_one_registry

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args(argv)
    found = manifests(args.roots)
    for sha, n in sorted(Counter(registry_shas(found).values()).items(), key=lambda kv: str(kv[0])):
        print(f"{sha or 'none (DROID run)'}: {n} manifests")
    try:
        require_one_registry(found)
    except ValueError as exc:
        print(f"REFUSED: {str(exc).split(':')[0]}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
