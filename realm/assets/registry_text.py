"""Edit the object list as text: entries replaced or inserted, the rest of the file untouched.

``realm/config/objects/objects.yaml`` (realm.assets.wrappers.REGISTRY_FILE) is a sorted dump with a few hand-wrapped
entries; rewriting it whole would reflow those. :func:`merge_entries` replaces the block of each given top-level key, or inserts it at its sorted
place, each block dumped as the normalizer dumps (``yaml.safe_dump``, sorted, width 140). Host-safe.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

TOP_KEY = re.compile(r"^(?![\s#-])(.+?):(\s|$)")


def _blocks(text):
    "The file as (key, block text) pairs in order; key None for leading text before the first entry."
    blocks, key, lines = [], None, []
    for line in text.splitlines(keepends=True):
        match = TOP_KEY.match(line)
        if match:
            blocks.append((key, "".join(lines)))
            # the key up to its own ": " (``usd:<file>`` keys hold a colon)
            key, lines = yaml.safe_load(match.group(1) + ": 0").popitem()[0], [line]
        else:
            lines.append(line)
    blocks.append((key, "".join(lines)))
    return [(k, b) for k, b in blocks if k is not None or b]


def merge_entries(path, entries):
    "Write ``entries`` (key -> mapping) into the registry at ``path``; returns the keys inserted."
    path = Path(path)
    blocks = _blocks(path.read_text())
    dumped = {key: yaml.safe_dump({key: value}, sort_keys=True, width=140) for key, value in entries.items()}
    present = {k for k, _ in blocks}
    out = [(k, dumped.pop(k) if k in dumped else b) for k, b in blocks]
    inserted = sorted(dumped)
    for key in inserted:
        at = next((i for i, (k, _) in enumerate(out) if k is not None and str(k) > str(key)), len(out))
        out.insert(at, (key, dumped[key]))
    path.write_text("".join(b for _, b in out))
    return [k for k in inserted if k not in present]
