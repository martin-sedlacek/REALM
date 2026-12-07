"""Reproduce the vendored official G1 USD without downloading the full scene archive."""

from __future__ import annotations

import hashlib
import json
import struct
import urllib.request
import zlib
from pathlib import Path


def extract_entry(payload, manifest):
    header = struct.unpack_from("<4s5H3I2H", payload)
    if header[0] != b"PK\x03\x04" or header[3] != 8:
        raise ValueError("expected a deflated ZIP member")
    name = payload[30 : 30 + header[9]].decode()
    if name != manifest["member"]:
        raise ValueError(f"archive member changed: {name}")
    start = 30 + header[9] + header[10]
    data = zlib.decompress(payload[start : start + manifest["compressed_size"]], -15)
    if hashlib.sha256(data).hexdigest() != manifest["sha256"]:
        raise ValueError("G1 USD checksum mismatch")
    return data


def main():
    from realm.paths import DATA_ROOT

    root = DATA_ROOT / "assets/robots/unitree"
    manifest = json.loads((root / "SOURCE.json").read_text())
    url = (
        f"https://huggingface.co/datasets/{manifest['repository']}/resolve/"
        f"{manifest['revision']}/assets.zip?realm_member=g1-fixed"
    )
    first = manifest["offset"]
    last = first + manifest["entry_size"] - 1
    request = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"})
    with urllib.request.urlopen(request, timeout=120) as response:
        if response.status != 206 or not response.headers["Content-Range"].startswith(
            f"bytes {first}-"
        ):
            raise RuntimeError("asset server did not honour the requested range")
        data = extract_entry(response.read(), manifest)
    target = root / Path(manifest["member"]).name
    target.write_bytes(data)
    print(f"PASSED -- {target} matches the pinned Unitree USD")


if __name__ == "__main__":
    main()
