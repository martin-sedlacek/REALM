"""Install the per-task room panoramas from hdri.zip as ``hdri:NAME`` backgrounds.

    uv run python -m realm.assets.install_hdri hdri.zip [--root $REALM_DATA_PATH/realm_assets/realm]

The archive holds ``hdri/hdri_robot_base/<task>/hdri_preview.png`` and ``hdri/hdri_wrist_cam/<task>/hdri_preview.png``
(4096 x 2048 equirectangular, 8-bit). They are copied to ``<root>/assets/third_party/droid_hdri/base__<task>.png``
and ``wrist__<task>.png`` and then usable as ``--background hdri:base__<task>``.
Only image members are extracted, into the target folder, with their names rewritten.
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from realm.common.paths import DATA_ROOT

VARIANTS = {"hdri_robot_base": "base", "hdri_wrist_cam": "wrist"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("archive")
    p.add_argument("--root", default=str(DATA_ROOT),
                   help="REALM asset directory (default: REALM_ASSET_DIR or custom_assets/realm)")
    a = p.parse_args(argv)
    out = Path(a.root) / "assets" / "third_party" / "droid_hdri"
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(a.archive) as z:
        for info in z.infolist():
            parts = Path(info.filename).parts
            if info.is_dir() or len(parts) < 4 or parts[1] not in VARIANTS:
                continue
            if not parts[-1].lower().endswith((".png", ".jpg", ".hdr", ".exr")):
                continue
            target = out / f"{VARIANTS[parts[1]]}__{parts[2]}{Path(parts[-1]).suffix.lower()}"
            with z.open(info) as src, open(target, "wb") as dst:
                dst.write(src.read())
            n += 1
    print(f"installed {n} panoramas under {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
