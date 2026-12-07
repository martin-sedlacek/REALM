"""Run sand3d programs and export them to OpenUSD (the generation half of the sand3d pipeline).

    <sand3d-venv>/bin/python -I tooling/sand3d_build.py PROGRAM.py OUT_DIR [--entry fn] [--row row.json]

Runs in the sand3d environment (Python 3.13, bpy 5.2, sand3d >= 1.6; see tooling/sand3d_import.md),
never in the Isaac container. PROGRAM.py is a sand3d program: either a file (its entry is the
function named like the file, or ``--entry``) or a dataset row's ``program`` column (``--row``,
then ``entry`` comes from the row; a null entry means the program builds the object as it runs,
as the Sandflow datasets' README describes). Writes OUT_DIR/source.usda (+ program.py,
fingerprint.txt). Then run tooling/sand3d_import.py on it in a process without bpy.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil


def build(program_text, entry, out_dir):
    """Run the program and export ``entry()`` (or the scene's root objects) to OUT_DIR/source.usda."""
    import bpy
    import sand3d as s3d

    bpy.ops.wm.read_factory_settings(use_empty=True)
    ns = {"__name__": "sand3d_program"}
    exec(compile(program_text, "program.py", "exec"), ns)
    if entry:
        obj = ns[entry]()
    else:
        roots = [o for o in bpy.context.scene.objects if o.parent is None]
        obj = roots[0] if len(roots) == 1 else s3d.group("object", *roots)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "source.usda")
    s3d.export(obj, out)
    with open(os.path.join(out_dir, "fingerprint.txt"), "w") as fh:
        fh.write(f"sand3d {getattr(s3d, '__version__', '?')} bpy {bpy.app.version_string}\n")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("program", help="sand3d program file (.py)")
    ap.add_argument("out_dir")
    ap.add_argument("--entry", help="entry function (default: the file's stem, or the row's entry)")
    ap.add_argument("--row", help="dataset row.json carrying 'entry' (program is then the row's program)")
    args = ap.parse_args()
    with open(args.program) as fh:
        text = fh.read()
    entry = args.entry
    if args.row:
        with open(args.row) as fh:
            entry = entry or json.load(fh).get("entry")
    elif not entry:
        entry = os.path.splitext(os.path.basename(args.program))[0]
    out = build(text, entry, args.out_dir)
    dst = os.path.join(args.out_dir, "program.py")
    if os.path.abspath(args.program) != os.path.abspath(dst):
        shutil.copyfile(args.program, dst)
    print(f"OK {out}")


if __name__ == "__main__":
    main()
