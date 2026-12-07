"""Pair reviewed twin language with existing Default gallery images, preserving render provenance."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
RULES = {"S-PROP": "Visible properties", "S-LANG": "Similar verbs; no articles",
         "S-MO": "Spatial relations", "S-AFF": "Human needs and uses", "S-INT": "World knowledge"}


def build(gallery, output):
    output.mkdir(parents=True, exist_ok=True)
    source = ROOT / "realm/config/twins/semantic_variants.yaml"
    tasks = yaml.safe_load(source.read_text())
    body = ["<h1>DROID twin semantic review</h1><p>Current cached language with existing Default renders. "
            "Images retain their original source state; this page does not claim a fresh GPU run.</p>"]
    evidence = {"language_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "images": {}}
    for task, kinds in tasks.items():
        body.append(f"<h2>{html.escape(task)}</h2>")
        images = sorted((gallery / "img" / task / "Default").glob("ex0_external*.jpg"))
        if not images:
            drawer = ROOT / f"tmp/twins/renders/REALM_DROID10_TWIN__{task}__reset.png"
            images = [drawer] if drawer.exists() else []
        evidence["images"][task] = []
        for image in images:
            evidence["images"][task].append({"path": str(image.resolve()),
                                            "sha256": hashlib.sha256(image.read_bytes()).hexdigest()})
            link = html.escape(os.path.relpath(image.resolve(), output.resolve()))
            body.append(f'<a href="{link}"><img src="{link}" style="max-width:900px;width:100%"></a>')
        if not images:
            body.append("<p>No source image available.</p>")
        for kind, rule in RULES.items():
            body.append(f"<h3>{kind}: {rule}</h3><ul>")
            body.extend(f"<li>{html.escape(prompt)}</li>" for prompt in kinds[kind])
            body.append("</ul>")
    (output / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>Semantic review</title>'
                                       '<body style="max-width:1000px;margin:30px auto;font:17px sans-serif">'
                                       + "\n".join(body) + "</body>")
    (output / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(output / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("tmp/semantic_review"))
    args = parser.parse_args()
    build(args.gallery, args.out)
