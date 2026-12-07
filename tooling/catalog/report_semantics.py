"""Write the complete shipped category inventory and DROID split for review (no network)."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from realm.assets import semantics  # noqa: E402
from realm.assets.catalog import Catalog  # noqa: E402
from realm.environments.perturbations.out_of_domain import catalog_pool  # noqa: E402


def report(directory):
    directory.mkdir(parents=True, exist_ok=True)
    inventory = semantics.inventory()
    counts, packages = Counter(), defaultdict(list)
    rows = []
    for package, row in inventory["packages"].items():
        domain = semantics.package_domain(package)
        counts[domain] += 1
        codes = sorted(semantics.package_codes(package))
        for code in codes:
            packages[code].append(package)
        rows.append((package, domain, " | ".join(codes), row["category_path"], row["source"], row["revision"]))
    def write(name, header, values):
        with (directory / name).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(values)
    write("packages.csv", ["package", "domain", "qcodes", "category_path", "source", "revision"], rows)
    category_rows = []
    for code, entries in sorted(packages.items()):
        category = inventory["categories"][code]
        domain = "in_domain" if code in semantics.in_domain_codes() else (
            "unlisted" if code in semantics.split()["ambiguous_qcodes"] else "out_of_domain")
        category_rows.append((code, category["label"], category["path"], domain, len(entries), " | ".join(entries[:4])))
    write("categories.csv", ["qcode", "label", "path", "domain", "packages", "examples"], category_rows)
    pool = catalog_pool(Catalog.load(), max_dim=.15)
    summary = dict(source=inventory["source"], packages=len(rows), categories=len(packages),
                   domains=dict(counts), measured_droid_ood_pool=[e.package for e in pool])
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = ["# Shipped SimReady categories and DROID split", "",
             f"{len(rows)} packages; {len(packages)} used NVIDIA Wikidata categories. Counts can overlap for multi-code assets.",
             "", f"Package domains: {dict(counts)}. Measured DROID OOD candidates at <= 0.15 m: {len(pool)}.", "",
             "Source identities and category assignments are NVIDIA's; only domain membership is curated by REALM.",
             "This is a metadata inventory, not a physical acceptance claim. See summary.json for source revisions.", "",
             "| Q-code | Shipped label | Domain | Packages |", "|---|---|---|---:|"]
    lines += [f"| {q} | {label.replace('|', '/')} | {domain} | {count} |"
              for q, label, _, domain, count, _ in category_rows]
    (directory / "README.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "source"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("tmp/simready_inventory/review"))
    report(parser.parse_args().out)
