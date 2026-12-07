"""Cell-scoped restart/resume bookkeeping without simulator imports."""

from __future__ import annotations

import csv
import json
from pathlib import Path


def completed_rows(report):
    report = Path(report)
    if not report.exists():
        return []
    with report.open() as stream:
        rows = list(csv.DictReader(stream))
    rows.sort(key=lambda row: int(row["run_id"]))
    if [int(row["run_id"]) for row in rows] != list(range(len(rows))):
        raise ValueError(f"{report}: report IDs must be a unique contiguous prefix from zero")
    return rows


def prepare_cell(root, task, kind, identity, *, resume=False):
    """Ready one cell: on ``resume`` keep the committed prefix after checking the manifest, else clear; write it."""
    from realm.realm_logging import close_parquets, plans_path

    root = Path(root)
    identity = json.loads(json.dumps(identity, sort_keys=True))
    report = root/"reports"/f"{task}_{kind}.csv"
    rows = completed_rows(report) if resume else []
    start = len(rows)
    manifest = Path(plans_path(str(root), task, kind)).with_suffix(".run.json")
    if rows and not manifest.exists():
        raise ValueError("resume configuration/source differs or run manifest is missing; use a fresh run")
    recorded = json.loads(manifest.read_text()) if rows else identity
    if recorded != identity:
        fields = sorted(k for k in recorded.keys() | identity.keys() if recorded.get(k) != identity.get(k))
        raise ValueError(f"resume configuration/source differs in {', '.join(fields)}; use a fresh run")
    close_parquets()
    for folder in ("qpos", "actions", "videos"):
        path = root/folder/f"{task}.parquet"
        if path.exists():
            _retain_committed(path, kind, start, required=folder != "videos")
        elif start and folder != "videos":
            raise ValueError(f"{path}: completed report has no trajectory; restart this cell")
    if not resume:
        report.unlink(missing_ok=True)
        report.with_suffix(".summary.json").unlink(missing_ok=True)
    journal = Path(plans_path(str(root), task, kind))
    if start and not journal.exists():
        raise ValueError("completed report has no plan journal; restart this cell")
    if journal.exists():
        # One record per rollout (realm_logging.plan_records); keep the committed prefix only.
        lines = _committed_records(journal, start) if resume and start else []
        if [line["run_id"] for line in lines] != list(range(start)):
            raise ValueError("committed plan journal IDs are missing or duplicated; restart this cell")
        temporary = journal.with_suffix(".tmp")
        temporary.write_text("".join(json.dumps(line, sort_keys=True) + "\n" for line in lines))
        temporary.replace(journal)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest.with_suffix(".tmp")
    temporary.write_text(json.dumps(identity, sort_keys=True, indent=2) + "\n")
    temporary.replace(manifest)
    return rows


def _committed_records(journal, start):
    "The journal's first ``start`` plan records; the uncommitted (possibly truncated) tail is never parsed."
    from realm.realm_logging import plan_records

    records = []
    with open(journal) as stream:
        for raw in stream:
            if len(records) >= start:
                break
            if raw.strip():
                records.extend(plan_records([json.loads(raw)]))
    return records[:start]


def _retain_committed(path, kind, start, *, required):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    metadata = pq.read_table(path, columns=["perturbation", "repeat"]).to_pydict()
    ids = [int(rid) for cell, rid in zip(metadata["perturbation"], metadata["repeat"]) if cell == kind]
    if required and sorted(rid for rid in ids if rid < start) != list(range(start)):
        raise ValueError(f"{path}: committed trajectories are missing or duplicated; restart this cell")
    if not any(rid >= start for rid in ids):
        return
    temporary = path.with_suffix(".restart.tmp")
    with pq.ParquetFile(path) as source:
        compression = {name: "NONE" if name == "video" else "snappy" for name in source.schema_arrow.names}
        with pq.ParquetWriter(temporary, source.schema_arrow, compression=compression) as writer:
            for batch in source.iter_batches(batch_size=1 if "video" in source.schema_arrow.names else 64):
                keep = pc.or_(pc.not_equal(batch.column("perturbation"), kind), pc.less(batch.column("repeat"), start))
                filtered = batch.filter(keep)
                if filtered.num_rows:
                    writer.write_batch(filtered)
    temporary.replace(path)


def registry_shas(manifests) -> dict:
    """``{manifest path: registry_sha256}`` of shared-engine run manifests (``plans/<task>_<kind>.run.json``, written
    by :func:`prepare_cell`); a DROID manifest has none (None)."""
    return {str(path): json.loads(Path(path).read_text()).get("registry_sha256") for path in manifests}


def require_one_registry(manifests):
    """The one object-registry sha every run of ``manifests`` planned with; refuses a comparison across registries
    (A51.7: a V-SC pool, and so every V-SC plan, depends on the repo's object registry, ``REGISTRY_FILE``)."""
    shas = registry_shas(manifests)
    distinct = sorted({sha for sha in shas.values() if sha is not None})
    if len(distinct) > 1:
        listing = "; ".join(f"{path}: {sha}" for path, sha in sorted(shas.items()))
        raise ValueError(f"runs planned with different object registries ({len(distinct)}), not comparable: {listing}")
    return distinct[0] if distinct else None
