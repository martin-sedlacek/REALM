"""Opt-in `--perf` switches, OFF unless named; none changes a plan.

Risk if wrong on the GPU: `medium` can shift an image, a timing or an artifact; `high` can change results
and must be A/B-verified before any benchmark use.
"""

from __future__ import annotations

PERF_FLAGS = {
    "nvtx": "low: label existing wall-clock phases for Nsight Systems; requires CUDA-enabled torch",
    "skip_finished_inference": "high (shared websocket): skip finished slots and their render-query pressure; server RNG consumption changes",
    "profile": "low: record wall-clock phase timings without extra GPU synchronization",
    "sync_profile": "medium: phase timings with a device synchronization before and after every phase, so each bucket holds its own GPU work; attribution only, slower",
    "parallel_inference": "medium: persistent thread pools fan out independent DROID/shared websocket clients",
}


def parse_perf(text) -> frozenset:
    names = frozenset(n.strip() for n in (text or "").split(",") if n.strip())
    unknown = names - set(PERF_FLAGS)
    if unknown:
        raise ValueError(f"unknown --perf switch(es) {sorted(unknown)}; choose from {sorted(PERF_FLAGS)}")
    return names
