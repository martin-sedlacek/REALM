"""Opt-in `--perf` switches, OFF unless named; none changes a plan (risks: wiki/Performance.md).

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


#: Switches that no longer exist, and why: naming one is an error, never a silent no-op.
RETIRED_PERF_FLAGS = {
    "render_passes": "on-demand rendering now renders only the query step, n_pre_obs_renders "
                     "captures deep, for every embodiment (realm.sim.render_schedule); the old "
                     "switch's extra passes never re-rendered and returned stale frames",
    "parallel_dynamics": "the DROID Coriolis term now runs every env in one batched recursion on the "
                         "simulator's device (realm.robots.droid_control.TorchCoriolis), equal to the "
                         "per-env MuJoCo reference within float32 rounding",
    "minimal_backgrounds": "every V-BG wave loads only its own room by default "
                           "(realm.sim.rooms.rooms_for_plan)",
    "batched_cameras": "every render pass captures all views together by default "
                       "(realm.sim.render_schedule)",
    "vectorized_scoring": "the shared engine's scoring reads every object, hand and joint in one packed transfer "
                          "and computes boxes batched across environments by default (ObjectPoses)",
    "reuse_scene": "the DROID engine rebinds a built scene to the next wave whenever layout.reusable accepts it, by "
                   "default on every preset; --fresh_scenes builds every wave",
    "ffmpeg_video": "it is always on: every recorded video streams through the bounded asynchronous ffmpeg encoder "
                    "(realm.video.FfmpegPipe) on both engines; the PNG spool and the in-memory frame list are gone",
    "rowgroup_parquet": "no measurable gain (T9); trajectory and video parquets are rewritten after every rollout, "
                        "so they stay readable while a run is going",
    "skip_warmup_renders": "no measurable gain (T9); the DROID warm-up always renders WARMUP_RENDERS frames "
                           "(realm.config.shared)",
    "sensor_update_per_control_step": "no measurable gain (T9); the shared engine updates its scene buffers after "
                                      "every physics substep",
    "keep_context": "it crashed on Newton from the second wave; every DROID wave that is not rebound builds on a "
                    "fresh SimulationContext (scene reuse is the default)",
}


def parse_perf(text) -> frozenset:
    names = frozenset(n.strip() for n in (text or "").split(",") if n.strip())
    retired = names & set(RETIRED_PERF_FLAGS)
    if retired:
        raise ValueError("; ".join(f"--perf {n} was removed: {RETIRED_PERF_FLAGS[n]}" for n in sorted(retired)))
    unknown = names - set(PERF_FLAGS)
    if unknown:
        raise ValueError(f"unknown --perf switch(es) {sorted(unknown)}; choose from {sorted(PERF_FLAGS)}")
    return names
