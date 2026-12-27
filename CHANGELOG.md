# Changelog

`VERSION` is the release source of truth. Merging a version bump into `main` tags `v<VERSION>` and publishes a
GitHub release whose notes are that version's section below.

## 1.5.0 (2026-12-28)

- **New simulation stack.** REALM now runs on Isaac Lab 3.0.0 with Isaac Sim 6.2 (PhysX + Kit RTX by default; Newton
  MuJoCo-Warp + OVRTX via `--sim_preset newton`). The OmniGibson / BEHAVIOR-1K dependency is removed.
- **More than 16× faster than v1.0.** Rollouts run in parallel environments on one GPU (maximum throughput on a single
  L40S; see the README figure).
- **More permissive licensing.** The code is MIT, and every bundled asset is CC-BY-4.0, CC0, MIT or Apache-2.0,
  permitting academic and commercial use with attribution. Assets fetched from NVIDIA at install keep their own terms;
  see [Licensing](wiki/Licensing.md).
- **Not comparable with 1.x results.** The simulator, assets and scenes changed, so scores from 1.5.0 on are not
  comparable with those recorded on 1.0.x / 1.1.x.
