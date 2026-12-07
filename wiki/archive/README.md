# Wiki archive

Dated history moved out of the live wiki pages so that each page states the current state. Every file here is a
verbatim snapshot of the page as it stood at `a72e430` (2026-11-15); only relative link targets were rewritten
for this directory. Commits, job ids and numbers are as recorded at the time and may be superseded: the live
page is authoritative. Raw evidence paths (`tmp/...`) refer to the maintainer's checkout and worktrees.

| Archive | Live page | Contents |
|---|---|---|
| [Status-2026.md](Status-2026.md) | [Status](../Status.md) | GPU validation log and maintainer decisions, 2026-11-07 to 2026-11-15: verification takeover, PhysX + Kit acceptance and freeze, galleries, G1D asset and dynamics, drawer gate, shipped categories, Newton integrity checkpoints, room lights |
| [Newton-TODO-2026.md](Newton-TODO-2026.md) | [Newton TODO](../Newton-TODO.md) | Newton investigation log, 2026-11-13 to 2026-11-15: convex seeds, free-body solve, asset qualification, contact residuals, robot interaction, grasp slip, hull threshold, scale check, catalogue ejections, mass rule, plan-time masses, velocity limits; the mass rule's full specification from `realm/assets/mass_rule.py`; the docstrings and comments moved out of `realm/sim/newton_*.py` |
| [Known-Issues-2026.md](Known-Issues-2026.md) | [Known issues](../Known-Issues.md) | Defect investigations, 2026-11-09 to 2026-11-11: mesh query crash, twin layout, plan overlaps, contact buffer, collider default, shipped SDF props under the Robotiq, reset drop, collider gate, twin matrix, body offsets; the module docstrings of `realm/assets/shipped.py` and `collider_gate.py` |
| [Newton-Matrix-2026.md](Newton-Matrix-2026.md) | [Newton matrix](../Newton-Matrix.md) | Twin-matrix campaigns, 2026-11-13 to 2026-11-14: pilots, `eb927e9`, fixed-source `6e63436`, same-plan PhysX reference |
| [Newton-handover-2026-11-14.md](Newton-handover-2026-11-14.md) | [Newton TODO](../Newton-TODO.md) | Agent handover of 2026-11-14 00:02 UTC on branch `newton-integrity` (formerly `wiki/handovers/`) |
| [Running-Evaluations-2026](Running-Evaluations-2026.md) | [Running evaluations](../Running-Evaluations.md) | Chiral-parity reproduction tables, studio and HDRI comparisons; the command-line and wave-loop module docstrings; the docstrings and comments of `realm/environments/env.py` and `realm/eval.py` |
| [Tasks-and-Perturbations-2026](Tasks-and-Perturbations-2026.md) | [Tasks and perturbations](../Tasks-and-Perturbations.md) | Parallel-wave investigations, placement-rule history, sampling and semantic-cache review notes, full plan / perturbation / scoring docstrings moved out of `realm/environments/`; the module docstrings of `realm/assets/catalog.py` and `nouns.py`; the placement rule's docstrings from `realm/placement.py` |
| [REALM10-Twins-2026](REALM10-Twins-2026.md) | [REALM10 twins](../REALM10-Twins.md) | Verification rounds, pi0.5 runs and fixes, drawer and banana-box investigations, galleries, panorama audit |
| [Bimanual-2026](Bimanual-2026.md) | [Shared manipulation engine](../Shared-Robots.md) | Newton Dex1 finger measurements, plan-time docstrings moved out of `realm/environments/bimanual/`; the Dex1 knob comments moved out of `realm/config/bimanual.py`; the docstrings and comments of `realm/sim/bimanual/`, `rubric.py` and `bimanual_eval.py` |
| [Grippers-2026](Grippers-2026.md) | [Grippers](../Grippers.md) | Newton gripper work before it was parked, AIRoA-0 run log and dataset survey |
| [Performance-Verification-2026](Performance-Verification-2026.md) | [Performance verification](../Performance-Verification.md) | The 2026-11-07 Newton camera A/B, collision-capacity and control-batching audit |
| [Performance-2026](Performance-2026.md) | [Performance](../Performance.md) | CPU host component measurements of 2026-11-05 / 06; the pose-table loader timing from `realm/config/io.py` |
| [Logging-2026](Logging-2026.md) | [Logging](../Logging.md) | The motion-metric and episode-bookkeeping docstrings of `realm/metrics.py` |
| [Robots-2026](Robots-2026.md) | [Robots](../Robots.md) | Reasoning and measurements moved out of `realm/robots/` comments: contact offset, gravity on Newton, DROID rotation error and Coriolis model, IK sharding, gripper drive modes |
| [Profile-2026](Profile-2026.md) | [Profile](../Profile.md) | H200 PhysX baseline, Newton phase profiles, wall-clock estimates, memory model, render-scale study |
| [Simulation-2026](Simulation-2026.md) | [Simulation 101](../Simulation-101.md) | Docstrings and comments moved out of `realm/sim/` (outside `bimanual/`): colliders, scene build, cameras and render, launch and presets |
| [User-Docs-2026-11-19](User-Docs-2026-11-19.md) | [Performance](../Performance.md), [Known issues](../Known-Issues.md) | Sections cut from the user pages by the docs overhaul of 2026-11-19: performance design references, implemented optimisations, scene-reuse equivalence, determinism-gate detail; open simulator review items, fixed defects and evidence rules |
| [Robot-Docs-2026-11-19](Robot-Docs-2026-11-19.md) | [Shared engine](../Shared-Robots.md), [Grippers](../Grippers.md), [Profile](../Profile.md), [Architecture](../Architecture.md) | Sections cut by the second docs pass of 2026-11-19: shared-engine Newton differences, Chiral provenance and the G1D arm-replay tables; gripper model audit, jaw coupling, real-camera comparison, PhysX validation, YUBI grip replays, AIRoA-0 log, flange and camera notes; the P5 / P5c profile narratives; Architecture's execution, physics and artifact prose |

Add a page here when a live page's history grows past what a reader needs: move the dated sections verbatim to
`<Page>-<year>.md`, link it from the live page, and add a row above.
