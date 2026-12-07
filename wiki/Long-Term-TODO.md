# Long-term TODOs

Work the maintainer has parked or deferred beyond the current phase. Do not start it without an explicit
reopen. Newton-specific parked items (swappable grippers on Newton, the drawer velocity probe) are in
[Newton TODO](Newton-TODO.md); the drawer execution gate is in [Status](Status.md#supported-scope).

## One mass-rule evaluation for both spawn paths — 2.0, the maintainer's call (2026-11-27)

REALM's mass rule runs twice per object: at plan time on the stored facts (`realm/config/objects/plan_masses.yaml`,
`realm.environments.masses.plan_mass`: the plan journal and the declared side) and at spawn on the file each preset
spawns (`realm.sim.mass.apply_mass_rule`; on PhysX the shipped SimReady package). PhysX delivers the spawn's number
exactly; it differs from the plan's by up to 0.13 % on the twin objects (R2.1; pinned within 0.2 % by
`tests/test_mass_two_evaluations_usd.py`). For 2.0: one evaluation feeding both, e.g. the spawn authoring the plan's
decision. It moves PhysX masses (by <= 0.13 %), so it is the maintainer's to open.

## B1 follow-ups for 2.0 — the maintainer's call (2026-11-27)

- **The engine-side cause.** On Isaac Lab 47.2 / PhysX, a mixed wave whose object variants span several envs lost
  every robot contact in a fixed env set while the DROID robot carried its self-contact FilteredPairs
  (`realm/sim/articulation.py`, `self_contact_unit`). Neither ingredient alone reproduces it, nor does a plain
  Isaac Lab scene; the USD (groups, filtered-pair targets) is correct per env. 1.5 avoids the structure (one
  prototype per env for a varying object) and refuses it at build; 2.0 should find the cause and report it upstream
  if it is Isaac Lab's or PhysX's.
- **A build-path contact assertion** (a short engine probe of robot-support contact per env at build, refusing the
  run): rejected for 1.5 as an active nudge in the build path; the per-env touch cells and the structural check
  stand in for it.
- **Dropping the self-contact FilteredPairs** for another exclusion of the Robotiq linkage: moves every PhysX result
  (the linkage pressed 20-35 N at rest without it), so a re-baseline.

## PhysX cooked carcass pieces: read them back — 2.0 (2026-11-28)

On the `open_drawer` sweep, PhysX's cooked convex pieces of the cabinet carcass (`drawer/base_link`, 32
convex-decomposition pieces) stand up to 3 mm outside the authored mesh at the front face: the knuckle meets the
carcass at +3.0 mm from the authored hull (201 N) and stops short of the handle bar. The delivered rest offset is 0
on every shape, so it is not an offset. The cooked pieces cannot be read back today (`RESULT_ERROR_INVALID_PARSING`),
so the face is located on the authored hull. 1.5 records it and changes no collider (the PhysX carcass is frozen
behaviour; the reference opens 16/16 through it). For 2.0: read the cooked pieces back and measure the overhang
per piece ([Known issues](Known-Issues.md), R1.6 in the [release ledger](REALM-1.5-Release.md)).

## Gripper force unification for non-DROID embodiments — parked, owned elsewhere (2026-11-22)

DROID's Robotiq keeps its 17 N m/rad, 4 N m drive (maintainer 2026-11-22: engines may differ; the asset's
26 N m drive was tried and reverted, see [Simulation Truth](Simulation-Truth.md)).
G1D, YAM and the other shared robots' grippers (`realm/robots/joint_drive.py`, `realm/robots/grippers.py`) are not
touched there: a colleague owns that work. Do not start it from this list.
Note for that owner: YAM's gripper limit is already 50 N per finger (was 100 N), lowered by c6769e0 to the i2rt
SDK's limit on the real arm; the maintainer kept it (2026-11-22) and leaves its confirmation to the owner.

## Custom and official G1 embodiments — parked (2026-11-12)

Maintainer direction: focus supported embodiment work on **DROID, YAM and G1D**. Park custom
`G1`, `G1_unitree` and `G1_unitree_native` (and the G1 gripper profiles `G1_specialist`, `G1_yubi`); do not
start G1 tuning, solver, render or validation sweeps without an explicit reopen. Implementations, assets, profiles and earlier evidence remain
registered/preserved for future work, but are excluded from the current supported gallery.

On reopening:

- Decide between the Chiral hybrid (G1 arms on G1D body/base) and official full-body G1.
- Reconcile controller gains, gravity conventions, timing, joint frames and camera calibration.
- Recheck simulator response and representative task scenes before claiming task-level support.
- Evaluate trained policies/hardware fidelity separately from earlier plumbing/alignment checks.

Keep the Chiral G1 asset in its original form; decorative legs and their code were removed.
Use the official Unitree asset if full-body legs are wanted. G1D is a distinct, supported rig
with the full upstream identified dynamics; this parking does not apply to it.

## Scripted expert grasping and motion planning — parked (2026-11-12)

Parked by the maintainer. Do not restart expert sweeps or tune grasping unless explicitly reopened.
The expert code, its tests, tools and docs left `main` on 2026-11-19 and live on branch `wip-experts` (from `c4addcc`).
Preserve the frozen sources, videos and partial reports under `tmp/expert_embodiment/`.
The six constrained sweep jobs 282025–282030 were stopped on this request.

- Plan and validate an entire grasp → lift → carry → release trajectory, including receiver access.
- Build measured grasp candidates and contact/clearance checks for thin tools, hollow rims and curved bodies.
- Handle lost grasps and blocked descent without pushing or chasing objects.
- Check feasibility through the lift and destination: a reachable grasp pose alone is insufficient.
- Review humanoid reset posture, arm/table clearance and idle-arm collisions across scene layouts.
- Revisit conservative embodiment workspace envelopes with kinematic and physical evidence.
- Compare repeated seeds only after these primitives are reliable; retain explicit rubric outcomes.

DROID curved-banana geometry improved one matched case from a 1,594-step failure to a 235-step success.
Other spoon/contact, humanoid lift/carry and placement failures remain. This is not solver acceptance.
Details and reproduction history: `wiki/Expert-Solvers.md` on branch `wip-experts`. The partial snapshot is
`tmp/expert_embodiment/parked-summary.json`. Drawers remain independently parked and execution-gated.

The Default-only task × embodiment still-image gallery (DROID, G1D and the YAM profiles) contains no expert
actions; G1's earlier images, in its original Chiral appearance, are kept as historical evidence.

## Identified dynamics: hardware validation — open (2026-11-12)

The maintainer requested Chiral's full G1D identification, including its paired camera payload.
That fit is now enabled on G1D profiles; custom G1 retains nominal dynamics and official Unitree
profiles are unchanged. See [comparison](Shared-Robots.md#chiral-provenance-and-dynamics-gap-2026-11-12).

Simulator readback and step-response checks do not establish agreement with the real lab robot.
A future hardware comparison should replay the identification probes and held-out trajectories.
This does not reopen expert grasping sweeps.

## Steel solver — parked (2026-11-22)

Steel is merged as an experimental engine; its open items (in-hand rotation/slip vs Newton, light-object drop,
throughput) are parked until Newton and PhysX are done on main. See [Steel TODO](Steel-TODO.md).

## High-fidelity per-object physics tuning — parked (2026-11-22)

Per-object physics corrections for a small set of objects, kept out of the benchmark's general rules (one
collider rule, one material per class) until every P0 item is done. Findings to start from when it is unparked:

- **Banana on PhysX slides early** on the incline (tan 0.252 against the declared 0.4) with its shipped SDF
  collider; with the REALM hull it gives 0.425 (lane material-unify, 2026-11-22, `REALM_SHIPPED_ASSETS=off`).
- **Teaspoon on PhysX slides early** (tan 0.315 / 0.306 with the hull, declared 0.4; Newton 0.437): a contact effect
  that depends on push direction. Pushed along the long axis it slides at mu (0.404); pushed across it, either
  sign, at about 0.77 × mu (0.315 at mu 0.4, 0.601 at mu 0.8). No general setting moves it by more than 1.5°:
  contact/rest offset, iterations, PGS, friction correlation distance, torsional patch radius, external-force
  mode and dt/4 were all tried. A box of the same size and mass slides at mu. Probable cause: the hull rests on
  two separated supports with uneven load, and PhysX patch friction does not split friction by load. PhysX 5
  has no other friction model. Plausibly affects other elongated objects. Candidates: a collider with a
  broader footprint, or a measured per-object compensation. Tooling: `computation_probe --tilt_dir/
  --physx_override` (lane `physx-thin`, 2026-11-22, `tmp/code-quality/lanes/physx-thin.md`).
- **Odd material classes from the mass rule's phrase matching**: colour-word primitives (`orange_block` comes out
  produce), `test_tube_rack` comes out glass; a contact-noun override list exists (lane material-defaults).
- **Objects that tip or roll instead of sliding** on the incline (water bottle, mug, marker, banana near 43 deg):
  geometry, not friction; relevant only if a task depends on sliding them.
- **Newton slide probe is not a friction readout**: the first step after the velocity write halves the speed on
  every variant (rotate_mug mu_eff 1.9); use the incline for friction (lane nan-spoon, 2026-11-21).
