# R2.1 Delivery census: host half (declared reference and comparison rule)

Gate R2.1 of the [release plan](../REALM-1.5-Release-Plan.md). Ledger row: [REALM-1.5-Release](../REALM-1.5-Release.md).

```sh
# the declared reference (host; usd-core reads the articulated assets' authored joint values and colliders)
uv run --locked --with usd-core==26.11 python -m tooling.physics.delivery_compare reference \
    --json tests/golden/r15_delivery_declared.json --page wiki/r15/delivery-declared.md
uv run --locked --with usd-core==26.11 python -m tooling.physics.delivery_compare reference \
    --json tests/golden/r15_delivery_declared.json --check            # the reference equals this checkout
uv run --locked python -m pytest -q tests/test_delivery_reference.py  # rule on dummy dumps, planted defects
```

## What was done

- **The reference.** [delivery-declared](delivery-declared.md) holds the generated tables;
  `tests/golden/r15_delivery_declared.json` holds the data. It is the declared side for DROID x the ten twins x
  {Default, B-HOBJ} x {physx, newton} at seed 1234: 40 cells, each with its plan hash. The columns are mass,
  inertia (primitives), friction, restitution, combine mode, collider kind, joint limits, gains, effort, velocity
  cap, friction and armature, solver iterations, and time step / decimation / substeps. Contact and rest offsets
  are not declared, because REALM sets none for twin objects. The GPU dump lists the engine's offsets as
  `undeclared`; [authored-attributes](authored-attributes.md) lists where assets author them.
- **New declared fields** (`delivery_compare`, DROID's articulated spawn `realm/sim/objects.py
  articulated_object_cfg`; the shared robots' twins are unchanged):
  - the task joint's effort (the plan's `max_effort`, else `DEFAULT_TASK_JOINT_EFFORT`) and its default damping,
    both x B-HOBJ;
  - the asset's authored `maxJointVelocity`, `jointFriction` (both x B-HOBJ) and `armature`, which the actuator
    leaves in effect;
  - the other joints locked at `LOCK_STIFFNESS` / `LOCK_DAMPING`;
  - per-body masses, clipped per body as `hidden_physics` does. An articulated body with no authored mass is
    weighed at the engine's default density (1000 kg/m^3);
  - per-body collider kinds as authored (the articulated spawn skips the collider rules).
  These cover the cabinet (R1.2) and the switch. For an articulated object the per-body masses replace the
  object's `mass_total`.
- **The comparison rule over the reference** (`compare --reference`, `delivery_summary --reference`). It is
  tested on dummy dumps in `tests/test_delivery_reference.py`:
  - all 40 cells are silent on a dump that delivers them;
  - each of nine planted defects gives exactly one mismatch row: the cap not scaled by B-HOBJ, the cap dropped,
    joint friction not delivered, effort not scaled, a locked drawer left free, a drawer weighed over its hull
    (14 kg), a drawer collider replaced, the cabinet's material not bound, robot solver iterations 64;
  - a carcass shape the engine did not build gives one `not_reported` row;
  - Newton's `CONVEX_MESH` for a drawer hull is silent;
  - a cell outside the reference is refused;
  - the summary reads the reference without planning.

## Dumps on disk (report only, not evidence)

There is no delivery dump from the release image (Newton 1.9 `realm.sif`, after 2026-11-26) under
`REALM_v2_runs/`, the main checkout's `tmp/` or the worktrees' `tmp/`. The newest are the 2026-11-22 censuses
(`tmp/code-quality/p8/a48_gpu/runs/census_9a3f7a8`, `tmp/code-quality/lanes/material-unify/runs_*`): seed 0, on
the pre-1.9 image. They are outside the reference (seed 1234) and were not compared. The R2.1 census (eight-twin GPU queue) never
ran: holder 320547 was cancelled before it started (`tmp/code-quality/r15/laneB/done.txt`).

## For the GPU run

1. **The drawer cells cannot run on `main` today.** `delivery_census` builds through `droid_env`, which calls
   `require_droid_plan_execution`; that raises `NotImplementedError` for `open_drawer` / `close_drawer`
   (`realm/environments/availability.py`). The eight executable twins run now. The drawer cells need the R1.7
   branch, or the drawer GPU queue's R1.2 path.
2. **The cabinet's carcass collider** is authored on the `base_link` Xform, and its mesh has no collision API
   ([authored-attributes](authored-attributes.md) finding 4). A `not_reported` collider row for
   `.*/base_link(/.*)?` means no engine shape there.
3. **Known authored-vs-declared rows** that the summary triages as `authored_overridden_by_declaration`:
   - the switch rocker's authored drive `maxForce` 1 N m against REALM's 1e8 (Simulation-Truth, "not delivered"
     row, open);
   - the Robotiq's 64 / 1 iterations against 16 / 1.
4. **Joint friction semantics** (VERIFY-IN-CONTAINER): the cabinet's authored `jointFriction` 1.0 is PhysX's
   unitless coefficient. The reference declares 1.0 on both engines, so a Newton value in other units shows as a
   mismatch row to explain.

## Proposed ledger line

R2.1 delivery census: host part done on `31276c4` (reference `tests/golden/r15_delivery_declared.json`, rule
tested on dummy dumps incl. planted defects). GPU part, in one held L40S allocation (`srun --overlap`), frozen
worktree at the release commit with `P8D_COMMIT` set. Each command runs once with `--sim_preset physx` and once
with `--sim_preset newton`:

```sh
./scripts/run_apptainer.sh python -u tooling/physics/delivery_census.py --robot DROID \
    --task put_green_block_into_bowl,pick_spoon,pick_water_bottle,put_banana_into_box,rotate_marker,rotate_mug,stack_cubes,push_switch \
    --kind Default,B-HOBJ --seed 1234 --sim_preset physx --num_envs 2 --out /logs/r2_1/dumps
# drawers, once their gate is lifted (R1.7 branch):
./scripts/run_apptainer.sh python -u tooling/physics/delivery_census.py --robot DROID --task open_drawer,close_drawer \
    --kind Default,B-HOBJ --seed 1234 --sim_preset physx --num_envs 2 --out /logs/r2_1/dumps
uv run python -m tooling.physics.delivery_summary <logs>/r2_1 --reference tests/golden/r15_delivery_declared.json
```

Cells: 40 (32 executable now plus 8 drawer cells). Expected time: about 15 min for the 32 cells (the 2026-11-22
census took about 2.5 min per 8 cells per preset), plus about 5 min for the drawer cells.
