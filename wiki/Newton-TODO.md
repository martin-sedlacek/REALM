# Newton TODO

PhysX + Kit with the dataset's shipped colliders is the default engine (2026-11-11). Newton + OVRTX is
selectable with `--sim_preset newton`; its twin matrix passes at seed 0 (651 / 651 at `1f5bc21`,
[Status](Status.md#newton--ovrtx-twin-matrix-2026-11-15-1f5bc21)). This page is the one list of what is open on
Newton and where each general fix lives. The investigation log behind it (2026-11-13 to 2026-11-15: mechanisms,
same-state traces, A/B tables, job ids, retractions) is in [archive/Newton-TODO-2026.md](archive/Newton-TODO-2026.md).

Acceptance bar (maintainer): a low rate of objects leaving their support is expected from object geometry;
collision-driven ejections, NaN and crashes are defects.

## Asset compatibility policy (maintainer, 2026-11-13)

Keep shipped source assets unchanged. Do not add object-name or scene-specific physics patches,
hand-adjust mass/inertia/colliders, or tune a scene until a particular object passes. General engine
fixes require reproducible evidence and regressions. Use the same declared drop/hold/push protocol
for assets; record which tested contexts pass or fail. The runtime corpus is 317 measured
catalogue/registry entries, not the entire 2,677-package shipped-category inventory; untested
packages remain unqualified. A pass is bounded by its test conditions,
not proof of compatibility with every possible contact.

Separate failures of an asset/contact pair from invalid tests such as exhausted engine buffers.
A mixed wave's crash alone does not identify which member is incompatible, and isolated passes do
not erase that mixed failure. Gate evidence records protocol, physics version and a test-settings
fingerprint; cached results are reused only for isolated tests. No gate is wired into benchmark
sampling; doing so changes the plan distribution and needs the normal review/version procedure.
Corpus report:

```sh
uv run python -m tooling.physics.compatibility_report --chunks <corpus dir> --expected-assets 317
```

## Open

### Coverage

- [ ] The current-source twin matrix is seed 0 only; seeds 1234 and 2026 were last run on `6e63436`
      ([Newton matrix](Newton-Matrix.md)). Visual review of the rendered matrix is per-gallery only.
- [ ] Shared-engine catalogue tasks (not the twins): the VSB-NOBJ out-of-domain pool, the collider default,
      reset drop, thin-feature and mass rules have host tests only on Newton.
- [ ] **Run-to-run object divergence (measured, not investigated; Newton is reported, not gated).** Two runs of the
      same put_banana_into_box Default cell, same seed (1234) and tree (main 40a04a5f + the drop-probe tooling,
      6143a76e), 16 envs, default (not `--deterministic`) mode, `tooling.physics.drop_probe` drop rows at 10 / 20 /
      50 / 100 mm and 20 mm at 0.3 m/s: the dropped objects' recorded positions differ by up to 7.8-16 mm (banana) and
      52-64 mm (orange) between the runs (`drop_summary --compare`; 2026-11-29, `tmp/code-quality/r15/laneA/drop_ar45/
      put_banana_newton_main{,_repeat}`). PhysX's same-cell repeats are bit-identical (stack_cubes, the 131-env
      sweeps). So a Newton A/B of two trees is judged on what they author and on outcomes, not bit-for-bit.
- [ ] `--deterministic` fails on the larger twin scenes (`ValueError: Dense is unsupported for nv > 60`:
      pick_water_bottle, pick_spoon), so a deterministic A/B of two commits is not available there.
- [ ] Newton runs the registry wrappers with REALM hulls; PhysX maps each wrapper to its shipped package at
      spawn (`realm/assets/shipped.py`). Decide whether Newton should also run the shipped packages, and state it.
- [x] Contact friction by engine: fixed by V1 (one material per class, combine `max` on every engine; GPU census
      2026-11-22, [Simulation truth](Simulation-Truth.md) V1).

### Physics

- [ ] **A light body pinched under or by a heavy one** (engine limitation, not a geometry defect): MuJoCo's soft
      contact resolves an off-centre contact on a body with a tiny moment about one axis as a spin within one
      step. The depth cap bounds it; the plan rule `separate_light_bodies` keeps tasks from setting it up. The
      corpus push waves still show it (spoon, sugar packet); `cleaning_sponge_f01` under the 3.7 kg spray can
      fails in native MuJoCo too. Unqualified for those mixed contexts on Newton (all pass on PhysX):
      `cleaning_sponge_f01`, `consumable_sugarPacket_a01`, `dishware_plastic_spoon_a01`.
- [ ] Pad impedance for light held bodies is built but **off** (`REALM_NEWTON_PAD_SOLIMP=on`): it removed the
      finger-only throws of a 2.4 g spoon but gave 1-10 kN single-step pad forces on heavier objects. A stiffness
      rule that scales with the held body's mass is not built.
- [ ] Joint velocity caps on mimic groups act through the leader: followers still overshoot their own cap
      transiently (Robotiq follower peak 16.4 rad/s against a 10 rad/s cap; PhysX holds 1.6) and the Robotiq
      closes slightly lopsided (0.056 / 0.10 rad). `REALM_NEWTON_VLIMIT_MIMIC=exempt|group` are the A/B modes;
      both leak momentum into the arm.
- [ ] Not reproduced in the current matrix, not fixed at their source either (recheck before closing): the edge
      kick (a 14 g object landing on a table edge at 1 m/s leaves at 5.5-7 m/s), swapped mains ejected in
      pick_water_bottle VSB-NOBJ (95-99 m/s once in 24), thin / flat catalogue NaNs, toppled bottles resting
      5-20 mm into the support after a push, the twin pot lid's 118 hull parts dominating the contact count.
- [x] `realm/config/objects/rest_poses.yaml` records the 10 mm Newton collider rungs: regenerated 2026-11-21
      (6161693; 246 hashes, 36 rows hull -> decomposition, hull / com unchanged, no plan moved); `--check` on
      `integ8` 93610e6 (2026-11-22) is byte-identical.
- [ ] Heterogeneous waves with per-env articulated or fixed-base variants (open_drawer VB-POSE, push_switch
      VB-MOBJ) run one env per wave on Newton (automatic, logged).

### Robot interaction

- [ ] G1D / G1 Dex1 grasps under trained policies score below PhysX + Kit (Chiral eval settings, 4 tasks x 20
      episodes; mostly put_fruit_on_plate). Arm responses agree between engines, so the gap is grasp contact.
      Measured before the grasp-slip fix (impratio 1000, pad condim 6); not rerun since
      ([archive](archive/Newton-TODO-2026.md#physics)).
- [ ] Rare non-finite worlds in large trained-policy waves of G1 (about 1 world in a few hundred at 32-100
      envs; ends as a `PHYSICS_NAN` failure). G1 is parked. Not rerun since the elliptic cone Hessian fix
      (`realm/sim/newton_elliptic_hessian.py`), the cause of the ABC bottles' non-finite worlds.
- [ ] DROID `put_banana_into_box`: the banana slips out of a 40-52 N pinch (hand probe, 16 envs: 0/16 carried at
      the collider-bounds and the centre-of-mass grasp; 14 never rise, or drop in the 5 s hold or at the stop
      after the 0.5 m/s move; PhysX 14/16; R2.4, `tmp/code-quality/r15/laneA/r2batch/HC*`). As delivered: pads mu
      1.0, torsional 0.005, rolling 0.005; banana mu 0.3, torsional 0.005, rolling 1e-4. To read, during the drop:
      per pad the normal and tangential force and their ratio against the delivered mu; the slip velocity; the
      solver's friction options as stepped (cone type, impratio, noslip iterations, condim and the torsional /
      rolling coefficients on pad and banana); the banana's collider pieces in the pinch. Tangential/normal well
      under mu while sliding points at the solver's friction model (probe-only toggles: elliptic cone, impratio,
      noslip); such a change reaches every Newton cell and needs the Newton gates.
- [ ] Before the grippers are unparked on Newton: their 8 Newton substeps were tuned with one collision pass per
      120 Hz tick; rerun that A/B under the 240 Hz refresh. Pad contacts dropped out while the arm accelerated
      ([Grippers](Grippers.md#newton)).

Not a defect: `open_drawer`'s no-skill sweep earns OPEN_JOINT_SMALL on Newton and nothing beyond touch on PhysX;
the engines differ in path, see R1.6 in the [release ledger](REALM-1.5-Release.md) and [Known issues](Known-Issues.md).

### Rendering (OVRTX)

- [ ] OVRTX vs Kit image parity is unreviewed beyond the galleries. V-LIGHT now scales the OVRTX ambient term
      too (`realm.sim.render_cfg.ovrtx_ambient`); compare V-LIGHT draws on both renderers.
- [ ] `pt` / `r` render modes were not rendered with V-LIGHT. The shared engine passes a twin's light draw to
      OVRTX's ambient term (`realm.sim.shared_backend.renderer_cfg`), but not to Kit's.
- [ ] 128 rendered DROID envs exhaust OVRTX memory on a 48 GB L40S.

## Fixed, and where in code

General fixes, none naming an object, task or scene. Newton runtime patches are installed in one order by
`realm.sim.launcher.install_newton_patches` for both launchers (pinned by `tests/test_step_order.py`); the
post-reset tuning is `realm/sim/newton_setup.py`. Knobs are `realm.config.engine.EngineSettings` fields for A/B
probes only; a run prints any non-default value. The "1.9 still needs" column is read from the 1.9 sources, not re-measured (`newton` 1.9.0.dev0, `mujoco_warp` 3.17); "A/B owed" rows wait for the knob A/B (GPU, staged, not run).

| Defect | Fix | Code | A/B knob | 1.9 still needs |
|---|---|---|---|---|
| Penetration turned into metres per second by the stiffness term | contacts deeper than 2 mm moved out to 2 mm before each substep | `realm/sim/newton_depth_cap.py`, `DEPTH_CAP` in `realm/config/engine.py` | `REALM_NEWTON_DEPTH_CAP` | A/B owed |
| Joint velocity limits not enforced by SolverMuJoCo | joint-space impulse at the cap; mimic groups through their leader | `realm/sim/newton_velocity_limit.py` | `REALM_NEWTON_VLIMIT_MIMIC` | yes (from source, not re-measured) |
| Soft friction creep and point pad contacts let grasps slip | impratio 1000; finger pads condim 6 with 5 mm torsional / rolling patch | `NEWTON_IMPRATIO` in `realm/sim/newton_cfg.py`, `realm/sim/newton_pad_friction.py` | `REALM_MJWARP_OVERRIDES=impratio=10`, `REALM_NEWTON_PAD_FRICTION=off` | A/B owed |
| Contacts refreshed at 120 Hz inside a 480 Hz solver | 240 Hz refresh on both engines | `NEWTON_COLLIDE_HZ` in `realm/sim/newton_cfg.py` | `REALM_NEWTON_COLLIDE_HZ` | A/B owed |
| Detection gap of 0, 2 or 10 mm by source asset | one 2 mm gap on every shape after reset | `realm.sim.newton_cfg.set_newton_contact_gap` | `REALM_NEWTON_CONTACT_GAP=authored` | A/B owed |
| Robotiq mimic rows and contacts at MuJoCo's soft 0.02 s default | equality rows and geoms at 0.004 s | `realm/sim/newton_setup.py`, `realm.sim.newton_cfg.tune_newton_contacts` | `REALM_NEWTON_EQ_SOLREF`, `REALM_NEWTON_GEOM_SOLREF` | A/B owed |
| Light task-object joint stops held at ~0.37 N m/rad (refsafe) | task-object joint limits at the contact solref / solimp | `realm.sim.articulation.newton_limit_solref` | `REALM_NEWTON_LIMIT_SOLREF=off` | A/B owed |
| Constraint / contact buffers exhausted on the catalogue reset | 4096 rows / 2048 contacts per world; mesh-contact reducer sized per world from 62 envs | `MJWARP_NJMAX`, `MJWARP_NCONMAX`, `newton_triangle_pairs` in `realm/sim/newton_cfg.py` | | yes (from source, not re-measured) |
| Worlds of a heterogeneous wave need one shape layout | slot variants welded to the slot prim and padded with massless group-0 shapes | `realm/sim/newton_worlds.py` | `REALM_NEWTON_UNIFORM_WORLDS=0` | yes (from source, not re-measured) |
| Per-axis spawn scale over a rotated child became a permuted diagonal | sheared collider maps baked into the points at spawn; sheared primitives meshed | `bake_sheared_colliders`, `mesh_sheared_primitives` in `realm/sim/spawn_normalize.py` | | yes (importer still warns) |
| `physics:rigidBodyEnabled = false` imported as a free body (the DROID desk fell) | such bodies kinematic | `realm/sim/spawn_normalize.py` | | yes (from source, not re-measured: USD 0.26.8 < 26.11) |
| Single hull 10 mm outside a thin object (the teaspoon pinch 21.5 mm wide) | Newton hull / decomposition threshold 10 mm (PhysX 15 mm); piece volume floor on component hulls | `NEWTON_PRECISE_MIN_DEPTH_M` in `realm/sim/colliders/ladder.py`, `realm/sim/colliders/newton_coacd.py` | `REALM_NEWTON_PRECISE_MIN_DEPTH_M` | REALM rule |
| Masses differed by engine (teaspoon 2.3 g Newton, 191 g PhysX) | one material-density mass rule, at plan time and at spawn | `realm/assets/mass_rule.py`, `realm/sim/mass.py`, `realm/environments/masses.py`, `realm/config/objects/plan_masses.yaml` | | REALM rule |
| 5 cm reset drop tipped and threw objects on Newton | Newton drops 2 cm (PhysX keeps 5 cm) | `NEWTON_SPAWN_DROP_M` in `realm/config/shared.py` | | REALM rule |
| Plan-level setups the engine cannot hold | layout rules: solid overlaps, robot clearance at the reset posture, light bodies (1/50 of the mass), stable rest poses | `realm/environments/layout_rules.py` (`separate_solids`, `clear_robot`, `separate_light_bodies`, `realm/environments/rest_poses.py`) | | REALM rule |
| Wrapper material overrides made shipped glass opaque | wrappers are built from the object list with the source materials (2026-11-21); the spawn-time undo is removed | `realm/sim/wrapper_usd.py` | | REALM rule |
| Contact partner columns matched by last path element | matched by full body path | `realm.sim.contact_topology.partner_order` | | REALM rule |
| OVRTX derived-data cache on the 64 MiB container root | persisted under the Kit cache bind | `realm.sim.launcher.ensure_ovrtx_datastore_cache` ([Known issues](Known-Issues.md#troubleshooting)) | `OVRTX_DATASTORE_CACHE_PATH` | maybe not (OVRTX 0.7 `datastore_cache`; unverified) |

Removed in the 1.9 port (`a57b989`, [Status](Status.md#open)), the engine carries them or they no longer fit: MPR
interior seeds, deep-convex face-axis depth, the implicitfast free-body solve, the elliptic-cone Hessian, the midphase
width cap, the narrow-manifold weld.

Evidence for each row (mechanism, same-state reproductions, before/after tables): the matching section of
[archive/Newton-TODO-2026.md](archive/Newton-TODO-2026.md) and [Known issues archive](archive/Known-Issues-2026.md).

## Held by the maintainer

- Steel (needs a new container on the redesigned Isaac Lab solver layer). Newton 1.9 is the image since `a57b989`.
- Drawer twins and all scripted-expert work (the experts are on branch `wip-experts`).

## Steel (`--sim_preset steel`)

- Pad torsion: the spin radius made no measurable difference under Steel's friction patches (probed before the
  gripper velocity-limit exemption); with the current preset an off-centre bottle grasp turns 0.7-1.1 deg
  (MuJoCo-Warp 0.2-0.4). Whether the torsion rows contribute is unmeasured; open with Skild.
  Details in [Engines](Engines.md#steel).
