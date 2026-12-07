# REALM10 completion checks

Scene inventory and acceptance checks for the REALM10 twin scenes (`REALM_DROID10_TWIN`, the only DROID suite).
State: the PhysX + Kit phase for the eight non-drawer twins was accepted by the maintainer on 2026-11-12, and
the Newton + OVRTX twin matrix passes at seed 0 ([Status](Status.md)). The two drawer twins are built but
execution-gated. Trained-policy evaluation is deferred; short DROID policy debugging is allowed. Keep the
accepted controllers, gains and render-on-query cadence. Archived DROID100 and reproduction of original-paper
scores are outside this target.

## Scene inventory

`python -m realm validate --matrix` (2026-11-15) compiles the matrix without errors: 162 ready DROID
task/setting cells and 8 declared gates over the ten twins. The eight executable twins hold 134 ready cells and
2 gates; the drawer twins' 28 ready cells (6 gates) are refused at execution by
`realm/environments/availability.py`. The shared engine has 22,552 ready cells and 1,996 refusals. These are
planning counts, not GPU acceptance.

Task objects of the eight executable twins (excluding stage/support geometry), by the noun each spawned asset
carries (`semantic_class` in the twin's `default.yaml`):

| Task | Task objects |
|---|---|
| put_green_block_into_bowl | green block, bowl, corkscrew, table knife, wineglass, water glass, wine bottle |
| put_banana_into_box | banana, box (the 1.x tray's slot), orange, lemon, two dice (white blocks) |
| rotate_marker | marker, yellow card, bowl, jar of puree, teaspoon, plate |
| rotate_mug | mug, chocolate bar, white block, bag of chips |
| pick_spoon | teaspoon, can, lemon half, cup, plate, tray |
| pick_water_bottle | water bottle in a frying pan, lid, orange, bowl |
| stack_cubes | green, yellow, blue and orange blocks, two white blocks (dice) |
| push_switch | light switch on the wall ahead |

The twin configs carry exact object extents and poses; `python -m realm validate` compiles the seed-1234
default plans. The lexical S-MO audit (`python -m realm audit`) flags no prompt on these eight; it flags the two
drawer twins' "cabinet" references. Its hints are review candidates, not confirmed errors: it does not understand
synonyms, geometry, colours or relations, and a zero count does not establish grounding.

## Physics and visual acceptance

The registered `scenes` suite level runs every built twin's Default on the default engine (PhysX + Kit RTX;
`scenes_newton` is the same hold on Newton + OVRTX), one environment, 60 hold steps, reset checks and finite
robot/object states. It retains the existing controller and scene contracts; it does not establish
grasp/placement success or absence of penetration.

```sh
uv run python tests/run_suite.py --level scenes --jobid JOB_ID --strict \
  --out tmp/verification/scenes.json --junit-xml tmp/verification/scenes.xml
```

For raw measured AABBs, articulation states and warmup/final PNGs from every camera, use a fresh output path
inside the GPU container:

```sh
python tests/test_env_smoke.py --all_tasks --steps 60 --sim_preset newton \
  --num_envs 1 --viz none --scene_report_dir /logs/realm10-scenes-RUN_ID
```

This all-task extension is **VERIFY-IN-CONTAINER** until its printed verdict and scene artifacts are reviewed.
For every perturbation setting on DROID, G1D and the YAM profiles, the twin matrix
([Newton matrix](Newton-Matrix.md), `--preset physx` for PhysX + Kit) is the broader check.

Review each task's warmup and final frames beside the planned/measured geometry. Record cell, seed, exact
command, source, evidence path, reviewer and verdict. Check support surfaces, initial penetration, objects
falling during warmup/hold, camera calibration and visibility, articulation limits and collision onsets.
Stable finite states alone do not pass visual review. Correct geometry or contact issues before reviewing
cached language against the actual scene.

Preserve the plan draw order and asset provenance. Language/catalogue changes alter the task distribution and
require review; do not silently substitute objects to make prompts appear grounded.
