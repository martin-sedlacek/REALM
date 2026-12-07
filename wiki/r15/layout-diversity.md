# R4.3 Layout diversity per (task, setting), DROID

Gate R4.3 of the [release plan](../REALM-1.5-Release-Plan.md), ledger row in [REALM-1.5-Release](../REALM-1.5-Release.md).
Host only, over plans.

```sh
uv run python -m tooling.physics.release_layouts --out tmp/r15/layouts --seeds 1234 2026 --repeats 25
```

Method (`tooling/physics/release_layouts.py`, tests in `tests/test_release_layouts.py`): the ten twins x 17
settings, per seed one evaluation stream as `realm.eval` plans it (one generator, rollouts 0..24; 25 is the vector
entry's default `--repeats`), the drawers through the planner (their execution gate untouched). Counted per stream:
distinct plan hashes (the env spec without run id and notes), distinct object layouts (every object's name, role,
model with its driven joint, extent and pose), distinct main-object poses, the closest pair of main poses and the
smallest "largest shared-object displacement" between two rollouts. Verdict: Default is one twin layout by design;
a setting whose row changes an object (V-SC, SB-NOUN, SB-VRB, VB-POSE, VB-MOBJ, VSB-NOBJ) must not collapse to one
layout; every other setting must keep Default's object layout and draw more than one plan.

## Verdict

161 ready (task, setting) pairs, 9 declared refusals. Every visual-only and semantic-only setting keeps Default's
object layout exactly (R4.2's "only what it says", at the plan level). Four pairs are flagged:

| task | setting | what | why |
|---|---|---|---|
| put_banana_into_box | SB-NOUN | one layout, one plan over 25 rollouts on both seeds: always "lemon" | one promotable distractor: the orange stands in the box, the two dice share "white block" |
| stack_cubes | SB-NOUN | one layout, one plan: always the blue block | one promotable distractor: `toy_dice2` ("white block") is ambiguous under the noun rule |
| open_drawer | V-VIEW | one plan | the drawers' V-VIEW is pinned to one camera pair, `DRAWER_V_VIEW_KEYS` (1.x `v_view.py`); not a layout setting |
| close_drawer | V-VIEW | one plan | as `open_drawer` |

None of the four moves a plan here. **Maintainer's decision (2026-11-28): all four are kept as documented
exceptions, in line with 1.x**, each with its reason:
- (a) SB-NOUN stays one layout on `put_banana_into_box` and `stack_cubes`: each has one promotable distractor (the
  orange stands in the box; the two dice share "white block", ambiguous under the noun rule). A second candidate
  would need a twin edit or a new noun rule, which 1.x did not have either.
- (b) The drawers' V-VIEW stays pinned to `DRAWER_V_VIEW_KEYS`, the 1.x `v_view.py` behaviour: one camera pair for
  `open_drawer` and `close_drawer`, not a draw from the episode pool.

Both are stated in [Scenes and perturbations](../Tasks-and-Perturbations.md) and the release notes.

Notes: VB-POSE's closest pairs are within 1 cm and 0.4-7.4 deg on the drawers (cabinet yaw range 0..0.57 rad), on
`pick_spoon` seed 2026 (2.7 mm, 0.4 deg) and on `push_switch` (no yaw); VSB-NOBJ repeats models (12-15 distinct of
25: the out-of-domain pool is small); `pick_spoon` VB-MOBJ seed 1234 has one repeated plan (24 of 25).

## Table

170 (task, setting) pairs, seeds [1234, 2026] (values per seed, in that order), 25 rollouts per stream; 9 declared refusals; flagged: 4.

| task | setting | plans | object layouts | main poses | min main translation (m) | its rotation (deg) | min layout distance (m) | verdict |
|---|---|---|---|---|---|---|---|---|
| put_green_block_into_bowl | Default | 1 / 1 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | one twin layout (by design) |
| put_green_block_into_bowl | V-AUG | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| put_green_block_into_bowl | V-VIEW | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| put_green_block_into_bowl | V-SC | 25 / 25 | 25 / 25 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.2477 / 0.2629 | layouts vary |
| put_green_block_into_bowl | V-LIGHT | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| put_green_block_into_bowl | S-PROP | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| put_green_block_into_bowl | S-LANG | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| put_green_block_into_bowl | S-MO | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| put_green_block_into_bowl | S-AFF | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| put_green_block_into_bowl | S-INT | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| put_green_block_into_bowl | B-HOBJ | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| put_green_block_into_bowl | SB-NOUN | 5 / 5 | 5 / 5 | 5 / 5 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | layouts vary |
| put_green_block_into_bowl | SB-VRB | 12 / 14 | 5 / 6 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | layouts vary |
| put_green_block_into_bowl | VB-POSE | 25 / 25 | 25 / 25 | 25 / 25 | 0.0030 / 0.0018 | 151.0 / 169.2 | 0.0030 / 0.0018 | layouts vary |
| put_green_block_into_bowl | VB-MOBJ | 25 / 25 | 25 / 25 | 15 / 13 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | layouts vary |
| put_green_block_into_bowl | VSB-NOBJ | 12 / 12 | 12 / 12 | 12 / 12 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | layouts vary |
| put_green_block_into_bowl | V-BG | 4 / 4 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| put_banana_into_box | Default | 1 / 1 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | one twin layout (by design) |
| put_banana_into_box | V-AUG | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| put_banana_into_box | V-VIEW | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| put_banana_into_box | V-SC | 25 / 25 | 25 / 25 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.1746 / 0.1374 | layouts vary |
| put_banana_into_box | V-LIGHT | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| put_banana_into_box | S-PROP | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| put_banana_into_box | S-LANG | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| put_banana_into_box | S-MO | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| put_banana_into_box | S-AFF | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| put_banana_into_box | S-INT | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| put_banana_into_box | B-HOBJ | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| put_banana_into_box | SB-NOUN | 1 / 1 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | COLLAPSES to one layout (seed 1234, 2026) |
| put_banana_into_box | SB-VRB | 12 / 15 | 5 / 6 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | layouts vary |
| put_banana_into_box | VB-POSE | 25 / 25 | 25 / 25 | 25 / 25 | 0.0017 / 0.0005 | 95.1 / 163.7 | 0.0017 / 0.0005 | layouts vary |
| put_banana_into_box | VB-MOBJ | 25 / 25 | 25 / 25 | 11 / 10 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | layouts vary |
| put_banana_into_box | VSB-NOBJ | 12 / 12 | 12 / 12 | 11 / 11 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | layouts vary |
| put_banana_into_box | V-BG | 4 / 4 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| rotate_marker | Default | 1 / 1 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | one twin layout (by design) |
| rotate_marker | V-AUG | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| rotate_marker | V-VIEW | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| rotate_marker | V-SC | 25 / 25 | 25 / 25 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.1447 / 0.2118 | layouts vary |
| rotate_marker | V-LIGHT | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| rotate_marker | S-PROP | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| rotate_marker | S-LANG | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| rotate_marker | S-MO | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| rotate_marker | S-AFF | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| rotate_marker | S-INT | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| rotate_marker | B-HOBJ | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| rotate_marker | SB-NOUN | 4 / 4 | 4 / 4 | 4 / 4 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | layouts vary |
| rotate_marker | SB-VRB | 25 / 25 | 25 / 25 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0028 / 0.0043 | layouts vary |
| rotate_marker | VB-POSE | 25 / 25 | 25 / 25 | 25 / 25 | 0.0011 / 0.0049 | 38.9 / 120.8 | 0.0010 / 0.0049 | layouts vary |
| rotate_marker | VB-MOBJ | 25 / 25 | 25 / 25 | 10 / 14 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | layouts vary |
| rotate_marker | VSB-NOBJ | 15 / 12 | 15 / 12 | 13 / 11 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | layouts vary |
| rotate_marker | V-BG | 4 / 4 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| rotate_mug | Default | 1 / 1 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | one twin layout (by design) |
| rotate_mug | V-AUG | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| rotate_mug | V-VIEW | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| rotate_mug | V-SC | 25 / 25 | 25 / 25 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.1657 / 0.1533 | layouts vary |
| rotate_mug | V-LIGHT | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| rotate_mug | S-PROP | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| rotate_mug | S-LANG | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| rotate_mug | S-MO | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| rotate_mug | S-AFF | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| rotate_mug | S-INT | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| rotate_mug | B-HOBJ | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| rotate_mug | SB-NOUN | 3 / 3 | 3 / 3 | 3 / 3 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | layouts vary |
| rotate_mug | SB-VRB | 25 / 25 | 25 / 25 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0059 / 0.0023 | layouts vary |
| rotate_mug | VB-POSE | 25 / 25 | 25 / 25 | 25 / 25 | 0.0043 / 0.0036 | 49.9 / 147.9 | 0.0044 / 0.0036 | layouts vary |
| rotate_mug | VB-MOBJ | 25 / 25 | 25 / 25 | 22 / 20 | 0.0001 / 0.0000 | 0.0 / 0.0 | 0.0001 / 0.0000 | layouts vary |
| rotate_mug | VSB-NOBJ | 12 / 12 | 12 / 12 | 11 / 11 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | layouts vary |
| rotate_mug | V-BG | 4 / 4 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| pick_spoon | Default | 1 / 1 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | one twin layout (by design) |
| pick_spoon | V-AUG | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| pick_spoon | V-VIEW | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| pick_spoon | V-SC | 25 / 25 | 25 / 25 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.1418 / 0.1353 | layouts vary |
| pick_spoon | V-LIGHT | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| pick_spoon | S-PROP | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| pick_spoon | S-LANG | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| pick_spoon | S-MO | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| pick_spoon | S-AFF | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| pick_spoon | S-INT | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| pick_spoon | B-HOBJ | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| pick_spoon | SB-NOUN | 3 / 3 | 3 / 3 | 3 / 3 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | layouts vary |
| pick_spoon | SB-VRB | 25 / 25 | 25 / 25 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0040 / 0.0041 | layouts vary |
| pick_spoon | VB-POSE | 25 / 25 | 25 / 25 | 25 / 25 | 0.0022 / 0.0027 | 18.8 / 0.4 | 0.0022 / 0.0027 | layouts vary |
| pick_spoon | VB-MOBJ | 24 / 25 | 24 / 24 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | layouts vary |
| pick_spoon | VSB-NOBJ | 12 / 12 | 12 / 12 | 10 / 11 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | layouts vary |
| pick_spoon | V-BG | 4 / 4 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| pick_water_bottle | Default | 1 / 1 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | one twin layout (by design) |
| pick_water_bottle | V-AUG | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| pick_water_bottle | V-VIEW | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| pick_water_bottle | V-SC | 25 / 25 | 25 / 25 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.1730 / 0.0927 | layouts vary |
| pick_water_bottle | V-LIGHT | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| pick_water_bottle | S-PROP | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| pick_water_bottle | S-LANG | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| pick_water_bottle | S-MO | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| pick_water_bottle | S-AFF | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| pick_water_bottle | S-INT | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| pick_water_bottle | B-HOBJ | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| pick_water_bottle | SB-NOUN | 3 / 3 | 3 / 3 | 3 / 3 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | layouts vary |
| pick_water_bottle | SB-VRB | 25 / 25 | 25 / 25 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0031 / 0.0059 | layouts vary |
| pick_water_bottle | VB-POSE | 25 / 25 | 25 / 25 | 25 / 25 | 0.0055 / 0.0047 | 88.1 / 107.2 | 0.0055 / 0.0046 | layouts vary |
| pick_water_bottle | VB-MOBJ | 25 / 25 | 25 / 25 | 19 / 15 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | layouts vary |
| pick_water_bottle | VSB-NOBJ | 13 / 13 | 13 / 13 | 11 / 12 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | layouts vary |
| pick_water_bottle | V-BG | 4 / 4 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| stack_cubes | Default | 1 / 1 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | one twin layout (by design) |
| stack_cubes | V-AUG | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| stack_cubes | V-VIEW | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| stack_cubes | V-SC | 25 / 25 | 25 / 25 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.1160 / 0.1127 | layouts vary |
| stack_cubes | V-LIGHT | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| stack_cubes | S-PROP | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| stack_cubes | S-LANG | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| stack_cubes | S-MO | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| stack_cubes | S-AFF | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| stack_cubes | S-INT | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| stack_cubes | B-HOBJ | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| stack_cubes | SB-NOUN | 1 / 1 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | COLLAPSES to one layout (seed 1234, 2026) |
| stack_cubes | SB-VRB | 14 / 13 | 11 / 12 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | layouts vary |
| stack_cubes | VB-POSE | 25 / 25 | 25 / 25 | 25 / 25 | 0.0115 / 0.0019 | 120.8 / 100.0 | 0.0115 / 0.0019 | layouts vary |
| stack_cubes | VB-MOBJ | 25 / 25 | 25 / 25 | 13 / 12 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0001 | layouts vary |
| stack_cubes | VSB-NOBJ | 14 / 12 | 14 / 12 | 14 / 11 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | layouts vary |
| stack_cubes | V-BG | 4 / 4 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| push_switch | Default | 1 / 1 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | one twin layout (by design) |
| push_switch | V-AUG | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| push_switch | V-VIEW | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| push_switch | V-SC | 25 / 25 | 25 / 25 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0859 / 0.0879 | layouts vary |
| push_switch | V-LIGHT | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| push_switch | S-PROP | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| push_switch | S-LANG | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| push_switch | S-MO | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| push_switch | S-AFF | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| push_switch | S-INT | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| push_switch | B-HOBJ | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| push_switch | SB-NOUN | | | | | | | refused (declared) |
| push_switch | SB-VRB | | | | | | | refused (declared) |
| push_switch | VB-POSE | 25 / 25 | 25 / 25 | 25 / 25 | 0.0020 / 0.0084 | 0.0 / 0.0 | 0.0019 / 0.0084 | layouts vary |
| push_switch | VB-MOBJ | 25 / 25 | 25 / 25 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | layouts vary |
| push_switch | VSB-NOBJ | | | | | | | refused (declared) |
| push_switch | V-BG | 4 / 4 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| open_drawer | Default | 1 / 1 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | one twin layout (by design) |
| open_drawer | V-AUG | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| open_drawer | V-VIEW | 1 / 1 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | DRAWS NOTHING (one plan, seed 1234, 2026) |
| open_drawer | V-SC | 25 / 25 | 25 / 25 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.1218 / 0.1273 | layouts vary |
| open_drawer | V-LIGHT | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| open_drawer | S-PROP | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| open_drawer | S-LANG | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| open_drawer | S-MO | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| open_drawer | S-AFF | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| open_drawer | S-INT | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| open_drawer | B-HOBJ | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| open_drawer | SB-NOUN | 2 / 2 | 2 / 2 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | layouts vary |
| open_drawer | SB-VRB | | | | | | | refused (declared) |
| open_drawer | VB-POSE | 25 / 25 | 25 / 25 | 25 / 25 | 0.0032 / 0.0012 | 7.4 / 1.8 | 0.0033 / 0.0012 | layouts vary |
| open_drawer | VB-MOBJ | | | | | | | refused (declared) |
| open_drawer | VSB-NOBJ | | | | | | | refused (declared) |
| open_drawer | V-BG | 4 / 4 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| close_drawer | Default | 1 / 1 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | one twin layout (by design) |
| close_drawer | V-AUG | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| close_drawer | V-VIEW | 1 / 1 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | DRAWS NOTHING (one plan, seed 1234, 2026) |
| close_drawer | V-SC | 25 / 25 | 25 / 25 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.1073 / 0.1383 | layouts vary |
| close_drawer | V-LIGHT | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| close_drawer | S-PROP | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| close_drawer | S-LANG | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| close_drawer | S-MO | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| close_drawer | S-AFF | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| close_drawer | S-INT | 3 / 3 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| close_drawer | B-HOBJ | 25 / 25 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
| close_drawer | SB-NOUN | 2 / 2 | 2 / 2 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | layouts vary |
| close_drawer | SB-VRB | | | | | | | refused (declared) |
| close_drawer | VB-POSE | 25 / 25 | 25 / 25 | 25 / 25 | 0.0026 / 0.0019 | 0.9 / 0.4 | 0.0026 / 0.0020 | layouts vary |
| close_drawer | VB-MOBJ | | | | | | | refused (declared) |
| close_drawer | VSB-NOBJ | | | | | | | refused (declared) |
| close_drawer | V-BG | 4 / 4 | 1 / 1 | 1 / 1 | 0.0000 / 0.0000 | 0.0 / 0.0 | 0.0000 / 0.0000 | Default's layout, plans vary |
