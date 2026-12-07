# R0.2 open-items census (DROID)

Gate R0.2 of the [release plan](../REALM-1.5-Release-Plan.md); ledger: [REALM-1.5-Release](../REALM-1.5-Release.md).
Read on `16dd4d2` (2026-11-26). Every line of `wiki/Status.md` (Open), `wiki/Newton-TODO.md`, `wiki/Known-Issues.md`,
`wiki/Simulation-Truth.md` and `wiki/Benchmark-Parity.md` that touches DROID, the ten twins, the Robotiq 2F-85, the
DROID cameras or a setting, plus the non-DROID lines with the reason they stay out. Lines are `file:line` on
`16dd4d2`. Owner: the R stage that closes or restates the item; "out" = not release-relevant.

**Stale** = the line says owed / open / not merged, and the evidence named closes it. Evidence under `tmp/` is in
the main checkout (gitignored). The integrator log is `tmp/code-quality/integrator.md`.

## Status.md, Open

| # | Item | Source | Owner | Note / evidence |
|---|---|---|---|---|
| C1 | 1.9 image owes: known Newton failure cases on 1.9, 1.6.1 workarounds 1.9 makes unnecessary, speed old vs new | Status.md:441-442 | R2.5, R8 | DROID cases: put_banana NaN (C19), press cells (C21); speed is the R8 env-steps/s column |
| C2 | 1.9 image owes: "the tray tasks' twin cells on both engines" | Status.md:442 | R2.1, R2.3 | pick_spoon's twin carries `kitchenware_tray_a01`; the CoACD re-pin split "the plastic tray" differently under 1.9 |
| C3 | Newton 1.9 port with G1, Specialist, YUBI, ABC | Status.md:443-488 | out | non-DROID robots; the DROID twin slice is ledger rows I0 / I1 |
| C4 | V-SC / VB-POSE structural planning fix; drawer twins re-authored for the robot-start audit | Status.md:490-513 | R1.1, R4.4 | twin plans unchanged then; drawer reset geometry to re-audit on the drawer cells |
| C5 | Object-registry provenance of shared-engine results | Status.md:515-525 | out | DROID runs use no registry (Status.md:523) |
| C6 | d4c seed / robot-episode defaults, "rerun on the merged tree is owed" | Status.md:527-544 | out | **closed (doc fixed in this commit)**: done on `028e114`, both engines (integrator.md:3812); shared robots only |
| C7 | P8 simulation-truth: "engine read-back (P8.1) is owed on GPU" | Status.md:546-547 | R2.1 | **closed (doc fixed in this commit)**: P8.1 GPU census ran 2026-11-20 on `6dd09bf` (Simulation-Truth.md:793); R2.1 re-takes it on the release image |
| C8 | One object list (`registry-list`), "GPU slice owed" | Status.md:549-563 | R7.1 | **closed (doc fixed in this commit)**: slice on `72a6720` PhysX 88 + 2 known reviews, Newton 90 / 90 (integrator.md:3729); R7.1 needs the rows the ten twins draw |
| C9 | Wrappers built, not shipped: heading "GPU slice passed", tail "Owed: a representative GPU slice" | Status.md:565-585 | R2.1 | **closed (doc fixed in this commit)** (slice `14bb632`, Status.md:566-569); DROID on Newton runs the wrappers (C35) |
| C10 | Mass rule on PhysX; pick_water_bottle VSB-NOBJ bottle displaced at reset | Status.md:587-596 | R2.5 | reviews were on shared robots; the plan's R2.5 names the DROID bottle |
| C11 | Same-plan PhysX reference partial (DROID 54 / 54, seed 0) | Status.md:597-600 | R8 | R8 is the full PhysX matrix at 1234 |
| C12 | G1D policy scores vs Chiral | Status.md:601-603 | out | G1D |
| C13 | V-BG work light only at seed 0; warehouse lights do not follow V-LIGHT | Status.md:604-605 | R4.5 | also Known-Issues.md:22 |
| C14 | PhysX scene reuse not bit-equal (accepted) | Status.md:606-611 | R2.6 | release notes; `--fresh_scenes` for bit-exact |
| C15 | On-demand query frames differ from every-step frames on PhysX + RTX | Status.md:612-614 | R3.4, R6 | "check trained-policy success before calling them equivalent" needs R6 |
| C16 | PhysX pick_water_bottle V-SC seed 1234 `lid__v7` scene-build failure; second heterogeneous cell per process | Status.md:615-617 | R2.5 | not rechecked since 2026-11-11 |
| C17 | SB-VRB orange planned on the bowl rim | Status.md:618-619 | R4.5 | |
| C18 | Held: Newton 1.9 / Steel; drawer pose; VERSION; DROID studio default | Status.md:623-624 | R1.5, R7.2 | **closed (doc fixed in this commit)** for Newton 1.9 (the image since `a57b989`); drawer pose: does R1's unpark release it?; VERSION: the cut's own file (R7.2); studio default out (parked cosmetic) |
| C19 | Newton PHYSICS_NAN, DROID put_banana_into_box, push probe (about 1 %) | Status.md:625-632 | R2.5 | 20 x 16 on 1.9 |
| C20 | Press into the support is a counted collision; force columns added | Status.md:633-641 | R5.4 | columns `env_contact_force_peak` / `env_contact_impulse` on the R8 output |
| C21 | PhysX press into the support diverges at 16/1 (10 / 6 of 16); 32/1 remedy not adopted | Status.md:642-649 | R2.5 | maintainer's call pending; also Benchmark-Parity.md:33; S10's linkage limits came after (C61) |
| C22 | Shared-robot contact sensors | Status.md:650-655 | out | shared robots |
| C23 | One scoring ladder (P6s2a), "GPU tier 2 owed" | Status.md:656-658 | R5.2 | **closed (doc fixed in this commit)**: tier 2 green 2026-11-17, PhysX 11 / 11 exact, Newton 11 / 11 discrete, synthetic smokes (integrator.md:1806-1810) |
| C24 | One twin plan format (P6s2c1), "GPU tier 2 owed" | Status.md:659-662 | out | **closed (doc fixed in this commit)**: c1 tier 2 green 2026-11-18, PhysX 40 / 40 exact, Newton 40 / 40 discrete (integrator.md:2497-2503); DROID hashes unchanged |
| C25 | One scene builder (d1), tier 2 recorded | Status.md:663-683 | out | closed in the line itself |
| C26 | "Stage 2 is verified as one batch": per-track owed lines below are covered | Status.md:684-688 | - | **closed (doc fixed in this commit)**: batch ran 2026-11-20, merged `04de72a` (`tmp/code-quality/stage2/gpu_verify.txt`, integrator.md:3521-3566) |
| C27 | d3 one read point, "GPU tier 2 owed (stage-2 batch)" | Status.md:689-692 | R5.4 | **closed (doc fixed in this commit)**: DROID e2e 102 cells and matrix shard EXPECTED, videos frame-identical, F1 accepted (gpu_verify.txt; integrator.md:3535, 3548) |
| C28 | c2 one application point, "owed on the stack" | Status.md:693-730 | R4.1 | **closed (doc fixed in this commit)**: c2 rows in gpu_verify.txt (PhysX classes hold, Newton within BASE x5, F2 accepted A50) |
| C29 | c2 / V-LIGHT in place: "GPU owed: G7 and a PhysX V-LIGHT cell unchanged" | Status.md:714-719 | R4.1, R4.5 | **closed (doc fixed in this commit)** for G7: GPU PASS, Newton 1 build + 24 relights, PhysX 25 builds (integrator.md:3716); no PhysX frame comparison recorded, so R4.1 reads V-LIGHT back on both renderers |
| C30 | d4a one launcher entry, "GPU tier 2 owed" | Status.md:731-741 | out | **closed (doc fixed in this commit)**: d4a CLI rows EXPECTED incl. DROID `--full-res` (gpu_verify.txt) |
| C31 | d4b twins on shared robots, "GPU rows owed" | Status.md:742-750 | out | **closed (doc fixed in this commit)**: 12 / 12 (gpu_verify.txt, d4b section); shared robots |
| C32 | d2 commit 6 (1.x facades gone), "GPU rows owed" | Status.md:751-760 | out | **closed (doc fixed in this commit)**: DROID smoke EQUAL; F5 twin_cell read fixed `885f0a1`, 4 / 4 per preset (integrator.md:3549-3554) |
| C33 | d2 one env class, "GPU tier 2 owed" | Status.md:761-781 | out | **closed (doc fixed in this commit)**: gpu_verify.txt (determinism 4 / 4, teardown pairs, speed PASS) |
| C34 | d2b one order, "GPU in the stage 2 batch" | Status.md:782-790 | R3.4 | **closed (doc fixed in this commit)**: G1-G5 pass, DROID renders per episode 49 -> 50 as stated (gpu_verify.txt d2b section) |
| C35 | Unverified while P7 is not run: stages past the first under a policy; TOUCH / GRASP of a non-env-0 main in SB-NOUN waves | Status.md:791-793 | R5.3, R6 | |
| C36 | Newton `--deterministic` refuses scenes over 60 DOF | Status.md:794 | R2.6 | also Known-Issues.md:23, Newton-TODO.md:41 |
| C37 | Plans host-independent (A40) | Status.md:795-799 | R7.5 | cut plans hash-equal to main's |
| C38 | CoACD pins: "Owed, CPU only in the image ... --census --rebuild --write" | Status.md:800-807 | R7.4 | **closed (doc fixed in this commit)**: full cold census in `realm_a57b989.sif`, 69 pinned, 0 unbuilt (`2601b46`, `tests/golden/coacd_pins.json`); the clean room fills its own cache |
| C39 | Docker collider-cache mount host-tested only | Status.md:808-812 | R7.4 | clean-room run if Docker is a documented path |

## Newton-TODO.md

| # | Item | Source | Owner | Note / evidence |
|---|---|---|---|---|
| C40 | Twin matrix seed 0 only on current source; visual review per gallery | Newton-TODO.md:37-38 | R8, R4.6 | Newton column at seed 1234 |
| C41 | Shared-engine catalogue tasks host-tested only | Newton-TODO.md:39-40 | out | native suites |
| C42 | `--deterministic` fails on large twins | Newton-TODO.md:41-42 | R2.6 | as C36 |
| C43 | Newton runs registry wrappers with REALM hulls, PhysX the shipped packages: decide and state | Newton-TODO.md:43-44 | R2.1 | a maintainer decision; the release notes state it |
| C44 | Contact friction of one object differs by engine | Newton-TODO.md:45-46 | R2.1 | **closed (doc fixed in this commit)**: V1 fixed, one material per class, `max` on every engine, GPU 2026-11-22 (Simulation-Truth.md:29) |
| C45 | Light body pinched under a heavy one (spoon, sugar packet) | Newton-TODO.md:50-55 | R2.3 | pick_spoon on Newton |
| C46 | Pad impedance for light held bodies off | Newton-TODO.md:56-58 | R2.4 | Newton column of the carry test (spoon) |
| C47 | Mimic velocity caps through the leader; Robotiq follower overshoot, lopsided close | Newton-TODO.md:59-62 | R2.4 | Robotiq on Newton |
| C48 | Not reproduced, not fixed: edge kick, swapped mains ejected in pick_water_bottle VSB-NOBJ, toppled bottles 5-20 mm into support, pot lid hull count | Newton-TODO.md:63-66 | R2.3, R2.5 | rates per cell |
| C49 | rest_poses regenerated | Newton-TODO.md:67-69 | - | closed |
| C50 | Heterogeneous waves one env per wave (open_drawer VB-POSE, push_switch VB-MOBJ) | Newton-TODO.md:70-71 | R1.5 | |
| C51 | G1D Dex1 grasps under policies; G1 non-finite worlds | Newton-TODO.md:75-81 | out | G1D / G1 |
| C52 | Drawer force-step probe never ran | Newton-TODO.md:82-83 | R1.3 | |
| C53 | Swappable grippers on Newton | Newton-TODO.md:84-86 | out | DROID_yubi / DROID_specialist outside the cut |
| C54 | OVRTX vs Kit image parity; V-LIGHT on both renderers | Newton-TODO.md:90-91 | R3.6, R4.1 | |
| C55 | `pt` / `r` render modes not rendered with V-LIGHT; shared Kit light path | Newton-TODO.md:92-93 | R4.1 | DROID part only: which render modes the release supports |
| C56 | 128 rendered DROID envs exhaust OVRTX memory on a 48 GB L40S | Newton-TODO.md:94 | R8 | a stated capacity limit |
| C57 | "Fixed" table rows for MPR seeds, manifold weld, convex depth, free-body solve, elliptic Hessian | Newton-TODO.md:106-111 | R2 | **closed (doc fixed in this commit)**: the 1.9 port removed these patches (Status.md:450-452); the table still lists them as in force |
| C58 | Held: "Newton 1.9 / Steel (needs a new container)" | Newton-TODO.md:135 | - | **closed (doc fixed in this commit)** |
| C59 | Held: drawer twins and scripted experts | Newton-TODO.md:136 | R1 | drawers unparked by R1 (maintainer's request); experts stay out (A3) |
| C60 | Steel pad torsion | Newton-TODO.md:140-143 | out | Steel out of scope |

## Simulation-Truth.md

| # | Item | Source | Owner | Note / evidence |
|---|---|---|---|---|
| C61 | Header "Findings ... not fixed"; "none is merged" | Simulation-Truth.md:10-14 | R5.2 | **closed (doc fixed in this commit)**: scoring-package merged `93610e6`, geom-score `499e80a`, material-unify, declared-values on main |
| C62 | S1-S4: PLACE_INTO box, PLACE_ONTO support, GRASP closure, LIFT box bottom: "fixed on branch, not merged" | Simulation-Truth.md:19-22, 520-531 | R5.2 | **closed (doc fixed in this commit)**: merged `93610e6` |
| C63 | S8 remainder (`geom-score`): "not merged, GPU check owed" | Simulation-Truth.md:27, 681 | R5.2 | **closed (doc fixed in this commit)**: merged `499e80a`; GPU readout PASS, twin slice 12 / 12 per engine (`tmp/code-quality/geom-score/readout.md`, integrator.md:3824) |
| C64 | S5: B-HOBJ friction factor is joint friction, never contact friction (7 of 8 twins mass only) | Simulation-Truth.md:23 | R4.1, R1.5 | for the maintainer; the drawers' joint factors are R1.5 |
| C65 | S6: 13 of 17 kinds start all rollouts from one main pose | Simulation-Truth.md:24, 690-718 | R4.3 | layout diversity ran on 8 twins; add the drawers |
| C66 | S7: G1D put_banana_into_box VB-POSE unplannable | Simulation-Truth.md:25, 739-754 | out | G1D |
| C67 | S9 reset geometry fixed (shared V-SC) | Simulation-Truth.md:26 | R4.4 | 0-violation gate on DROID cells incl. drawers |
| C68 | S10 Robotiq linkage fold under fingertip load, fixed (`gripper_linkage_limits`) | Simulation-Truth.md:28 | R2.4, R2.5 | re-check on the release image; Newton push-probe "ejections" are pushed objects at 1.5-4.3 m/s |
| C69 | V1 / V2 fixed (materials, primitive masses) | Simulation-Truth.md:29, 31 | R2.1, R2.2 | confirm on the release image |
| C70 | V3, V4, V5, V8 (YAM, native task, shared twin surface) | Simulation-Truth.md:30, 32-34 | out | non-DROID |
| C71 | V6 retracted | Simulation-Truth.md:35 | - | closed |
| C72 | V7: 14-15 of 1,000 DROID episodes exceed the Panda's q6 (FR3 labs); FR3 share 2.1-79 % | Simulation-Truth.md:36, 319-345 | R2.2, R3.2 | the Panda-vs-FR3 statement; replay episodes chosen inside the Panda's range |
| C73 | Thin 18 g spoon slides at 0.31 on PhysX against 0.4 declared ("a PhysX contact effect, open") | Simulation-Truth.md:190-193 | R2.4 | pick_spoon carry |
| C74 | DROID Robotiq pads declare no friction (default 1.0) | Simulation-Truth.md:207-210 | R2.4 | state it with the carry test |
| C75 | Ceramic and cardboard friction have no published source | Simulation-Truth.md:283-284 | R2.2 | mug, box in the twins |
| C76 | Robotiq closing speed 1.16x the fastest real close | Simulation-Truth.md:312 | R2.4, R3.3 | |
| C77 | Real-episode replay on 4 DROID 1.0.1 episodes | Simulation-Truth.md:321-323 | R3.2 | plan asks 20 |
| C78 | Reset audit (P8.4.2) on 8 twins only; "construction": gripper open after the warm-up not decided on host | Simulation-Truth.md:349-395 | R1.1, R5.2 | drawers absent from the audit |
| C79 | Predicate audit (P8.4.3) has no drawer stages | Simulation-Truth.md:396-519 | R1.6, R5.2 | OPEN_* / CLOSE_* / TOUCH_AND_MOVE_JOINT rows to add |
| C80 | Scoring package run 1: DROID Newton sweep / push not run | Simulation-Truth.md:534 | R5.1 | |
| C81 | Evaluation-stream census on 8 twins | Simulation-Truth.md:720-738 | R4.3 | add the drawers |
| C82 | Not delivered: push_switch rocker effort 1 N m authored, 1e8 in effect | Simulation-Truth.md:826-828 | R2.1 | accepted as is (maintainer 2026-11-21, Simulation-Truth.md:870); an explained ledger row |
| C83 | PhysX solver iterations in effect not readable (16 / 1 root, 64 / 1 Robotiq authored) | Simulation-Truth.md:829-830 | R2.1 | explained row |
| C84 | Newton mug mu_eff 1.94 against 1.0; "incline and toggles not run" | Simulation-Truth.md:850-854 | R2.3, R2.7 | incline later ran in material-unify (Simulation-Truth.md:189-193); the mug toggle is open |
| C85 | Hand probe: PhysX bottle slips 8 cm in the lift; stack_cubes approach missed; P8.5.3 / P8.5.4 not run | Simulation-Truth.md:856-861 | R2.4 | |
| C86 | Credit: DROID sweep turns push_switch on (5-11 of 16-32) | Simulation-Truth.md:862-871 | R5.1 | rocker accepted as is; the release notes state sweep credit |
| C87 | `realm/shared_eval.py` IndexError naming the failing stage | Simulation-Truth.md:878-881 | out | shared driver; DROID scores through `realm.rollout` |

## Known-Issues.md

| # | Item | Source | Owner | Note / evidence |
|---|---|---|---|---|
| C88 | Comparability with 1.x and earlier 2.x | Known-Issues.md:11 | R7.2 | release notes |
| C89 | Original parity not reproduced | Known-Issues.md:12 | R7.2 | release notes |
| C90 | Trained policies not validated | Known-Issues.md:13 | R6 | else "validated with scripted probes only" |
| C91 | DROID drawers raise `NotImplementedError` | Known-Issues.md:14, 31 | R1.7 | |
| C92 | Humanoids; swappable grippers PhysX only; DROID -> shared teardown carry-over | Known-Issues.md:15-16, 48 | out | shared robots / grippers outside the cut |
| C93 | Scripted experts parked | Known-Issues.md:17 | out | A3's arm probe is tooling, not an expert |
| C94 | Authored props need visual and physical review | Known-Issues.md:18 | R2.2, R4.6 | the twins' authored switch (`custom_assets/realm_switch`) |
| C95 | Refused cells are refusals | Known-Issues.md:19 | R0.1, R8 | `wiki/r15/matrix.json` |
| C96 | Resume restarts physics and policy state | Known-Issues.md:20 | R7.2 | |
| C97 | `smoke` preset is plumbing only | Known-Issues.md:21 | R7.1 | keep or drop in the cut |
| C98 | V-LIGHT: warehouse lights; OVRTX-only ambient on the shared engine | Known-Issues.md:22 | R4.5 | DROID half only |
| C99 | Determinism (Newton > 60 DOF; PhysX reuse) | Known-Issues.md:23 | R2.6 | |
| C100 | Viewer "Generate PDF Report" broken | Known-Issues.md:24 | R7.1 | only if the manifest keeps the viewer |
| C101 | DreamZero launcher calls a deleted script | Known-Issues.md:25 | R3.5, R7.1 | DreamZero is a DROID adapter in scope |
| C102 | Troubleshooting: "Use the Isaac Lab 3.0.0 image" | Known-Issues.md:45 | R7.2 | **closed (doc fixed in this commit)**: the release image is Isaac Sim 6.2.0 + Isaac Lab main (ledger header) |
| C103 | Remaining troubleshooting rows (Kit start, ffmpeg, verdicts, ports, contact overflow, faults, removed switches, HF 429, YAML commas, throughput) | Known-Issues.md:29-47 | R7.2 | reviewed once for the DROID wiki subset |

## Benchmark-Parity.md

| # | Item | Source | Owner | Note / evidence |
|---|---|---|---|---|
| C104 | Audit totals: 162 ready DROID cells + 8 gates; 22,552 / 1,996 shared (2026-11-15) | Benchmark-Parity.md:16-21 | R0.1 | DROID unchanged (162 / 8); **closed (doc fixed in this commit)**: shared now 23,788 / 2,834 over 20 robots (`validate --matrix` on `c586641`) |
| C105 | Language grounding: two S-MO candidates on the twins (cabinet references, drawers) | Benchmark-Parity.md:27 | R1.5 | the plan's "two cabinet audit hints" |
| C106 | Semantic difficulty of shared specs | Benchmark-Parity.md:28 | out | shared specs |
| C107 | Object distribution: OOD pools of 15 DROID packages and 7 registry models | Benchmark-Parity.md:29 | R4.1, R7.2 | VSB-NOBJ draws; release-notes statement |
| C108 | Second task set (DROID100 archive) | Benchmark-Parity.md:30 | out | outside the track |
| C109 | Policy coverage: debug, openpi, DreamZero active; GR00T / molmoact unported | Benchmark-Parity.md:31 | R3.5, R7.1 | unported adapters out |
| C110 | Physical validity: DROID reference-law host tests do not establish Isaac response equivalence | Benchmark-Parity.md:32 | R3.1, R3.2 | |
| C111 | PhysX press into the support | Benchmark-Parity.md:33 | R2.5 | as C21 |
| C112 | One success rule (holds, LIFT grasp gate "host-tested, not GPU-proven", horizon) | Benchmark-Parity.md:34, 43-66 | R5.3 | the scripted reference exercises the gate and the hold |
| C113 | Read point (d3) column comparability | Benchmark-Parity.md:35 | R5.4, R7.2 | |
| C114 | ROTATED heading delta; open_drawer TOUCH_AND_MOVE_JOINT "needs touch but no opening motion" | Benchmark-Parity.md:36 | R1.6, R5.2 | the drawer credit table |

## Counts

114 items. An item with two owners counts under both.

| Owner | Items | Ids |
|---|---|---|
| R0 | 2 | C95 C104 |
| R1 | 11 | C4 C18 C50 C52 C59 C64 C78 C79 C91 C105 C114 |
| R2 | 32 | C1 C2 C7 C9 C10 C14 C16 C19 C21 C36 C42 C43 C44 C45 C46 C47 C48 C57 C68 C69 C72 C73 C74 C75 C76 C82 C83 C84 C85 C94 C99 C111 |
| R3 | 9 | C15 C34 C54 C72 C76 C77 C101 C109 C110 |
| R4 | 15 | C4 C13 C17 C28 C29 C40 C54 C55 C64 C65 C67 C81 C94 C98 C107 |
| R5 | 14 | C20 C23 C27 C35 C61 C62 C63 C78 C79 C80 C86 C112 C113 C114 |
| R6 | 3 | C15 C35 C90 |
| R7 | 16 | C8 C18 C37 C38 C39 C88 C89 C96 C97 C100 C101 C102 C103 C107 C109 C113 |
| R8 | 5 | C1 C11 C40 C56 C95 |
| out | 22 | C3 C5 C6 C12 C22 C24 C25 C30 C31 C32 C33 C41 C51 C53 C60 C66 C70 C87 C92 C93 C106 C108 |
| closed, no owner | 4 | C26 C49 C58 C71 |

Stale lines (25): C6 C7 C8 C9 C18 C23 C24 C26 C27 C28 C29 C30 C31 C32 C33 C34 C38 C44 C57 C58 C61 C62 C63 C102 C104: all closed (doc fixed in this commit, branch `r15-docs`).
