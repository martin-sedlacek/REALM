# Performance: CPU host measurements (2026-11-05 / 06)

Moved verbatim from [Performance](../Performance.md) on 2026-11-15. Synthetic CPU component timings from
the `cpu-host-opt-2` branch, not GPU end-to-end throughput; the counts they quote (74 shared tasks, 11
profiles, the desk-suite DROID cells) are those of their time. Current throughput: [Status](../Status.md).

## CPU host measurements (cpu-host-opt-2, 2026-11-05)

These are synthetic CPU component timings on macOS 15.7.4 arm64 (10 logical CPUs), Python
3.12.14, NumPy 2.5.2 and Pillow 12.3.0. They are **not GPU end-to-end FPS**. Baselines load the
original functions from `390748f`; comparisons alternate before/after order and report median
wall time after warmup (three pairs for planning, five for image preparation/encoding and
seven for the client I/O measurements below).
Benchmark scripts, per-task timings, profiles and JSON evidence live under ignored
`tmp/host2/` in the `cpu-host-opt-2` worktree. No dependencies or serialized formats change.

### Expert IK

| CPU operation | Before ms/call | After ms/call | Speedup |
|---|---:|---:|---:|
| IK candidate search, mean per task over all 74 task states | 35.516 | 10.883 | 3.26× |

The benchmark uses each task's main-object position and height as a synthetic torso-frame target,
two ordered approach axes and the existing seed search, capped at 40 iterations per solve. The
paired complete sweeps take 2628.172 → 805.308 ms. This exercises CPU candidate search, not a
complete expert episode with live raycasts, contacts or object motion.

Batching seven joint cross products removes small NumPy dispatches; one forward-kinematics
evaluation now serves both residual and Jacobian. The Jacobian retains its original contiguous
layout so BLAS reductions keep the same bits. Every task's chosen candidate, joint vector and
reported errors match exactly. `test_expert_ik` also compares every iterate against the original
scalar solve for both arm models/sides, optional finger/rest constraints and sequential waypoints.
No RNG, candidate order, tolerances, matrix solve or trajectory timing changes.

VERIFY-IN-CONTAINER: physical expert behavior remains unverified. On a prepared GPU host, compare
the completed verdict and action artifacts against `390748f` using:

```sh
./scripts/run_apptainer.sh python -m realm.expert.expert --robot G1D --task G1/put_fruit_on_plate --out tmp/cpu-host-opt-2/expert --no-record --viz none
```

### Policy observations and wire encoding

| Client CPU I/O | Batch | Before ms/query | After ms/query | Speedup |
|---|---:|---:|---:|---:|
| DROID openpi | 1 | 3.346 | 3.267 | 1.02× |
| DROID openpi | 16 | 54.946 | 18.133 | 3.03× |
| DROID openpi | 96 | 339.348 | 112.574 | 3.01× |
| G1 openpi, JPEG enabled | 1 | 3.344 | 3.343 | 1.00× |
| G1 openpi, JPEG enabled | 16 | 61.323 | 26.456 | 2.32× |
| G1 openpi, JPEG enabled | 96 | 350.959 | 144.185 | 2.43× |
| YAM openpi | 1 | 4.022 | 4.018 | 1.00× |
| YAM openpi | 16 | 69.298 | 26.290 | 2.64× |
| YAM openpi | 96 | 419.215 | 141.227 | 2.97× |
| G1 LBM, raw stereo + wrists | 1 | 0.317 | 0.243 | 1.31× |
| G1 LBM, raw stereo + wrists | 16 | 4.331 | 3.644 | 1.19× |
| G1 LBM, raw stereo + wrists | 96 | 34.561 | 30.424 | 1.14× |

These queries run real observation adapters and `WebsocketClientPolicy.infer`, with persistent
msgpack packers (msgpack 1.2.4) and a synthetic transport. They include preparation, payload
encoding and decoding 50-step float32 action replies of native width (DROID 8, G1/LBM 16,
YAM 14). They exclude network waits and policy compute. DROID inputs are 720×1280 RGB,
selecting two views from three sources; G1 supplies 480×640 head stereo plus wrists, with
openpi consuming three views and LBM all four. YAM supplies a 720×1280 head and two 720×960
wrists, retaining the existing aspect crop. RGB frame content is seeded and shared across
slots to bound benchmark RAM; every slot still performs its full preparation and encoding.
The 224×224 openpi resize/padding and G1 JPEG quality 95 remain unchanged.

Existing batched DROID/openpi G1/YAM requests prepare independent observations on at most four
persistent CPU workers. The caller still issues one ordered policy request after preparation
completes. Single observations and cheap raw LBM/YAMLab preparation stay serial; independent
RPC scheduling and server batching are unchanged. Each client owns and closes its workers.
Contiguous NumPy payloads use a byte buffer instead of an intermediate `tobytes()` allocation;
strided, empty and unsupported buffer-format arrays retain the original copying path.

Tests prove exact image/state/dtype/key-order equivalence, byte-identical msgpack messages,
decoded array ownership, ordered active slots and transport calls on the caller's thread.
Noncontiguous, endian-swapped, scalar, empty, datetime and rejected dtype cases are covered.
Separately, conversion of 96 G1 action chunks takes approximately 0.30 ms and is unchanged.
No server, policy, image algorithm, action horizon or serialized format changes.

VERIFY-IN-CONTAINER: real policy, image and GPU end-to-end acceptance remain owed. Use matching
checkpoints on a REALM batched policy server advertising capacity 16; restart the server for
each policy's checkpoint/schema. Compare these against the same baseline commands and seed:

```sh
./scripts/run_apptainer.sh python examples/04_vector_evaluate.py --robot DROID --model_type openpi --model_name cpu_host_opt2 --port 8000 --task_id 1 --num_envs 16 --repeats 16 --max_steps 50 --batched_inference --no_record --viz none --experiment_name cpu_host_opt2_droid --run_id candidate
./scripts/run_apptainer.sh python examples/04_vector_evaluate.py --robot G1D --task G1/put_fruit_on_plate --model_type openpi_g1 --model_name cpu_host_opt2 --port 8000 --num_envs 16 --repeats 16 --max_steps 50 --batched_inference --no_record --viz none --experiment_name cpu_host_opt2_g1 --run_id candidate
./scripts/run_apptainer.sh python examples/04_vector_evaluate.py --robot YAM_bimanual --task G1/put_fruit_on_plate --model_type openpi_yam --model_name cpu_host_opt2 --port 8000 --num_envs 16 --repeats 16 --max_steps 50 --batched_inference --no_record --viz none --experiment_name cpu_host_opt2_yam --run_id candidate
```

### Matrix planning and validation

| CPU operation | Before ms/call | After ms/call | Speedup |
|---|---:|---:|---:|
| `validate(matrix=True)`, three alternating pairs | 34329.876 | 12168.552 | 2.82× |
| `uv run python -m realm validate --matrix`, one process pair | 34249.619 | 12609.259 | 2.72× |
| Serialize all 14,178 plan cells, one complete pass pair | 28277.004 | 15068.421 | 1.88× |

The matrix profile attributes most time to rejection sampling in shared planning: about
30 million tiny NumPy norm calls. Placement now prepares collision thresholds once and checks
two-dimensional squared distances with Python scalars. Within eight float64 epsilons of the
squared threshold, it uses the original NumPy norm; unusual/nonfinite thresholds also retain
the original comparison. Tests cover adjacent floating-point boundary values, crowded failures,
degenerate occupancy and identical post-call RNG states. Candidate generation still draws two
uniforms in the same order, stopping at the same accepted candidate or the same 4000-attempt limit.

CLI reports are exactly equal: 162 DROID cells, eight gated cells (the desk suite of the time; 134 and 2 on the twins since 2026-11-11), 74 shared tasks, 12,375 ready
and 1,463 refused shared cells, with no errors. CLI timing runs the literal command above, loading
the reference placement function through an ignored benchmark-only startup hook in the baseline
process; both processes preload the same modules. No repository startup hooks are installed.
The full plan pass covers both DROID definitions and all 11 shared robot profiles, including
1,479 refusals, with an RNG seeded at 113 per task and advanced across settings. Normalized
serialized output and final RNG states match exactly across all 14,178 cells:

- Plan SHA-256: `89b466e082a4e02f5501580f28d4c963bb527c2ae8066b5cee86d2a1e77301a8`.
- RNG-state SHA-256: `37f342b1d2e1f2d20d649f857ba107e199b788a8848c73f13656ce3246c06664`.
- The earlier 3,944-cell digest from the `1d6b0ae` approach also remains
  `4dce452c9db58dc6737d72771e7f9cd645e376e513891e31c1f87ef39b704097`.

No plan schema, catalogue, asset, refusal, RNG sequence or VERSION changes. These CPU checks
do not establish physical execution. VERIFY-IN-CONTAINER: the branch's runtime determinism gate
remains owed on the prepared GPU host:

```sh
uv run python tests/run_suite.py --level determinism --strict --out tmp/cpu-host-opt-2/determinism.json --junit-xml tmp/cpu-host-opt-2/determinism.xml
```

### Result summaries

| CPU operation | Before ms/call | After ms/call | Speedup |
|---|---:|---:|---:|
| Summarize 10,000 synthetic result rows | 108.525 | 34.501 | 3.15× |

After the existing conversion to Python `float`, scalar `math.isfinite` replaces scalar NumPy
dispatch. The benchmark uses seeded rows in the result-column schema, including metadata
strings, missing values and string NaNs, with five alternating pairs. Summary dictionaries match
exactly. Tests also cover string booleans, infinities, signed zero, subnormals and cancellation;
the sequence passed to each unchanged NumPy mean retains the same order and bits. Metric
definitions, credible intervals, journal/resume formats and parquet readers are unchanged.
This pure host aggregation change adds no GPU-only checks.

The completed host gate is `uv run make check`: Ruff and **38 strict host groups PASS**.
The four new/extended focused files contain 48 passing tests. Changed Python files also parse
with Python 3.9 syntax, and the vendored codec passes its Ruff check. `uv sync --locked` succeeds;
no lockfile or dependency declarations change. All evidence and benchmark programs remain in
ignored `tmp/host2/`; no GPU, Isaac Lab or container was used for these measurements.

## Further CPU host measurements (2026-11-06)

Two fresh fetches still resolve `origin/main` to `390748f`; the prior CPU branch has not been
merged. These follow-up changes remain on `cpu-host-opt-2`, with `7e4868d` as their baseline.
Measurements use the same macOS/Python/NumPy environment described above and alternate
before/after order after warmup. Absolute timings differ between sessions; compare each paired
run rather than treating separate sessions as one throughput series. These are CPU component
measurements, **not GPU end-to-end FPS**. Scripts, profiles and JSON evidence are in ignored
`tmp/host3/`.

### Parsed task templates

| CPU operation | Before ms/call | After ms/call | Speedup |
|---|---:|---:|---:|
| Load and normalize all 74 task files, nine pairs | 33.517 | 7.648 | 4.38× |
| `validate(matrix=True)`, three pairs | 23969.304 | 18655.170 | 1.28× |

The new matrix profile found almost 14,000 loads of the same 74 task files. A bounded cache
retains at most 128 parsed YAML documents, keyed by their complete current text. Every load
still resolves the path and reads its content, copies the entire parsed template, and normalizes
quaternions under the caller's NumPy error settings. File edits are visible even with unchanged
size and timestamps; mutable objects, assets and rollout state never cross caller boundaries.
Dictionary inputs, parse errors, configuration knobs and per-load normalization retain their
original behavior. No dependency, asset, plan format, RNG sequence or VERSION changes.

All 14,178 serialized plan cells, including 1,479 refusals, and final RNG states match the
`7e4868d` baseline. The plan and RNG hashes remain respectively
`89b466e082a4e02f5501580f28d4c963bb527c2ae8066b5cee86d2a1e77301a8` and
`37f342b1d2e1f2d20d649f857ba107e199b788a8848c73f13656ce3246c06664`.
The full digest pass is equivalence evidence; the timings above come from separate paired runs.

VERIFY-IN-CONTAINER: no simulator calls change. The branch's runtime acceptance remains owed;
the exact determinism command is:

```sh
uv run python tests/run_suite.py --level determinism --strict --out tmp/cpu-host-opt-2/determinism.json --junit-xml tmp/cpu-host-opt-2/determinism.xml
```

### Long joint smoothness calculations

| Trajectory samples × joints | Before ms/call | After ms/call | Speedup |
|---|---:|---:|---:|
| 500 × 7 | 1.282 | 1.297 | 0.99×, serial |
| 500 × 16 | 2.824 | 2.842 | 0.99×, serial |
| 2000 × 7 | 5.631 | 2.558 | 2.20× |
| 2000 × 16 | 12.496 | 5.101 | 2.45× |
| 10000 × 17 | 152.477 | 55.110 | 2.77× |

These are nine alternating pairs of complete `smoothness_metrics(..., prefix="joint")`
calls at 30 Hz, including worker startup/shutdown. FFTs dominate long SPARC calculations.
More than 1,024 samples and at least four joints now use at most four CPU workers for the
independent existing scalar calculations. Ordered results enter the same final NumPy mean;
the FFT, gradients, spectral thresholds and metric formulas are unchanged. Workers close before
returning, and retain the caller's NumPy error settings. Stateful `call`/`log`/`print` error modes
stay serial. Short/few-joint trajectories and all EE metrics also stay serial; the short-workload
timings show no useful speedup.

Twenty focused checks prove exact scalar results on C-contiguous, Fortran and strided float32
trajectories, stationary-column handling, column order, NumPy error settings and worker cleanup.
The complete follow-up gate passes Ruff and **40 strict host groups**, with 109 focused tests
passing. Changed source/tests remain Python 3.9-valid. No dependencies or metric/report formats
change. No simulator calls change and no new GPU-only checks are added for these host metrics;
the branch's previously recorded real-policy and determinism acceptance remains pending.

## Pose-table loader (moved out of `realm/config/io.py`, 2026-11-16)

Verbatim from the `load_pose_table` docstring: "realm/config/env/camera_extrinsics.yaml: 141k entries, 20 s
through YAML, about a second here".
