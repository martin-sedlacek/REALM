# Perturbations

![The 16 perturbations at step 0, one task each](../images/readme_perturbations.jpg)

REALM evaluates tasks under **16 distinct perturbation settings** plus the `Default` nominal setting. Perturbations randomize one specific aspect of the environment and are broadly categorized into visual, semantic, and behavioural, specified by `--perturbation NAME` or `--perturbation_id N`.

The list of supported perturbations:

| ID | Name | Category | What changes |
| ---: | --- | --- | --- |
| 0 | `Default` | — | Unperturbed scene and instruction |
| 1 | `V-AUG` | Visual | Rendered views blurred or sharpened (`|σ| ∈ [1.0, 2.5]` px) and scaled by a log-uniform gain (`1.2–1.6×`); scene untouched |
| 2 | `V-VIEW` | Visual | External cameras use a calibrated real DROID episode pair (level within 21° roll; under `--multi-view` both views must show the task) |
| 3 | `V-SC` | Visual | Add 3 distractors and swap every distractor's model across categories (`<= 0.12 m`), placed collision-free; main and target stay fixed |
| 4 | `V-LIGHT` | Visual | Log-uniform intensity scale (`0.25–2×`) and colour temperature (`3500–12000 K`) on all scene lights and dome |
| 5 | `S-PROP` | Semantic | Refer to objects by visible properties |
| 6 | `S-LANG` | Semantic | Paraphrased verbs, articles removed |
| 7 | `S-MO` | Semantic | Refer to objects by spatial relations in the scene |
| 8 | `S-AFF` | Semantic | Refer to objects by human needs and uses |
| 9 | `S-INT` | Semantic | Refer to objects through world knowledge |
| 10 | `B-HOBJ` | Behavioural | Log-uniform `exp(U(-1, 1))` factors on main-object mass (capped at 2 kg) and, for articulated objects, joint velocity, effort, stiffness, damping, and friction |
| 11 | `SB-NOUN` | Semantic + behavioural | Promote a distractor with an unambiguous noun to main object and rewrite the instruction |
| 12 | `SB-VRB` | Semantic + behavioural | Switch to a compatible skill, update the ladder/receiver, and rewrite the instruction |
| 13 | `VB-POSE` | Visual + behavioural | New collision-free main-object position and yaw |
| 14 | `VB-MOBJ` | Visual + behavioural | Anisotropic main-object scaling with volume and axis caps |
| 15 | `VSB-NOBJ` | Visual + semantic + behavioural | Replace main object with an out-of-DROID-domain category (`<= 0.15 m`) and rewrite its noun |
| 16 | `V-BG` | Visual | One of four Isaac Sim rooms (`simple_room`, `warehouse`, `office`, `hospital`), adding a work light if the table is dim |


## Unsupported combinations
<a id="droid-gated-cells"></a>



| Setting | DROID10  | Reason |
| --- | --- | --- |
| `SB-NOUN` | `push_switch`, `open_drawer`, `close_drawer` | No distractor to promote |
| `SB-VRB` | `push_switch`, `open_drawer`, `close_drawer`  | No compatible alternate skill or placeable receiver |
| `VB-MOBJ` | `open_drawer`, `close_drawer` | Cabinet resize not supported |
| `VSB-NOBJ` | `push_switch`, `open_drawer`, `close_drawer` | No verified alternative assets |

<!-- ## Backgrounds (`--background`)

| Value | Effect |
| --- | --- |
| `room:NAME` | Isaac Sim room: `simple_room`, `warehouse`, `office`, `hospital` (used by `V-BG`) |
| `hdri:NAME` | Poly Haven HDR map or installed panorama (`python -m realm.assets.install_hdri hdri.zip`) on a dome light |

Under `room:` or `hdri:`, the stage floor and desk backdrop are hidden. Do not compare runs across
different backgrounds. -->

<!-- ## Parallel waves (`--num_envs > 1`)

Most cells run all `N` envs in one wave. The following automatically serialize to 1 env per wave
(`realm/environments/waves.py`) while keeping the same deterministic plans:

| Cells | Engines | Why |
| --- | --- | --- |
| `V-BG` and `--background room:NAME` | Both | Isaac Sim rooms carry infinite lights shared across the stage |
| `V-LIGHT` | Both | Scales global lights (dome, ambient term, studio key light) |
| Fixed-base / articulated per-env variants (`push_switch` `VB-POSE`/`VB-MOBJ`, drawer `SB-NOUN`/`VB-POSE`) | Newton | A single Newton world cannot vary them per env | -->

<!-- ## Placement & object sampling

- **Collision-free placement (`realm/environments/layout_rules.py`):** Placed objects stay inside the
  support's usable top (5 cm edge inset) with at least a 1 cm gap; swapped/rescaled objects shift to the
  nearest free spot without consuming extra RNG draws.
- **Spawn height:** Objects rest on their delivered collider hull (`realm/config/objects/rest_poses.yaml`)
  rather than the rotated extent box, or on a container's measured floor + 2 mm (`top_profiles.yaml`).
- **Object library:** Draws come from the measured SimReady asset library (`simready_catalog.yaml`, 227
  entries, split into DROID in-domain vs out-of-domain via Wikidata categories): `VSB-NOBJ` draws only
  out-of-domain objects `<= 0.15 m`; `V-SC` excludes main/target categories; `SB-VRB` draws measured open
  containers (`put`) or flat surfaces (`stack`).
- **Validate all 161 cells on the host:** `uv run python -m realm validate --out tmp/verification/validate.json` -->
