# UnifoLM on the G1 benchmark

The `unifolm` policy adapter talks to UnifoLM-VLA-Base's upstream FastAPI `POST /act` server and
solves its end-effector chunks to joints with Unitree's dual-arm IK. Weights and the inference
environment stay outside the simulator. The upstream deployment uses
`unitreerobotics/UnifoLM-VLA-Base` and `UnifoLM-VLM-Base`; check their CC BY-NC-SA 4.0 terms first.

It needs a calibrated Dex1-1 G1 rig (`G1D`, `G1D_g1dsort`, `G1D_waist`; see
[Robots](../../../wiki/Robots.md)); `realm/shared_eval.py` refuses other families and swapped
grippers.

## Run

`scripts/clara/campaign/eval_unifolm.sbatch` (via `scripts/clara/campaign/policy_job.sh`) starts the upstream
server and runs `tooling.campaign.eval_policy`. Environment:

| Variable | Default | Meaning |
|---|---|---|
| `UF` | `$HOME/projects/unifolm-vla` | server checkout, with its `.venv` |
| `HF` | `$HOME/.cache/unifolm` | weights: `UnifoLM-VLA-Base/checkpoints/pytorch_model.pt`, `UnifoLM-VLM-Base` |
| `UNNORM_KEY` | `g1_stack_block` | the server's normalisation key |
| `TAG` | required | summary tag passed to `eval_policy` |

Against an already running server, inside the simulation container:

```sh
python -m tooling.campaign.eval_policy --viz none --policy unifolm \
  --task UNIFOLM/stack_rgy_blocks --robot G1D --port 8777 \
  --unnorm_key g1_stack_block --horizon 25 --episodes 8
```

Tasks live in `realm/config/tasks/UNIFOLM/` (`stack_rgy_blocks`, `prepare_fruit`,
`pack_stationery`). Use each training dataset's normalisation key. `pack_stationery` inherits an
incomplete expert; validate it before including it in a scored campaign.

## State and action contract

`realm/inference/unifolm_client.py` sends a 23-value state: per arm (left, right) the
torso-frame xyz and 6D rotation (rotation-matrix columns 0 and 1), then the Dex1 gripper widths
in the server's right/left order on its 0-4.5 scale, then three waist values. REALM actions use
left/right order and continuous 0-1 openings. On `G1D_waist` the first waist value is the
measured yaw; otherwise the waist values are fixed defaults. The server's action rows are the same
layout without the waist (20 values); `--horizon` sets how many rows of each chunk are executed.

`realm/inference/unitree_ik.py` solves each pose pair to the 14 arm joints with
CasADi/Ipopt, warm-started from the measured joints, then applies Unitree's four-tap weighted
moving filter (0.4, 0.3, 0.2, 0.1). The controlled frame is the Dex1 base plus `TCP_X` = 0.0635 m
along local X (`realm/robots/g1_spec.py`).

## Diagnostics

Run from the UnifoLM checkout with REALM on `PYTHONPATH` (they import the upstream server and need
its model/data dependencies):

| Module | Checks |
|---|---|
| `python -m tooling.policies.unifolm.offline_check --data D --ckpt C --vlm V` | predicted chunks against the recorded end-effector actions of a G1 LeRobot dataset |
| `python -m tooling.policies.unifolm.swap_check --data D --dump P --ckpt C --vlm V` | server responses for every mix of recorded and simulated images and state |

Set `UNIFOLM_DUMP=<path>` during an evaluation to save env 0's query state, chunks and images for
`swap_check --dump`. Earlier sibling-repo results do not validate this port; run the gates in
[Bimanual](../../../wiki/Shared-Robots.md#controller-diagnostics-and-acceptance) before reporting
simulator results.
