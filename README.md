# REALM: A Real-to-Sim Validated Benchmark for Generalization in Robotic Manipulation

<p align="center">
  <a href="https://martin-sedlacek.com/realm"><img src="https://img.shields.io/badge/project-page-brightgreen" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2512.19562/"><img src="https://img.shields.io/badge/paper-preprint-red" alt="arXiv"></a>
  <a href="https://github.com/martin-sedlacek/REALM/wiki"><img src="https://img.shields.io/badge/doc-page-orange" alt="Documentation"></a>
  <a href="https://github.com/martin-sedlacek/REALM/issues"><img src="https://img.shields.io/github/issues/martin-sedlacek/REALM?color=yellow" alt="Issues"></a>
  <a href="https://github.com/martin-sedlacek/REALM/discussions"><img src="https://img.shields.io/github/discussions/martin-sedlacek/REALM?color=blueviolet" alt="Discussions"></a>
</p>

![](./images/realm_overview_fig.png)

REALM is a large-scale realistic simulation environment and benchmark for generalization 
in robotic manipulation. It supports 7 distinct manipulation skills and stress-tests them 
against 15 perturbations. Through empirical validation, we show that evaluation results 
in simulation are strongly correlated to real-world performance. 

> **New in 1.1.0: HDRI scenes are the default.** Each task now runs in a lightweight scene: the
> table, furniture and lamps it needs, in front of an HDRI photo-sphere of the original house taken
> from the robot's wrist camera. Scenes build about 2.5x faster than the full house. **1.1.0 results
> are not comparable with 1.0.x**; pass `--no-hdri_background` to run the 1.0.x house scenes. See
> [Running evaluations](https://github.com/martin-sedlacek/REALM/wiki/Running-Evaluations#hdri-background-default-since-110).

# Installation 🛠️

See the [Installation guide](https://github.com/martin-sedlacek/REALM/wiki/Installation) for the
full setup and dataset options.

1. Clone the project repository:
```
git clone https://github.com/martin-sedlacek/REALM.git
cd REALM
```

2. Run the setup script:
```bash
# [RECOMMENDED] Docker:
./setup.sh --docker --dataset

# w/ custom dataset path:
./setup.sh --docker --dataset --data-path /path/to/dataset

# Apptainer (HPC clusters, less stable):
./setup.sh --apptainer --dataset
```

[//]: # (> ❗ **Please note that running with apptainer is currently not stable.**)

[//]: # (> We noticed that the apptainer can crash inexplicably on some systems. )

[//]: # (> It is recommended to use the stable Docker container if possible.)

# Quick Start (Pi0.5 evaluation)

See [Quick start](https://github.com/martin-sedlacek/REALM/wiki/Quick-Start) for the complete
container and evaluation workflow.

1. Start a model server (e.g., [openpi](https://github.com/Physical-Intelligence/openpi)):
```bash
git clone https://github.com/Physical-Intelligence/openpi.git
cd openpi
uv sync
XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 uv run scripts/serve_policy.py policy:checkpoint \
    --policy.config=pi05_full_droid_finetune \
    --policy.dir=gs://openpi-assets/checkpoints/pi05_droid_jointpos
```

2. Open the containerized environment:
```bash
cd $REALM_ROOT
source ./scripts/run_docker.sh
```

3. Run an evaluation inside the container:
```bash
OMNIGIBSON_HEADLESS=1 python /app/examples/01_pi0_eval.py
```

4. View results in the REALM viewer:
```bash
# !!! Set this to point to your local REALM logs folder:
export REALM_LOGS=/path/to/REALM/logs

uv sync --locked
uv run streamlit run tooling/realm_viewer/dashboard.py
```

This will open a web UI where you can view results from the experiments. Navigate to the experiment created from step 3
and scroll to the bottom. Click on the "unpack video parquet" and view the video of your simulated rollout. 

See [Logging](https://github.com/martin-sedlacek/REALM/wiki/Logging) for the report schema and
dashboard options.

# Full benchmark evaluation:

See [Running evaluations](https://github.com/martin-sedlacek/REALM/wiki/Running-Evaluations) for
all flags, rendering modes, model clients, and how to resume interrupted runs.

```bash
# Example:
examples/02_evaluate.py \
    --perturbation_id <0-15> \
    --task_id <0-9> \
    --repeats 25 \
    --max_steps 800 \
    --model_name pi05 \
    --model_type openpi \
    --port 8000 \
    --experiment_name my_full_eval
# HDRI scenes are the default; add --no-hdri_background for the 1.0.x house scenes.
```

# Tasks and Perturbations

See [Tasks and perturbations](https://github.com/martin-sedlacek/REALM/wiki/Tasks-and-Perturbations)
for task progression, perturbation behavior, and compatibility details.

| PERTURBATION_ID | Perturbation | Description                                                                                     | Category |
|:----------------| :--- |:------------------------------------------------------------------------------------------------| :--- |
| 0               | **Default** | Testing a skill under no specific perturbations.                                                | General |
| 1               | **V-AUG** | Randomize *blur* and *contrast*.                                                                | Visual |
| 2               | **V-VIEW** | Random shifts to external *camera pose*.                                                        | Visual |
| 3               | **V-SC** | Randomly spawn *new distractors* in the scene.                                                  | Visual |
| 4               | **V-LIGHT** | Randomize illumination *color* and *intensity*.                                                 | Visual |
| 5               | **S-PROP** | Reference objects based on their properties.                                                    | Semantic |
| 6               | **S-LANG** | Reference similar verbs and remove articles.                                                    | Semantic |
| 7               | **S-MO** | Reference spatial relationships in the scene.                                                   | Semantic |
| 8               | **S-AFF** | Reference human needs and use cases.                                                            | Semantic |
| 9               | **S-INT** | Reference facts about the world that typically require knowledge from Internet-scale text data. | Semantic |
| 10              | **B-HOBJ** | Randomize manipulated object *mass*.                                                            | Behavioral |
| 11              | **SB-NOUN** | Reference *another known object* in the scene.                                                  | Semantic + Behavioral |
| 12              | **SB-VRB** | Change the *tested skill* for another compatible one.                                           | Semantic + Behavioral |
| 13              | **VB-POSE** | Randomize manipulated *object pose*.                                                            | Visual + Behavioral |
| 14              | **VB-MOBJ** | Randomize object *size* and *shape*.                                                            | Visual + Behavioral |
| 15              | **VSB-NOBJ** | Sample a *new unseen manipulated object*.                                                       | Visual + Semantic + Behavioral |

| TASK_ID | Task |
|:--------| :--- |
| 0       | put_green_block_in_bowl |
| 1       | put_banana_into_box |
| 2       | rotate_marker |
| 3       | rotate_mug |
| 4       | pick_spoon |
| 5       | pick_water_bottle |
| 6       | stack_cubes |
| 7       | push_switch |
| 8       | open_drawer |
| 9       | close_drawer |

The paper results and the exact evaluation conditions are documented on the
[Reproducibility](https://github.com/martin-sedlacek/REALM/wiki/Reproducibility) page.


# Acknowledgments and Licensing
REALM-authored source code is available under the [MIT License](LICENSE).
Bundled third-party code retains its own licenses. Simulator assets, datasets, and
external runtime components have separate terms described in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Most importantly, please note that we build on top of essential simulation tooling and the dataset from BEHAVIOR-1K, which adheres to its own licensing and terms of usage prohibiting e.g., commercial usage. For more information, please see https://behavior.stanford.edu/.

This work was supported by the European Union's Horizon Europe projects AGIMUS (No. 101070165), euROBIN (No. 101070596), 
ERC FRONTIER (No. 101097822), and ELLIOT (No. 101214398). Pavlo Yefanov (PY) and Georgy Ponimatkin (GP) were also partly 
supported by Grant Agency of the Czech Technical University in Prague under allocations SGS25/158/OHK3/3T/13 (PY) and 
SGS25/156/OHK3/3T/13 (GP). Martin Sedlacek was partly supported by the ELLIS Unit Amsterdam as part of the MSc Honours Programme. 
Compute resources and infrastructure were supported by the Ministry of Education, Youth and Sports of the Czech Republic 
through the e-INFRA CZ (ID:90254) and by the European Union's Horizon Europe project CLARA (No. 101136607).

# Citation

If you use REALM or found our results useful for your research, please consider citing this work:
```
@article{sedlacek2025realm,
    title = {REALM: A Real-to-Sim Validated Benchmark for Generalization in Robotic Manipulation},
    author = {Martin Sedlacek, Pavlo Yefanov, Georgy Ponimatkin, Jai Bardhan, Simon Pilc, Mederic Fourmy, Evangelos Kazakos, Cees G. M. Snoek, Josef Sivic, Vladimir Petrik},
    year = {2026},
    journal = {IEEE Robotics and Automation Letters (RA-L)}
}
```
