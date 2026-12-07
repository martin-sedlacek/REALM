"""Streamlit task-authoring workspace (1.x task schema): arrange catalogue objects on a scene support."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Optional

import streamlit as st
import streamlit.components.v1 as components
import yaml

from authoring import (
    default_dataset_roots,
    demo_assets,
    discover_assets,
    discover_existing_task_names,
    discover_task_types,
    load_drawer_cabinet_models,
    load_droid_categories,
    load_camera_extrinsics,
    load_panda_preview_meshes,
    load_scene_regions,
    sample_opposite_camera_pair,
)
from save_server import start_save_server


REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = REPO_ROOT / "realm" / "config"
TASK_CONFIG_ROOT = CONFIG_ROOT / "tasks"
HERE = Path(__file__).parent
SCAN_ALL = {"", "N/A", "NA", "NONE", "ALL"}


@st.cache_data(show_spinner="Loading full DROID camera-pose pool…")
def get_camera_poses(path_text: str):
    return load_camera_extrinsics(Path(path_text))


@st.cache_resource
def get_save_server(repo_root_text: str, camera_path_text: str, _camera_poses):
    """One server per (repository, pose table): the path keys the cache, the poses are not hashed."""
    del camera_path_text
    return start_save_server(Path(repo_root_text), _camera_poses)

st.set_page_config(
    page_title="REALM Task Authoring",
    page_icon="🧊",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.title("REALM Task Authoring")
st.caption("Arrange asset bounding boxes on a scene footprint and export a REALM task YAML draft.")

roots = default_dataset_roots(REPO_ROOT)
camera_path = CONFIG_ROOT / "env" / "external_sensors" / "camera_extrinsics.yaml"
all_camera_extrinsics = get_camera_poses(str(camera_path))
save_server, save_url, camera_sample_url = get_save_server(
    str(REPO_ROOT), str(camera_path), all_camera_extrinsics
)
default_root = next((root for root in roots if root.is_dir()), roots[0] if roots else REPO_ROOT / "datasets")

source_column, limit_column = st.columns([4, 1])
with source_column:
    dataset_text = st.text_input("OmniGibson dataset root", value=str(default_root))
with limit_column:
    scan_limit_text = st.text_input("Maximum USD files", value="N/A")

normalized_limit = scan_limit_text.strip().upper()
if normalized_limit in SCAN_ALL:
    scan_limit = None
else:
    try:
        scan_limit = int(normalized_limit)
        if scan_limit <= 0:
            raise ValueError
    except ValueError:
        st.error("Maximum USD files must be a positive integer or N/A.")
        st.stop()


@st.cache_data(show_spinner="Indexing USD assets…")
def load_assets(root_text: str, limit: Optional[int]):
    return discover_assets(Path(root_text).expanduser().resolve(), limit)


assets = load_assets(dataset_text, scan_limit)
using_demo = not assets
if using_demo:
    assets = demo_assets()
    st.warning("No USD assets found at that path. Showing demo objects while the dataset downloads.")
else:
    st.success(f"Indexed {len(assets):,} USD assets from `{dataset_text}`.")

task_options = {str(path.relative_to(TASK_CONFIG_ROOT)): path for path in sorted(TASK_CONFIG_ROOT.rglob("*.yaml"))}
load_column, upload_column = st.columns(2)
with load_column:
    selected_task = st.selectbox(
        "Load existing REALM task YAML",
        ["New task"] + list(task_options),
    )
with upload_column:
    uploaded_task = st.file_uploader("Or upload task YAML", type=("yaml", "yml"))

initial_task = None
initial_task_source = None
try:
    if uploaded_task is not None:
        initial_task = yaml.safe_load(uploaded_task.getvalue())
        initial_task_source = uploaded_task.name
    elif selected_task != "New task":
        initial_task = yaml.safe_load(task_options[selected_task].read_text(encoding="utf-8"))
        initial_task_source = selected_task
    if initial_task is not None and not isinstance(initial_task, dict):
        raise ValueError("the YAML root must be a mapping")
except (OSError, ValueError, yaml.YAMLError) as error:
    st.error(f"Could not load task YAML: {error}")
    initial_task = None
if initial_task_source and initial_task is not None:
    st.success(f"Loaded editable draft from `{initial_task_source}`.")


def script_json(value) -> str:
    """JSON safe to inline in a <script> element."""
    return json.dumps(value).replace("</", "<\\/")


camera_extrinsics = sample_opposite_camera_pair(all_camera_extrinsics, random.SystemRandom())
if initial_task:
    for value in (initial_task.get("camera_extrinsics") or {}).values():
        if isinstance(value, str) and value in all_camera_extrinsics:
            camera_extrinsics[value] = all_camera_extrinsics[value]
robot_mesh_root = REPO_ROOT / "data/datasets_og391/omnigibson-robot-assets/source/franka/meshes/collision"
# Placeholders of workspace.html, substituted in this order.
placeholders = {
    "__ASSET_CATALOG__": script_json(assets),
    "__SCENE_REGIONS__": script_json(load_scene_regions(CONFIG_ROOT / "scenes" / "scenes.yaml")),
    "__TASK_TYPE_OPTIONS__": "".join(f'<option value="{value}">{value}</option>'
                                     for value in discover_task_types(TASK_CONFIG_ROOT)),
    "__EXISTING_TASK_NAMES__": json.dumps(discover_existing_task_names(TASK_CONFIG_ROOT)),
    "__DRAWER_MODELS__": json.dumps(load_drawer_cabinet_models(
        REPO_ROOT / "realm" / "environments" / "perturbations" / "object_sampling.py")),
    "__DROID_CATEGORIES__": json.dumps(load_droid_categories(CONFIG_ROOT / "objects" / "categories.yaml")),
    "__CAMERA_EXTRINSICS__": json.dumps(camera_extrinsics),
    "__INITIAL_TASK__": script_json(initial_task),
    "__SAVE_URL__": json.dumps(save_url),
    "__CAMERA_SAMPLE_URL__": json.dumps(camera_sample_url),
    "__ROBOT_MESHES__": json.dumps(load_panda_preview_meshes(robot_mesh_root), separators=(",", ":")),
    "__THREE_JS__": (HERE / "three.min.js").read_text(encoding="utf-8"),
    "__ORBIT_CONTROLS_JS__": (HERE / "OrbitControls.js").read_text(encoding="utf-8"),
}
workspace = (HERE / "workspace.html").read_text(encoding="utf-8")
for placeholder, value in placeholders.items():
    workspace = workspace.replace(placeholder, value)
components.html(workspace, height=940, scrolling=True)

with st.expander("How coordinates map to REALM"):
    st.markdown(
        "The square is the top-down XY spawn rectangle from `realm/config/scenes/scenes.yaml`. "
        "Those regions are typically about 0.4 × 0.6 m (40 × 60 cm). Dragging changes the first two values of "
        "`relative_bbox_position`; Z, bounding-box dimensions, orientation, role, and fixed-base "
        "status are editable in the inspector. Generated YAML follows the object lists used by "
        "`realm/config/tasks/REALM_DROID10/*/default.yaml`."
    )
