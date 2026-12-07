"""Catalogue, scene and camera-pose loading for the task-authoring dashboard and the batch generator."""

from __future__ import annotations

import ast
import json
import math
import os
import random
import re
import struct
from pathlib import Path
from typing import Optional

import yaml


USD_SUFFIXES = {".usd", ".usda", ".usdc", ".usdz"}
PANDA_LINKS = 8
# Binary STL: 80-byte header, uint32 triangle count, then 50 bytes per triangle (normal, 3 vertices, attribute).
STL_HEADER = 84
STL_TRIANGLE = 50
STL_NORMAL = 12
REGION_KEYS = ("x_min", "x_max", "y_min", "y_max")
TASK_TYPE_ORDER = ("put", "pick", "rotate", "push", "stack", "open_drawer", "close_drawer")
# Category-keyword bbox estimates (m) for assets without metadata, first match wins.
BBOX_ESTIMATES = (
    (("apple", "orange"), [0.09, 0.09, 0.09]),
    (("bowl",), [0.18, 0.18, 0.08]),
    (("plate",), [0.24, 0.24, 0.03]),
    (("spoon", "fork", "knife"), [0.19, 0.04, 0.02]),
    (("bottle",), [0.08, 0.08, 0.20]),
    (("box",), [0.25, 0.20, 0.12]),
)
DEFAULT_BBOX_ESTIMATE = [0.12, 0.12, 0.12]
# Camera-pose naming schemes of the extrinsics table: raw DROID calibrations, curated episodes and the
# converted DROID pool (tooling/task_authoring/convert_droid_extrinsics.py).
DROID_RAW_POSE = re.compile(r"^(droid_v2_ep_\d+)_(cam[12])$")
CURATED_POSE = re.compile(r"^(ep_\d+)_(cam[12])$")
DROID_REALM_POSE = re.compile(r"^(droid_realm_ep_\d+)_(cam[12])$")
# Complete camera pairs of a pose table, keyed on id(table): (table size when cached, pairs).
_DROID_PAIR_CACHE: dict[int, tuple[int, list[list[tuple[str, dict[str, list[float]]]]]]] = {}
_REALM_PAIR_CACHE: dict[int, tuple[int, list[list[tuple[str, dict[str, list[float]]]]]]] = {}


def load_panda_preview_meshes(mesh_root: Path, triangles_per_link: int = 1200) -> list[dict[str, object]]:
    """Triangle soups of the Panda link STLs, at most ``triangles_per_link`` each, for the 3D preview."""
    meshes = []
    for link_index in range(PANDA_LINKS):
        path = mesh_root / f"link{link_index}.stl"
        if not path.is_file():
            continue
        data = path.read_bytes()
        if len(data) < STL_HEADER:
            continue
        triangle_count = min(struct.unpack_from("<I", data, STL_HEADER - 4)[0], triangles_per_link)
        positions = []
        for triangle_index in range(triangle_count):
            positions.extend(struct.unpack_from("<9f", data, STL_HEADER + triangle_index * STL_TRIANGLE + STL_NORMAL))
        meshes.append({
            "link": link_index,
            "positions": positions,
            "indices": list(range(triangle_count * 3)),
        })
    return meshes


def default_dataset_roots(repo_root: Path) -> list[Path]:
    candidates = [
        os.environ.get("OMNIGIBSON_DATASET_PATH"),
        os.environ.get("OG_DATASET_PATH"),
        repo_root / "datasets",
        repo_root / "data",
    ]
    roots = []
    for candidate in candidates:
        if candidate:
            path = Path(candidate).expanduser().resolve()
            if path not in roots:
                roots.append(path)
    return roots


def asset_from_usd(path: Path, root: Path) -> dict[str, object]:
    """Catalogue entry of a USD file: ``objects/<category>/<model>/...`` or ``<category>/<model>/usd/<file>``."""
    relative = path.relative_to(root)
    parts = relative.parts
    model = path.stem
    category = path.parent.name
    if "objects" in parts:
        index = parts.index("objects")
        if len(parts) > index + 1:
            category = parts[index + 1]
        if len(parts) > index + 2:
            model = parts[index + 2]
    elif path.parent.name.lower() == "usd" and len(path.parents) >= 3:
        model = path.parent.parent.name
        category = path.parent.parent.parent.name

    bbox, bbox_source = load_asset_bbox(path.parent.parent / "misc" / "metadata.json", category)
    return {
        "id": str(relative),
        "name": category,
        "category": category,
        "model": model,
        "usd_path": str(path),
        "bbox": bbox,
        "bbox_source": bbox_source,
    }


def load_asset_bbox(metadata_path: Path, category: str) -> tuple[list[float], str]:
    """The model metadata's ``bbox_size``, else the category estimate."""
    try:
        bbox = json.loads(metadata_path.read_text(encoding="utf-8")).get("bbox_size")
        if isinstance(bbox, list) and len(bbox) == 3 and all(float(value) > 0 for value in bbox):
            return [float(value) for value in bbox], "model metadata"
    except (OSError, ValueError, TypeError):
        pass
    return suggested_bbox(category), "category estimate"


def load_scene_regions(path: Path) -> list[dict[str, object]]:
    """Spawn rectangles ``scene -> support -> {x_min, x_max, y_min, y_max, z, pos, rot}`` of a scenes YAML."""
    if not path.is_file():
        return []
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    regions = []
    for scene, supports in document.items():
        if not isinstance(supports, dict):
            continue
        for support, config in supports.items():
            if not isinstance(config, dict) or not all(key in config for key in REGION_KEYS):
                continue
            x_min, x_max, y_min, y_max = (float(config[key]) for key in REGION_KEYS)
            regions.append({
                "id": f"{scene} / {support}",
                "scene": str(scene),
                "support": str(support),
                "x_min": x_min,
                "x_max": x_max,
                "y_min": y_min,
                "y_max": y_max,
                "width": x_max - x_min,
                "depth": y_max - y_min,
                "z": float(config.get("z", 0.0)),
                "robot_pos": [float(value) for value in config.get("pos", [0.0, 0.0, 0.0])],
                "robot_rot": [float(value) for value in config.get("rot", [0.0, 0.0, 0.0])],
            })
    return regions


def discover_task_types(config_root: Path) -> list[str]:
    """``task_type`` values of the task YAMLs: the known types in their usual order, then the rest sorted."""
    task_types = set()
    if config_root.is_dir():
        for path in config_root.rglob("*.yaml"):
            try:
                document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError):
                continue
            task_type = document.get("task_type") if isinstance(document, dict) else None
            if isinstance(task_type, str) and task_type:
                task_types.add(task_type)
    return [value for value in TASK_TYPE_ORDER if value in task_types] + sorted(task_types - set(TASK_TYPE_ORDER))


def discover_existing_task_names(config_root: Path) -> list[str]:
    if not config_root.is_dir():
        return []
    return sorted({path.parent.name for path in config_root.rglob("default.yaml")})


def load_drawer_cabinet_models(path: Path) -> list[str]:
    """``DRAWER_CABINET_MODELS`` of a Python module, read without importing it."""
    try:
        module = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return []
    for node in module.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "DRAWER_CABINET_MODELS"
            for target in node.targets
        ):
            return [str(model) for model in ast.literal_eval(node.value)]
    return []


def load_droid_categories(path: Path) -> list[str]:
    """The sorted categories of ``droid_categories_by_theme: {theme: {group: [category, ...]}}``."""
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return []
    categories = set()
    for subcategories in document.get("droid_categories_by_theme", {}).values():
        if not isinstance(subcategories, dict):
            continue
        for values in subcategories.values():
            if isinstance(values, list):
                categories.update(str(value) for value in values)
    return sorted(categories)


def load_camera_extrinsics(path: Path) -> dict[str, dict[str, list[float]]]:
    """``name -> {pos, rot}`` of the extrinsics YAML, parsed line by line (the table is too large for PyYAML)."""
    poses = {}
    current_name = None
    try:
        with path.open(encoding="utf-8") as source:
            for line in source:
                if line and not line[0].isspace() and not line.startswith("#"):
                    current_name = line.split(":", 1)[0].strip()
                    poses[current_name] = {}
                    continue
                match = re.match(r"\s+(pos|rot):\s*(\[[^]]+\])", line)
                if current_name and match:
                    poses[current_name][match.group(1)] = [float(value) for value in json.loads(match.group(2))]
    except (OSError, ValueError, json.JSONDecodeError):
        return {}
    return {
        name: pose for name, pose in poses.items()
        if len(pose.get("pos", [])) == 3 and len(pose.get("rot", [])) == 4
    }


def _episode_pairs(poses, pattern):
    """``[(cam1 name, pose), (cam2 name, pose)]`` of every episode ``pattern`` finds both cameras of."""
    episodes = {}
    for name, pose in poses.items():
        match = pattern.fullmatch(name)
        if match:
            episodes.setdefault(match.group(1), {})[match.group(2)] = (name, pose)
    return [[cameras["cam1"], cameras["cam2"]] for cameras in episodes.values() if set(cameras) == {"cam1", "cam2"}]


def _cached_pairs(cache, poses, build):
    cached = cache.get(id(poses))
    if cached and cached[0] == len(poses):
        return cached[1]
    pairs = build()
    cache[id(poses)] = (len(poses), pairs)
    return pairs


def _opposite_sides(pair) -> bool:
    return pair[0][1]["pos"][1] * pair[1][1]["pos"][1] < 0


def _raw_droid_pairs(poses):
    """Raw DROID pairs facing the robot, converted to the OmniGibson camera convention, on opposite sides."""
    pairs = []
    for pair in _episode_pairs(poses, DROID_RAW_POSE):
        if all(_plausible_droid_camera(pose) for _, pose in pair):
            canonical = _canonicalize_droid_pair(pair)
            if _opposite_sides(canonical):
                pairs.append(canonical)
    return pairs


def sample_opposite_camera_pair(
    poses: dict[str, dict[str, list[float]]], rng: random.Random
) -> dict[str, dict[str, list[float]]]:
    """Two camera poses on opposite sides of the robot, from the first naming scheme ``poses`` has pairs of.

    Raw DROID episodes, then curated episodes, then the converted DROID pool, then any pose with y < 0
    and any with y > 0 (in random order).
    """
    valid_pairs = _cached_pairs(_DROID_PAIR_CACHE, poses, lambda: _raw_droid_pairs(poses))
    if valid_pairs:
        return dict(rng.choice(valid_pairs))
    curated_pairs = [pair for pair in _episode_pairs(poses, CURATED_POSE) if _opposite_sides(pair)]
    if curated_pairs:
        return dict(rng.choice(curated_pairs))
    realm_pairs = _cached_pairs(_REALM_PAIR_CACHE, poses, lambda: _episode_pairs(poses, DROID_REALM_POSE))
    if realm_pairs:
        return dict(rng.choice(realm_pairs))

    # Small synthetic or curated pools do not necessarily carry episode names.
    negative = sorted(name for name, pose in poses.items() if pose["pos"][1] < 0)
    positive = sorted(name for name, pose in poses.items() if pose["pos"][1] > 0)
    if not negative or not positive:
        raise ValueError("camera pool must contain poses on both sides of the robot")
    names = [rng.choice(negative), rng.choice(positive)]
    if rng.random() < 0.5:
        names.reverse()
    return {name: poses[name] for name in names}


def _plausible_droid_camera(pose: dict[str, list[float]]) -> bool:
    """Within 0.15-1.5 m of the base (radially and in height) and looking substantially toward it."""
    x, y, z = pose["pos"]
    radial = (x * x + y * y) ** 0.5
    if not 0.15 <= radial <= 1.5 or not 0.15 <= z <= 1.5:
        return False
    qx, qy, qz, qw = pose["rot"]
    # Raw DROID calibration uses CV +Z as camera forward. Rotate that axis
    # into the base frame and require it to point substantially toward the base.
    forward = [
        2 * (qx * qz + qw * qy),
        2 * (qy * qz - qw * qx),
        1 - 2 * (qx * qx + qy * qy),
    ]
    distance = (x * x + y * y + z * z) ** 0.5
    alignment = -(forward[0] * x + forward[1] * y + forward[2] * z) / distance
    return alignment > 0.2


def _droid_cv_pose_to_omnigibson(
    pose: dict[str, list[float]],
) -> dict[str, list[float]]:
    qx, qy, qz, qw = pose["rot"]
    # Right-multiply by RotX(pi), quaternion [1, 0, 0, 0] in xyzw order.
    return {
        "pos": list(pose["pos"]),
        "rot": [qw, qz, -qy, -qx],
    }


def _canonicalize_droid_pair(
    pair: list[tuple[str, dict[str, list[float]]]],
) -> list[tuple[str, dict[str, list[float]]]]:
    """Convert both poses and yaw the pair about the base so the cameras sit left and right, behind the base."""
    converted = [(name, _droid_cv_pose_to_omnigibson(pose)) for name, pose in pair]
    first, second = converted[0][1]["pos"], converted[1][1]["pos"]
    dx, dy = first[0] - second[0], first[1] - second[1]
    yaw = math.pi / 2 - math.atan2(dy, dx)
    midpoint_x = (first[0] + second[0]) / 2
    midpoint_y = (first[1] + second[1]) / 2
    if math.cos(yaw) * midpoint_x - math.sin(yaw) * midpoint_y > 0:
        yaw += math.pi
    half = yaw / 2
    yaw_quat = [0.0, 0.0, math.sin(half), math.cos(half)]
    result = []
    for name, pose in converted:
        x, y, z = pose["pos"]
        rotated_pos = [
            math.cos(yaw) * x - math.sin(yaw) * y,
            math.sin(yaw) * x + math.cos(yaw) * y,
            z,
        ]
        result.append((name, {"pos": rotated_pos, "rot": _multiply_quaternions_xyzw(yaw_quat, pose["rot"])}))
    return result


def _multiply_quaternions_xyzw(left: list[float], right: list[float]) -> list[float]:
    lx, ly, lz, lw = left
    rx, ry, rz, rw = right
    return [
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
        lw * rw - lx * rx - ly * ry - lz * rz,
    ]


def suggested_bbox(category: str) -> list[float]:
    name = category.lower()
    for keywords, bbox in BBOX_ESTIMATES:
        if any(keyword in name for keyword in keywords):
            return list(bbox)
    return list(DEFAULT_BBOX_ESTIMATE)


def discover_assets(root: Path, limit: Optional[int] = None) -> list[dict[str, object]]:
    """Catalogue entries of the USD files under ``root`` (the first ``limit`` found), by category and model."""
    if not root.is_dir():
        return []
    assets = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in USD_SUFFIXES:
            assets.append(asset_from_usd(path, root))
            if limit is not None and len(assets) >= limit:
                break
    return sorted(assets, key=lambda item: (str(item["category"]), str(item["model"])))


def demo_assets() -> list[dict[str, object]]:
    """Stand-in catalogue while no dataset is indexed."""
    return [
        {"id": f"demo/{demo_id}", "name": name, "category": name, "model": "", "usd_path": "",
         "bbox": bbox, "bbox_source": "demo estimate"}
        for demo_id, name, bbox in (("apple", "apple", [0.09, 0.09, 0.09]), ("bowl", "bowl", [0.18, 0.18, 0.08]),
                                    ("plate", "plate", [0.24, 0.24, 0.03]),
                                    ("bottle", "bottle_of_water", [0.08, 0.08, 0.20]))
    ]
