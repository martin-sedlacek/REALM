"""Execute one saved twin matrix plan on the preset its input names, with policy cameras.

One code path for both engines: the plan, the reset / hold, the cameras and every verdict rule are
shared; what is read from the physics engine goes through ``twin_engines`` (Newton: production CUDA
graphs and solver arrays; PhysX: Isaac Lab's tensor views and the stage's colliders)."""
from __future__ import annotations

import argparse
import faulthandler
import json
import os
from pathlib import Path
import sys
import socket
import time
import traceback

import numpy as np

from tooling.common import add_launcher_args, twin_config
from tooling.physics import twin_checks
from tooling.physics.twin_engines import (  # noqa: F401 (collision_bounds: tests)
    ENGINES, ENV0, CapacityError, assert_readback, collision_bounds, tilt_deg, under)
from tooling.physics.twin_matrix import HOLD_STEPS, MIN_IMAGE_STD, digest, plan_cell, source_identity, write

#: The hold renders every RENDER_EVERY-th step and the last one.
RENDER_EVERY = 16
JPEG_QUALITY = 90
#: Interval (s) of the faulthandler traceback dump that locates native render / initialisation stalls.
STALL_DUMP_S = 120
#: Reset depth image range (m), mapped black .. white on a log scale.
DEPTH_NEAR_M, DEPTH_FAR_M = 0.05, 3.0
#: Support rule: an object whose top is this far below the desk top left it; one whose bottom is
#: this far below it sank into it.
OFF_SUPPORT_M, SUNK_M = 0.05, 0.01
#: A fixed-base object's root moved or turned by more than this is no longer anchored.
ANCHOR_TOLERANCE = 1e-5
#: Tolerance of a policy camera's pose read-back against the pose a V-VIEW plan placed it at.
VIEW_POSE_TOLERANCE = 2e-5
#: Overlap (m) at the first reset step above which a movable object counts as spawned in contact.
#: The reset writes every movable object above its support (config/shared.py spawn_drop_m) so that
#: nothing starts in contact; a deeper first-step contact is a placement defect, not a physics one.
SPAWN_OVERLAP_M = 0.001
#: The shared engine's review camera: rendered for people, never a policy input.
REVIEW_CAMERA = 'scene'
#: Cameras a V-VIEW plan places; only these are held to the near-field rule (a wrist camera sees its gripper).
PLACED_CAMERAS = ('head_left', 'external_0')
#: Finding statuses, most severe first: the cell's status is its most severe finding.
SEVERITY = ('fail', 'no_effect', 'review', 'partial')
#: Record fields left out of the printed NEWTON_MATRIX_CELL line (result.json keeps them).
BULKY_FIELDS = ('images', 'physics', 'cameras', 'reset_cameras', 'support', 'scene', 'visibility', 'hold')


def is_shared(payload):
    "Whether the cell runs on the shared (bimanual) engine; DROID has its own."
    return payload['robot'] != 'DROID'


def droid_spec(payload):
    "The saved plan's EnvSpec, DROID frame (every robot's twin plan is a ScenePlan; a shared robot's has ``transfer``)."
    return payload['plan']['env_specs'][0]


def translation(payload):
    "How far the shared engine moved the DROID scene (``EnvSpec.transfer``); zero for DROID."
    return np.asarray((droid_spec(payload).get('transfer') or {}).get('translation', np.zeros(3)), float)


def stage_of(env, shared):
    return env.scene.stage if shared else env.h.scene.stage


def object_key(env, name, shared):
    "Scene key the engine spawned plan object ``name`` under."
    return env.objects[name]['key'] if shared else env.h.env_objects[0][name].key


def label_ids(labels, prefix):
    "Indices of the body or shape paths under ``prefix``."
    return [i for i, label in enumerate(labels) if under(label, prefix)]


def object_roots(parents, children, bodies):
    "The bodies of ``bodies`` jointed to something outside them (the world): an object's roots, from topology."
    selected = set(bodies)
    return sorted({int(child) for parent, child in zip(parents, children)
                   if int(child) in selected and int(parent) not in selected})


def authored_configuration(parents, children, initial, current, bodies):
    """Body poses (position, quaternion xyzw) with one articulated object's links in the configuration its file
    authors, carried by its root's current pose; every other body keeps ``current``. Also the largest distance (m)
    a link's origin lies from that place: the joint opening the reset applied.

    The planned AABB is the asset's authored extent (``view_setup.planned_aabb``); a planned joint opening
    (``articulation.init_openness``: close_drawer starts with its drawer open) is not in it, so the reset centre of
    an articulated object is compared in this configuration. ``initial`` is the authored pose (both engines)."""
    from scipy.spatial.transform import Rotation

    roots = object_roots(parents, children, bodies)
    if len(roots) != 1:
        raise CapacityError(f'cannot identify the articulation root: {roots}')
    root = roots[0]
    initial, poses = np.asarray(initial, float), np.array(current, float)
    carry = Rotation.from_quat(poses[root, 3:])*Rotation.from_quat(initial[root, 3:]).inv()
    moved = poses.copy()
    for body in bodies:
        moved[body, :3] = poses[root, :3]+carry.apply(initial[body, :3]-initial[root, :3])
        moved[body, 3:] = (carry*Rotation.from_quat(initial[body, 3:])).as_quat()
    offset = float(np.linalg.norm(poses[list(bodies), :3]-moved[list(bodies), :3], axis=1).max())
    return moved, offset


def fixed_anchor_errors(parents, children, initial, current, bodies):
    """Check roots from physical topology; child names and moving joints do not identify roots."""
    roots = object_roots(parents, children, bodies)
    if not roots:
        raise CapacityError('cannot identify the fixed object anchor')
    position = float(np.linalg.norm(current[roots, :3]-initial[roots, :3], axis=1).max())
    orientation = float(np.max(np.abs(1-np.abs(np.sum(current[roots, 3:]*initial[roots, 3:], axis=1)))))
    return position, orientation


def planned_objects(payload, env, family='newton'):
    """Every planned object in the executed env frame, with the scene key it was spawned under and
    the spec the engine spawned for it: the plan's own, or on PhysX the shipped package behind a
    registry stand-in (realm/assets/shipped.py: the same world geometry from another file; DROID
    through ``engine_plan``, the shared engine in ``bimanual/twins.object_cfg``)."""
    import dataclasses

    from realm.environments.spec import ScenePlan

    spec = ScenePlan.from_dict(payload['plan']).env_specs[0]
    if not is_shared(payload):
        spawned = {obj.name: obj for obj in env.plan.env_specs[0].objects}
        return [(obj, env.h.env_objects[0][obj.name].key if obj.name in env.h.env_objects[0] else None,
                 spawned.get(obj.name, obj)) for obj in spec.objects]
    twin = env.spec['scene']['droid_twin']
    shift = translation(payload)
    scenery = {fields['name']: 'BimanTable' if fields['role'] == 'surface' else f'TwinScenery_{index}'
               for index, fields in enumerate(twin['scenery'])}
    rows = []
    for obj in spec.objects:
        key = env.objects[obj.name]['key'] if obj.name in env.objects else scenery.get(obj.name)
        moved = dataclasses.replace(obj, position=(np.asarray(obj.position)+shift).tolist())
        if family == 'physx':
            from realm.assets.shipped import shipped_object

            rows.append((moved, key, shipped_object(moved)))
        else:
            rows.append((moved, key, moved))
    return rows


def primitive_extent(spec):
    """Collider extent the primitive spawner builds for a planned primitive (scene_builder.py:418)."""
    from realm.sim.object_rules import cylinder_dims

    extent = [float(v) for v in spec.bounding_box]
    shape = spec.primitive['shape']
    if shape == 'sphere':
        return [min(extent)]*3
    if shape == 'cylinder':
        axis, radius, height = cylinder_dims(extent)
        out = [2*radius]*3
        out['XYZ'.index(str(axis).upper())] = height
        return out
    return extent


def layer_signature(path):
    """Content identity of a USD layer that survives Isaac Lab's localized spawn copies
    (/tmp/isaaclab_usd_*/N/<name>, dependency paths rewritten): the layer text with every
    dependency path reduced to its file name. The copies' dependencies are localized in turn, so
    their bytes are not compared; the layer text names them."""
    import hashlib

    from pxr import Sdf

    layer = Sdf.Layer.FindOrOpen(path)
    if layer is None:
        return None
    text = layer.ExportToString()
    for dependency in sorted(layer.GetCompositionAssetDependencies(), key=len, reverse=True):
        text = text.replace(dependency, os.path.basename(dependency))
    return os.path.basename(path), hashlib.sha256(text.encode()).hexdigest()


def layer_identity(expected, layers):
    "How the composed ``layers`` hold the ``expected`` asset file: 'path', 'localized copy' or None."
    if expected in layers:
        return 'path'
    if layer_signature(expected) in [layer_signature(path) for path in layers]:
        return 'localized copy'
    return None


def own_frame_poses(payload, env, engine):
    """Body poses that put every planned object's bodies in the plan's own object frame at the origin:
    the authored body orientation with the planned orientation removed. Bounds under these poses are
    the collider's extent along the planned object's axes, whatever frame the spawned file gave the
    body (a shipped package is the registry stand-in turned by a 90-degree multiple)."""
    from scipy.spatial.transform import Rotation

    labels, poses = engine.body_labels(), np.array(engine.initial_poses(), float)
    poses[:, :3] = 0.0
    for spec, key, _ in planned_objects(payload, env, engine.family):
        if key is None:
            continue
        planned = Rotation.from_quat(spec.orientation).inv()
        for i in label_ids(labels, ENV0+'/'+key):
            poses[i, 3:] = (planned*Rotation.from_quat(poses[i, 3:])).as_quat()
    return poses


def scene_evidence(payload, env, engine):
    """Read every planned object back from the USD stage and the physics engine.

    Stage: prim, composed asset layers (or primitive type), authored scale and pose against the plan.
    Engine: colliding shapes under the prim, their current bounds, their extent along the planned
    object's own axes and the tilt of the object's body from its authored orientation.
    """
    from pxr import Usd, UsdGeom
    from realm.assets.catalog import Catalog
    from realm.sim.frames import prim_origin
    from realm.sim.objects import effective_origin_offset, usd_path_of
    from realm.sim.scene_plan import planned_aabb

    stage = stage_of(env, is_shared(payload))
    catalog = Catalog.load()
    shapes = engine.shapes()
    labels, shape_body, lower, upper = shapes['labels'], shapes['body'], shapes['lower'], shapes['upper']
    local_lower, local_upper = engine.shape_bounds_at(own_frame_poses(payload, env, engine))
    initial, current = engine.initial_poses(), engine.body_poses()
    types = dict(cube='Cube', sphere='Sphere', cylinder='Cylinder')
    rows = []
    for spec, key, spawned in planned_objects(payload, env, engine.family):
        row = dict(name=spec.name, role=spec.role, kind=spec.kind, key=key, fixed_base=bool(spec.fixed_base),
                   physical=True, prim=False, identity_ok=False, shapes=0)
        rows.append(row)
        if key is None:
            continue
        prefix = ENV0+'/'+key
        prim = stage.GetPrimAtPath(prefix)
        if not prim or not prim.IsValid() or not prim.IsActive():
            continue
        row['prim'] = True
        layers = sorted({os.path.realpath(s.layer.realPath) for s in prim.GetPrimStack() if s.layer.realPath})
        row['composed'] = layers
        matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        if spec.kind == 'primitive':
            found = sorted({p.GetTypeName() for p in Usd.PrimRange(prim) if p.GetTypeName() in types.values()})
            row.update(expected_asset=types[spec.primitive['shape']], spawned=found,
                       identity_ok=found == [types[spec.primitive['shape']]])
        else:
            expected = os.path.realpath(usd_path_of(spawned, catalog))
            identity = layer_identity(expected, layers)
            row.update(expected_asset=expected, identity=identity, identity_ok=identity is not None,
                       shipped_package=spawned is not spec and spawned.usd_path != spec.usd_path)
            scale = np.linalg.norm(np.array([[matrix[i][j] for j in range(3)] for i in range(3)]), axis=1)
            row['scale_error'] = float(np.max(np.abs(scale/np.asarray(spawned.scale, float)-1)))
        origin = prim_origin(spawned, effective_origin_offset(spawned, catalog))
        row['authored_position_error_m'] = float(np.linalg.norm(np.asarray(matrix.ExtractTranslation())-origin))
        rotation = matrix.RemoveScaleShear().ExtractRotationQuat()
        quat = np.r_[list(rotation.GetImaginary()), rotation.GetReal()]
        row['authored_orientation_error'] = float(
            1-abs(np.dot(quat, spawned.orientation))/np.linalg.norm(spawned.orientation))
        ids = np.array(label_ids(labels, prefix), int)
        row['shapes'] = int(len(ids))
        if not len(ids):
            continue
        lo, hi = lower[ids].min(0), upper[ids].max(0)
        planned_lo, planned_hi = planned_aabb(spec)
        row.update(reset_lower=lo.tolist(), reset_upper=hi.tolist(),
                   planned_lower=planned_lo.tolist(), planned_upper=planned_hi.tolist(),
                   reset_centre_error=((lo+hi)/2-(planned_lo+planned_hi)/2).tolist(),
                   bodies=sorted({int(b) for b in shape_body[ids]}))
        if spec.is_articulated:
            # The plan's joint opening is not in the planned AABB: compare with the links as authored, about the
            # root's reset pose (the anchor rule holds the root itself), and record the opening the reset applied.
            # VERIFY-IN-CONTAINER: Newton's model.body_q holds the authored link poses, not the reset's opening.
            poses, opening = authored_configuration(*engine.topology(), initial, current,
                                                    label_ids(engine.body_labels(), prefix))
            authored_lower, authored_upper = engine.shape_bounds_at(poses)
            lo, hi = authored_lower[ids].min(0), authored_upper[ids].max(0)
            row.update(authored_lower=lo.tolist(), authored_upper=hi.tolist(), link_offset_m=opening,
                       planned_opening=dict(joint=spec.articulation.get('joint'),
                                            init_pos=spec.articulation.get('init_pos')),
                       reset_centre_error=((lo+hi)/2-(planned_lo+planned_hi)/2).tolist())
        if len(row['bodies']) == 1 and row['bodies'][0] >= 0:
            body = row['bodies'][0]
            row['reset_tilt_deg'] = tilt_deg(initial[body, 3:], current[body, 3:])
        if len(row['bodies']) == 1 and spec.extent is not None:
            extent = local_upper[ids].max(0)-local_lower[ids].min(0)
            row['collider_extent'] = extent.tolist()
            row['collider_extent_error'] = twin_checks.sorted_extent_error(spec.extent, extent)
            if spec.kind == 'primitive':
                row['primitive_extent_error_m'] = float(
                    np.max(np.abs(np.sort(extent)-np.sort(primitive_extent(spec)))))
    return rows


def hold_evidence(scene, engine):
    """The same per-object collision bounds and tilt after the hold, for every object the reset
    read-back found shapes for: where each object is at the end of the cell, not only after the settle."""
    shapes = engine.shapes()
    labels, lower, upper = shapes['labels'], shapes['lower'], shapes['upper']
    initial, current = engine.initial_poses(), engine.body_poses()
    rows = []
    for row in scene:
        if 'reset_lower' not in row:
            continue
        ids = np.array(label_ids(labels, ENV0+'/'+row['key']), int)
        lo, hi = lower[ids].min(0), upper[ids].max(0)
        planned = (np.asarray(row['planned_lower'])+np.asarray(row['planned_upper']))/2
        entry = dict(name=row['name'], role=row['role'], fixed_base=row['fixed_base'], lower=lo.tolist(),
                     upper=hi.tolist(), centre_error=((lo+hi)/2-planned).tolist(),
                     moved_since_reset_m=float(np.linalg.norm(
                         (lo+hi)/2-(np.asarray(row['reset_lower'])+np.asarray(row['reset_upper']))/2)))
        if len(row['bodies']) == 1 and row['bodies'][0] >= 0:
            entry['tilt_deg'] = tilt_deg(initial[row['bodies'][0], 3:], current[row['bodies'][0], 3:])
        rows.append(entry)
    return rows


def room_evidence(payload, env):
    """V-BG: the drawn room must be the one composed on the rendered stage, and the only one."""
    from realm.sim.background_plan import room_key
    from realm.sim.rooms import ROOMS

    shared = is_shared(payload)
    background = droid_spec(payload)['extras']['background']
    assert background.startswith('room:')
    room = background[len('room:'):]
    if shared:
        assert env.background == background and env.room_names == [room]
    stage = stage_of(env, shared)
    prims = {name: stage.GetPrimAtPath(ENV0+'/'+room_key(name)) for name in ROOMS}
    present = [name for name, prim in prims.items() if prim and prim.IsValid() and prim.IsActive()]
    assert present == [room], f'rooms on the stage: {present}'
    prim = prims[room]
    layers = [os.path.realpath(s.layer.realPath) for s in prim.GetPrimStack() if s.layer.realPath]
    expected = os.path.realpath(str(ROOMS[room]['usd']))
    identity = layer_identity(expected, layers)
    assert identity, f'room prim composes {layers}, not {expected}'
    return dict(background=background, prim=str(prim.GetPath()), usd=expected, identity=identity)


def robot_bounds(engine):
    """World (lower, upper) collision boxes of the robot's bodies in the current state."""
    lower, upper = engine.body_bounds()
    return [(lower[i].tolist(), upper[i].tolist()) for i, label in enumerate(engine.body_labels())
            if ENV0+'/Robot' in label and np.isfinite(lower[i]).all() and np.isfinite(upper[i]).all()]


def visibility_evidence(scene, sensors, cameras, policy, crops, own=()):
    """Coverage of the task objects' current collision bounds in every policy camera: the frustum,
    and the rendered depth where the sensor delivers one (occlusion, near-field obstruction)."""
    from realm.environments import view_rules
    from realm.sim.arrays import N, T
    from realm.sim.camera_rules import DEPTH

    boxes = {row['name']: dict(role=row['role'], lower=row['reset_lower'], upper=row['reset_upper'])
             for row in scene if row['role'] in twin_checks.TASK_ROLES and 'reset_lower' in row}
    views, depths = {}, {}
    for name in policy:
        output = sensors[name].data.output
        height, width = (int(v) for v in N(output['rgb']).shape[1:3])
        views[name] = dict(position=cameras[name]['position'][0], orientation=cameras[name]['orientation'][0],
                           intrinsics=cameras[name]['intrinsics'][0], sensor_size=[width, height],
                           crop=list(crops.get(name, (0, 0, height, width))))
        if DEPTH in output:
            depths[name] = N(T(output[DEPTH]))[0, ..., 0]
            views[name]['near_field_fraction'] = view_rules.near_field_fraction(views[name], depths[name])
            finite = depths[name][np.isfinite(depths[name]) & (depths[name] > 0)]
            views[name]['depth_min_m'] = float(finite.min()) if finite.size else None
    return dict(twin_checks.task_visibility(boxes, views, depths, own), cameras=views), depths


def save_depth(out, depths, crops):
    """Reset depth of every policy camera as an 8-bit image (near black .. far white, log scale)."""
    from tooling.gallery.render import save_jpeg

    for name, depth in depths.items():
        top, left, height, width = crops.get(name, (0, 0, *depth.shape))
        window = np.where(np.isfinite(depth) & (depth > 0), depth, DEPTH_FAR_M)[top:top+height, left:left+width]
        grey = np.clip(np.log(np.clip(window, DEPTH_NEAR_M, DEPTH_FAR_M)/DEPTH_NEAR_M)
                       / np.log(DEPTH_FAR_M/DEPTH_NEAR_M), 0, 1)
        save_jpeg(out/f'images/reset_depth_{name}.jpg', np.repeat((grey[..., None]*255).astype(np.uint8), 3, axis=2),
                  JPEG_QUALITY)


def task_binding(payload, env):
    """The scorer's task type, main and target against the saved plan."""
    spec = droid_spec(payload)
    names = {role: next((o['name'] for o in spec['objects'] if o['role'] == role), None)
             for role in twin_checks.TASK_ROLES}
    expected = [spec['task_type'], names['main'], names['target']]
    if is_shared(payload):
        actual = [env.scorer.one.rules.task_type, env.scorer.facts.main, env.scorer.facts.target]
    else:
        # DROID: env 0's row of the wave scorer (``DroidWaveLogic.scorer``, as ``realm.rollout`` reads stages) and
        # the main / target the snapshot binds (the env's plan, as ``DroidWaveLogic._bind`` derives them).
        group, _ = env.scorer.where[0]
        bound = env.plan.env_specs[0]
        target = bound.target_object()
        actual = [env.scorer.groups[group][2].rules.task_type, bound.main_object().name,
                  None if target is None else target.name]
    assert actual == expected, f'scorer bound to {actual}, plan says {expected}'
    return dict(task_type=actual[0], main=actual[1], target=actual[2])


def unperturbed_spec(payload):
    """The same task, robot and seed without a perturbation, from the current planner."""
    base = plan_cell(payload['robot'], payload['task'], 'Default', payload['seed'],
                     multi_view=bool(payload.get('multi_view')))
    assert base['status'] == 'ready', f"no unperturbed plan: {base.get('reason')}"
    return droid_spec(dict(payload, plan=base['plan']))


def support_evidence(payload, env, engine):
    from realm.environments.spec import ScenePlan
    from tooling.placement.support_probe import desk_top

    shared = is_shared(payload)
    spec = ScenePlan.from_dict(payload['plan']).env_specs[0]
    footprint, top = desk_top(spec)
    shift = translation(payload)
    labels = engine.body_labels()
    lower, upper = engine.body_bounds()
    rows = []
    for obj in spec.objects:
        if obj.role not in (*twin_checks.TASK_ROLES, 'distractor'):
            continue
        ids = label_ids(labels, ENV0+'/'+object_key(env, obj.name, shared))
        assert ids, f'no physical bodies for {obj.name}'
        if obj.fixed_base:
            # A wall-mounted articulation is anchored, not supported by the task table.
            position_error, orientation_error = fixed_anchor_errors(
                *engine.topology(), engine.initial_poses(), engine.body_poses(), ids)
            anchored = position_error < ANCHOR_TOLERANCE and orientation_error < ANCHOR_TOLERANCE
            rows.append(dict(name=obj.name, role=obj.role, asset=obj.asset, fixed_base=True,
                             anchor_position_error_m=position_error, anchor_orientation_error=orientation_error,
                             off_support=not anchored, sunk=False))
            continue
        lo, hi = lower[ids].min(0)-shift, upper[ids].max(0)-shift
        assert np.isfinite(lo).all() and np.isfinite(hi).all() and (lo <= hi).all(), obj.name
        centre = (lo+hi)/2
        over = footprint.holds(float(centre[0]), float(centre[1]))
        rows.append(dict(name=obj.name, role=obj.role, asset=obj.asset, centre=centre.tolist(),
                         bottom_m=float(lo[2]-top), off_support=bool(not over or hi[2] < top-OFF_SUPPORT_M),
                         sunk=bool(over and lo[2] < top-SUNK_M)))
    return rows


def movable_prefixes(payload, env):
    """{body path prefix: plan object name} of the objects the plan leaves free to move."""
    shared = is_shared(payload)
    return {ENV0+'/'+object_key(env, obj['name'], shared): obj['name'] for obj in droid_spec(payload)['objects']
            if not obj['fixed_base'] and obj['role'] != 'surface'}


def spawn_overlaps(payload, env, physics):
    """Movable plan objects that the reset wrote into another body (cooked colliders, first solver step)."""
    prefixes = movable_prefixes(payload, env)
    rows = []
    for contact in physics.get('spawn_contacts', []):
        owner = twin_checks.body_owner(contact['body'], prefixes)
        if owner is not None and contact['depth_m'] > SPAWN_OVERLAP_M:
            rows.append(dict(name=owner, **contact))
    return rows


def hold_action(robot, state):
    action = np.asarray(state).copy()
    action[:, robot.gripper_indices] = 1.
    return action


def stage_lights(stage):
    """Every light prim on the built stage: what can light the image besides the drawn dome."""
    from pxr import UsdGeom, UsdLux

    rows = []
    for prim in stage.Traverse():
        if not (prim.HasAPI(UsdLux.LightAPI) or prim.IsA(UsdLux.BoundableLightBase)
                or prim.IsA(UsdLux.NonboundableLightBase)):
            continue
        value = lambda name: prim.GetAttribute(name).Get() if prim.GetAttribute(name) else None  # noqa: E731
        texture = value('inputs:texture:file')
        rows.append(dict(path=str(prim.GetPath()), type=str(prim.GetTypeName()),
                         intensity=value('inputs:intensity'), exposure=value('inputs:exposure'),
                         color=None if value('inputs:color') is None else list(value('inputs:color')),
                         texture=None if not texture else str(texture.path),
                         visibility=str(UsdGeom.Imageable(prim).ComputeVisibility())))
    return rows


def camera_metadata(sensors):
    from realm.sim.arrays import N

    return {name: dict(position=N(sensor.data.pos_w).tolist(),
                       orientation=N(sensor.data.quat_w_opengl).tolist(),
                       intrinsics=N(sensor.data.intrinsic_matrices).tolist())
            for name, sensor in sensors.items()}


def authored_velocity_limits(main):
    """{joint name: authored speed cap or None} of the main object's source USD; {} when it cannot be read."""
    try:
        from realm.assets.catalog import expand_path
        from realm.assets.usd_inspect import inspect_stage

        return {joint['path'].rsplit('/', 1)[-1]: joint.get('max_velocity')
                for joint in inspect_stage(expand_path(main['usd_path']))['joints']}
    except Exception as exc:  # noqa: BLE001 - an unreadable asset keeps the cell partial
        print(f'[twin_cell] authored joint limits unreadable: {type(exc).__name__}: {exc}', flush=True)
        return {}


# Per-setting application checks: each reads back what its setting changed and records the evidence.

def check_view(record, payload, env, sensors, images, engine):
    if is_shared(payload):
        camera = env.plan['episodes'][0]['camera']
        observed = record['reset_cameras']['head_left']
    else:
        camera = next(c for c in droid_spec(payload)['cameras'] if c['name'] == 'external_0')
        observed = record['cameras']['external_0']
    np.testing.assert_allclose(observed['position'][0], camera['position'], atol=VIEW_POSE_TOLERANCE)
    assert abs(np.dot(observed['orientation'][0], camera['orientation'])) > 1-VIEW_POSE_TOLERANCE
    record['checks']['view_pose'] = True


def check_hidden_physics(record, payload, env, sensors, images, engine):
    from realm.sim.arrays import N

    main = next(o for o in droid_spec(payload)['objects'] if o['role'] == 'main')
    if is_shared(payload):
        key = env.objects[main['name']]['key']
        base = env.physics._physics_defaults   # realm.sim.shared_physics.PhysicsEdits.capture
        asset = env.scene[key]
        selected_joints = None
    else:
        handle = env.h.env_objects[0][main['name']]
        key = handle.key
        base = env.h.physics_baseline[handle.key]
        asset = handle.asset
        selected_joints = [handle.joint_id] if handle.articulated else None
    baseline = N(base['mass'])[0]
    prefix = ENV0+'/'+key
    actual = engine.masses(prefix)
    factors = main['physics']
    expected = np.minimum(baseline*float(factors['mass_scale']), float(factors['mass_clip_kg']))
    assert_readback(np.sort(actual), np.sort(expected), atol=1e-7)
    record['hidden_physics'] = dict(expected_mass=np.asarray(expected).tolist(), native_mass=actual.tolist(),
                                    baseline_mass=np.asarray(baseline).tolist())
    if 'joint_stiffness' in base:
        records, limitation = engine.joint_evidence(prefix, asset, base, factors, selected_joints)
        record['hidden_physics']['joints'] = records
        authored = authored_velocity_limits(main)
        for joint in records:
            joint['velocity_limit_authored'] = authored.get(joint['name'], 'unreadable')
        if limitation:      # the engine does not enforce velocity limits: only an authored cap is a gap
            limits = twin_checks.velocity_limit_limitations([joint['name'] for joint in records], authored)
            if limits:
                record.setdefault('limitations', []).extend(limits)
            else:
                record['checks']['velocity_limit_unauthored'] = True
        else:
            record['checks']['velocity_limit_enforced'] = True
    record['checks']['native_mass'] = True


def ovrtx_ambient_term(legacy, lines) -> bool:
    """Whether OVRTX's render products carry the ambient term REALM scales with a light draw: OVRTX 0.5's builder
    (``legacy``, isaaclab_ov 3.0.0 ``build_render_scope_usd``) authors it; on 0.7 only a ``REALM_OVRTX_SETTINGS``
    line (``lines``, e.g. ``legacy_look``) does (``realm.sim.render_cfg.install_ovrtx_product_settings``)."""
    from realm.sim.presets import OVRTX_AMBIENT_LINE

    return bool(legacy) or OVRTX_AMBIENT_LINE in lines


def check_light(record, payload, env, sensors, images, engine):
    from realm.sim.background_plan import hdri_intensity

    draw = droid_spec(payload)['extras']['light']
    lights = []
    for prim in stage_of(env, is_shared(payload)).Traverse():
        if prim.GetTypeName() != 'DomeLight':
            continue
        texture = prim.GetAttribute('inputs:texture:file').Get()
        if not texture:
            continue
        actual = float(prim.GetAttribute('inputs:intensity').Get())
        color = list(prim.GetAttribute('inputs:color').Get())
        expected = hdri_intensity(texture.path)*draw['scale']
        assert_readback(actual, expected, atol=0)
        np.testing.assert_allclose(color, draw['color'], atol=2e-5)
        lights.append(dict(path=str(prim.GetPath()), intensity=actual, expected=expected, color=color))
    assert lights, 'no drawn textured dome found'
    if engine.renderer == 'ovrtx':
        # Light no prim carries: where OVRTX's render products carry an ambient term, it must have been built with
        # the same draw. OVRTX 0.7 (Isaac Lab main, the 1.9 image) authors none and REALM adds none unless
        # REALM_OVRTX_SETTINGS asks for it (render_cfg.ovrtx_ambient, required=False): nothing to follow, on
        # Default either, and nothing must have been authored.
        from isaaclab_ov.renderers import ovrtx_usd
        from realm.sim.presets import OVRTX_AMBIENT_COLOR, ovrtx_ambient_authored, ovrtx_product_settings

        ambient = ovrtx_ambient_authored()
        record['ambient_term'] = ovrtx_ambient_term(hasattr(ovrtx_usd, 'build_render_scope_usd'),
                                                    ovrtx_product_settings())
        if record['ambient_term']:
            assert ambient is not None, 'the OVRTX ambient term was built without the light draw'
            assert_readback(ambient[0], draw['scale'], atol=0)
            assert_readback(ambient[1], np.asarray(OVRTX_AMBIENT_COLOR)*draw['color'], atol=1e-9)
            record['ambient'] = dict(intensity=ambient[0], color=list(ambient[1]))
        else:
            assert ambient is None, f'an OVRTX ambient term {ambient} was authored on products that carry none'
            record['ambient'] = None
    record['lights'] = lights
    record['light_draw'] = draw
    record['checks']['light_draw'] = True


def check_room(record, payload, env, sensors, images, engine):
    record['room'] = room_evidence(payload, env)
    record['checks']['room'] = record['room']['background']


def check_image_aug(record, payload, env, sensors, images, engine):
    from realm.environments.perturbations.v_aug import augment_frames
    from realm.sim.arrays import N, T

    shared = is_shared(payload)
    spec = droid_spec(payload)
    for name, pixels in images.items():
        raw = T(sensors[name].data.output['rgb'])[..., :3]
        if shared:
            raw = env.robot.crop(name, raw)
        raw = N(raw)
        if shared and env.knobs.look == 'real':
            gain = env.knobs.look_gain_head if name.startswith('head') else env.knobs.look_gain_wrist
            raw = np.clip(raw.astype(np.float32)*np.asarray(gain, np.float32), 0, 255)
        elif not shared and raw.dtype != np.uint8:
            raw = np.clip(raw*(255. if raw.max() <= 1. else 1.), 0, 255).astype(np.uint8)
        np.testing.assert_array_equal(pixels, augment_frames(raw, [spec['image_aug']])[0])
    record['checks']['image_aug'] = spec['image_aug']


SETTING_CHECKS = {'V-VIEW': check_view, 'B-HOBJ': check_hidden_physics, 'V-LIGHT': check_light,
                  'V-BG': check_room, 'V-AUG': check_image_aug}


def check_effects(record, payload, env, sensors, images, engine):
    record['cameras'] = camera_metadata(sensors)
    record['stage_lights'] = stage_lights(stage_of(env, is_shared(payload)))
    record['checks'] = dict(saved_plan=True, finite_images=True)
    check = SETTING_CHECKS.get(payload['kind'])
    if check is not None:
        check(record, payload, env, sensors, images, engine)


def save_images(out, images):
    from tooling.gallery.render import save_jpeg

    records = []
    for name, pixels in images.items():
        pixels = np.asarray(pixels)
        assert pixels.ndim == 3 and pixels.shape[-1] >= 3 and np.isfinite(pixels).all()
        path = f'images/{name}.jpg'
        save_jpeg(out/path, pixels, JPEG_QUALITY)
        records.append(dict(camera=name, path=path, mean=float(pixels.mean()), std=float(pixels.std()),
                            rgb_mean=pixels[..., :3].reshape(-1, 3).mean(0).tolist(),
                            size=[int(pixels.shape[1]), int(pixels.shape[0])]))
    assert records and all(image['std'] >= MIN_IMAGE_STD for image in records), 'blank policy camera'
    return records


def short_body(path):
    "A body path relative to the environment, for a finding's text."
    return path.rsplit('env_0/', 1)[-1]


def cell_findings(record, kind, problems, moved):
    """Every finding of a completed cell as (status, reason); none of them is a pass."""
    findings = []
    if record['physics']['failures']:
        findings.append(('fail', 'nonfinite state or object ejection'))
    if problems:
        findings.append(('fail', f'spawned scene differs from the saved plan: {problems}'))
    if not record['plan_effect']['applied']:
        findings.append(('no_effect', f"saved {kind} plan does not change the field it owns "
                                      f"(changed: {record['plan_effect']['changed']})"))
    if any(row['off_support'] or row['sunk'] for row in record['support']):
        findings.append(('review', 'object left or penetrated its support'))
    if record['spawn_overlaps']:
        findings.append(('review', 'object spawned in contact: '+', '.join(
            f"{row['name']} / {short_body(row['partner'])} {row['depth_m']*1e3:.1f} mm"
            for row in record['spawn_overlaps'])))
    if record['fixed_body_motion']:
        findings.append(('review', 'a body the plan holds fixed is simulated as free: '+', '.join(
            f"{short_body(row['body'])} {row['peak_level_mps']:.2f} m/s" for row in record['fixed_body_motion'])))
    if moved:
        findings.append(('review', f'task object displaced from its planned pose at reset: {moved}'))
    if not record['visibility']['main_visible']:
        findings.append(('review', 'no policy camera shows the main task object at reset '
                                   f"({record['visibility']['rule']} rule)"))
    placed = PLACED_CAMERAS if kind == 'V-VIEW' else ()
    blocked = {name: view['near_field_fraction'] for name, view in record['visibility']['cameras'].items()
               if name in placed and view.get('near_field_fraction', 0.0) > twin_checks.NEAR_FIELD_LIMIT}
    if blocked:
        findings.append(('review', f'policy camera obstructed within 0.10 m over part of its image: {blocked}'))
    if record.get('limitations'):
        findings.append(('partial', '; '.join(record['limitations'])))
    return findings


def build_env(payload, args, engine_class):
    """The cell's environment (``shared_env`` or ``droid_env``), from the saved plan."""
    if is_shared(payload):
        from realm.environments.env import shared_env

        return shared_env(twin_config(payload['task']), robot=payload['robot'],
                       num_envs=1, seed=payload['seed'], cameras=True, plan=payload['plan'], depth=True,
                       perturbation=payload['kind'], background=droid_spec(payload)['extras']['background'])
    from realm.environments.env import droid_env
    from realm.environments.spec import ScenePlan
    from realm.rollout import CameraSetup
    from realm.sim.presets import resolve_preset

    # the cameras the plan carries: the two default policy views (external_0, wrist); external_1 under --multi-view
    # (twin_matrix prepare --multi-view); ``frames`` (R4.6) saves the first frame of each
    return droid_env(ScenePlan.from_dict(payload['plan']), resolve_preset(engine_class.preset),
                    CameraSetup(multi_view=bool(payload.get('frames') or payload.get('multi_view')), render=True,
                                record=False, depth=True),
                    args.device)


def reset_reads(env, shared):
    "The cell's reset: (observation, hold action, policy camera sensors)."
    obs = env.reset()
    if shared:
        return obs, hold_action(env.robot, env.policy_state()), env._camera_sensors
    obs = env.warmup()
    return obs, np.concatenate([obs.joint_pos, np.ones((1, 1))], axis=1), env.h.cameras


def hold_reads(env, shared, obs, action, steps, after_step=lambda: None):
    """The hold: ``steps`` steps of ``action``, rendering every RENDER_EVERY-th and the last; returns the last
    rendered observation's policy images and the runtime instruction."""
    for i in range(steps):
        render = i % RENDER_EVERY == RENDER_EVERY-1 or i == steps-1
        result = env.step(action, render=render)
        after_step()
        if render:
            obs = result[0]
    if shared:
        images = {name: pixels[0] for name, pixels in obs['images'].items() if name != REVIEW_CAMERA}
        return images, obs['prompt'][0]
    return droid_views(obs), env.plan.env_specs[0].instruction


def droid_views(obs) -> dict:
    "Env 0's DROID policy views of ``obs``: external_0, external_1 when the env built it, wrist."
    views = {'external_0': obs.base_im[0]}
    if getattr(obs, 'base_im_second', None) is not None:
        views['external_1'] = obs.base_im_second[0]
    views['wrist'] = obs.wrist_im[0]
    return views


def save_first_frames(out, obs, shared):
    """``frames``: the first policy frame of every view (the warm-up's observation, what the policy is handed at step
    0) as ``images/first_<camera>.jpg``; the last frame is the hold's (``images/<camera>.jpg``)."""
    from tooling.gallery.render import save_jpeg

    views = ({name: pixels[0] for name, pixels in obs['images'].items() if name != REVIEW_CAMERA} if shared
             else droid_views(obs))
    records = []
    for name, pixels in views.items():
        pixels = np.asarray(pixels)
        path = f'images/first_{name}.jpg'
        save_jpeg(out/path, pixels, JPEG_QUALITY)
        records.append(dict(camera=name, path=path, mean=float(pixels.mean()), std=float(pixels.std())))
    return records


def execute(payload, args, record):
    shared = is_shared(payload)
    engine_class = ENGINES[payload.get('preset', 'newton')]
    diagnostic = payload.get('diagnostic') or {}
    if 'spawn_drop_m' in diagnostic:
        # Both engines read the reset drop through this one function at reset time (scene_builder.py:1169,
        # bimanual/env.py:356); the diagnostic replaces it for this process only.
        import realm.config.shared as shared_config
        shared_config.spawn_drop_m = lambda family, value=float(diagnostic['spawn_drop_m']): value
        record['diagnostic'] = diagnostic
        record.setdefault('limitations', []).append(f'diagnostic cell: reset drop {diagnostic["spawn_drop_m"]} m')
    env = build_env(payload, args, engine_class)
    engine = engine_class(env, shared)
    try:
        preset = env.backend if shared else env.preset
        assert (preset.physics, preset.renderer) == (engine.physics, engine.renderer)
        record['runtime'] = dict(job=os.environ.get('SLURM_JOB_ID'), node=socket.gethostname(),
                                 cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), preset=engine.preset,
                                 physics=engine.physics, renderer=engine.renderer, **engine.runtime())
        record['not_measured'] = list(engine.not_measured)
        obs, action, sensors = reset_reads(env, shared)
        record['reset_cameras'] = camera_metadata(sensors)
        if payload.get('frames'):
            record['first_images'] = save_first_frames(args.input.parent, obs, shared)
        record['scene'] = scene_evidence(payload, env, engine)
        crops = env.robot.camera_crops if shared else {}
        record['visibility'], depths = visibility_evidence(
            record['scene'], sensors, record['reset_cameras'],
            [name for name in sensors if not shared or name != REVIEW_CAMERA], crops, robot_bounds(engine))
        save_depth(args.input.parent, depths, crops)
        engine.capacity()
        images, prompt = hold_reads(env, shared, obs, action, args.steps, engine.capacity)
        spec = droid_spec(payload)
        assert prompt == spec['instruction'], 'runtime instruction differs from saved plan'
        record['prompt'] = prompt
        record['images'] = save_images(args.input.parent, images)
        check_effects(record, payload, env, sensors, images, engine)
        assert set(record['visibility']['cameras']) == set(images), 'visibility must cover the policy cameras'
        record['checks']['instruction'] = True
        record['task_binding'] = task_binding(payload, env)
        record['checks']['task_binding'] = True
        record['plan_effect'] = twin_checks.plan_effect(payload['kind'], unperturbed_spec(payload), spec)
        record['checks']['plan_effect'] = record['plan_effect']['applied']
        problems = {row['name']: twin_checks.object_verdict(row)[1] for row in record['scene']}
        problems = {name: found for name, found in problems.items() if found}
        record['checks']['scene_objects'] = not problems
        moved = [row['name'] for row in record['scene'] if twin_checks.displaced(row)]
        record['checks']['task_visible'] = record['visibility']['main_visible']
        record['physics'] = engine.result()
        record['support'] = support_evidence(payload, env, engine)
        record['hold'] = hold_evidence(record['scene'], engine)
        record['spawn_overlaps'] = (None if 'spawn_contacts' in engine.not_measured
                                    else spawn_overlaps(payload, env, record['physics']))
        record['fixed_body_motion'] = twin_checks.fixed_body_motion(record['physics']['bodies'],
                                                                    movable_prefixes(payload, env))
        record['steps'] = args.steps
        record['runtime'].update(engine.runtime())
        record['tipped'] = [row['name'] for row in record['scene'] if twin_checks.tipped(row)]
        findings = cell_findings(record, payload['kind'], problems, moved)
        record['findings'] = [dict(status=status, reason=reason) for status, reason in findings]
        record['status'] = 'pass'
        for status in SEVERITY:
            reasons = [reason for found, reason in findings if found == status]
            if reasons:
                record.update(status=status, reason='; '.join(reasons))
                break
    finally:
        record.setdefault('physics', engine.result())
        engine.close()
        env.close()


def record_failure(record, exc):
    "An exhausted engine buffer leaves the cell inconclusive; any other exception is an error."
    if isinstance(exc, CapacityError):
        record.update(status='inconclusive', reason=str(exc))
    else:
        traceback.print_exc()
        record.update(status='error', reason=f'{type(exc).__name__}: {exc}')


def finish_worker(record, out, started):
    """Publish before launcher teardown, then terminate this isolated one-cell process.

    OVRTX bindings.py:1924-1940 can spin in its interpreter-exit shutdown after simulation
    and image capture have completed. The shared launcher already uses os._exit for workers.
    Completed failure/inconclusive verdicts keep their nonzero exit and are never greened.
    """
    record.update(complete=True, wall_s=round(time.monotonic()-started, 2))
    write(out, record)
    print('NEWTON_MATRIX_CELL '+json.dumps({key: value for key, value in record.items() if key not in BULKY_FIELDS}),
          flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if record['status'] == 'pass' else 1)


def execute_and_finish(payload, args, record, out, started):
    try:
        execute(payload, args, record)
    except Exception as exc:
        record_failure(record, exc)
    finish_worker(record, out, started)


def main():
    # Capture native-render/initialization stalls without modifying physics or its CUDA graph.
    faulthandler.enable()
    faulthandler.dump_traceback_later(STALL_DUMP_S, repeat=True)
    preview = argparse.ArgumentParser(add_help=False)
    preview.add_argument('--input', type=Path, required=True)
    known, _ = preview.parse_known_args()
    payload = json.loads(known.input.read_text())
    shared = is_shared(payload)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=HOLD_STEPS)
    add_launcher_args(parser, shared)
    args = parser.parse_args()
    args.seed = payload['seed']
    record = {key: payload[key] for key in ('key', 'robot', 'task', 'kind', 'seed', 'source', 'plan_sha256')}
    record.update(status='running', complete=False)
    out = args.input.parent/'result.json'
    write(out, record)
    started = time.monotonic()
    try:
        actual_source = source_identity()
        record['execution_source'] = actual_source
        for key in ('version', 'source_sha256', 'verification_sha256'):
            assert actual_source[key] == payload['source'][key], f'source mismatch: {key}'
        if actual_source['commit'] is not None:
            assert actual_source['commit'] == payload['source']['commit'] and not actual_source['dirty']
        assert digest(payload['plan']) == payload['plan_sha256'], 'saved plan changed'
        preset = ENGINES[payload.get('preset', 'newton')].preset
        record.update(preset=preset, plan_origin=payload.get('plan_origin'))
        if shared:
            from realm.sim.launcher import start

            args.sim_preset = preset
            start(args, cameras=True)
            execute_and_finish(payload, args, record, out, started)
        else:
            from realm.sim.launcher import launch
            from realm.sim.presets import resolve_preset

            with launch(resolve_preset(preset), args, cameras=True):
                execute_and_finish(payload, args, record, out, started)
    except Exception as exc:
        record_failure(record, exc)
    finish_worker(record, out, started)


if __name__ == '__main__':
    main()
