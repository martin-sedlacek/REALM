"""CameraSpec -> Isaac Lab ``CameraCfg``; read ``camera.data`` only after a forced update (sensor_base.py:197-212)."""
from __future__ import annotations

from isaaclab.sensors import CameraCfg
from isaaclab.sim import FisheyeCameraCfg, PinholeCameraCfg
from isaaclab.sim.utils.semantics import add_labels

from realm.environments.spec import CameraSpec
from realm.sim.camera_rules import camera_prim_path, data_types


def label_prims(stage, labels, required_prefix=None):
    """Write ``{prim_path: label}`` as each prim's ``class`` label; absent paths skipped. VERIFY-IN-CONTAINER: clone inheritance."""
    for path, label in labels.items():
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            if required_prefix is not None and path.startswith(required_prefix + "/"):
                raise ValueError(f"segmentation label target {path} does not exist")
            continue
        add_labels(prim, labels=[label], instance_name="class")


def camera_cfg(camera: CameraSpec, renderer_cfg, depth=False, segmentation=False, mount_path=None):
    if camera.is_wrist:
        pos = tuple(float(v) for v in (camera.offset_pos or (0.0, 0.0, 0.0)))
        rot = tuple(float(v) for v in (camera.offset_rot or (0.0, 0.0, 0.0, 1.0)))
    else:
        pos = tuple(float(v) for v in camera.position)
        rot = tuple(float(v) for v in camera.orientation)
    return CameraCfg(
        prim_path=camera_prim_path(camera, mount_path),
        update_period=0.0,
        height=int(camera.height),
        width=int(camera.width),
        data_types=data_types(depth, segmentation),
        spawn=PinholeCameraCfg(  # Isaac Lab 3.0.0 sim/spawners/sensors/sensors_cfg.py:96
            focal_length=float(camera.focal_length),
            horizontal_aperture=float(camera.horizontal_aperture),
            clipping_range=tuple(float(v) for v in camera.clipping_range),
        ),
        offset=CameraCfg.OffsetCfg(pos=pos, rot=rot, convention="opengl"),   # sensors/camera/camera.py:199
        renderer_cfg=renderer_cfg,
        colorize_semantic_segmentation=False,   # int32 ids (ovrtx_renderer_cfg.py:98-119, newton_warp_renderer_cfg.py:91)
        # the wrist camera rides on a moving link: refresh its pose before every capture
        update_latest_camera_pose=bool(camera.is_wrist),
    )


def fisheye_spawn(width, height, cx, cy, ftheta, max_fov_deg, clipping_range):
    """Spawn cfg of an f-theta fisheye at ``width`` x ``height`` (``ftheta``: angle [rad] polynomial of pixel radius)."""
    # Isaac Lab 3.0.0: sim/spawners/sensors/sensors_cfg.py:297 (FisheyeCameraCfg).
    a, b, c, d, e, f = ftheta
    return FisheyeCameraCfg(
        projection_type="fisheyePolynomial", clipping_range=clipping_range,
        fisheye_nominal_width=width, fisheye_nominal_height=height,
        fisheye_optical_centre_x=cx, fisheye_optical_centre_y=cy, fisheye_max_fov=max_fov_deg,
        fisheye_polynomial_a=a, fisheye_polynomial_b=b, fisheye_polynomial_c=c,
        fisheye_polynomial_d=d, fisheye_polynomial_e=e, fisheye_polynomial_f=f)


