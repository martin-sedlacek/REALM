"""Calibrated camera spawning shared by manipulation robots."""

from __future__ import annotations

import numpy as np

from realm.sim.camera_rules import fisheye_post

FAR_CLIP = 100.0  # m, every robot camera


class CalibratedCameras:
    image_sizes = {}  # camera key -> (W, H) when it differs from the requested size
    camera_outside = {}  # fisheye key -> (H, W) bool: outside the lens's image circle (set by camera_cfgs)
    camera_photometry = {}  # fisheye key -> realm.sim.cameras.FisheyePhotometry (set by camera_cfgs)
    full_res = False  # native sensor resolution instead of the observation sizes (--full-res; set by the driver)

    def camera_models(self, width=640, height=480, head_stereo=False):
        """{key: dict(link, pos, rot (wxyz, ROS axes), fx, fy, cx, cy, near, sensor_size (W, H),
        crop (top, left, height, width), centred, fisheye)}: each view's optics at the delivered size."""
        from realm.sim.camera_rules import observation_size

        crop = self.knobs.cam_crop
        models = {}
        native_width, native_height = width, height
        for key, (link, pos, rot, fx, fy, cx, cy, near, *fisheye) in self.camera_specs(width, height,
                                                                                         head_stereo).items():
            width, height = self.image_sizes.get(key, (native_width, native_height))
            # Fixed observation preset: preserve field of view and calibrated principal point. An f-theta
            # polynomial is in the pixels of its own frame: a gripper's fisheye stays at its native size.
            new_w, new_h = observation_size(width, height, self.full_res)
            if not fisheye and (new_w, new_h) != (width, height):
                sx, sy = new_w / width, new_h / height
                fx, fy, cx, cy = fx * sx, fy * sy, cx * sx, cy * sy
                width, height = new_w, new_h
            if crop and not fisheye:
                half_w = int(np.ceil(max(cx, width - cx)))
                half_h = int(np.ceil(max(cy, height - cy)))
                W, H = 2 * half_w, 2 * half_h
                window = (int(round(half_h - cy)), int(round(half_w - cx)), height, width)
            else:
                W, H = width, height
                window = (0, 0, height, width)
            models[key] = dict(link=link, pos=tuple(pos), rot=tuple(rot), fx=fx, fy=fy, cx=cx, cy=cy,
                               near=near, sensor_size=(W, H), crop=window, centred=bool(crop) and not fisheye,
                               fisheye=fisheye[0] if fisheye else None)
        return models

    def camera_cfgs(self, robot_prim="{ENV_REGEX_NS}/Robot", width=640, height=480, renderer_cfg=None,
                    head_stereo=False, data_types=("rgb",)):
        "Spawn each named view at its calibrated link pose and resolution."
        # Isaac Lab 3.0.0: sensors/camera/camera_cfg.py:35; spawners/sensors/sensors_cfg.py:65.
        # VERIFY-IN-CONTAINER: moving mounts and calibrated principal points.
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import CameraCfg
        from isaaclab.sim.spawners.sensors.sensors_cfg import OpenCvPinholeDistortionCfg

        cams, self.camera_crops = {}, {}
        self.camera_outside = {}
        self.camera_photometry = {}
        for key, model in self.camera_models(width, height, head_stereo).items():
            fx, fy, cx, cy = (model[name] for name in ("fx", "fy", "cx", "cy"))
            W, H = model["sensor_size"]
            self.camera_crops[key] = model["crop"]
            lens = model["fisheye"]
            if lens:  # a gripper's own lens, wider than a hemisphere
                from realm.sim.cameras import fisheye_spawn

                self.camera_outside[key], photometry = fisheye_post(
                    W, H, cx, cy, lens["ftheta"], lens.get("circle_fov", lens["max_fov"]), lens.get("photometry"))
                if photometry is not None:
                    self.camera_photometry[key] = photometry
                spawn = fisheye_spawn(W, H, cx, cy, lens["ftheta"], float(np.degrees(lens["max_fov"])),
                                      (model["near"], FAR_CLIP))
            else:
                spawn = sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
                    intrinsic_matrix=[fx, 0.0, W / 2, 0.0, fy, H / 2, 0.0, 0.0, 1.0], width=W, height=H,
                    clipping_range=(model["near"], FAR_CLIP))
            if not lens and not model["centred"]:
                spawn.distortion = OpenCvPinholeDistortionCfg(fx=fx, fy=fy, cx=cx, cy=cy, image_size=(W, H))
            w, x, y, z = model["rot"]
            cams[key] = CameraCfg(
                prim_path=f"{robot_prim}/{model['link']}/biman_{key}_cam", width=W, height=H,
                data_types=list(data_types), update_latest_camera_pose=True, update_period=0.0, spawn=spawn,
                **({"renderer_cfg": renderer_cfg} if renderer_cfg else {}),
                offset=CameraCfg.OffsetCfg(pos=model["pos"], rot=(x, y, z, w), convention="ros"))
        return cams

    def crop(self, key, img):
        r, c, h, w = self.camera_crops[key]
        return img[..., r : r + h, c : c + w, :]
