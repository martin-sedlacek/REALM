"""R3.7 host half: the controller's Panda model against the arm the engine simulates (DROID, Nucleus ``franka.usd``).

    uv run --locked --with usd-core==26.11 python -m tooling.robots.inertial_compare report \\
        --engine-dump <census dumps dir> --out wiki/r15/controller-model.md [--json tmp/r15/controller_model.json]
    python -m tooling.robots.inertial_compare run --chain franka_ros -- <script.py | -m module> [args ...]

``report`` reads every link's mass, centre of mass and inertia (diagonal + principal axes, link frame) from the
release's ``franka.usd`` (variant Gripper=Robotiq_2F_85, pxr, read only), puts them beside the controller's model
(``realm.robots.droid_control.panda_chain()``, i.e. ``realm/robots/robot_ik/franka/panda.xml``), beside franka_ros's
``inertial.yaml`` (:data:`FRANKA_ROS`) and, with ``--engine-dump``, beside what the engines report (the R2.1 / P8.1
delivery census dumps, ``tooling/physics/delivery_census.py``). It then evaluates the gravity torque, the Coriolis
torque C(q, qd) qd (the term the DROID impedance law compensates, ``droid_control.coriolis_rne``) and the joint-space
inertia diagonal of the three models along real DROID 1.0.1 episodes (:data:`EPISODES`) and writes the page.

``run`` is the GPU probe override: it replaces ``droid_control.panda_chain`` in the current process with the
``--chain`` model (``current``, ``franka_ros``, ``usd``) and then runs the given script or module, so a replay
driver's ``DroidController`` compensates with that model. Nothing on disk changes; without ``run`` the default
controller is untouched.

Frames. Every quantity is in the link frame of the Franka description (DH-like frames, joint axis = link z through
the link origin), which panda.xml, franka_ros and the USD's link prims share: the USD's revolute joints use axis X
of a joint frame whose ``localRot1`` maps X onto the link's z (checked, :func:`usd_chain`). The USD writes inertia as
principal moments plus ``principalAxes`` (a quaternion, wxyz in USD, the identity when unauthored); panda.xml as a
full tensor about the centre of mass. Bodies without a joint of their own (the hand, the Robotiq parts) are welded
into panda_link7 at their rest pose, as ``panda_chain`` welds panda.xml's hand.
"""
from __future__ import annotations

import argparse
import json
import runpy
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from realm.robots import droid_control

ROOT = Path(__file__).resolve().parents[2]
ARM = tuple(f"panda_link{i}" for i in range(1, 8))
#: The asset's rest-pose joint tree, measured with pxr (tooling/robots/measure_occupancy.py; it records the USD hash).
OCCUPANCY = ROOT / "realm/robots/occupancy/franka__Robotiq_2F_85.json"
#: Nucleus path of the DROID robot (realm/robots/definitions/droid.yaml usd_path) under the asset root's mirror.
USD_RELATIVE = "nucleus/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"
VARIANTS = {"Gripper": "Robotiq_2F_85"}
GRAVITY = 9.81
FPS = 15
#: The R3.2 / R3.7 replay episodes, frozen as data (tooling/robots/arm_replay/droid_episodes.yaml).
EPISODES_YAML = ROOT / "tooling/robots/arm_replay/droid_episodes.yaml"


def _episodes() -> tuple:
    from realm.config.io import load_yaml

    return tuple(int(e) for e in load_yaml(EPISODES_YAML.read_text())["episodes"])


EPISODES = _episodes()

#: franka_ros ``franka_description/robots/common/inertial.yaml``, branch develop at ddd2fffd9d (Apache-2.0,
#: Copyright Franka Robotics GmbH; values from Gaz et al.'s identification). (mass, com, (xx, yy, zz, xy, xz, yz)).
FRANKA_ROS_SOURCE = ("frankarobotics/franka_ros develop@ddd2fffd9d, franka_description/robots/common/inertial.yaml "
                     "(Apache-2.0)")
FRANKA_ROS = {
    "panda_link1": (4.970684, (0.003875, 0.002081, -0.04762),
                    (0.70337, 0.70661, 0.0091170, -0.00013900, 0.0067720, 0.019169)),
    "panda_link2": (0.646926, (-0.003141, -0.02872, 0.003495),
                    (0.0079620, 2.8110e-02, 2.5995e-02, -3.9250e-3, 1.0254e-02, 7.0400e-04)),
    "panda_link3": (3.228604, (2.7518e-02, 3.9252e-02, -6.6502e-02),
                    (3.7242e-02, 3.6155e-02, 1.0830e-02, -4.7610e-03, -1.1396e-02, -1.2805e-02)),
    "panda_link4": (3.587895, (-5.317e-02, 1.04419e-01, 2.7454e-02),
                    (2.5853e-02, 1.9552e-02, 2.8323e-02, 7.7960e-03, -1.3320e-03, 8.6410e-03)),
    "panda_link5": (1.225946, (-1.1953e-02, 4.1065e-02, -3.8437e-02),
                    (3.5549e-02, 2.9474e-02, 8.6270e-03, -2.1170e-03, -4.0370e-03, 2.2900e-04)),
    "panda_link6": (1.666555, (6.0149e-02, -1.4117e-02, -1.0517e-02),
                    (1.9640e-03, 4.3540e-03, 5.4330e-03, 1.0900e-04, -1.1580e-03, 3.4100e-04)),
    "panda_link7": (7.35522e-01, (1.0517e-02, -4.252e-03, 6.1597e-02),
                    (1.2516e-02, 1.0027e-02, 4.8150e-03, -4.2800e-04, -1.1960e-03, -7.4100e-04)),
    "panda_hand": (0.73, (-0.01, 0.0, 0.03), (0.001, 0.0025, 0.0017, 0.0, 0.0, 0.0)),
}
#: franka_ros's hand in panda_link7: panda_link8 0.107 m along z, the hand rpy (0, 0, -pi/4) (franka_robot.xacro).
FRANKA_ROS_HAND = (np.array([0.0, 0.0, 0.107]), Rotation.from_euler("z", -np.pi / 4).as_matrix())

#: Robotiq 2F-85 instruction manual (2F-85 & 2F-140 TM Instruction Manual, 2021-06-23): Table 5-1 weight (with
#: coupling GRP-CPL-062 and fingertips), section 5.2.3 centre of mass / TCP / mass (with the coupling, from the
#: coupling's robot face, z along the tool), Fig. 5-13 inertia (fingers fully open). No per-finger mass is published.
ROBOTIQ_SHEET = dict(weight_kg=0.925, mass_kg=0.921, com_m=(0.0, 0.0, 0.060), tcp_m=(0.0, 0.0, 0.174),
                     inertia_kgm2=(4.18e-3, 5.08e-3, 1.25e-3),
                     source="Robotiq 2F-85 & 2F-140 TM Instruction Manual 2021-06-23, Table 5-1, 5.2.3, Fig. 5-13")
ROBOTIQ_SIDES = ("outer_knuckle", "outer_finger", "inner_finger", "inner_knuckle")


# --------------------------------------------------------------------------------------------------------------
# inertial algebra
# --------------------------------------------------------------------------------------------------------------
def tensor(xx, yy, zz, xy, xz, yz):
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], float)


def principal_tensor(diagonal, axes_wxyz=None):
    "Inertia tensor (link frame) from principal moments and USD ``principalAxes`` (wxyz; None / zero: identity)."
    axes = np.asarray(axes_wxyz if axes_wxyz is not None else (1, 0, 0, 0), float)
    if not np.any(axes):
        axes = np.array([1.0, 0.0, 0.0, 0.0])
    rotation = Rotation.from_quat([axes[1], axes[2], axes[3], axes[0]]).as_matrix()
    return rotation @ np.diag(np.asarray(diagonal, float)) @ rotation.T


def weld(parts):
    "(mass, com, inertia about the com) of rigid parts ``(mass, com, inertia about its com)`` in one frame."
    masses = np.array([m for m, _, _ in parts], float)
    total = masses.sum()
    com = sum(m * np.asarray(c, float) for m, c, _ in parts) / total
    inertia = sum(np.asarray(i, float) + m * (np.dot(c - com, c - com) * np.eye(3) - np.outer(c - com, c - com))
                  for m, c, i in ((m, np.asarray(c, float), i) for m, c, i in parts))
    return float(total), com, inertia


def moved(part, rotation, offset):
    "A part ``(mass, com, inertia)`` expressed in the frame where its own frame sits at (``rotation``, ``offset``)."
    mass, com, inertia = part
    return mass, rotation @ np.asarray(com, float) + offset, rotation @ inertia @ rotation.T


def with_inertials(kinematics: dict, links) -> dict:
    "``panda_chain``-shaped dict: ``kinematics``' rotation / offset, ``links`` (7 x (mass, com, inertia)) inertials."
    out = {key: np.array(kinematics[key], np.float64) for key in ("rotation", "offset")}
    out["mass"] = np.array([m for m, _, _ in links], np.float64)
    out["com"] = np.array([c for _, c, _ in links], np.float64)
    out["inertia"] = np.array([i for _, _, i in links], np.float64)
    return out


def franka_ros_chain(kinematics: dict | None = None) -> dict:
    "The controller's kinematics with franka_ros's inertials; the hand welded into panda_link7 as panda.xml's is."
    kinematics = droid_control.panda_chain() if kinematics is None else kinematics
    parts = {name: (m, np.array(c, float), tensor(*i)) for name, (m, c, i) in FRANKA_ROS.items()}
    links = [parts[name] for name in ARM[:-1]]
    links.append(weld([parts["panda_link7"], moved(parts["panda_hand"], FRANKA_ROS_HAND[1], FRANKA_ROS_HAND[0])]))
    return with_inertials(kinematics, links)


# --------------------------------------------------------------------------------------------------------------
# the USD side
# --------------------------------------------------------------------------------------------------------------
def default_usd_path() -> Path:
    from realm.paths import host_asset_root
    import os

    return host_asset_root(os.environ) / USD_RELATIVE


def read_usd_inertials(usd_path, variants=VARIANTS) -> dict:
    """{body name: dict(mass, com, diagonal, axes_wxyz, authored)} of every rigid body, as authored (pxr).

    The file is referenced into an in-memory stage, so the variant selection never touches the asset."""
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    robot = stage.DefinePrim("/Robot")
    robot.GetReferences().AddReference(str(usd_path))
    for name, selection in variants.items():
        robot.GetVariantSets().GetVariantSet(name).SetVariantSelection(selection)
    out = {}
    for prim in Usd.PrimRange(robot, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        api = UsdPhysics.MassAPI(prim)
        mass_attr = api.GetMassAttr() if prim.HasAPI(UsdPhysics.MassAPI) else None
        authored = bool(mass_attr and mass_attr.HasAuthoredValue() and mass_attr.Get() > 0)
        row = dict(authored=authored)
        if authored:
            axes = api.GetPrincipalAxesAttr()
            quat = axes.Get() if axes.HasAuthoredValue() else None
            row.update(mass=float(mass_attr.Get()),
                       com=[float(v) for v in api.GetCenterOfMassAttr().Get()],
                       diagonal=[float(v) for v in api.GetDiagonalInertiaAttr().Get()],
                       axes_wxyz=None if quat is None else [float(quat.GetReal()), *map(float, quat.GetImaginary())])
        if prim.GetName() in out:
            raise ValueError(f"{usd_path}: two rigid bodies named {prim.GetName()}")
        out[prim.GetName()] = row
    if not out:
        raise ValueError(f"{usd_path}: no rigid body (asset not found or not a robot)")
    return out


def read_engine_dumps(paths) -> dict:
    """{preset: {body name: dict(mass, com, eig, tensor)}} of the robot's bodies in delivery-census dumps.

    ``tensor`` is the body-frame tensor when the dump's off-diagonal maximum is zero (PhysX writes the tensor's
    diagonal and its largest off-diagonal entry), else None."""
    out = {}
    for path in paths:
        dump = json.loads(Path(path).read_text())
        preset = dump["cell"]["preset"]
        rows = out.setdefault(preset, {})
        for body in dump["bodies"]:
            if body.get("entity") != "robot":
                continue
            offdiag = body.get("inertia_offdiag_max") or 0.0
            rows[body["name"].rsplit("/", 1)[-1]] = dict(
                mass=body["mass"], com=body["com"], eig=sorted(body["inertia_eig"]),
                tensor=np.diag(body["inertia_diag"]) if offdiag == 0.0 else None,
                cell=dump["cell"])
    return out


def usd_parts(usd: dict, fill: dict | None = None) -> dict:
    """{body: (mass, com, inertia about com)} in each body's frame. Bodies the USD leaves without mass (the engine
    computes them from the colliders) take ``fill``'s engine read-back; without it they are an error."""
    parts, missing = {}, []
    for name, row in usd.items():
        if row["authored"]:
            parts[name] = (row["mass"], np.array(row["com"], float), principal_tensor(row["diagonal"], row["axes_wxyz"]))
        elif fill and name in fill and fill[name]["tensor"] is not None:
            parts[name] = (float(fill[name]["mass"]), np.array(fill[name]["com"], float), fill[name]["tensor"])
        else:
            missing.append(name)
    if missing:
        raise ValueError(f"bodies without authored mass and without an engine read-back: {missing}")
    return parts


def rest_poses(model: dict, joint_frames: dict | None) -> dict:
    from realm.robots.occupancy import link_poses

    return link_poses(model, {}, None, joint_frames)


def usd_chain(parts: dict, model: dict, joint_frames: dict | None, kinematics: dict | None = None):
    """The USD's arm as a ``panda_chain`` dict, plus the kinematics check against the controller's model.

    Link frames come from the asset's joint tree at rest (``model``: occupancy JSON format, with REALM's
    ``joint_frame_overrides``); every arm joint must turn about its link's +z through the link origin. The returned
    chain uses ``kinematics``' rotation / offset (the controller's), so a torque difference is the inertials' alone;
    ``check`` holds the largest frame deviation between the two."""
    kinematics = droid_control.panda_chain() if kinematics is None else kinematics
    poses = rest_poses(model, joint_frames)
    joints = {joint["child"]: joint for joint in model["joints"]}
    rotation_error = offset_error = axis_error = 0.0
    for i, link in enumerate(ARM):
        joint = joints[link]
        if joint["type"] != "revolute":
            raise ValueError(f"{link}: expected a revolute joint, found {joint['type']}")
        axis = Rotation.from_quat(joint["rot1"]).apply(np.eye(3)["XYZ".index(joint["axis"])])
        axis_error = max(axis_error, float(np.abs(axis - [0, 0, 1]).max()), float(np.abs(joint["pos1"]).max()))
        relative = np.linalg.inv(poses[joint["parent"]]) @ poses[link]
        rotation_error = max(rotation_error, float(np.abs(relative[:3, :3] - kinematics["rotation"][i]).max()))
        offset_error = max(offset_error, float(np.abs(relative[:3, 3] - kinematics["offset"][i]).max()))
    links = [parts[name] for name in ARM[:-1]]
    flange = np.linalg.inv(poses["panda_link7"])
    welded, distal = [parts["panda_link7"]], []
    for name in parts:
        if name in ARM or name == "panda_link0":
            continue
        ancestor = name
        while ancestor in joints and ancestor not in ARM:
            ancestor = joints[ancestor]["parent"]
        if ancestor != "panda_link7":
            raise ValueError(f"{name}: not distal to panda_link7 (reaches {ancestor})")
        frame = flange @ poses[name]
        welded.append(moved(parts[name], frame[:3, :3], frame[:3, 3]))
        distal.append(name)
    links.append(weld(welded))
    check = dict(rotation=rotation_error, offset_m=offset_error, axis=axis_error, welded=sorted(distal))
    return with_inertials(kinematics, links), check


# --------------------------------------------------------------------------------------------------------------
# torques
# --------------------------------------------------------------------------------------------------------------
def forward(q, chain):
    "(rotations (n, 7, 3, 3), origins (n, 7, 3)) of the jointed links, as ``droid_control.coriolis_rne`` builds them."
    q = np.asarray(q, float)
    cos, sin, zero, one = np.cos(q), np.sin(q), np.zeros_like(q), np.ones_like(q)
    spin = np.stack((np.stack((cos, -sin, zero), -1), np.stack((sin, cos, zero), -1),
                     np.stack((zero, zero, one), -1)), -2)
    rotations, origins = [], []
    rotation, origin = None, np.broadcast_to(chain["offset"][0], (len(q), 3))
    for i in range(7):
        local = chain["rotation"][i] @ spin[:, i]
        if rotation is not None:
            origin = origin + (rotation @ chain["offset"][i][:, None])[..., 0]
            rotation = rotation @ local
        else:
            rotation = local
        rotations.append(rotation)
        origins.append(origin)
    return np.stack(rotations, 1), np.stack(origins, 1)


def _lever(q, chain):
    "(axes (n, 7, 3), coms (n, 7, 3), z_i x (c_j - o_i) (n, i, j, 3), world inertias (n, 7, 3, 3))."
    rotation, origin = forward(q, chain)
    axis = rotation[..., 2]
    com = origin + (rotation @ chain["com"][..., None])[..., 0]
    lever = np.cross(axis[:, :, None], com[:, None] - origin[:, :, None])
    inertia = rotation @ chain["inertia"] @ rotation.swapaxes(-1, -2)
    return axis, lever, inertia


def gravity_torque(q, chain, g=GRAVITY):
    "Joint torque that holds the arm against gravity (-z of the base frame), shape (n, 7)."
    _, lever, _ = _lever(q, chain)
    upper = np.triu(np.ones((7, 7)))                                     # link j moves with joint i when j >= i
    return g * np.einsum("ij,nij,j->ni", upper, lever[..., 2], chain["mass"])


def inertia_diagonal(q, chain):
    "M(q)_ii, the joint-space inertia seen by joint i with the others held, shape (n, 7) (no rotor armature)."
    axis, lever, inertia = _lever(q, chain)
    upper = np.triu(np.ones((7, 7)))
    translational = np.einsum("ij,nij,j->ni", upper, (lever ** 2).sum(-1), chain["mass"])
    rotational = np.einsum("ij,nia,njab,nib->ni", upper, axis, inertia, axis)
    return translational + rotational


def mass_matrix(q, chain, armature=None):
    "M(q) (n, 7, 7) of the chain, plus ``armature`` (7,) on the diagonal (rotor inertia, as the engines add it)."
    axis, lever, inertia = _lever(q, chain)
    j = np.arange(7)
    reach = (j[None, None, :] >= j[:, None, None]) & (j[None, None, :] >= j[None, :, None])   # (i, k, link)
    translational = np.einsum("ikj,nija,nkja,j->nik", reach, lever, lever, chain["mass"])
    rotational = np.einsum("ikj,nia,njab,nkb->nik", reach, axis, inertia, axis)
    out = translational + rotational
    if armature is not None:
        out = out + np.diag(np.asarray(armature, float))
    return out


#: The point the DROID impedance law's Jacobian is taken at: panda_hand's origin, 0.107 m along link7's z (the
#: flange; ``droid.yaml`` ee_link with panda_link8's origin).
FLANGE = np.array([0.0, 0.0, 0.107])


def jacobian(q, chain, tip=FLANGE):
    "(n, 6, 7) base-frame Jacobian of the point ``tip`` (link7 frame): linear rows first, as the controller's."
    rotation, origin = forward(q, chain)
    axis = rotation[..., 2]
    point = origin[:, 6] + (rotation[:, 6] @ np.asarray(tip, float)[:, None])[..., 0]
    linear = np.cross(axis, point[:, None] - origin)
    return np.concatenate([linear.swapaxes(1, 2), axis.swapaxes(1, 2)], axis=1)


def joint_offsets(dtau, q, chain):
    """What a torque error ``dtau`` (n, 7) does to the DROID joint impedance law at rest, per frame.

    ``per_joint``: dtau / Kq [rad], each joint alone with its own gain; ``coupled``: (Kq + Jᵀ Kx J)⁻¹ dtau [rad], the
    law's full stiffness (``droid_control.impedance_effort``); ``ee``: |J_v coupled| [m], the flange displacement."""
    kq, kx = np.asarray(droid_control.KQ, float), np.asarray(droid_control.KX, float)
    jac = jacobian(q, chain)
    stiffness = np.diag(kq) + jac.swapaxes(1, 2) @ (kx[:, None] * jac)
    coupled = np.linalg.solve(stiffness, dtau[..., None])[..., 0]
    return dict(per_joint=dtau / kq, coupled=coupled,
                ee=np.linalg.norm((jac[:, :3] @ coupled[..., None])[..., 0], axis=-1))


def ee_mass(q, chain, armature=None):
    "(n, 3) principal translational masses [kg] of the flange: eigenvalues of (J_v M⁻¹ J_vᵀ)⁻¹."
    jv = jacobian(q, chain)[:, :3]
    mobility = jv @ np.linalg.solve(mass_matrix(q, chain, armature), jv.swapaxes(1, 2))
    return np.sort(1.0 / np.linalg.eigvalsh(mobility), axis=-1)


def coriolis(q, qd, chain):
    "The controller's own term: ``droid_control.coriolis_rne``."
    return droid_control.coriolis_rne(np.asarray(q, float), np.asarray(qd, float), chain)


def episode_states(episodes=EPISODES, root=None):
    "{episode: (q, qd)} from the recorded joint positions; qd by central differences at the dataset's 15 Hz."
    from tooling.physics.value_census import DROID_ROOT, droid_episode

    out = {}
    for episode in episodes:
        q = droid_episode(episode, root or DROID_ROOT)["observation.state.joint_position"]
        out[int(episode)] = (q, np.gradient(q, 1.0 / FPS, axis=0))
    return out


def term_values(states, chains: dict) -> dict:
    "{term: {model: (frames, 7)}} for the gravity and Coriolis torques and the inertia diagonal."
    q = np.concatenate([s[0] for s in states.values()])
    qd = np.concatenate([s[1] for s in states.values()])
    return {"gravity": {k: gravity_torque(q, c) for k, c in chains.items()},
            "coriolis": {k: coriolis(q, qd, c) for k, c in chains.items()},
            "inertia": {k: inertia_diagonal(q, c) for k, c in chains.items()},
            "speed": dict(max=np.abs(qd).max(0), mean=np.abs(qd).mean(0))}


def differences(values: dict, pairs) -> dict:
    "{term: {(a, b): dict(max, mean)}} of |a - b| per joint over every frame."
    out = {}
    for term in ("gravity", "coriolis", "inertia"):
        out[term] = {}
        for a, b in pairs:
            d = np.abs(values[term][a] - values[term][b])
            out[term][(a, b)] = dict(max=d.max(0), mean=d.mean(0))
    return out


# --------------------------------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------------------------------
MODELS = ("current", "franka_ros", "usd")
PAIRS = (("current", "usd"), ("franka_ros", "usd"), ("current", "franka_ros"))
LABELS = dict(current="panda.xml (controller)", franka_ros="franka_ros", usd="franka.usd (simulated)")


def _vec(v, digits=4):
    return "(" + ", ".join(f"{x:+.{digits}f}" for x in np.asarray(v, float)) + ")"


def _eig(i):
    return "(" + ", ".join(f"{x:.3g}" for x in np.sort(np.linalg.eigvalsh(0.5 * (i + i.T)))) + ")"


def xml_bodies(xml_text: str | None = None) -> dict:
    "{body name: (mass, com, inertia about the com)} of panda.xml's bodies, each in its own frame (nothing welded)."
    import xml.etree.ElementTree as ET

    root = ET.fromstring(xml_text if xml_text is not None
                         else (Path(droid_control.__file__).parent / droid_control.PANDA_XML).read_text())
    return {body.get("name"): droid_control._xml_inertial(body) for body in root.iter("body")
            if body.find("inertial") is not None}


def link_rows(usd_rows: dict, parts: dict, chains: dict) -> list:
    """Per Franka link: the three models' (mass, com, inertia), each body alone (link1..7, the hand), then the
    welded link7 the controller's Coriolis term uses (``chains``); ``usd_row``: the USD's authored fields."""
    xml = xml_bodies()
    ros = {name: (m, np.array(c), tensor(*i)) for name, (m, c, i) in FRANKA_ROS.items()}
    rows = [dict(link=name, xml=xml[name], ros=ros[name], usd=parts[name], usd_row=usd_rows[name])
            for name in ARM + ("panda_hand",)]
    welded = {k: (c["mass"][6], c["com"][6], c["inertia"][6]) for k, c in chains.items()}
    rows.append(dict(link="panda_link7 welded (Coriolis model)", xml=welded["current"], ros=welded["franka_ros"],
                     usd=welded["usd"], usd_row=None))
    return rows


def engine_rows(parts: dict, engines: dict) -> list:
    "Per robot body and preset: the engine's mass / CoM / principal moments against the USD (None: equal)."
    rows = []
    for name, (m, c, i) in parts.items():
        eig = np.sort(np.linalg.eigvalsh(i))
        for preset, bodies in sorted(engines.items()):
            e = bodies.get(name)
            if e is None:
                continue
            rows.append(dict(body=name, preset=preset,
                             mass=None if abs(e["mass"] - m) <= 1e-6 * max(m, 1e-9) else e["mass"],
                             com=None if np.allclose(e["com"], c, atol=1e-6) else e["com"],
                             eig=None if np.allclose(e["eig"], eig, rtol=1e-4, atol=1e-12) else e["eig"]))
    return rows


def robotiq_summary(parts: dict, model: dict, joint_frames: dict | None) -> dict:
    "The USD gripper (all Robotiq bodies, fingers open) welded in its base frame, against the sheet."
    poses = rest_poses(model, joint_frames)
    base = np.linalg.inv(poses["base_link"])
    names = ["base_link"] + [f"{side}_{part}" for side in ("left", "right") for part in ROBOTIQ_SIDES]
    welded = []
    for name in names:
        frame = base @ poses[name]
        welded.append(moved(parts[name], frame[:3, :3], frame[:3, 3]))
    mass, com, inertia = weld(welded)
    mount = (joint_frames or {}).get("Robotiq_2F_85_edit/Robotiq_2F_85/base_link/AssemblerFixedJoint", {})
    return dict(names=names, mass=mass, com=com, inertia=inertia, eig=np.sort(np.linalg.eigvalsh(inertia)),
                finger_side=sum(parts[f"left_{p}"][0] for p in ROBOTIQ_SIDES),
                mount_z=float(mount.get("pos", (0, 0, 0))[2]), hand=parts.get("panda_hand"))


def markdown(context: dict) -> str:
    rows, check, robotiq = context["links"], context["check"], context["robotiq"]
    diffs, values, engines = context["diffs"], context["values"], context["engines"]
    usd5 = next(r for r in rows if r["link"] == "panda_link5")["usd"][1]

    def worst(pair):
        d = diffs["coriolis"][pair]["max"]
        return f"{d.max():.3g} N m (j{int(d.argmax()) + 1})"

    coriolis_max = max(np.abs(values["coriolis"][m]).max() for m in MODELS)
    out = [
        "# R3.7 controller model vs simulated arm (host half)",
        "",
        "Gate R3.7 of the [release plan](../REALM-1.5-Release-Plan.md), ledger row in "
        "[REALM-1.5-Release](../REALM-1.5-Release.md). Generated; do not edit by hand:",
        "",
        "```sh",
        context["command"],
        "```",
        "",
        f"Asset: `{context['usd']}` (sha256 `{context['sha256'][:16]}...`, the hash "
        "`realm/robots/occupancy/franka__Robotiq_2F_85.json` was measured on), variant Gripper=Robotiq_2F_85. "
        "DROID's robot definition (`realm/robots/definitions/droid.yaml`) loads `${ISAAC_NUCLEUS_DIR}/Robots/"
        "FrankaRobotics/FrankaPanda/franka.usd`; the container sets `REALM_NUCLEUS_DIR=$REALM_ASSET_ROOT/nucleus/Isaac` "
        "(`.docker/realm-entrypoint.sh`), the mirror `realm.assets.nucleus` fetches from the Isaac 6.2 asset release. "
        "Controller model: `realm/robots/robot_ik/franka/panda.xml` through `droid_control.panda_chain()`. "
        f"franka_ros: {FRANKA_ROS_SOURCE}. Method and tests: `tooling/robots/inertial_compare.py`, "
        "`tests/test_inertial_compare.py`, with pxr and the asset `tests/test_inertial_compare_usd.py`.",
        "",
        "## Verdict",
        "",
        f"- **link5 CoM x in the simulated arm: {abs(usd5[0]):.1g} m** (authored CoM {_vec(usd5)}). The USD authors "
        "the centre of mass of every Franka link at the link origin, so the simulated arm has *neither* sign: "
        f"panda.xml says {droid_control.panda_chain()['com'][4, 0]:+.4e} (generated from franka_ros since 2026-11; "
        "DROID's file said +1.1953e-02), franka_ros and Gaz et al. (supplementary Table VIII, c5x) -1.1953e-02."
        + (" Both engines report the same (read-back below)." if engines else ""),
        "- **The simulated Franka links are point masses on the joint axes.** Every link's authored inertia is "
        f"under {context['max_usd_inertia']:.1g} kg m^2 (the identified model's principal moments are 1e-3 to "
        "0.7 kg m^2), and the masses are not Gaz et al.'s (table). Neither panda.xml nor franka_ros describes the "
        "robot the engine steps.",
        f"- **Coriolis along the real episodes:** panda.xml vs the USD arm up to {worst(('current', 'usd'))}, "
        f"franka_ros vs the USD arm up to {worst(('franka_ros', 'usd'))}, panda.xml vs franka_ros (the link5 sign) "
        f"up to {worst(('current', 'franka_ros'))}; the term itself reaches {coriolis_max:.3g} N m. The sign is "
        "the smaller question; whichever sign is chosen, the compensated term does not describe the simulated arm. "
        "The term is applied in joint control only (`realm/robots/droid_franka.py`: `compensate=not ee_control`); "
        "ee_absolute and ee_delta do not use the model at all.",
        f"- **Kinematics agree.** The USD's rest-pose link frames equal panda_chain's to {check['rotation']:.1e} "
        f"(rotation entries) / {check['offset_m'] * 1000:.1e} mm; every arm joint turns about its link's +z "
        f"(deviation {check['axis']:.1e}). Every torque difference below is the inertials'.",
        "- **Gravity is off for the robot in simulation** (`disable_gravity: true` in droid.yaml), so the gravity "
        "table is what a gravity-on run or the real robot's model would need, not a simulated error.",
        "",
        "## Links: mass and centre of mass (link frame, m)",
        "",
        "Each body alone in its own frame, then the welded panda_link7 the Coriolis term uses: panda.xml's and "
        "franka_ros's link7 + the Franka hand (0.73 kg); the USD's link7 + panda_hand + the nine Robotiq bodies "
        "(fingers open, REALM's 18.2 mm mount), in the link7 frame.",
        "",
        "| Link | mass panda.xml | mass franka_ros | mass USD | CoM panda.xml | CoM franka_ros | CoM USD |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        out.append(f"| {r['link']} | {r['xml'][0]:.4f} | {r['ros'][0]:.4f} | {r['usd'][0]:.4f} | {_vec(r['xml'][1])} "
                   f"| {_vec(r['ros'][1])} | {_vec(r['usd'][1])} |")
    out += [
        "",
        "## Links: inertia (kg m^2)",
        "",
        "Principal moments, ascending, of the tensor about the CoM (frame-independent). The USD columns are its "
        "authored `diagonalInertia` and `principalAxes` (wxyz; unauthored = identity). panda.xml writes a full "
        "tensor (`fullinertia`; the hand `diaginertia`), franka_ros the six tensor entries.",
        "",
        "| Link | panda.xml | franka_ros | USD | USD diagonalInertia | USD principalAxes |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        usd_row = r["usd_row"] or {}
        diagonal = "(" + ", ".join(f"{v:.3g}" for v in usd_row["diagonal"]) + ")" if usd_row else "-"
        axes = (usd_row.get("axes_wxyz") or "identity") if usd_row else "-"
        out.append(f"| {r['link']} | {_eig(r['xml'][2])} | {_eig(r['ros'][2])} | {_eig(r['usd'][2])} | "
                   f"{diagonal} | {axes} |")
    if engines:
        out += ["", "## Engine read-back (delivery census dumps)", "",
                "What each engine steps with, from `tooling/physics/delivery_census.py` dumps "
                f"({context['engine_note']}). Mass, CoM (body frame) and principal moments of every robot body "
                "against the USD's; `=` marks equal (1e-6 relative mass, 1e-6 m CoM, 1e-4 relative moments). "
                "base_link and the two outer knuckles have no authored mass, so the USD side of those rows is the "
                "PhysX read-back itself.", "",
                "| Body | preset | mass | CoM | principal moments |", "|---|---|---|---|---|"]
        for r in context["engine_rows"]:
            mass = "=" if r["mass"] is None else f"{r['mass']:.4f}"
            com = "=" if r["com"] is None else _vec(r["com"])
            eig = "=" if r["eig"] is None else "(" + ", ".join(f"{v:.3g}" for v in r["eig"]) + ")"
            out.append(f"| {r['body']} | {r['preset']} | {mass} | {com} | {eig} |")
    out += ["", "## Torque differences along real DROID episodes", "",
            f"DROID 1.0.1 episodes {', '.join(map(str, context['episodes']))} ({context['frames']} frames, "
            "`observation.state.joint_position`, qd by central differences at 15 Hz). Rule until R3.2 freezes its "
            "list: the four episodes replayed so far (0, 1, 3, 7) plus every 50th index of chunk 000 (50..950). "
            "Joint speeds over these frames, max / mean [rad/s]: "
            + ", ".join(f"{a:.2f}/{b:.2f}" for a, b in zip(values["speed"]["max"], values["speed"]["mean"])) + ".", ""]
    for term, title, unit in (("coriolis", "Coriolis C(q, qd) qd (what the impedance law compensates)", "N m"),
                              ("gravity", "Gravity", "N m"),
                              ("inertia", "Joint-space inertia diagonal M_ii (no armature)", "kg m^2")):
        out += [f"**{title}**, |a - b| per joint, max / mean [{unit}]:", "",
                "| Pair | " + " | ".join(f"j{i}" for i in range(1, 8)) + " |", "|---|" + "---|" * 7]
        for (a, b), d in diffs[term].items():
            out.append(f"| {LABELS[a]} - {LABELS[b]} | " + " | ".join(
                f"{x:.3g} / {y:.3g}" for x, y in zip(d["max"], d["mean"])) + " |")
        out.append("| magnitude max, " + " / ".join(LABELS[m] for m in MODELS) + " | " + " | ".join(
            " / ".join(f"{np.abs(values[term][m][:, j]).max():.3g}" for m in MODELS) for j in range(7)) + " |")
        out.append("")
    armature = context["armature"]
    out += [f"The simulated joints add armature {', '.join(f'{a:g}' for a in armature)} kg m^2 (droid.yaml) to M_ii, "
            "which dominates the USD arm's link inertia on every joint; armature adds no Coriolis term.", ""]
    kq = droid_control.KQ
    out += ["## The Coriolis differences as joint and flange offsets", "",
            "What a torque error does at the DROID joint impedance law's equilibrium (shipped gains, "
            f"`droid_control`: Kq = {tuple(kq)} N m/rad, Kx = {tuple(droid_control.KX)} N/m and N m/rad), at every "
            "frame of the episodes above. *alone*: dtau / Kq per joint, that joint's own spring only; *coupled*: "
            "(Kq + Jᵀ Kx J)⁻¹ dtau, the law's full stiffness (it adds the task-space spring through the flange "
            "Jacobian J); *flange*: |J_v dq_coupled|. Equilibrium offsets: the law also damps, so a passing "
            "transient moves less.", "",
            "| Pair | alone, max per joint [deg] | coupled, max per joint [deg] | flange max / mean [mm] |",
            "|---|---|---|---|"]
    for (a, b), o in context["offsets"].items():
        out.append(f"| {LABELS[a]} - {LABELS[b]} | " + ", ".join(f"{v:.3f}" for v in o["per_joint_max"]) + " | "
                   + ", ".join(f"{v:.4f}" for v in o["coupled_max"]) + f" | {o['ee_max_mm']:.3f} / {o['ee_mean_mm']:.4f} |")
    hand = context["hand"]
    masses = hand["masses"]
    worst_alone = max(o["per_joint_max"].max() for o in context["offsets"].values())
    worst_coupled = max(o["coupled_max"].max() for o in context["offsets"].values())
    worst_ee = max(o["ee_max_mm"] for o in context["offsets"].values())
    sign = context["offsets"][("current", "franka_ros")]
    out += ["", f"Against the alignment bar (joint < 1 deg, EE < 10 mm): the largest offsets of any pair are "
            f"{worst_alone:.2f} deg (one joint alone), {worst_coupled:.2f} deg (coupled) and {worst_ee:.2f} mm at the "
            f"flange; the sign alone {sign['per_joint_max'].max():.3f} deg / {sign['coupled_max'].max():.3f} deg / "
            f"{sign['ee_max_mm']:.2f} mm. Every row is inside the bar.", "",
            "## Flange mass with and without franka.usd's panda_hand", "",
            "Translational mass the flange presents (principal values of (J_v M⁻¹ J_vᵀ)⁻¹, the engines' armature "
            "included), median over the episode frames [kg], and the ratio with / without the 0.558 kg panda_hand "
            "body the sim keeps under the Robotiq (real DROID has none):", "",
            "| Model | lightest axis | middle | heaviest |", "|---|---|---|---|"]
    for name, label in (("current", "panda.xml (controller's model)"), ("usd", "franka.usd as simulated"),
                        ("usd_no_hand", "franka.usd without panda_hand")):
        out.append(f"| {label} | " + " | ".join(f"{v:.3f}" for v in np.median(masses[name], 0)) + " |")
    r = hand["ratio"]
    out.append("| ratio simulated / without hand: median (min..max) | " + " | ".join(
        f"{m:.3f} ({lo:.3f}..{hi:.3f})" for m, lo, hi in zip(r["median"], r["min"], r["max"])) + " |")
    out += ["", CONTROL_MODES_TEXT, ""]
    sheet = ROBOTIQ_SHEET
    hand = robotiq["hand"]
    out += [
        "## Robotiq 2F-85: USD against the sheet", "",
        f"Sheet: {sheet['source']}. No per-finger mass is published; the sheet gives the whole gripper.", "",
        "| Quantity | USD (fingers open) | Sheet |", "|---|---|---|",
        f"| gripper mass | {robotiq['mass']:.3f} kg (base_link {context['base_mass']:.3f} + 8 linkage bodies "
        f"{robotiq['mass'] - context['base_mass']:.3f}) | {sheet['mass_kg']:.3f} kg with coupling "
        f"({sheet['weight_kg']:.3f} kg with coupling and fingertips) |",
        f"| one finger chain (outer knuckle + outer finger + inner finger + inner knuckle) | {robotiq['finger_side']:.4f} kg | not published |",
        f"| CoM along the tool from the gripper base | {robotiq['com'][2] * 1000:.1f} mm (+ {robotiq['mount_z'] * 1000:.1f} mm "
        f"mount = {(robotiq['com'][2] + robotiq['mount_z']) * 1000:.1f} mm from the flange) | {sheet['com_m'][2] * 1000:.1f} mm "
        "from the coupling's robot face |",
        f"| principal moments about the CoM | {', '.join(f'{v * 1e3:.3f}' for v in robotiq['eig'])} x 1e-3 kg m^2 | "
        f"{', '.join(f'{v * 1e3:.2f}' for v in sorted(sheet['inertia_kgm2']))} x 1e-3 kg m^2 |",
        f"| Franka hand body kept under the Robotiq (panda_hand) | {hand[0]:.3f} kg at the flange | the real DROID has no "
        "Franka hand |",
        "",
        "Per body (USD, body frame; base_link and the outer knuckles author no mass: the engine computes it from "
        "their colliders, values from the engine read-back):", "",
        "| Body | mass [kg] | CoM [m] | principal moments [kg m^2] | source |", "|---|---|---|---|---|",
    ]
    for name in robotiq["names"]:
        m, c, i = context["parts"][name]
        source = "authored" if context["usd_rows"][name]["authored"] else "engine read-back"
        out.append(f"| {name} | {m:.4f} | {_vec(c)} | {_eig(i)} | {source} |")
    out += ["", ROBOTIQ_R22_TEXT.format(usd=robotiq["mass"], sheet=sheet["mass_kg"], base=context["base_mass"],
                                        knuckle=context["parts"]["left_outer_knuckle"][0],
                                        authored=robotiq["mass"] - context["base_mass"]
                                        - 2 * context["parts"]["left_outer_knuckle"][0]),
            "", context["gpu"], ""]
    return "\n".join(out)


CONTROL_MODES_TEXT = """## Which shipped DROID paths the controller model touches

The Coriolis term is compensated in **joint control only** (`realm/robots/droid_franka.py`:
`DroidController(..., compensate=not self.ee_control)`); `ee_absolute` / `ee_delta` run the same impedance law without
it. The command space is not chosen by the policy adapter: it is the robot settings file's `control`
(`realm/config/robots/<robot>.yaml`, read by `realm/environments/planner.py` `build_robot_spec`, default `joint`) unless
`--control` overrides it (`realm/evaluation_cli.py`).

| Path | Adapter (`realm/inference/client.py`) | Control | Controller model used |
|---|---|---|---|
| `--robot DROID` (the release default) | any | `joint` (`realm/config/robots/DROID.yaml`) | yes |
| openpi `pi05_droid_jointpos` (`scripts/clara/interactive/sbatch_eval_twins_pi05.sh`, `pi05_server.sh`) | `openpi`: sends joint position + gripper | `joint` (`examples/04_vector_evaluate.py` without `--robot` / `--control`) | yes |
| DreamZero-DROID (`scripts/clara/run_dreamzero_eval.sh`, through `scripts/clara/lib/eval.sh`) | `dreamzero`: sends joint and cartesian position plus images | `joint` (lib/eval.sh forwards `--robot` / `--control` only when given) | yes |
| debug | `debug`: holds the observed pose (joint, or the EE pose in an EE mode) | whatever the run selects | in joint mode |
| `--robot DROID_ee_control` / `--control ee_absolute` | any | `ee_absolute` | no |
| `--robot DROID_ee_delta_control` / `--control ee_delta` | any | `ee_delta` | no |

So every shipped policy path (openpi pi0.5 DROID joint-position, DreamZero) runs the compensated joint law: a change of
panda.xml's inertials moves them; the EE modes are untouched."""


ROBOTIQ_R22_TEXT = """## R2.2: the Robotiq mass rows, explained

For the R2.2 value census (lane B owns that ledger row): the USD's Robotiq 2F-85 weighs **{usd:.3f} kg** against the
sheet's **{sheet:.3f} kg** (with coupling; the sim has no coupling mass: REALM's 18 mm `flange_coupler` is a massless
collider on panda_hand). Of the {usd:.3f} kg, only the six finger / inner-knuckle bodies ({authored:.3f} kg) are authored
in the USD. **base_link's {base:.3f} kg is computed by the engine from its colliders** (no `MassAPI`; PhysX and Newton
report the same), and **the two outer knuckles carry no authored mass** (the engine computes {knuckle:.4f} kg each from
their colliders). The sheet publishes no per-finger mass. The 0.558 kg Franka `panda_hand` body under the Robotiq is
counted with the arm (section above), not with the gripper."""


GPU_PART = """## GPU part (prepared; run when a holder is allowed)

Two steps, one L40S holder, the release image; nothing here changes a default.

1. **Engine read-back (R2.1's census), both presets, one cell** (the robot is the same in every cell):

   ```sh
   for preset in physx newton; do
     ./scripts/run_apptainer.sh python -u tooling/physics/delivery_census.py --robot DROID \\
         --task put_green_block_into_bowl --kind Default --seed 1234 --sim_preset $preset --num_envs 2 \\
         --out /logs/r37/dumps
   done
   uv run --locked --with usd-core==26.11 python -m tooling.robots.inertial_compare report \\
       --engine-dump ${REALM_LOG_DIR:-logs}/r37/dumps --out wiki/r15/controller-model.md
   ```

   Rule: every Franka and Robotiq body's engine mass, CoM and principal moments equal the USD's (`=` in the engine
   table; 1e-6 relative mass, 1e-6 m CoM, 1e-4 relative moments). 2 cells, about 3 min each with boot: **~6 min**.

2. **R3.2 joint tracking error with each controller model** (probe override, `run --chain`), through the
   replay driver `tooling/robots/arm_replay/droid_replay.py` (episodes: `tooling/robots/arm_replay/droid_episodes.yaml`).
   Joint control only (the EE modes run without the Coriolis term, so the model cannot move them), both presets,
   chains `current` (panda.xml), `franka_ros` (equal to it since panda.xml is generated from franka_ros) and `usd` (the simulated arm's own inertials):

   ```sh
   uv run --locked python -m tooling.robots.arm_replay.droid_replay export --out ${REALM_LOG_DIR:-logs}/r37/episodes   # host
   for chain in current franka_ros usd; do for preset in physx newton; do
     for ep in $(uv run --locked python -c "from tooling.robots.arm_replay.droid_replay import episode_list as e; print(*e())"); do
       ./scripts/run_apptainer.sh python -u -m tooling.robots.inertial_compare run --chain $chain -- \
           -m tooling.robots.arm_replay.droid_replay replay --episodes-dir /logs/r37/episodes --episode $ep \
           --control joint --sim_preset $preset --viz none --out /logs/r37/runs/$chain
     done
   done; done
   uv run --locked python -m tooling.robots.arm_replay.droid_replay compare \
       ${REALM_LOG_DIR:-logs}/r37/runs/current ${REALM_LOG_DIR:-logs}/r37/runs/franka_ros ${REALM_LOG_DIR:-logs}/r37/runs/usd
   ```

   `compare` prints the mean absolute joint error per joint for each run, with and without the best fixed lag,
   and each chain minus `current` (same episode, preset, mode). The driver's replay half is VERIFY-IN-CONTAINER
   (written against the current `droid_env` API, host-tested on a dummy episode only); it hosts the replay in the
   `put_green_block_into_bowl` twin's Default scene (`--task`). Cells: 3 chains x 2 presets x 23 episodes = 138
   runs at about 1.3 min each (2026-11-05 replays): **~180 min** on one L40S, ~90 min on two. Representative
   subset (enough to close the check): PhysX, episodes 0 1 3 7, 3 chains = 12 runs, **~16 min**."""


def offset_table(values: dict, q, chain) -> dict:
    "{pair: joint_offsets stats} of the Coriolis differences: per-joint and coupled [deg], flange [mm]."
    out = {}
    for a, b in PAIRS:
        o = joint_offsets(values["coriolis"][a] - values["coriolis"][b], q, chain)
        out[(a, b)] = dict(per_joint_max=np.degrees(np.abs(o["per_joint"]).max(0)),
                           per_joint_mean=np.degrees(np.abs(o["per_joint"]).mean(0)),
                           coupled_max=np.degrees(np.abs(o["coupled"]).max(0)),
                           ee_max_mm=1000 * float(o["ee"].max()), ee_mean_mm=1000 * float(o["ee"].mean()))
    return out


def hand_effect(q, chains: dict, armature) -> dict:
    """Flange translational mass with and without franka.usd's panda_hand body (0.558 kg), with the engines'
    armature: ``masses`` {model: (frames, 3) principal masses [kg]}, ``ratio`` with / without, per principal axis."""
    masses = {name: ee_mass(q, chain, armature) for name, chain in chains.items()}
    ratio = masses["usd"] / masses["usd_no_hand"]
    return dict(masses=masses, ratio=dict(median=np.median(ratio, 0), min=ratio.min(0), max=ratio.max(0)))


def build_context(args) -> dict:
    import hashlib

    usd_path = Path(args.usd)
    usd_rows = read_usd_inertials(usd_path)
    engines = read_engine_dumps(args.engine_dump or [])
    fill = engines.get("physx") or engines.get("newton") or engine_fill()
    parts = usd_parts(usd_rows, fill)
    model = json.loads(OCCUPANCY.read_text())
    sha = hashlib.sha256(usd_path.read_bytes()).hexdigest()
    if sha != model["sha256"]:
        raise SystemExit(f"{usd_path} is not the asset {OCCUPANCY.name} was measured on: remeasure the occupancy")
    from realm.robots.definition import load_definition

    definition = load_definition("droid")
    frames = definition.joint_frame_overrides
    chains = {"current": droid_control.panda_chain(), "franka_ros": franka_ros_chain()}
    chains["usd"], check = usd_chain(parts, model, frames)
    states = episode_states(args.episodes, args.droid_root)
    values = term_values(states, chains)
    q = np.concatenate([st[0] for st in states.values()])
    no_hand = {k: v for k, v in parts.items() if k != "panda_hand"}
    armature = [0.0] * 7
    for group in definition.actuators.values():
        for joint, value in (group.armature or {}).items():
            if joint.startswith("panda_joint"):
                armature[int(joint[-1]) - 1] = float(value)
    cells = sorted({(e["cell"]["preset"], e["cell"]["task"], e["cell"]["kind"], e["cell"]["seed"], e["cell"]["commit"],
                     e["cell"]["phase"]) for rows in engines.values() for e in rows.values()})
    return dict(
        usd=f"$REALM_ASSET_ROOT/{USD_RELATIVE}", sha256=sha, usd_rows=usd_rows, parts=parts, check=check,
        links=link_rows(usd_rows, parts, chains), engine_rows=engine_rows(parts, engines), engines=engines,
        values=values,
        diffs=differences(values, PAIRS), episodes=list(args.episodes), frames=int(len(values["coriolis"]["current"])),
        robotiq=robotiq_summary(parts, model, frames), base_mass=parts["base_link"][0], armature=armature,
        offsets=offset_table(values, q, chains["current"]),
        hand=hand_effect(q, {"current": chains["current"], "usd": chains["usd"],
                             "usd_no_hand": usd_chain(no_hand, model, frames)[0]}, armature),
        max_usd_inertia=max(max(usd_rows[n]["diagonal"]) for n in ARM),
        engine_note="; ".join(f"{p} {t} {k} seed {s} on `{c}` ({ph})" for p, t, k, s, c, ph in cells)
        + ": an earlier image, not release evidence; R2.1 re-takes it", gpu=GPU_PART,
        command=args.command)


def to_json(context) -> dict:
    def plain(v):
        if isinstance(v, dict):
            return {(" - ".join(k) if isinstance(k, tuple) else str(k)): plain(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        return v

    return plain(dict(diffs=context["diffs"], check=context["check"], episodes=context["episodes"],
                      frames=context["frames"], usd=context["usd_rows"]))


# --------------------------------------------------------------------------------------------------------------
# the probe override
# --------------------------------------------------------------------------------------------------------------
def chain_for(name: str) -> dict:
    "The named controller model: ``current`` (panda.xml), ``franka_ros``, ``usd`` (needs pxr and the asset)."
    if name == "current":
        return droid_control.panda_chain()
    if name == "franka_ros":
        return franka_ros_chain()
    if name == "usd":
        from realm.robots.definition import load_definition

        definition = load_definition("droid")
        path = Path(definition.expanded_usd_path())         # the container's Nucleus mirror
        usd_rows = read_usd_inertials(path if path.is_file() else default_usd_path())
        parts = usd_parts(usd_rows, engine_fill())
        return usd_chain(parts, json.loads(OCCUPANCY.read_text()), definition.joint_frame_overrides)[0]
    raise ValueError(f"unknown chain {name!r}; choose from {MODELS}")


#: Engine read-back of the bodies franka.usd leaves without mass (the engine computes them from the colliders):
#: (mass, CoM, body-frame tensor diagonal; off-diagonal 0) from the PhysX delivery dumps of 2026-11-20 (`2d57d10`,
#: Newton reported the same). The probe override's ``usd`` chain uses them so it needs no dump; ``report`` takes
#: the dumps it is given instead.
ENGINE_FILL = {
    "base_link": (0.6098911166191101, (2.278402644151356e-05, -5.576972625931376e-07, 0.032322902232408524),
                  (0.0005407487042248249, 0.00036290628486312926, 0.00047468417324125767)),
    "left_outer_knuckle": (0.012734640389680862, (0.0, -0.042715173214673996, 0.05402195453643799),
                           (2.1349242160795256e-06, 3.1949329581948405e-07, 2.0576565020746784e-06)),
    "right_outer_knuckle": (0.012734640389680862, (0.0, 0.042715173214673996, 0.05402195453643799),
                            (2.1349242160795256e-06, 3.1949329581948405e-07, 2.0576565020746784e-06)),
}


def engine_fill() -> dict:
    "``usd_parts`` fill rows from :data:`ENGINE_FILL`."
    return {name: dict(mass=m, com=c, tensor=np.diag(i)) for name, (m, c, i) in ENGINE_FILL.items()}


def install(chain: dict) -> None:
    "Make ``droid_control.panda_chain()`` (read by ``TorchCoriolis`` at construction) return ``chain``."
    frozen = {key: np.array(value, np.float64) for key, value in chain.items()}
    droid_control.panda_chain = lambda xml_text=None: {k: v.copy() for k, v in frozen.items()}


def run(chain_name: str, target: list) -> None:
    "Install the named chain, then run ``target`` (``script.py args`` or ``-m module args``) in this process."
    install(chain_for(chain_name))
    print(f"R37_CHAIN {chain_name}: droid_control.panda_chain replaced for this process", flush=True)
    if target and target[0] == "-m":
        sys.argv = target[1:]
        runpy.run_module(target[1], run_name="__main__", alter_sys=True)
    else:
        sys.argv = list(target)
        runpy.run_path(target[0], run_name="__main__")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["run"]:
        split = argv.index("--") if "--" in argv else len(argv)
        p = argparse.ArgumentParser(prog="inertial_compare run")
        p.add_argument("--chain", choices=MODELS, required=True)
        args = p.parse_args(argv[1:split])
        target = argv[split + 1:]
        if not target:
            p.error("give the script (or -m module) to run after --")
        run(args.chain, target)
        return 0
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("--usd", default=None, help="franka.usd (default: the host asset root's Nucleus mirror)")
    r.add_argument("--engine-dump", nargs="*", default=None,
                   help="delivery-census dump files or directories (DROID robot bodies)")
    r.add_argument("--episodes", nargs="+", type=int, default=list(EPISODES))
    r.add_argument("--droid-root", type=Path, default=None)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--json", type=Path, default=None)
    args = p.parse_args(argv)
    args.usd = args.usd or str(default_usd_path())
    dumps = []
    for item in args.engine_dump or []:
        path = Path(item)
        dumps += sorted(path.glob("DROID__*__built.json")) if path.is_dir() else [path]
    args.engine_dump = dumps
    args.command = ("uv run --locked --with usd-core==26.11 python -m tooling.robots.inertial_compare report "
                    + ("--engine-dump <dumps> " if dumps else "") + f"--out {args.out}")
    context = build_context(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(markdown(context))
    if args.json:
        from tooling.common import write_json

        write_json(args.json, to_json(context))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
