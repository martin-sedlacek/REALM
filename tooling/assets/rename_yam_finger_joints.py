"""Give the YAM finger joints names distinct from the finger bodies.

The YAMLab assets name a prismatic joint and the rigid body it drives both ``<side>_finger``.
PhysX's tensor contact views then resolve ``Robot/left_finger`` to two prims (the body and
``joints/left_finger``) and every filtered contact sensor on the arm fails to initialise. Each
joint whose name equals a rigid body's is renamed ``<name>_joint``; nothing else changes. Run in
the container, then update realm/robots/yam/PROVENANCE:

    scripts/run_apptainer.sh python tooling/assets/rename_yam_finger_joints.py realm/robots/yam/yam*.usd
"""

from __future__ import annotations

import sys


def rename(path: str) -> list:
    from pxr import Sdf, Usd, UsdPhysics

    stage = Usd.Stage.Open(path)
    bodies = {p.GetName() for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    joints = [p.GetPath() for p in stage.Traverse() if p.IsA(UsdPhysics.Joint) and p.GetName() in bodies]
    layer = stage.GetRootLayer()
    edit = Sdf.BatchNamespaceEdit()
    for joint in joints:
        edit.Add(joint, joint.ReplaceName(joint.name + "_joint"))
    if joints and not layer.Apply(edit):
        raise RuntimeError(f"{path}: could not rename {joints}")
    layer.Save()
    return [str(j) for j in joints]


if __name__ == "__main__":
    for usd in sys.argv[1:]:
        print(usd, "renamed", rename(usd))
