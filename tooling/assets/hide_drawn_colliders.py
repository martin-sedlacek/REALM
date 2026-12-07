"""Hide collision-only meshes from renderers, as the YAMLab source does (YAM).

YAMLab's yam.usd keeps every collision Mesh under an invisible ``<link>/collisions`` Xform. The REALM
build (realm/robots/yam/PROVENANCE) moved each collision Mesh up under its link, which dropped the
inherited ``visibility = invisible``: RTX then drew the convex collision hulls in its default grey
over the visual meshes, and the arms rendered uniformly grey instead of YAMLab's black/white. Each
Mesh with PhysicsCollisionAPI that is not also a visual (no bound material) gets ``invisible``
authored on itself. Physics is unchanged: PhysX and Newton import colliders regardless of
visibility (newton/_src/utils/import_usd.py only uses visibility to decide what it draws). Run in the container, then update
realm/robots/yam/PROVENANCE and tests/test_yam_usd.py for YAM:

    scripts/run_apptainer.sh python tooling/assets/hide_drawn_colliders.py realm/robots/yam/yam*.usd
"""

from __future__ import annotations

import sys


def hide(path: str) -> int:
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.Open(path)
    hidden = 0
    for prim in stage.Traverse():
        if not (prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI)):
            continue
        if UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]:
            continue  # a visual mesh that also collides stays drawn
        image = UsdGeom.Imageable(prim)
        if image.ComputeVisibility() != UsdGeom.Tokens.invisible:
            image.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
            hidden += 1
    stage.GetRootLayer().Save()
    return hidden


if __name__ == "__main__":
    for usd in sys.argv[1:]:
        print(usd, "hid", hide(usd), "collision meshes")
