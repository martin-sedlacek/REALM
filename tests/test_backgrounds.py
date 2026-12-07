"""One room / wall layout for both engines (realm.sim.background_plan, realm.sim.backgrounds): the poses each engine
computed before."""
from __future__ import annotations

import numpy as np
import pytest

from realm.sim.background_plan import DROID_WALLS, SHARED_WALLS, room_key, room_pose, wall_layout
from realm.sim.rooms import ROOMS


def _droid_room_pose(room, floor_z=0.0):
    "realm.sim.backgrounds.entities before the unification (DROID)."
    yaw = -np.radians(room["robot_yaw"])
    c, s = np.cos(yaw), np.sin(yaw)
    xy = -np.array([[c, -s], [s, c]]) @ np.asarray(room["robot_xy"])
    return ((float(xy[0]), float(xy[1]), floor_z - room["floor_z"]),
            (0., 0., float(np.sin(yaw / 2)), float(np.cos(yaw / 2))))


def _shared_room_pose(room, floor_z):
    "realm.sim.shared_scene._add_room before the unification (wxyz turned into Isaac Lab's xyzw)."
    yaw = np.radians(room["robot_yaw"])
    c, s_ = np.cos(yaw), np.sin(yaw)
    xy = -np.array([[c, s_], [-s_, c]]) @ np.asarray(room["robot_xy"], float)
    w, x, y, z = np.cos(-yaw / 2), 0.0, 0.0, np.sin(-yaw / 2)
    return (float(xy[0]), float(xy[1]), floor_z - room["floor_z"]), (x, y, z, w)


@pytest.mark.parametrize("name", list(ROOMS))
def test_room_pose_is_both_engines_old_pose(name):
    pos, rot = room_pose(name)
    old_pos, old_rot = _droid_room_pose(ROOMS[name])
    assert pos == old_pos and np.allclose(rot, old_rot, atol=1e-15)
    pos, rot = room_pose(name, -0.74)
    old_pos, old_rot = _shared_room_pose(ROOMS[name], -0.74)
    assert pos == old_pos and tuple(rot) == tuple(float(v) for v in old_rot)


def test_wall_layout_keeps_each_engines_framing():
    droid = wall_layout(DROID_WALLS["front_x"], DROID_WALLS["side_x"])
    assert [(p, s) for _, p, s in droid] == [((1.8, 0, 1.3), (.05, 3, 2.6)), ((.6, 1.45, 1.3), (2.6, .05, 2.6)),
                                             ((.6, -1.45, 1.3), (2.6, .05, 2.6))]
    x0, floor_z = -0.07, -0.81
    shared = wall_layout(x0 + SHARED_WALLS["front_x"], x0 + SHARED_WALLS["side_x"], floor_z)
    old = [((x0 + 1.6, 0.0, floor_z + 1.3), (0.05, 3.0, 2.6)), ((x0 + 0.3, 1.45, floor_z + 1.3), (2.6, 0.05, 2.6)),
           ((x0 + 0.3, -1.45, floor_z + 1.3), (2.6, 0.05, 2.6))]
    assert [(p, s) for _, p, s in shared] == old
    assert [n for n, _, _ in shared] == ["wall_front", "wall_left", "wall_right"]


class _Prim:
    def __init__(self, path, children=()):
        self.path, self.active = path, True
        self.children = {name: _Prim(f"{path}/{name}") for name in children}

    def __bool__(self):
        return True

    def IsValid(self):
        return True

    def IsActive(self):
        return self.active

    def SetActive(self, value):
        self.active = value

    def GetChild(self, name):
        return self.children.get(name)


class _Stage:
    def __init__(self, prims):
        self.prims = {p.path: p for p in prims}

    def GetPrimAtPath(self, path):
        return self.prims.get(path)


def test_drop_room_prims_deactivates_only_the_rooms_own_table_and_ground(simulator):
    from realm.sim.backgrounds import drop_room_prims

    simple = [_Prim(f"/World/envs/env_{i}/{room_key('simple_room')}", ("table_low_327", "GroundPlane", "Walls"))
              for i in (0, 2)]
    office = _Prim(f"/World/envs/env_1/{room_key('office')}", ("table",))
    stage = _Stage([*simple, office])
    drop_room_prims(stage, [f"/World/envs/env_{i}" for i in range(3)], ["simple_room", "office"])
    for room in simple:
        assert not room.children["table_low_327"].active and not room.children["GroundPlane"].active
        assert room.children["Walls"].active
    assert office.children["table"].active


def test_ambient_light_is_untouched_without_a_light_draw():
    # Kit's ambient term is a global setting. A process that never builds a drawn scene must not write it
    # (Default renders stay as they were), and renderers other than Kit RTX are not wired at all: neither
    # call may reach carb, which does not exist on the host.
    from realm.sim import lights

    assert lights._ambient_nominal is None
    lights.apply_ambient_light(None, "isaacsim_rtx")
    lights.apply_ambient_light(dict(scale=0.2, kelvin=3500.0, color=[1.0, 0.8, 0.5]), "ovrtx")
    assert lights._ambient_nominal is None


def test_ambient_light_follows_the_draw_and_is_restored(monkeypatch):
    import sys
    import types

    from realm.sim import lights

    store = {lights.AMBIENT_INTENSITY: 1.0, lights.AMBIENT_COLOR: [0.1, 0.1, 0.1]}
    fake = types.SimpleNamespace(get=store.get, set=store.__setitem__)
    monkeypatch.setitem(sys.modules, "carb", types.SimpleNamespace(settings=types.SimpleNamespace(get_settings=lambda: fake)))
    monkeypatch.setattr(lights, "_ambient_nominal", None)
    lights.apply_ambient_light(dict(scale=0.5, kelvin=3500.0, color=[1.0, 0.8, 0.5]), "isaacsim_rtx")
    assert store[lights.AMBIENT_INTENSITY] == 0.5 and store[lights.AMBIENT_COLOR] == pytest.approx([0.1, 0.08, 0.05])
    lights.apply_ambient_light(dict(scale=2.0, kelvin=6600.0, color=[1.0, 1.0, 1.0]), "isaacsim_rtx")   # from nominal, not compounded
    assert store[lights.AMBIENT_INTENSITY] == 2.0 and store[lights.AMBIENT_COLOR] == pytest.approx([0.1, 0.1, 0.1])
    lights.apply_ambient_light(None, "isaacsim_rtx")       # the next scene without a draw gets Kit's own values back
    assert store == {lights.AMBIENT_INTENSITY: 1.0, lights.AMBIENT_COLOR: [0.1, 0.1, 0.1]}


def test_ovrtx_ambient_term_follows_the_light_draw():
    """isaaclab_ov authors a constant ambient term on every RenderProduct; a draw must scale it too."""
    import pytest

    from realm.sim import presets

    text = ('    def RenderProduct "p" {\n        float omni:rtx:rt:ambientLight:intensity = 1.0\n'
            "        rel orderedVars = []\n    }\n")
    assert presets.ovrtx_ambient(text, None) == text and presets.ovrtx_ambient_authored() is None
    drawn = presets.ovrtx_ambient(text, dict(scale=0.25, color=[1.0, 0.5, 0.2]))
    assert "float omni:rtx:rt:ambientLight:intensity = 0.25\n" in drawn
    assert "color3f omni:rtx:rt:ambientLight:color = (0.1, 0.05, 0.020000000000000004)\n" in drawn
    assert presets.OVRTX_AMBIENT_LINE not in drawn
    assert presets.ovrtx_ambient_authored() == (0.25, (0.1, 0.05, 0.020000000000000004))
    with pytest.raises(RuntimeError, match="ambient"):
        presets.ovrtx_ambient("def RenderProduct {}", dict(scale=0.25, color=[1.0, 1.0, 1.0]))


def test_light_irradiance_matches_the_closed_forms(simulator):
    from realm.sim.backgrounds import light_irradiance

    # a downward disk straight overhead: E = pi L r^2 / (r^2 + h^2)
    assert light_irradiance("disk", 1000.0, (0, 0, 0), (0, 0, 1.6), radius=1.0) == pytest.approx(
        np.pi * 1000.0 / (1.0 + 1.6 ** 2), rel=0.015)
    # far from a small rect it is a point: L A cos cos / d^2
    assert light_irradiance("rect", 1000.0, (0, 0, 0), (0, 0, 10.0), width=0.1, height=0.1) == pytest.approx(0.1, rel=1e-3)
    assert light_irradiance("sphere", 1000.0, (0, 0, 0), (3.0, 0, 4.0), radius=0.5) == pytest.approx(
        1000.0 * np.pi * 0.25 * 0.8 / 25.0)
    # one-sided area lights, and nothing reaches an upward surface from below
    assert light_irradiance("disk", 1000.0, (0, 0, 0), (0, 0, 1.6), axis=(0, 0, 1), radius=1.0) == 0.0
    assert light_irradiance("sphere", 1000.0, (0, 0, 2.0), (0, 0, 0), radius=0.5) == 0.0


def test_work_light_makes_up_only_the_missing_light(simulator):
    from realm.sim.background_plan import WORK_LIGHT
    from realm.sim.backgrounds import light_irradiance, work_light_radiance

    target = WORK_LIGHT["irradiance"]
    assert work_light_radiance(target) == 0.0 and work_light_radiance(3 * target) == 0.0
    for room in (0.0, 0.25 * target, 0.9 * target):
        radiance = work_light_radiance(room)
        added = light_irradiance("disk", radiance, (0, 0, 0), (0, 0, WORK_LIGHT["above"]), radius=WORK_LIGHT["radius"])
        assert room + added == pytest.approx(target)


def _backgrounds(simulator, monkeypatch, irradiance):
    """realm.sim.backgrounds against stand-in light / asset cfgs, with the rooms' own irradiance ``irradiance``."""
    from types import SimpleNamespace

    simulator("isaaclab.sim", DiskLightCfg=SimpleNamespace)
    simulator("isaaclab.assets", AssetBaseCfg=type("AssetBaseCfg", (SimpleNamespace,), {"InitialStateCfg": SimpleNamespace}))
    from realm.sim import backgrounds

    monkeypatch.setattr(backgrounds, "_room_irradiance", irradiance)
    return backgrounds


def test_work_light_is_local_over_the_work_area_and_follows_the_light_draw(simulator, monkeypatch):
    backgrounds = _backgrounds(simulator, monkeypatch, {"office": 0.0, "warehouse": 1e4})
    assert backgrounds.work_light_entity("warehouse", (0.5, 0.0, 0.8)) is None     # lit by its own lights
    nominal = backgrounds.work_light_entity("office", (0.5, 0.1, 0.8))
    assert nominal.prim_path == "{ENV_REGEX_NS}/" + backgrounds.WORK_LIGHT_LEAF     # one per env, local
    assert nominal.init_state.pos == pytest.approx((0.5, 0.1, 0.8 + backgrounds.WORK_LIGHT["above"]))
    assert nominal.spawn.intensity == pytest.approx(backgrounds.work_light_radiance(0.0))
    assert nominal.spawn.color == (1.0, 1.0, 1.0) and nominal.spawn.radius == backgrounds.WORK_LIGHT["radius"]
    drawn = backgrounds.work_light_entity("office", (0.5, 0.1, 0.8), dict(scale=0.25, color=[1.0, 0.8, 0.5]))
    assert drawn.spawn.intensity == pytest.approx(0.25 * nominal.spawn.intensity)
    assert drawn.spawn.color == (1.0, 0.8, 0.5)


def test_droid_room_background_carries_the_work_light(simulator, monkeypatch):
    backgrounds = _backgrounds(simulator, monkeypatch, {"hospital": 0.0, "simple_room": 1e4})
    monkeypatch.setattr(backgrounds, "room_entity", lambda name, *a, **k: name)
    out = backgrounds.entities("room:hospital", work_centre=(0.5, 0.0, 0.8))
    assert set(out) == {backgrounds.room_key("hospital"), backgrounds.WORK_LIGHT_KEY}
    assert set(backgrounds.entities("room:simple_room", work_centre=(0.5, 0.0, 0.8))) == {backgrounds.room_key("simple_room")}
