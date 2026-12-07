"""R3.7 host half (tooling/robots/inertial_compare.py) on fixture values: no asset, no pxr, no dataset.

The fixture is franka.usd's authored inertials (Isaac 6.2 Nucleus asset, variant Gripper=Robotiq_2F_85, read with
pxr; tests/test_inertial_compare_usd.py checks it against the asset when it is present). The joint tree is the
committed occupancy measurement of the same asset (realm/robots/occupancy/franka__Robotiq_2F_85.json)."""
from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from realm.robots import droid_control
from realm.robots.definition import load_definition
from tooling.robots import inertial_compare as ic

#: {body: (mass, com, diagonalInertia, principalAxes wxyz or None)}, as franka.usd authors them.
USD_FIXTURE = {
    "left_outer_finger": (0.039179202169179916, (5.531253918888979e-06, -0.06595046818256378, 0.06895308941602707),
                          (1.3220198525232263e-05, 4.2931023926939815e-06, 1.0880907211685553e-05),
                          (0.7660444378852844, -0.6427876353263855, 0.0, 0.0)),
    "left_inner_finger": (0.03925471752882004, (1.2590097853149018e-08, -0.05424156039953232, 0.11390198767185211),
                          (1.1577923032746185e-05, 8.962239917309489e-06, 3.97783333028201e-06),
                          (0.9914448857307434, -0.13052618503570557, 0.0, 0.0)),
    "left_inner_knuckle": (0.027306942269206047,
                           (-2.0053210481041361e-10, -0.032220661640167236, 0.08342036604881287),
                           (1.1838777936645783e-05, 4.487779278861126e-06, 8.004880328371655e-06),
                           (0.9063078165054321, -0.4226182699203491, 0.0, 0.0)),
    "right_outer_finger": (0.039179202169179916, (-5.531253918888979e-06, 0.06595046818256378, 0.06895308941602707),
                           (1.3220198525232263e-05, 4.2931023926939815e-06, 1.0880907211685553e-05),
                           (0.7660444378852844, 0.6427876353263855, 0.0, 0.0)),
    "right_inner_finger": (0.03925471752882004, (-1.2590097853149018e-08, 0.05424156039953232, 0.11390198767185211),
                           (1.1577923032746185e-05, 8.962239917309489e-06, 3.97783333028201e-06),
                           (0.9914448857307434, 0.13052618503570557, 0.0, 0.0)),
    "right_inner_knuckle": (0.027306942269206047,
                            (2.0053210481041361e-10, 0.032220661640167236, 0.08342036604881287),
                            (1.1838777936645783e-05, 4.487779278861126e-06, 8.004880328371655e-06),
                            (0.9063078165054321, 0.4226182699203491, 0.0, 0.0)),
    "panda_link0": (2.8142027854919434, (0.0, 0.0, 0.0),
                    (1.298869733545871e-06, 1.6535527720407117e-06, 2.033116288657766e-06), None),
    "panda_link1": (2.359999656677246, (0.0, 0.0, 0.0),
                    (1.8686388330024783e-06, 1.4378986179508502e-06, 9.068119766197924e-07), None),
    "panda_link2": (2.379518747329712, (0.0, 0.0, 0.0),
                    (1.90388720966439e-06, 9.142911494564032e-07, 1.469753669880447e-06), None),
    "panda_link3": (2.6498823165893555, (0.0, 0.0, 0.0),
                    (1.2930017874168698e-06, 1.5024211279524025e-06, 1.4273459782998543e-06), None),
    "panda_link4": (2.6948018074035645, (0.0, 0.0, 0.0),
                    (1.3387460739977541e-06, 1.45143246754742e-06, 1.55175541749486e-06), None),
    "panda_link5": (2.9812817573547363, (0.0, 0.0, 0.0),
                    (3.255657020417857e-06, 2.706604618651909e-06, 1.1502337429192266e-06), None),
    "panda_link6": (1.1285806894302368, (0.0, 0.0, 0.0),
                    (2.6052563839584764e-07, 3.9897227566143556e-07, 4.7048590090525977e-07), None),
    "panda_link7": (0.40529125928878784, (0.0, 0.0, 0.0),
                    (6.316591338872968e-08, 6.319638856666643e-08, 1.0607720923871966e-07), None),
    "panda_hand": (0.5583304762840271, (0.0, 0.0, 0.0),
                   (2.3394447623559245e-07, 5.782785805763524e-08, 2.131029361862602e-07), None),
}
#: Bodies franka.usd leaves without mass (the engine computes it from their colliders).
UNAUTHORED = ("base_link", "left_outer_knuckle", "right_outer_knuckle")


def usd_rows():
    rows = {name: dict(authored=True, mass=m, com=list(c), diagonal=list(d), axes_wxyz=None if a is None else list(a))
            for name, (m, c, d, a) in USD_FIXTURE.items()}
    rows.update({name: dict(authored=False) for name in UNAUTHORED})
    return rows


@pytest.fixture(scope="module")
def model():
    return json.loads(ic.OCCUPANCY.read_text())


@pytest.fixture(scope="module")
def frames():
    return load_definition("droid").joint_frame_overrides


@pytest.fixture(scope="module")
def usd(model, frames):
    parts = ic.usd_parts(usd_rows(), ic.engine_fill())
    chain, check = ic.usd_chain(parts, model, frames)
    return parts, chain, check


def random_states(n=64, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(-2.5, 2.5, (n, 7)), rng.uniform(-2.0, 2.0, (n, 7))


def test_panda_xml_is_franka_ros():
    """panda.xml is generated from franka_ros (tooling/robots/panda_mjcf.py), link5's CoM x included: -1.1953e-02 m,
    Gaz et al.'s c5x (supplementary material, Table VIII); DROID's file had +1.1953e-02."""
    current, ros = droid_control.panda_chain(), ic.franka_ros_chain()
    assert current["com"][4, 0] == pytest.approx(-1.1953e-02)
    for key in current:
        np.testing.assert_allclose(ros[key], current[key], rtol=0, atol=1e-12, err_msg=key)


def test_weld_and_principal_tensor():
    mass, com, inertia = ic.weld([(1.0, (1, 0, 0), np.zeros((3, 3))), (1.0, (-1, 0, 0), np.zeros((3, 3)))])
    assert mass == 2.0 and np.allclose(com, 0) and np.allclose(inertia, np.diag([0, 2, 2]))
    quarter = Rotation.from_euler("z", np.pi / 2).as_quat()                       # xyzw
    tensor = ic.principal_tensor((1.0, 2.0, 3.0), (quarter[3], *quarter[:3]))
    assert np.allclose(tensor, np.diag([2.0, 1.0, 3.0]))
    assert np.allclose(ic.principal_tensor((1.0, 2.0, 3.0), (0, 0, 0, 0)), np.diag([1.0, 2.0, 3.0]))


def test_gravity_torque_is_the_gradient_of_the_potential_energy():
    chain = droid_control.panda_chain()
    q, _ = random_states(16)

    def energy(q):
        rotation, origin = ic.forward(q, chain)
        com = origin + (rotation @ chain["com"][..., None])[..., 0]
        return ic.GRAVITY * (chain["mass"] * com[..., 2]).sum(-1)

    h = 1e-6
    numeric = np.stack([(energy(q + h * np.eye(7)[i]) - energy(q - h * np.eye(7)[i])) / (2 * h) for i in range(7)], -1)
    np.testing.assert_allclose(ic.gravity_torque(q, chain), numeric, atol=1e-6)


def test_inertia_diagonal_is_twice_the_kinetic_energy_of_a_unit_joint_speed():
    chain = droid_control.panda_chain()
    q, _ = random_states(8)
    h = 1e-6
    expected = np.zeros_like(q)
    for i in range(7):
        plus, minus = q + h * np.eye(7)[i], q - h * np.eye(7)[i]
        (rp, op), (rm, om) = ic.forward(plus, chain), ic.forward(minus, chain)
        cp = op + (rp @ chain["com"][..., None])[..., 0]
        cm = om + (rm @ chain["com"][..., None])[..., 0]
        speed = (cp - cm) / (2 * h)
        omega = Rotation.from_matrix((rp @ rm.swapaxes(-1, -2)).reshape(-1, 3, 3)).as_rotvec().reshape(speed.shape) / (2 * h)
        rotation, _ = ic.forward(q, chain)
        inertia = rotation @ chain["inertia"] @ rotation.swapaxes(-1, -2)
        expected[:, i] = (chain["mass"] * (speed ** 2).sum(-1)).sum(-1) + np.einsum("nja,njab,njb->n", omega, inertia, omega)
    np.testing.assert_allclose(ic.inertia_diagonal(q, chain), expected, rtol=1e-6, atol=1e-9)


def test_forward_matches_the_controllers_coriolis_frames():
    "forward() puts the links where the USD's rest pose has them (link7 origin, its axis pointing down)."
    chain = droid_control.panda_chain()
    q, qd = random_states(8)
    assert np.allclose(ic.coriolis(q, qd, chain), droid_control.coriolis_rne(q, qd, chain))
    rotation, origin = ic.forward(np.zeros((1, 7)), chain)
    assert np.allclose(origin[0, 6], [0.088, 0.0, 1.033], atol=1e-6)               # panda_link7 at q = 0
    assert np.allclose(rotation[0, 6], np.diag([1.0, -1.0, -1.0]), atol=1e-6)


def test_usd_frames_reproduce_panda_xml_when_given_panda_xml_inertials(model):
    """panda.xml's own inertials on the USD's joint tree (hand frame included) give panda_chain() back: the frame
    handling (X-axis joints, localRot1, welding the hand) is the controller's."""
    xml = ic.xml_bodies()
    parts = {name: xml[name] for name in ic.ARM + ("panda_hand",)}
    chain, check = ic.usd_chain(parts, model, None)
    current = droid_control.panda_chain()
    assert check["welded"] == ["panda_hand"]
    for key in current:
        np.testing.assert_allclose(chain[key], current[key], rtol=0, atol=2e-7, err_msg=key)


def test_usd_chain_on_the_fixture(usd):
    parts, chain, check = usd
    assert check["rotation"] < 1e-6 and check["offset_m"] < 1e-6 and check["axis"] < 1e-6
    assert set(check["welded"]) == {"panda_hand", "base_link"} | {f"{s}_{p}" for s in ("left", "right")
                                                                 for p in ic.ROBOTIQ_SIDES}
    for i, name in enumerate(ic.ARM[:-1]):
        assert chain["mass"][i] == USD_FIXTURE[name][0] and np.all(chain["com"][i] == 0)
    gripper = sum(parts[f"{s}_{p}"][0] for s in ("left", "right") for p in ic.ROBOTIQ_SIDES) + parts["base_link"][0]
    assert chain["mass"][6] == pytest.approx(USD_FIXTURE["panda_link7"][0] + USD_FIXTURE["panda_hand"][0] + gripper)
    assert chain["com"][4, 0] == 0.0                                               # the R3.7 verdict: no sign at all


def test_usd_parts_refuses_an_unauthored_body_without_a_read_back():
    with pytest.raises(ValueError, match="base_link"):
        ic.usd_parts(usd_rows())


def test_torque_tables(usd):
    _, chain, _ = usd
    q, qd = random_states(32)
    chains = {"current": droid_control.panda_chain(), "franka_ros": ic.franka_ros_chain(), "usd": chain}
    values = ic.term_values({0: (q, qd)}, chains)
    diffs = ic.differences(values, ic.PAIRS)
    for term in ("gravity", "coriolis", "inertia"):
        assert values[term]["usd"].shape == (32, 7)
        for d in diffs[term].values():
            assert np.all(d["max"] >= d["mean"]) and np.all(d["mean"] >= 0)
    same = ic.differences(ic.term_values({0: (q, qd)}, {"current": chains["current"], "usd": chains["current"],
                                                          "franka_ros": chains["current"]}), ic.PAIRS)
    assert all(np.all(d["max"] == 0) for term in same.values() for d in term.values())
    # panda.xml is franka_ros's model: no difference left between the two
    assert np.all(diffs["coriolis"][("current", "franka_ros")]["max"] < 1e-12)


def test_engine_rows_and_dump_reading(tmp_path, usd):
    parts = usd[0]
    m, c, i = parts["panda_link5"]
    bodies = [dict(entity="robot", name=f"/World/envs/env_0/Robot/{name}", mass=p[0], com=list(p[1]),
                   inertia_diag=list(np.diag(p[2])), inertia_offdiag_max=0.0,
                   inertia_eig=list(np.linalg.eigvalsh(p[2]))) for name, p in parts.items()]
    bodies[[b["name"].endswith("panda_link5") for b in bodies].index(True)]["mass"] = 1.5 * m    # planted miss
    dump = dict(cell=dict(preset="physx", task="t", kind="Default", seed=0, commit="abc", phase="built"),
                bodies=bodies + [dict(entity="object:x", name="/World/envs/env_0/x", mass=1.0)])
    path = tmp_path / "DROID__t__Default__s0__physx__built.json"
    path.write_text(json.dumps(dump))
    engines = ic.read_engine_dumps([path])
    assert set(engines["physx"]) == set(parts)
    rows = ic.engine_rows(parts, engines)
    flagged = [r for r in rows if r["mass"] is not None or r["com"] is not None or r["eig"] is not None]
    assert [(r["body"], r["mass"]) for r in flagged] == [("panda_link5", pytest.approx(1.5 * m))]


def test_episode_rule():
    assert ic.EPISODES[:4] == (0, 1, 3, 7) and len(set(ic.EPISODES)) == len(ic.EPISODES) == 23
    assert ic.EPISODES[4:] == tuple(range(50, 1000, 50))


def test_probe_override_swaps_the_controllers_model(tmp_path, monkeypatch):
    monkeypatch.setattr(droid_control, "panda_chain", droid_control.panda_chain)   # restored after the test
    out = tmp_path / "seen.json"
    script = tmp_path / "probe.py"
    script.write_text("import json, sys\nfrom realm.robots import droid_control\n"
                      "json.dump(dict(argv=sys.argv, x=float(droid_control.panda_chain()['com'][4][0])),"
                      " open(sys.argv[1], 'w'))\n")
    ic.main(["run", "--chain", "franka_ros", "--", str(script), str(out)])
    seen = json.loads(out.read_text())
    assert seen["x"] == pytest.approx(-1.1953e-02) and seen["argv"] == [str(script), str(out)]
    with pytest.raises(SystemExit):
        ic.main(["run", "--chain", "franka_ros"])


def test_robotiq_summary_on_the_fixture(usd, model, frames):
    parts = usd[0]
    summary = ic.robotiq_summary(parts, model, frames)
    assert summary["mass"] == pytest.approx(sum(parts[n][0] for n in summary["names"]))
    assert summary["finger_side"] == pytest.approx(0.1184755, abs=1e-6)
    assert summary["mount_z"] == pytest.approx(0.0182)
    assert 0.0 < summary["com"][2] < ic.ROBOTIQ_SHEET["tcp_m"][2]


def test_mass_matrix_jacobian_and_offsets():
    chain = droid_control.panda_chain()
    q, qd = random_states(8, seed=3)
    mass = ic.mass_matrix(q, chain)
    assert np.allclose(mass, mass.swapaxes(1, 2)) and np.allclose(np.diagonal(mass, 0, 1, 2), ic.inertia_diagonal(q, chain))
    armature = np.arange(1, 8) * 0.1
    assert np.allclose(ic.mass_matrix(q, chain, armature) - mass, np.diag(armature))
    # the flange Jacobian is the derivative of the flange point
    h = 1e-6

    def flange(q):
        rotation, origin = ic.forward(q, chain)
        return origin[:, 6] + (rotation[:, 6] @ ic.FLANGE[:, None])[..., 0]

    numeric = np.stack([(flange(q + h * np.eye(7)[i]) - flange(q - h * np.eye(7)[i])) / (2 * h) for i in range(7)], -1)
    np.testing.assert_allclose(ic.jacobian(q, chain)[:, :3], numeric, atol=1e-6)
    dtau = np.random.default_rng(4).normal(size=(8, 7))
    offsets = ic.joint_offsets(dtau, q, chain)
    jac = ic.jacobian(q, chain)
    stiffness = np.diag(droid_control.KQ) + jac.swapaxes(1, 2) @ (np.asarray(droid_control.KX, float)[:, None] * jac)
    assert np.allclose((stiffness @ offsets["coupled"][..., None])[..., 0], dtau)
    assert np.allclose(offsets["per_joint"], dtau / np.asarray(droid_control.KQ, float))


def test_flange_mass_grows_with_a_mass_at_the_flange(usd, model, frames):
    parts = usd[0]
    q, _ = random_states(6, seed=5)
    without = ic.usd_chain({k: v for k, v in parts.items() if k != "panda_hand"}, model, frames)[0]
    effect = ic.hand_effect(q, {"usd": usd[1], "usd_no_hand": without}, None)
    assert np.all(effect["ratio"]["min"] > 1.0)
    masses = effect["masses"]["usd"]
    assert masses.shape == (6, 3) and np.all(np.diff(masses, axis=1) >= 0)
