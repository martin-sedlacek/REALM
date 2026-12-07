"""R3.2 bare-replay contact split (tooling/robots/arm_replay/contact_split.py) on synthetic traced replays: host."""
from __future__ import annotations

import numpy as np

from tooling.robots.arm_replay import contact_split as C
from tooling.robots.arm_replay import droid_replay as R

T = 40


def _replay(path, ep, preset, control, main_at=None, support_at=None, offset=0.0, scene="bare"):
    rng = np.random.default_rng(ep)
    real = np.c_[np.cumsum(rng.normal(0, 0.01, (T, 7)), 0) + [0, -0.6, 0, -2.5, 0, 1.9, 0], np.zeros(T)]
    sim = np.r_[real[R.REAL_OFFSET:], np.repeat(real[-1:], R.REAL_OFFSET, 0)] + offset
    cmd = np.zeros((T, 8))
    cmd[30:, 7] = 1.0                                          # first close at step 30
    z = {f"trace_{k}": np.zeros(T) for k in R.TRACE_FIELDS}
    z["trace_finger_force"] = np.zeros((T, 2))
    if main_at is not None:
        z["trace_main_force"][main_at:] = 3.0
    if support_at is not None:
        z["trace_env_force"][support_at:] = 5.0
    np.savez(path / f"droid_ep{ep:06d}_{preset}+device=cuda:0_{control}.npz", sim=sim, real=real, cmd=cmd, **z)


def test_split_sets_contacts_and_the_headline_rule(tmp_path):
    bare = tmp_path / "bare"
    bare.mkdir()
    for ep in range(16):
        _replay(bare, ep, "physx", "joint")
    _replay(bare, 16, "physx", "joint", main_at=10)
    _replay(bare, 17, "physx", "joint", support_at=20, offset=0.05)
    _replay(bare, 18, "physx", "joint", main_at=0)
    _replay(bare, 0, "newton", "ee_absolute", support_at=5)
    groups = C.analyze(bare)
    g = groups["physx/joint"]
    assert set(g["episodes"]) == set(range(19))
    assert g["episodes"][16]["main_first"] == 10 and g["episodes"][17]["support_first"] == 20
    assert len(g["sets"]["no_contact"]) == 16 and g["headline"] == "no_contact"
    assert 18 not in g["sets"]["before_contact"] and g["sets"]["before_contact"][16]["aligned"]["whole"]["steps"] == 10
    # aligned pairing: an ideal replay has zero error, the offset one does not (before its contact at 20)
    assert g["sets"]["all"][3]["aligned"]["whole"]["joint"] < 1e-9
    assert g["sets"]["before_contact"][17]["aligned"]["whole"]["joint"] > 1.0
    assert g["cube_touch"] == 2 and not g["propose_main_parking"]
    assert groups["newton/ee_absolute"]["headline"] == "before_contact"
    lines = C.report(groups)
    assert any("headline set: **no_contact**" in line for line in lines)


def test_hosted_side_by_side_and_cli(tmp_path):
    bare, hosted = tmp_path / "bare", tmp_path / "hosted"
    bare.mkdir()
    hosted.mkdir()
    for ep in range(3):
        _replay(bare, ep, "physx", "joint")
        np.savez(hosted / f"droid_ep{ep:06d}_physx+device=cuda:0_joint.npz",
                 **{k: v for k, v in np.load(bare / f"droid_ep{ep:06d}_physx+device=cuda:0_joint.npz").items()
                    if not k.startswith("trace_")})
    groups = C.analyze(bare, hosted)
    assert set(groups["physx/joint"]["hosted"]) == {0, 1, 2}
    assert C.main([str(bare), "--hosted", str(hosted), "--md", str(tmp_path / "r.md")]) == 0
    assert "| hosted |" in (tmp_path / "r.md").read_text()
