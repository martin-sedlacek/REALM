"""The entry points moved out of scripts/ and tooling/bimanual/ still start: ``--help`` exits 0 with a usage line.

``--help`` stops at argparse, before any simulator launch, download or file write. Tools without an argument
parser run their work on ``__main__`` (they rewrite USDs or registries), so for them only the import is checked.
A tool whose module-scope imports need the container or an extra (``uv run --with ...``) must, where that
dependency is absent, fail on exactly that import and nothing earlier.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

#: module -> the module-scope dependency it needs beyond the host environment (None: runs on the host).
HELP = {
    "realm.assets.install_hdri": None,
    "tooling.assets.build_g1_usd": None,
    "tooling.assets.build_gripper_usds": None,
    "tooling.assets.record_wrappers": None,
    "tooling.robots.controller_response": None,
    "tooling.robots.arm_replay.compare": None,
    "tooling.realm_viewer.videos_parquet_to_mp4": None,
    "tooling.grippers.demo": None,
    "tooling.grippers.demo_two_hands": None,
    "tooling.grippers.stroke": None,
    "tooling.grippers.tag_check": "cv2",
    "tooling.grippers.wrist_view": None,
    "tooling.grippers.real.compare": None,
    "tooling.grippers.real.photometry": None,
    "tooling.grippers.real.scan": None,
    "tooling.physics.env_smoke": None,
    # the P8 GPU lane's audit tools (from tmp/code-quality/p8/); the probes need the container
    "tooling.physics.delivery_census": "isaaclab",
    "tooling.physics.delivery_summary": None,
    "tooling.physics.computation_probe": "isaaclab",
    "tooling.physics.hand_probe": "isaaclab",
    "tooling.physics.probe_summary": None,
    "tooling.physics.credit_table": None,
    "tooling.policies.lbm_dummy_server": "openpi_client",
    "tooling.campaign.eval_policy": None,
    "tooling.campaign.campaign": None,
    "tooling.campaign.curves": "matplotlib",
}
#: Tools that act on ``__main__`` without a parser: importing them must have no side effect and need nothing extra.
IMPORT_ONLY = (
    "tooling.assets.fetch_unitree_g1",
    "tooling.assets.hide_drawn_colliders",
    "tooling.assets.rename_yam_finger_joints",
    "tooling.robots.inspect_unitree_g1",
    "tooling.robots.inspect_yam",
    "tooling.grippers.model_audit",
)


@pytest.mark.parametrize("module", sorted(HELP))
def test_help_runs(module):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH")))))
    result = subprocess.run([sys.executable, "-m", module, "--help"], cwd=ROOT, env=env,
                            capture_output=True, text=True, timeout=180)
    needs = HELP[module]
    if needs and importlib.util.find_spec(needs) is None:
        # Without its declared dependency the tool must get as far as importing it, and fail on nothing else.
        assert result.returncode != 0 and f"No module named '{needs}'" in result.stderr, result.stderr[-2000:]
        return
    assert result.returncode == 0, result.stderr[-2000:]
    assert "usage:" in result.stdout


@pytest.mark.parametrize("module", IMPORT_ONLY)
def test_import_only_tools_import(module):
    assert importlib.import_module(module).__doc__


def test_every_moved_file_exists():
    for module in (*HELP, *IMPORT_ONLY):
        assert (ROOT / (module.replace(".", "/") + ".py")).is_file(), module
