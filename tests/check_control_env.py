"""Run the native DM Robotics tests in its isolated CPU environment before launching Kit."""

from __future__ import annotations

import os
import re
import subprocess
import sys


#: The control tests run here, and the counts they must give: no test may drop out silently. The one skip is the
#: device Coriolis check, which needs torch (not in the control venv; the image's Isaac venv runs it as
#: ``test_droid_dynamics``). Neither file reads YAML, so the venv needs no PyYAML. Update the counts with the tests.
FILES = ("tests/test_droid_mujoco.py", "tests/test_droid_ik.py")
EXPECTED = dict(passed=33, skipped=1)
EXPECTED_SKIP = "could not import 'torch'"


def counts(output: str) -> dict:
    "{outcome: n} from pytest's final summary line (``33 passed, 1 skipped, 302 warnings in 25s``)."
    lines = [line for line in output.splitlines() if re.search(r"\d+ (passed|failed|error)", line)]
    return {word: int(n) for n, word in re.findall(r"(\d+) (passed|failed|skipped|errors?|xfailed|xpassed)",
                                                     lines[-1])} if lines else {}


def main():
    python = os.environ.get("REALM_CONTROL_PYTHON", "/opt/realm-control-venv/bin/python")
    result = subprocess.run([python, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", *FILES],
                            env=dict(os.environ, PYTHONPATH=os.getcwd(), MUJOCO_GL="disable"),
                            capture_output=True, text=True)
    print(result.stdout, result.stderr, sep="", end="", flush=True)
    got = counts(result.stdout)
    skips = [line for line in result.stdout.splitlines() if line.startswith("SKIPPED")]
    if result.returncode or got != EXPECTED or any(EXPECTED_SKIP not in line for line in skips):
        print(f"FAILED -- 1 problem(s): isolated DROID control tests: {got}, expected {EXPECTED} "
              f"(skips: {len(skips)}, each must be {EXPECTED_SKIP!r})", flush=True)
        return 1
    print(f"PASSED -- isolated DM Robotics and MuJoCo CPU tests ({got['passed']} passed, {got['skipped']} skipped: "
          f"{EXPECTED_SKIP})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
