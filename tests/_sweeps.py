"""The fast subset of a parametrised sweep: ``@pytest.mark.sweep(*cases)`` on the test keeps the listed cases in
``make test-fast`` and marks every other case ``slow`` (tests/conftest.py); ``make check`` runs them all.

A case is a dict of parameter values; a test case is fast when some case matches all of its keys. The subsets
cover each code path once: one DROID twin per task type and one perturbation per family.
"""
from __future__ import annotations

from itertools import product

#: One DROID twin per task type.
TYPE_TASKS = ("put_green_block_into_bowl", "rotate_mug", "pick_spoon", "stack_cubes", "push_switch",
              "open_drawer", "close_drawer")
#: One perturbation per family (Default, V, S, B, SB, VB, VSB).
FAMILY_PERTURBATIONS = ("Default", "V-SC", "S-LANG", "B-HOBJ", "SB-VRB", "VB-POSE", "VSB-NOBJ")


#: Each task type once and each perturbation family once, for sweeps whose full cross is the cost.
COVERING = (("put_green_block_into_bowl", "SB-VRB"), ("rotate_mug", "VSB-NOBJ"), ("pick_spoon", "V-SC"),
            ("stack_cubes", "VB-POSE"), ("push_switch", "S-LANG"), ("open_drawer", "B-HOBJ"),
            ("close_drawer", "Default"))


def cases(**values) -> list:
    "Every combination of the given parameter values, as sweep cases."
    names = list(values)
    return [dict(zip(names, combo)) for combo in product(*values.values())]


def is_fast(params: dict, fast) -> bool:
    "Whether the test case ``params`` matches one of the sweep's ``fast`` cases."
    return any(all(name in params and params[name] == value for name, value in case.items()) for case in fast)
