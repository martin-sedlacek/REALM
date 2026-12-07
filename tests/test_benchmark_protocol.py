"""Protocol gates reject partial/invalid artifacts and compile scoring paths without simulation."""

from __future__ import annotations

import numpy as np
import pytest

from realm import realm_logging
from realm.environments.plan_coverage import cells
from realm.environments.shared_planner import KINDS
from realm.eval import SUPPORTED_PERTURBATIONS
from tests.test_benchmark_e2e import check_artifacts


def test_every_core_setting_has_a_shared_implementation_and_rubric():
    assert set(SUPPORTED_PERTURBATIONS) <= set(KINDS)
    compiled = list(cells(robot_names=["G1D", "YAM", "G1_unitree_native"],
                          task_names=["G1/put_fruit_on_plate", "DROID10/open_drawer", "DROID10/close_drawer",
                                      "G1_ST/pour_pills_into_box", "G1_B/hang_mug_on_tree"]))
    assert len(compiled) == 3*5*len(KINDS)
    assert all(cell["status"] in ("ready", "refused") for cell in compiled), [c for c in compiled if c["status"] == "error"]
    assert all(any(c["perturbation"] == kind and c["status"] == "ready" for c in compiled) for kind in KINDS)


def test_e2e_artifact_gate_rejects_stale_partial_and_nonfinite_runs(tmp_path):
    with pytest.raises(ValueError, match="report"):
        check_artifacts(tmp_path, 1)
    realm_logging.save_results([dict(run_id=0, binary_SR=0., task_progression=0., steps=3, unsupported=[], placeholders=[])],
                               str(tmp_path/"reports"), "task", "Default")
    realm_logging.append_trajectory(str(tmp_path), "task", "Default", 0, np.zeros((3,7)), np.zeros((3,7)))
    realm_logging.close_parquets()
    path = tmp_path/"plans/task_Default.jsonl"
    path.parent.mkdir()
    path.write_text('{"run_id":0}\n')
    check_artifacts(tmp_path, 1)
    with pytest.raises(ValueError, match="report"):
        check_artifacts(tmp_path, 2)
    realm_logging.append_trajectory(str(tmp_path), "task", "Default", 0, np.full((3,7), np.nan), np.zeros((3,7)))
    realm_logging.close_parquets()
    with pytest.raises(ValueError, match="qpos"):
        check_artifacts(tmp_path, 1)


def test_artifact_gate_streams_and_filters_trajectory_rows(tmp_path, monkeypatch):
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    from realm.artifacts import check_run

    rows = [dict(run_id=i, binary_SR=0., task_progression=0., steps=300) for i in range(3)]
    realm_logging.save_results(rows, str(tmp_path/"reports"), "task", "Default")
    try:
        for i in range(3):
            trajectory = np.full((300, 8), i/3)
            realm_logging.append_trajectory(str(tmp_path), "task", "Default", i, trajectory, trajectory)
        invalid = np.zeros((300, 8))
        invalid[0, 0] = np.nan
        realm_logging.append_trajectory(str(tmp_path), "task", "Other", 0, invalid, np.zeros((300, 8)))
    finally:
        realm_logging.close_parquets()
    journal = tmp_path/"plans/task_Default.jsonl"
    journal.parent.mkdir()
    journal.write_text("".join(f'{{"run_id":{i}}}\n' for i in range(3)))
    original = ds.dataset
    sizes = []

    class RecordingDataset:
        def __init__(self, *args, **kwargs):
            self.dataset = original(*args, **kwargs)

        def to_batches(self, **kwargs):
            for batch in self.dataset.to_batches(**kwargs):
                sizes.append(batch.num_rows)
                yield batch

    monkeypatch.setattr(ds, "dataset", RecordingDataset)
    monkeypatch.setattr(pq, "read_table", lambda *a, **kw: pytest.fail("entire file was loaded"))
    check_run(tmp_path, 3, task="task", perturbation="Default")
    assert sum(sizes) == 6 and max(sizes) == 1


@pytest.mark.parametrize("dtype", ["float32", "float64", "int64", "bool"])
def test_arrow_trajectory_reads_respect_nested_slice_offsets(dtype):
    import pyarrow as pa

    from realm.artifacts import trajectory_array

    values = np.arange(15).reshape(5, 3).astype(dtype)
    stored = pa.array([values[:1, :1].tolist(), values.tolist(), values[-1:, :2].tolist()]).slice(1, 1)
    np.testing.assert_array_equal(trajectory_array(stored[0]), values.astype(float))


def test_fractional_command_delay_is_reset_between_episodes():
    from realm.robots.joints import ActionDelay

    delay = ActionDelay(.5, np.zeros((2,3)))
    np.testing.assert_allclose(delay.apply(np.ones((2,3))), .5)
    np.testing.assert_allclose(delay.apply(np.full((2,3), 3)), 2)
    delay.reset(np.zeros((2,3)))
    np.testing.assert_allclose(delay.apply(np.ones((2,3))), .5)
    delayed = ActionDelay(2, np.zeros((1,2)))
    np.testing.assert_array_equal(delayed.apply(np.ones((1,2))), 0)
    np.testing.assert_array_equal(delayed.apply(np.ones((1,2))*2), 0)
    np.testing.assert_array_equal(delayed.apply(np.ones((1,2))*3), 1)


def test_pill_pouring_and_hanging_have_reachable_success_and_physical_hold_times():
    from types import SimpleNamespace

    from realm.config.knobs import BimanualKnobs
    from realm.environments.shared_scoring import SharedSnapshot
    from realm.environments.ladder import Reference
    from tests.fakes.shared_rubric import rubric_of

    env = SimpleNamespace(robot=SimpleNamespace(knobs=BimanualKnobs(), control_hz=100, grasp_fingers={}),
                          vectorized_scoring=False, objects={}, fluid=SimpleNamespace(n=6, min_in_target=1),
                          spec=dict(name="hang", task_type="hang", rubric={},
                                    objects=[dict(name="mug", role="main"), dict(name="peg", role="target")]),
                          main_contact_n_target=1, table_top_z=.7,
                          num_envs=1, origins=np.zeros((1,3)))
    rubric = rubric_of(env)
    assert rubric.one.rules.holds["HUNG"] == 300
    state = dict(fluid_target=np.array([6]), fluid_source=np.array([0]), main_contact=np.array([[True]]),
                 mbox=np.array([[[0, 0, .8], [0, 0, .9]]]))
    rubric.one.reference = Reference(None, None, None, np.ones(1, bool), np.zeros(1, bool), source0=np.array([6]))

    def stage(name, held=False):
        rubric.observe(SharedSnapshot(fluid_counts=(state["fluid_target"], state["fluid_source"]),
                                      main_contact=state["main_contact"], main_box=state["mbox"]))
        if held is not None:
            rubric.one.inputs.grasped = lambda name=None: np.array([held])
        return bool(rubric.one.evaluate(name, rubric.one.inputs)[0])

    assert stage("POURED_PROXY")
    state["fluid_target"][0] = 1  # foam balls: any one ball in the target counts
    assert stage("POURED_PROXY")
    state["fluid_target"][0] = 0
    assert not stage("POURED_PROXY")
    env.fluid = SimpleNamespace(n=200)  # PBD liquid keeps max(15 particles, 10%)
    rubric = rubric_of(env)
    rubric.one.reference = Reference(None, None, None, np.ones(1, bool), np.zeros(1, bool), source0=np.array([6]))
    state["fluid_target"][0] = 19
    assert not stage("POURED_PROXY")
    state["fluid_target"][0] = 20
    assert stage("POURED_PROXY")
    state["fluid_target"][0] = 6
    assert stage("HUNG")
    assert not stage("HUNG", held=True)
    state["main_contact"][0, 0] = False
    assert not stage("HUNG")
    state["main_contact"][0, 0] = True
    state["mbox"][0, 0, 2] = .71
    assert not stage("HUNG")
