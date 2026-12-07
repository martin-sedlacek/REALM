"""Matrix evidence cannot turn source mismatches, refusals or incomplete probes into passes."""
from __future__ import annotations

import copy

import pytest

from tooling.physics.twin_matrix import digest, plan_cell, validate_result
from tests._registered import SHARED, needs_shared, profiles, registered


def evidence():
    source=dict(commit='abc',version='2.5.9',dirty=False,source_sha256='code',verification_sha256='driver')
    cell=dict(key='DROID/pick_spoon/Default/seed_0',kind='Default',plan_sha256=digest({'plan':1}))
    manifest=dict(source=source,hold_steps=60)
    result=dict(cell,source=source,execution_source=source,complete=True,status='pass',steps=60,
                physics=dict(ticks=1000,failures=[],peak_level_mps=.5,bodies=[dict(nonfinite=False)]),
                checks=dict(saved_plan=True,finite_images=True,plan_effect=True,instruction=True,
                            task_binding=True,scene_objects=True,task_visible=True),
                plan_effect=dict(applied=True,changed=[]),findings=[],
                scene=[dict(name='spoon',role='main',prim=True,identity_ok=True,physical=True,shapes=1,
                            scale_error=0.,authored_position_error_m=0.,authored_orientation_error=0.,
                            reset_centre_error=[0.,0.,0.])],
                visibility=dict(main_visible=True,rows=[dict(object='spoon',role='main',camera='head',
                                                             centre_in_view=True)]),
                support=[dict(off_support=False,sunk=False)],
                images=[dict(camera='head',path='images/head.jpg',std=20,rgb_mean=[100.,100.,100.])])
    return cell,result,manifest


def test_complete_matching_matrix_evidence_is_accepted():
    assert validate_result(*evidence())==('pass','')


def test_container_without_git_metadata_must_still_match_actual_source_fingerprints():
    cell,result,manifest=evidence()
    result['execution_source']=dict(result['source'],commit=None,dirty=None)
    assert validate_result(cell,result,manifest)==('pass','')
    result['execution_source']['source_sha256']='modified code'
    assert validate_result(cell,result,manifest)[0]=='invalid'


def test_interruption_before_source_readback_stays_incomplete():
    cell,result,manifest=evidence()
    result.pop('execution_source')
    result['complete']=False
    result['status']='running'
    assert validate_result(cell,result,manifest)[0]=='incomplete'


@pytest.mark.parametrize('field,value', [('key','another cell'),('plan_sha256','wrong'),
    ('source',{'commit':'older'}),('complete',False),('steps',0),('images',[]),
    ('images',[{'path':'head.jpg','std':0}]),('physics',{'ticks':1000,'failures':['NaN']})])
def test_matrix_rejects_wrong_or_incomplete_evidence(field,value):
    cell,result,manifest=evidence()
    result=copy.deepcopy(result);result[field]=value
    assert validate_result(cell,result,manifest)[0]!='pass'


def test_every_setting_needs_its_own_application_checks():
    from tooling.gallery.cells import kinds
    from tooling.physics import twin_checks

    for kind in kinds():
        cell,result,manifest=evidence()
        cell['kind']=result['kind']=kind
        extra=twin_checks.KIND_CHECKS.get(kind)
        if extra:
            assert validate_result(cell,result,manifest)[0]=='invalid',kind
            result['checks'][extra]=True
        assert validate_result(cell,result,manifest)==('pass',''),kind
        for name in twin_checks.required_checks(kind):
            broken=copy.deepcopy(result);broken['checks'][name]=False
            assert validate_result(cell,broken,manifest)[0]=='invalid',(kind,name)
            broken['checks'].pop(name)
            assert validate_result(cell,broken,manifest)[0]=='invalid',(kind,name)


@pytest.mark.parametrize('path,value', [
    (('plan_effect','applied'),False),                       # indistinguishable from Default
    (('scene',),[]),                                         # no spawned-scene read-back
    (('scene',0,'identity_ok'),False),                       # another asset was spawned
    (('scene',0,'shapes'),0),                                # object missing from the physics model
    (('scene',0,'scale_error'),.2),                          # rescale not authored
    (('scene',0,'authored_position_error_m'),.1),            # planned pose not authored
    (('scene',0,'reset_centre_error'),[.3,0.,0.]),           # task object rolled away from its plan
    (('visibility','main_visible'),False),                   # camera miss
    (('visibility','rows'),[]),
    (('findings',),[dict(status='review',reason='camera miss')])])
def test_pass_label_cannot_hide_contradicting_application_evidence(path,value):
    cell,result,manifest=evidence()
    target=result
    for key in path[:-1]:
        target=target[key]
    target[path[-1]]=value
    assert validate_result(cell,result,manifest)[0]=='invalid'


def test_light_draw_needs_a_completed_default_reference_and_a_matching_image_response():
    from tooling.physics.twin_matrix import light_effect

    cell,result,manifest=evidence()
    result['light_draw']=dict(scale=.4,color=[1.,.9,.8])
    reference=copy.deepcopy(result)
    assert light_effect(result,None)[0]=='incomplete'
    assert light_effect(result,dict(reference,complete=False))[0]=='incomplete'
    assert light_effect(result,reference)[0]=='fail'          # same brightness as Default: a no-op
    result['images'][0]['rgb_mean']=[70.,68.,66.]
    status,_,evidence_=light_effect(result,reference)
    assert status=='pass' and evidence_['agrees'] is True
    reference['images'][0].pop('rgb_mean')
    assert light_effect(result,reference)[0]=='incomplete'


def test_unqualified_or_exhausted_results_are_never_passing_evidence():
    cell,result,manifest=evidence()
    for status in ['refused','not_applicable','error','fail','inconclusive','timeout','partial','review','no_effect']:
        result['status']=status
        assert validate_result(cell,result,manifest)[0]==status


def test_matrix_distinguishes_intrinsic_incompatibility_and_declared_opt_out():
    assert plan_cell('DROID','push_switch','SB-NOUN',0)['status']=='refused'
    if SHARED:                                   # the shared robots' cells, when this tree carries them
        assert plan_cell('G1D','push_switch','VSB-NOBJ',0)['status']=='refused'
        # push_switch SB-VRB: a declared planner refusal (no compatible skill for push, A-R1 a), not an opt-out no-op
        assert plan_cell('YAM_crank_bimanual_aligned_pd_control','push_switch','SB-VRB',0)['status']=='refused'
    assert plan_cell('DROID','pick_spoon','unknown',0)['status']=='error'


@pytest.mark.parametrize('profile',registered('G1D','YAM','YAM_crank_bimanual_aligned_pd_control'))
def test_hold_action_uses_profile_gripper_columns_without_changing_arm_or_waist_state(profile):
    import numpy as np
    from tooling.physics.twin_cell import hold_action

    robot=profiles()[profile]()
    state=np.arange(robot.action_dim,dtype=float)[None,:]/100
    held=hold_action(robot,state)
    arms=[i for i in range(robot.action_dim) if i not in robot.gripper_indices]
    np.testing.assert_array_equal(held[:,arms],state[:,arms])
    np.testing.assert_array_equal(held[:,robot.gripper_indices],1.)
    np.testing.assert_array_equal(state,np.arange(robot.action_dim,dtype=float)[None,:]/100)


def test_prepared_droid_plan_uses_its_stage_panorama_and_preserves_the_drawn_room():
    default=plan_cell('DROID','pick_spoon','Default',0)
    room=plan_cell('DROID','pick_spoon','V-BG',0)
    assert default['status']==room['status']=='ready'
    assert default['plan']['env_specs'][0]['extras']['background']=='hdri:twin__pick_spoon'
    assert room['plan']['env_specs'][0]['extras']['background'].startswith('room:')


@pytest.mark.parametrize('status,exit_code',[('pass',0),('fail',1),('inconclusive',1),('error',1)])
def test_worker_publishes_complete_evidence_before_exiting(tmp_path,monkeypatch,status,exit_code):
    import json
    import time
    from tooling.physics import twin_cell

    def stop(code):
        raise SystemExit(code)

    monkeypatch.setattr(twin_cell.os,'_exit',stop)
    path=tmp_path/'result.json'
    with pytest.raises(SystemExit) as raised:
        twin_cell.finish_worker(dict(status=status),path,time.monotonic())
    assert raised.value.code==exit_code
    record=json.loads(path.read_text())
    assert record['complete'] and record['status']==status


def test_capacity_failure_is_published_before_launcher_teardown(tmp_path,monkeypatch):
    import json
    import time
    from tooling.physics import twin_cell

    def exhausted(*args):
        raise twin_cell.CapacityError('contact buffer exhausted')

    def stop(code):
        raise SystemExit(code)

    monkeypatch.setattr(twin_cell,'execute',exhausted)
    monkeypatch.setattr(twin_cell.os,'_exit',stop)
    path=tmp_path/'result.json'
    with pytest.raises(SystemExit):
        twin_cell.execute_and_finish({},None,dict(status='running'),path,time.monotonic())
    record=json.loads(path.read_text())
    assert record['complete'] and record['status']=='inconclusive'


def test_fixed_anchor_checks_topological_root_and_allows_child_joint_motion():
    import numpy as np
    from tooling.physics.twin_cell import fixed_anchor_errors

    initial=np.array([[0.,0.,0.,0.,0.,0.,1.],[1.,2.,3.,0.,0.,0.,1.]])
    current=initial.copy();current[1,2]+=.02;current[0,3:]*=-1
    assert fixed_anchor_errors([-1,0],[0,1],initial,current,[0,1])==(0.,0.)
    current[0,0]+=.03
    assert fixed_anchor_errors([-1,0],[0,1],initial,current,[0,1])[0]==.03


@needs_shared
def test_hidden_physics_check_reads_the_shared_engines_baseline_where_the_env_keeps_it(monkeypatch):
    """B-HOBJ on a shared twin: check_hidden_physics reads the built-mass baseline from the real TaskEnv layout
    (``env.physics``, a PhysicsEdits whose ``capture`` ran at build), not from an attribute of the env itself;
    reading ``env._physics_defaults`` errored every B-HOBJ twin cell on both presets."""
    import numpy as np
    from tests.fakes import task_env as harness
    from tooling.physics import twin_cell
    from realm.sim.arrays import N

    task = 'REALM_DROID10_TWIN/pick_spoon/default.yaml'
    module, journal = harness.load(monkeypatch)
    env, _ = harness.build(monkeypatch, module, journal, task, perturbation='B-HOBJ')
    payload = dict(robot='G1D', plan=harness.plan_of(task, 'G1D', (0,), 'B-HOBJ'))
    main = next(o for o in twin_cell.droid_spec(payload)['objects'] if o['role'] == 'main')
    factors = main['physics']
    baseline = N(env.physics._physics_defaults['mass'])[0]
    expected = np.minimum(baseline*float(factors['mass_scale']), float(factors['mass_clip_kg']))
    prefixes = []

    class Engine:       # what twin_engines reads back from the simulator: here, the planned masses
        def masses(self, prefix):
            prefixes.append(prefix)
            return np.asarray(expected, float)

    record = dict(checks={})
    twin_cell.check_hidden_physics(record, payload, env, {}, {}, Engine())
    assert record['checks']['native_mass'] and prefixes == [twin_cell.ENV0+'/'+env.objects[main['name']]['key']]
    assert record['hidden_physics']['baseline_mass'] == np.asarray(baseline).tolist()
    with pytest.raises(AssertionError):     # a read-back that ignores the B-HOBJ factors fails the check
        Engine.masses = lambda self, prefix: np.asarray(baseline, float)*0 + 123.0
        twin_cell.check_hidden_physics(dict(checks={}), payload, env, {}, {}, Engine())


@pytest.mark.parametrize('task', ['put_green_block_into_bowl', 'push_switch'])
def test_droid_task_binding_reads_the_current_droid_env(monkeypatch, task):
    """twin_cell's DROID path against DROID's env as built today (``droid_env`` over host fakes; the wave scorer
    and plan, no 1.x facade): reading the removed ``env._progress`` errored every DROID twin cell on both presets."""
    from tests.fakes import droid_env as harness
    from tooling.physics import twin_cell

    module, journal = harness.load(monkeypatch)
    plan = harness.plan_of(task, 'joint', run_ids=(0,))
    env = harness.open_env(monkeypatch, module, journal, plan, 'physx')
    assert not hasattr(env, '_progress') and not hasattr(env, 'view')
    payload = dict(robot='DROID', plan=plan.to_dict())
    spec = twin_cell.droid_spec(payload)
    role = {o['role']: o['name'] for o in spec['objects']}
    assert twin_cell.task_binding(payload, env) == dict(task_type=spec['task_type'], main=role['main'],
                                                        target=role.get('target'))
    wrong = copy.deepcopy(payload)
    wrong['plan']['env_specs'][0]['task_type'] = 'not_' + spec['task_type']
    with pytest.raises(AssertionError, match='scorer bound to'):
        twin_cell.task_binding(wrong, env)


@pytest.mark.parametrize('robot', registered('DROID', 'G1D'))
def test_twin_cell_env_reads_run_on_the_scripted_env(monkeypatch, robot):
    """Every env read of a twin_matrix cell that does not go through the physics engine reader, on the env the cell
    builds today (host fakes; DROID through droid_env, a shared robot through the task env): the reset, the hold with
    its renders, the instruction, the policy images, the scorer binding and the plan objects' scene keys. A read of a
    name the env no longer has fails here, not on the GPU (F5: ``env._progress``)."""
    import numpy as np
    from tooling.physics import twin_cell

    task = 'put_green_block_into_bowl'
    if robot == 'DROID':
        from tests.fakes import droid_env as harness

        module, journal = harness.load(monkeypatch)
        plan = harness.plan_of(task, 'joint', run_ids=(0,))
        env = harness.open_env(monkeypatch, module, journal, plan, 'physx')
        plan = plan.to_dict()
    else:
        from tests.fakes import task_env as harness

        cfg = f'REALM_DROID10_TWIN/{task}/default.yaml'
        module, journal = harness.load(monkeypatch)
        env, _ = harness.build(monkeypatch, module, journal, cfg)
        plan = harness.plan_of(cfg, robot, (0,))
    payload = dict(robot=robot, plan=plan)
    shared = twin_cell.is_shared(payload)
    obs, action, sensors = twin_cell.reset_reads(env, shared)
    assert action.shape[0] == 1 and len(sensors)
    images, prompt = twin_cell.hold_reads(env, shared, obs, action, twin_cell.RENDER_EVERY + 1)
    assert prompt == twin_cell.droid_spec(payload)['instruction']
    assert images and all(np.asarray(image).ndim == 3 for image in images.values())
    assert twin_cell.task_binding(payload, env)['main'] == next(
        o['name'] for o in twin_cell.droid_spec(payload)['objects'] if o['role'] == 'main')
    assert twin_cell.movable_prefixes(payload, env)
    assert all(key is not None for spec, key, _ in twin_cell.planned_objects(payload, env) if spec.role != 'surface')


def test_articulated_reset_centre_is_read_with_links_as_authored_about_the_root():
    """close_drawer starts open (init_pos 0.3 m): its links, put back in the authored configuration about the
    root's reset pose, give the planned AABB's extent; the opening is recorded, not read as a displacement."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from tooling.physics.twin_cell import CapacityError, authored_configuration

    turn = Rotation.from_euler('z', 30, degrees=True)
    # world -> root (body 1), root -> drawers (2, 3); body 0 is another object and is left alone
    parents, children = [-1, -1, 1, 1], [0, 1, 2, 3]
    initial = np.array([[5., 5., 0., 0., 0., 0., 1.], [1., 0., 0., 0., 0., 0., 1.],
                        [1., .2, .5, 0., 0., 0., 1.], [1., .2, .2, 0., 0., 0., 1.]])
    current = initial.copy()
    current[2, 1] += .3                                              # the planned opening
    poses, opening = authored_configuration(parents, children, initial, current, [1, 2, 3])
    np.testing.assert_allclose(poses, initial, atol=1e-12)
    assert abs(opening-.3) < 1e-12
    # the same scene turned and moved as a whole: links come back about the root's current pose
    moved = current.copy()
    for body in (1, 2, 3):
        moved[body, :3] = turn.apply(current[body, :3])+[0., 1., 0.]
        moved[body, 3:] = (turn*Rotation.from_quat(current[body, 3:])).as_quat()
    root_carry = Rotation.from_quat(moved[1, 3:])
    poses, opening = authored_configuration(parents, children, initial, moved, [1, 2, 3])
    np.testing.assert_allclose(poses[2, :3], moved[1, :3]+root_carry.apply(initial[2, :3]-initial[1, :3]), atol=1e-12)
    np.testing.assert_allclose(poses[0], moved[0])
    assert abs(opening-.3) < 1e-12
    with pytest.raises(CapacityError):
        authored_configuration([-1, -1], [1, 2], initial, current, [1, 2])     # two roots: not one articulation


def test_ovrtx_ambient_term_follows_the_product_builder_and_settings():
    "OVRTX 0.5 authors the ambient term; 0.7 only under a REALM_OVRTX_SETTINGS line (legacy_look): r41's V-LIGHT."
    from realm.sim.presets import ovrtx_product_settings
    from tooling.physics.twin_cell import ovrtx_ambient_term

    assert ovrtx_ambient_term(True, [])
    assert not ovrtx_ambient_term(False, ovrtx_product_settings(raw='token omni:rtx:post:dlss:execMode=rtxaa'))
    assert ovrtx_ambient_term(False, ovrtx_product_settings(raw='legacy_look'))
