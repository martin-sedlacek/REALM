"""Actual Warp reduction kernels used inside Newton's CUDA graphs; CPU reference."""
from __future__ import annotations

import numpy as np
import pytest


def test_monitor_preserves_state_and_accumulates_integration_failures():
    wp = pytest.importorskip('warp')
    pytest.importorskip('newton')
    from realm.sim.newton_monitor import _sample

    poses = np.array([[0,0,1,0,0,0,1],[0,0,.7,0,0,0,1],[0,0,1,0,0,0,1]],np.float32)
    velocity = np.array([[2,0,0,0,0,0],[10,0,0,0,0,0],[99,0,0,0,0,0]],np.float32)
    pose = wp.array(poses,dtype=wp.transform,device='cpu')
    vel = wp.array(velocity,dtype=wp.spatial_vector,device='cpu')
    objects = wp.array([1,1,0],dtype=int,device='cpu')
    initial = wp.array([1,1,1],dtype=float,device='cpu')
    peaks=wp.zeros(3,dtype=float,device='cpu');invalid=wp.zeros(3,dtype=int,device='cpu')
    ticks=wp.zeros(1,dtype=int,device='cpu')
    inputs=[pose,vel,objects,initial,peaks,invalid,ticks]
    wp.launch(_sample,3,inputs=inputs,device='cpu')
    np.testing.assert_array_equal(peaks.numpy(),[2,0,0])  # fallen object and robot excluded from speed gate
    np.testing.assert_array_equal(pose.numpy(),poses)
    np.testing.assert_array_equal(vel.numpy(),velocity)
    poses[0,3:]=0
    pose.assign(poses)
    wp.launch(_sample,3,inputs=inputs,device='cpu')
    poses[0,6]=1
    pose.assign(poses)
    wp.launch(_sample,3,inputs=inputs,device='cpu')
    np.testing.assert_array_equal(invalid.numpy(),[1,0,0])  # invalid quaternion persists after recovery
    assert int(ticks.numpy()[0])==3


def test_monitor_reports_bodies_written_into_contact_at_the_first_step_only():
    # 2026-11-14: a transferred V-SC can was written 41 mm inside a YAM_crank_bimanual_aligned_pd_control finger and left at
    # 1.59 m/s; the speed gate named an "ejection", the cause was the placement.
    wp = pytest.importorskip('warp')
    pytest.importorskip('newton')
    from realm.sim.newton_monitor import _spawn_contacts

    pose = wp.array(np.array([[0,0,1,0,0,0,1],[1,0,0,0,0,0,1],[5,5,5,0,0,0,1]],np.float32),dtype=wp.transform,device='cpu')
    shape_body = wp.array([0,1,2,-1],dtype=int,device='cpu')
    # contact 0: body 0 (point at world z=0.99) 10 mm inside the static world shape (point z=1.0, normal +z from 0 to 1)
    # contact 1: bodies 0 and 1, separated by 5 mm; contact 2 is past the valid count and must be ignored
    count = wp.array([2],dtype=int,device='cpu')
    shape0 = wp.array([0,0,2],dtype=int,device='cpu'); shape1 = wp.array([3,1,3],dtype=int,device='cpu')
    point0 = wp.array(np.array([[0,0,-.01],[.5,0,0],[0,0,0]],np.float32),dtype=wp.vec3,device='cpu')
    point1 = wp.array(np.array([[0,0,1.],[-.495,0,1.],[0,0,9.]],np.float32),dtype=wp.vec3,device='cpu')
    normal = wp.array(np.array([[0,0,-1],[1,0,0],[0,0,-1]],np.float32),dtype=wp.vec3,device='cpu')
    margin = wp.zeros(3,dtype=float,device='cpu')
    ticks = wp.zeros(1,dtype=int,device='cpu')
    depth = wp.full(3,-1e30,dtype=float,device='cpu'); partner = wp.full(3,-2,dtype=int,device='cpu')
    inputs=[pose,shape_body,count,shape0,shape1,point0,point1,normal,margin,margin,ticks,depth,partner]
    wp.launch(_spawn_contacts,3,inputs=inputs,device='cpu')
    np.testing.assert_allclose(depth.numpy()[:2],[0.01,-0.005],atol=1e-6)
    assert depth.numpy()[2] < -1e29 and partner.numpy().tolist() == [-1,0,-2]
    ticks.assign([1])                                    # later steps never overwrite the spawn record
    point0.assign(np.array([[0,0,-.5],[.5,0,0],[0,0,0]],np.float32))
    wp.launch(_spawn_contacts,3,inputs=inputs,device='cpu')
    np.testing.assert_allclose(depth.numpy()[:2],[0.01,-0.005],atol=1e-6)


def test_cooked_collision_bounds_ignore_visuals_and_follow_rotated_scaled_meshes():
    wp = pytest.importorskip('warp')
    newton = pytest.importorskip('newton')
    from tooling.physics.twin_cell import collision_bounds

    builder = newton.ModelBuilder()
    box_pose = wp.transform(wp.vec3(1,2,3), wp.quat_from_axis_angle(wp.vec3(0,0,1),.4))
    mesh_pose = wp.transform(wp.vec3(-.3,.2,1), wp.quat_from_axis_angle(wp.vec3(0,1,0),.7))
    b0=builder.add_body(xform=box_pose)
    b1=builder.add_body(xform=mesh_pose)
    local=wp.transform(wp.vec3(.1,.2,.3),wp.quat_from_axis_angle(wp.vec3(1,0,0),.2))
    builder.add_shape_box(body=b0,xform=local,hx=.2,hy=.1,hz=.05)
    builder.add_shape_box(body=b0,xform=wp.transform(wp.vec3(0,0,-100),wp.quat_identity()),
                          hx=10,hy=10,hz=10,cfg=builder.ShapeConfig(has_shape_collision=False))
    vertices=np.array([[0,0,0],[2,0,0],[0,2,0],[0,0,2]],np.float32)
    faces=np.array([0,2,1,0,1,3,0,3,2,1,2,3],np.int32)
    builder.add_shape_mesh(body=b1,mesh=newton.Mesh(vertices,faces,compute_inertia=False),scale=(1.,.5,2.))
    model=builder.finalize(device='cpu')
    lo,hi=collision_bounds(model,model.state())
    corners=np.array([[x,y,z] for x in [-.2,.2] for y in [-.1,.1] for z in [-.05,.05]])
    transform=wp.transform_multiply(box_pose,local)
    box=np.array([list(wp.transform_point(transform,wp.vec3(*point))) for point in corners])
    mesh=np.array([list(wp.transform_point(mesh_pose,wp.vec3(*point))) for point in vertices*[1.,.5,2.]])
    np.testing.assert_allclose(lo,[box.min(0),mesh.min(0)],atol=1e-6)
    np.testing.assert_allclose(hi,[box.max(0),mesh.max(0)],atol=1e-6)
