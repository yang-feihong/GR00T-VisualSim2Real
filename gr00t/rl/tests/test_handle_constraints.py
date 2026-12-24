"""Horizontal planning references and geometric axle rejection."""
from types import SimpleNamespace as NS
import pytest
import torch

from gr00t.rl.auto_open.handle_constraints import (
    horizontal_handle_reference, fingertip_axis_coverage,
)
from gr00t.rl.robot_control.motion_math import _axis_angle_quat


def test_horizontal_planning_reference_does_not_mutate_live_feedback_or_commands():
    q=_axis_angle_quat(torch.tensor([[1.,0.,0.]]),torch.tensor([.13825217]))
    bodies=torch.zeros(1,2,13);bodies[:,:,3]=1;bodies[:,1,3:7]=q
    fsm=NS(handle_body_idx=1,panel_body_idx=0,handle_joint_idx=1,
           handle_joint_axis_panel_local=torch.tensor([[1.,0.,0.]]))
    s=dict(door_body_state_w=bodies,door_joint_position=torch.tensor([[0.,.13825217,0.]]),
           ee_reference_cart_world=torch.tensor([[.1,.2,.3]]),gripper_position=torch.tensor([[-.157]]))
    ref=horizontal_handle_reference(fsm,s)
    torch.testing.assert_close(ref['door_body_state_w'][:,1,3:7],torch.tensor([[1.,0.,0.,0.]]))
    assert ref['door_joint_position'][0,1]==0
    assert s['door_joint_position'][0,1]>.13
    assert ref['ee_reference_cart_world'] is s['ee_reference_cart_world']
    assert ref['gripper_position'] is s['gripper_position']


def test_offline_scene_uses_zero_handle_with_authored_joint_axis(monkeypatch,tmp_path):
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    from gr00t.rl.scripts import offline_ee_search as offline
    from gr00t.rl.robot_control.motion_math import _quat_multiply
    asset=tmp_path/'door.usda'
    stage=Usd.Stage.CreateNew(str(asset))
    UsdGeom.Xform.Define(stage,'/Door')
    joint=UsdPhysics.RevoluteJoint.Define(stage,'/Door/door_panel/handle_joint')
    joint.CreateAxisAttr('Z')
    joint.CreateLocalRot0Attr(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0,1,0),90).GetQuat()))
    stage.GetRootLayer().Save()
    panel_q=_axis_angle_quat(torch.tensor([[0.,0.,1.]]),torch.tensor([.6]))[0]
    bodies=torch.zeros(3,13);bodies[:,3]=1;bodies[1,3:7]=panel_q
    turn=_axis_angle_quat(torch.tensor([[1.,0.,0.]]),torch.tensor([.3]))[0]
    bodies[2,3:7]=_quat_multiply(panel_q,turn)
    state=dict(door_body_state_w=bodies,door_joint_position=torch.tensor([.6,.3]),
               ee_goal_cart_world=torch.tensor([.4,.2,.8]))
    item=NS(state={key:value.numpy() for key,value in state.items()},
            provenance={'batch_scene_origin_m':[0.,0.,0.]},side='push')
    seen=[]
    def scene(env,controllers,reference,**kwargs):
        seen.append(reference)
        return NS()
    def lever(env,controllers,reference,geometry):
        seen.append(reference)
        return NS()
    monkeypatch.setattr(offline,'GraspScene',scene)
    monkeypatch.setattr(offline,'LeverSurfaces',NS(from_env=lever))
    monkeypatch.setattr(offline,'grouped_room_geometries',lambda *args:[])
    reference,*_=offline.prepare_batch([item],
        dict(scene_usd_path=str(asset),source_prim='/Door',center=[0.,0.,0.]),'cpu')
    assert seen[0] is reference and seen[1] is reference
    torch.testing.assert_close(reference['door_body_state_w'][0,2,3:7],panel_q)
    torch.testing.assert_close(reference['door_body_state_w'][0,1],bodies[1])
    assert reference['door_joint_position'][0,1]==0
    torch.testing.assert_close(reference['ee_goal_cart_world'][0],state['ee_goal_cart_world'])
    assert state['door_joint_position'][1]>.29


def test_only_fingertip_interval_not_pad_or_contact_points_decides_axle_coverage(monkeypatch):
    tips=torch.tensor([[.1,-.025,0.],[.1,.030,0.]],dtype=torch.float64)
    monkeypatch.setattr('gr00t.rl.auto_open.joint_grasp_endpoint._endpoint_tip_vertices',lambda model:(tips,tips))
    model=NS(pivot=torch.zeros(3,dtype=torch.float64),
             moving_pose=lambda a:torch.tensor([[1.,0.,0.,0.]],dtype=torch.float64).expand(len(a),-1))
    fsm=NS(joint_grasp_model=model,handle_body_idx=0,
           handle_axis_local=torch.tensor([[0.,1.,0.]]*3))
    body=torch.zeros(3,1,7);body[:,:,3]=1
    s=dict(ee_pos=torch.tensor([[0.,0.,0.],[0.,-.08,0.],[0.,.08,0.]]),
           ee_orn=torch.tensor([[1.,0.,0.,0.]]*3),door_body_state_w=body,
           gripper_position=torch.zeros(3,1))
    covers,bounds=fingertip_axis_coverage(fsm,s,torch.tensor([2,0,1]))
    assert covers.tolist()==[False,True,False]
    torch.testing.assert_close(bounds[1],torch.tensor([[-.025,.030]]*2,dtype=torch.float64))


@pytest.mark.parametrize('phase', [0,1])
def test_invalid_engaged_grasp_reuses_existing_grasp_planner(monkeypatch, phase):
    from gr00t.rl.tests.test_push_dagger import task_fixture
    task,fsm,planner,state,events=task_fixture(monkeypatch,phase,True,at_handle=False,latch=bool(phase))
    state['test_axis_coverage']=torch.tensor([True])
    state['test_pocket_occupied']=torch.tensor([True])
    task.resume(761,fsm,planner,state)
    assert events.count('plan_grasp')==1
    assert 'recover_handle' not in events
    assert 'plan_restore' not in events
    assert 'RESET_HANDLE' not in events
    assert 'approach' not in events
