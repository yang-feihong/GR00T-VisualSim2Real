"""Continuous handle-frame correction and geometric axle rejection."""
from types import SimpleNamespace as NS
import math
import pytest
import torch

from gr00t.rl.auto_open.handle_constraints import (
    aligned_handle_orientation, handle_orbit_orientations,
    horizontal_handle_reference, fingertip_axis_coverage,
)
from gr00t.rl.robot_control.motion_math import _axis_angle_quat, _quat_multiply
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


@pytest.mark.parametrize('motion', ['press', 'open', 'reset'])
@pytest.mark.parametrize('side', [-1., 1.])
def test_seed3_error_converges_while_orbit_rotates_without_command_jump(motion, side):
    # Actual seed3 takeover quaternions, with an independent mirrored branch.
    start=torch.tensor([[.0151737221,-.0139430035,.9994939566,.0242309552]],dtype=torch.float64)
    handle=torch.tensor([[.986055553,.152439401,.010199258,.065974087]],dtype=torch.float64)
    fsm=NS(handle_body_idx=0,handle_axis_local=torch.tensor([[0.,side,0.]],dtype=torch.float64))
    bodies=torch.cat((torch.zeros(1,3,dtype=torch.float64),handle),-1)[:,None]
    state={'door_body_state_w':bodies}
    target=aligned_handle_orientation(fsm,state,torch.tensor([0]),start)
    fraction=torch.linspace(0,1,121,dtype=torch.float64)[None]
    axis=torch.tensor([[1.,0.,0.]] if motion!='open' else [[0.,0.,1.]],dtype=torch.float64)
    angle=(-math.radians(17.576) if motion=='reset' else .4)*fraction
    turn=_axis_angle_quat(axis[:,None].expand(-1,121,-1),angle)
    path=handle_orbit_orientations(start,target,turn,fraction)
    lever=_quat_rotate(handle,torch.tensor([[0.,side,0.]],dtype=torch.float64))
    lever=lever/lever.norm(dim=-1,keepdim=True)
    ideal=_quat_rotate(turn,lever[:,None])
    width=_quat_rotate(path,torch.tensor([0.,1.,0.],dtype=torch.float64).expand(1,121,3))
    error=torch.acos((ideal*width).sum(-1).abs().clamp(0,1))
    torch.testing.assert_close(path[:,0],start,rtol=0,atol=0)
    assert math.degrees(float(error[0,0]))==pytest.approx(15.95569,abs=.001)
    assert error[0,-1]<1e-6
    assert (error[:,1:]-error[:,:-1]).max()<1e-7
    assert torch.minimum((path[:,1:]-path[:,:-1]).norm(dim=-1),
                         (path[:,1:]+path[:,:-1]).norm(dim=-1)).max()<.01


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


@pytest.mark.parametrize('motion', ['press', 'open', 'reset'])
def test_formal_fsm_paths_use_alignment_and_inherit_reference_zero(motion):
    from gr00t.rl.tests.test_handle_lock_routing import fixture
    fsm,state=fixture(n=3)
    rows=torch.tensor([2,0])
    state['door_body_state_w'][:,1,3:7]=torch.tensor([.986055553,.152439401,.010199258,.065974087])
    state['ee_reference_orn_quat_world'][:]=torch.tensor([.0151737221,-.0139430035,.9994939566,.0242309552])
    state['door_joint_position'][:,1]=.30676174
    fsm.release_return_steps=torch.full((3,),60,dtype=torch.int32)
    fsm.reset_handle_command_complete=torch.zeros(3,dtype=torch.bool)
    if motion=='press':
        fsm.begin_press_handle(state,rows)
        angle=fsm.turn_target_handle_angle[rows]-fsm.turn_start_handle_angle[rows]
        axis=fsm.turn_handle_axis_world[rows]
    elif motion=='open':
        state['door_latch_locked'][:]=False
        fsm.begin_handle_operation(state,rows)
        angle=state['ee_pos'].new_full((2,),.16-math.radians(1.472))
        axis=state['ee_pos'].new_tensor([[0.,0.,1.]]*2)
    else:
        fsm.begin_reset_handle(state,rows)
        angle=-state['door_joint_position'][rows,1]
        axis=fsm.handle_joint_axis_panel_local[rows]
    torch.testing.assert_close(fsm.turn_path.positions[rows,0],state['ee_reference_cart_world'][rows])
    torch.testing.assert_close(fsm.turn_path.orientations[rows,0],state['ee_reference_orn_quat_world'][rows])
    end=fsm.turn_path.length[rows].long()-1
    actual=_quat_rotate(fsm.turn_path.orientations[rows,end],torch.tensor([[0.,1.,0.]]*2))
    lever=_quat_rotate(state['door_body_state_w'][rows,1,3:7],fsm.handle_axis_local[rows])
    ideal=_quat_rotate(_axis_angle_quat(axis,angle),lever)
    torch.testing.assert_close(actual,ideal,atol=2e-6,rtol=2e-6)
    assert fsm.turn_path.length[1]==0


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
    assert 'plan_release_open' not in events
    assert 'RESET_HANDLE' not in events
    assert 'approach' not in events
