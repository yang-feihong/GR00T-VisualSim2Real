"""Native lock memory selects the necessary held-handle action."""
from types import SimpleNamespace as NS
import math
import pytest
import torch

from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
from gr00t.rl.scripts.doorman_auto_open import Stage
from gr00t.rl.robot_control.motion_targets import PaddedPathBank


def fixture(device='cpu', n=8, sign=1.):
    f=TensorDoorFSM.__new__(TensorDoorFSM)
    f.num_envs=n;f.device=torch.device(device);f.Stage=Stage
    f.stage=torch.full((n,),int(Stage.GRASP_HANDLE),device=device,dtype=torch.long)
    f.stage_steps=torch.zeros(n,device=device,dtype=torch.int32)
    f.mask=lambda stage:f.stage==int(stage)
    f.transition=lambda rows,stage:f.stage.index_fill_(0,rows,int(stage))
    f.record_acceptance=lambda *args,**kw:None
    f.hinge_idx=0;f.handle_joint_idx=1;f.latch_joint_idx=2
    f.handle_body_idx=1;f.panel_body_idx=0
    for name in ['turn_start_handle_angle','turn_start_hinge_angle','turn_target_handle_angle',
                 'turn_target_hinge_angle']:
        setattr(f,name,torch.zeros(n,device=device))
    for name in ['turn_handle_axis_world','turn_axle_world','turn_grasp_offset_world','hinge_world']:
        setattr(f,name,torch.zeros(n,3,device=device))
    f.turn_grasp_orientation=torch.zeros(n,4,device=device)
    f.turn_aligned_orientation=torch.zeros(n,4,device=device)
    f.handle_axis_local=torch.tensor([[0.,1.,0.]],device=device).repeat(n,1)
    f.hinge_axis_sign=torch.full((n,),sign,device=device)
    f.turn_gap_angle=torch.full((n,),.16,device=device)
    f.turn_gap_acceptance_angle=torch.full((n,),.08,device=device)
    f.press_handle_latch_threshold_m=torch.full((n,),.025,device=device)
    f.handle_joint_axis_panel_local=torch.tensor([1.,0.,0.],device=device).repeat(n,1)
    f.turn_path=PaddedPathBank(n,512,device)
    body=torch.zeros(n,2,7,device=device);body[:,:,3]=1;body[:,1,0]=1;body[:,1,2]=1
    root=torch.zeros(n,13,device=device);root[:,3]=1
    quat=torch.tensor([1.,0.,0.,0.],device=device).repeat(n,1)
    f.env=NS(dt=.02,get_goal_reference_origin=lambda:root[:,:3],
        get_goal_reference_quat=lambda:quat,get_goal_center_offset_local=lambda:root[:,:3]*0)
    command=torch.tensor([1.,-.1,1.],device=device).repeat(n,1)
    state=dict(root_states=root,door_body_state_w=body,door_joint_position=torch.zeros(n,3,device=device),
        door_latch_locked=torch.ones(n,device=device,dtype=torch.bool),
        ee_pos=command*1.02,ee_orn=quat,ee_goal_cart_world=command+.02,
        ee_goal_orn_quat_world=quat,ee_reference_cart_world=command,
        ee_reference_orn_quat_world=quat,ee_reference_valid=torch.ones(n,device=device,dtype=torch.bool))
    state['door_joint_position'][:,0]=math.radians(1.472)
    return f,state


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('sign',[1.,-1.])
def test_sparse_mixed_native_locks_open_without_recovery_and_inherit_full_path(device,sign):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    f,s=fixture(device,sign=sign)
    rows=torch.tensor([6,1,4],device=device)
    s['door_latch_locked'][[6,4]]=False  # Even with fully extended bolt.
    s['door_joint_position'][1,2]=.03  # Native locked state wins over retraction.
    s['door_joint_position'][4,1]=.3   # Already pressed before takeover.
    untouched=f.turn_path.positions.clone()
    f.begin_handle_operation(s,rows)
    opening=torch.tensor([6,4],device=device)
    assert f.stage[opening].tolist()==[int(Stage.OPEN_DOOR_WITH_HANDLE)]*2
    assert f.stage[1]==int(Stage.PRESS_HANDLE)
    assert f.handle_command_recovery.active.nonzero().flatten().tolist()==[1]
    torch.testing.assert_close(f.turn_path.positions[opening,0],s['ee_reference_cart_world'][opening])
    torch.testing.assert_close(f.turn_path.orientations[opening,0],s['ee_reference_orn_quat_world'][opening])
    length=f.turn_path.length[opening].long();last=f.turn_path.positions[opening,length-1]
    p=s['ee_reference_cart_world'][opening]
    # Remaining motion is the absolute planning angle minus actual progress;
    # no FK or measured-position waypoint, for either hinge direction.
    delta=sign*(.16-math.radians(1.472))
    expected=torch.stack((p[:,0]*math.cos(delta)-p[:,1]*math.sin(delta),
                          p[:,0]*math.sin(delta)+p[:,1]*math.cos(delta),p[:,2]),-1)
    torch.testing.assert_close(last,expected)
    torch.testing.assert_close(f.turn_path.positions[[0,2,3,5,7]],untouched[[0,2,3,5,7]])


def test_native_unlock_advances_press_even_when_bolt_returned_to_zero():
    f,s=fixture();f.stage[:]=int(Stage.PRESS_HANDLE)
    s['door_latch_locked'][[1,5]]=False
    s['door_joint_position'][2,2]=.03  # Retraction cannot override native locked.
    assert f.advance_press_handle(s).tolist()==[1,5]


def test_explicitly_unavailable_physical_lock_is_not_guessed_from_bolt():
    f,s=fixture();s['door_latch_locked']=None
    with pytest.raises(ValueError,match='latch state'):
        f.begin_handle_operation(s,torch.tensor([0]))


def test_unlock_during_recovery_cancels_only_unlocked_held_rows(monkeypatch):
    f,s=fixture()
    rows=torch.tensor([1,4,6]);f.begin_handle_operation(s,rows)
    # Large error deliberately cannot meet the pose-recovery tolerance.
    s['ee_pos']+=.2
    s['door_latch_locked'][[1,4]]=False
    monkeypatch.setattr('gr00t.rl.auto_open.joint_grasp_execution.handle_grasp_state',
        lambda f,s,r:(r!=4,None,None))
    done=f.advance_handle_recovery(s)
    assert done.tolist()==[1]
    assert f.stage[1]==int(Stage.OPEN_DOOR_WITH_HANDLE)
    assert f.handle_command_recovery.active[[1,4,6]].tolist()==[False,True,True]
    torch.testing.assert_close(f.turn_path.positions[1,0],s['ee_reference_cart_world'][1])


def test_locked_recovery_completion_builds_press_from_recovered_reference(monkeypatch):
    f,s=fixture();rows=torch.tensor([1,6]);f.begin_handle_operation(s,rows)
    monkeypatch.setattr('gr00t.rl.auto_open.joint_grasp_execution.handle_grasp_state',
        lambda f,s,r:(torch.ones(len(r),dtype=torch.bool),None,None))
    # Simulate convergence while the door really remains locked.
    p,q=f.handle_command_recovery.reference(rows,f.env)
    s['ee_pos'][rows]=p.float();s['ee_orn'][rows]=q.float()
    s['ee_goal_cart_world'][rows]=p.float()
    f.handle_command_recovery.command(rows,s,f.env)
    for _ in range(9):assert not len(f.advance_handle_recovery(s))
    assert f.advance_handle_recovery(s).tolist()==[1,6]
    assert not f.handle_command_recovery.active[rows].any()
    assert (f.stage[rows]==int(Stage.PRESS_HANDLE)).all()
    torch.testing.assert_close(f.turn_path.positions[rows,0],p.float())


def test_grasp_completion_routes_and_emits_one_plan_per_stage(monkeypatch):
    f,s=fixture();rows=torch.tensor([1,4,6]);s['door_latch_locked'][[1,6]]=False
    f.terminal_stage=None;f.through_motion_ready=torch.zeros(8,dtype=torch.bool)
    f.through_trajectory=NS(length=torch.zeros(8,dtype=torch.long))
    f.update_control_joint_velocity=lambda state:None
    empty=torch.empty(0,dtype=torch.long)
    for name in ['advance_pass_through_doorway','advance_push_panel_open','advance_advance_to_next_push_station',
        'advance_stow_arm_after_push','advance_move_to_panel_standoff','advance_move_to_panel_station',
        'advance_pry_door_open','advance_insert_into_door_gap','advance_follow_wall_to_panel',
        'advance_move_to_gap_station','advance_stow_arm_and_close_gripper','advance_release_handle',
        'advance_reset_handle','advance_open_door_with_handle','advance_approach_handle','apply_timeouts']:
        setattr(f,name,lambda *args:empty)
    f.advance_joint_grasp=lambda state:rows
    events=f.advance(s,finger_clearance=torch.ones(8))
    assert events['press_handle_plan'].tolist()==[4]
    assert events['push_pull_plan'].tolist()==[1,6]
    assert not hasattr(f,'handle_command_recovery')  # Ordinary grasp does not add a takeover recovery.
