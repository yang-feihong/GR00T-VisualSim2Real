"""Release and retraction execute one admitted path in one FSM visit."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
from gr00t.rl.robot_control.motion_targets import PaddedPathBank
from gr00t.rl.scripts.doorman_auto_open import Stage


def release_fixture():
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage = Stage
    fsm.device = torch.device('cpu')
    fsm.handle_unlocked = lambda state, rows: torch.ones(len(rows), dtype=torch.bool)
    fsm.stage = torch.tensor([int(Stage.STOW_ARM_AND_CLOSE_GRIPPER), int(Stage.PRESS_HANDLE),
                              int(Stage.STOW_ARM_AND_CLOSE_GRIPPER)])
    fsm.release_restore_path = PaddedPathBank(3, 6, 'cpu')
    p = torch.zeros(3, 6, 3)
    p[:, 3:, 0] = torch.tensor([.01, .02, .03])
    q = torch.zeros(3, 6, 4); q[..., 0] = 1
    fsm.release_restore_path.install_tensor(torch.arange(3), p, q, torch.full((3,), 6))
    fsm.release_restore_aperture_path = torch.tensor([[0., -.1, -.2, -.2, -.1, 0.]]).expand(3, -1).clone()
    fsm.release_handoff = torch.full((3,), 2, dtype=torch.long)
    fsm._base_hold_command = lambda *args: None
    commands = []
    fsm.arm_pose_target = lambda rows, p, q, buffers, **kwargs: commands.append(('arm', rows.clone(), p.clone(), q.clone()))
    fsm.gripper_target = lambda rows, a, buffers: commands.append(('jaw', rows.clone(), a.clone()))
    return fsm, commands


@pytest.mark.parametrize('lag', [0., float('nan')])
def test_opening_wait_and_withdrawal_share_one_state_and_continuous_path(lag):
    fsm, commands = release_fixture()
    original_stage = fsm.stage.clone()
    state = {'gripper_position': torch.tensor([[lag], [0.], [-.2]]),
             'release_interval_blocking_handle_contacts': torch.ones(3, 2, dtype=torch.bool)}
    for _ in range(3):
        fsm.command_stow_arm_and_close_gripper(state, None)
    assert fsm.release_restore_path.index.tolist() == [2, 0, 3]
    assert fsm.release_opening_mask().tolist() == [True, False, False]
    # Row 0 keeps the last stationary release command while row 2 withdraws.
    fsm.command_stow_arm_and_close_gripper(state, None)
    jaw = commands[-2]; arm = commands[-1]
    assert arm[1].tolist() == [0, 2]
    torch.testing.assert_close(arm[2][:, 0], torch.tensor([0., .01]))
    torch.testing.assert_close(jaw[2], torch.tensor([-.2, -.2]))
    assert fsm.release_restore_path.index.tolist() == [2, 0, 4]
    state['gripper_position'][0] = -.2
    fsm.command_stow_arm_and_close_gripper(state, None)
    assert fsm.release_restore_path.index.tolist() == [3, 0, 5]
    fsm.command_stow_arm_and_close_gripper(state, None)
    assert commands[-1][2][0, 0] == pytest.approx(.01)
    assert not fsm.release_opening_mask().any()
    assert torch.equal(fsm.stage, original_stage)
    assert not hasattr(Stage, 'RELEASE_HANDLE')
    assert not hasattr(fsm, 'release_restore_ready')


def test_elapsed_wait_cannot_complete_an_unfinished_release_stow_path():
    fsm, _ = release_fixture()
    fsm.stage_steps = torch.full((3,), 500)
    fsm.arm_stability = SimpleNamespace(update=lambda s, r: (torch.ones(len(r), dtype=torch.bool), None, None))
    fsm.q_closed = torch.zeros(3)
    fsm.release_endpoint_world = torch.zeros(3, 3)
    fsm.release_endpoint_quat = torch.tensor([[1., 0., 0., 0.]]).expand(3, -1)
    fsm.release_stable_steps = torch.full((3,), 9)
    fsm._terminal_physical_conditions = lambda s, r: (torch.ones(len(r), dtype=torch.bool), {})
    fsm.record_acceptance = lambda *a, **kw: None
    state = dict(gripper_position=torch.zeros(3, 1), ee_pos=fsm.release_endpoint_world,
                 ee_orn=fsm.release_endpoint_quat)
    assert not fsm.advance_stow_arm_and_close_gripper(state).numel()
    assert fsm.release_stable_steps.tolist() == [0, 9, 0]


def test_merged_stage_keeps_release_prefix_and_original_departure_contact_clock():
    from gr00t.rl.data_collection.door_acceptance import _handle_stow_contact_frames
    legacy = ['RELEASE_HANDLE'] * 80 + ['STOW_ARM_AND_CLOSE_GRIPPER'] * 80
    merged = ['STOW_ARM_AND_CLOSE_GRIPPER'] * 160
    opening = [True] * 80 + [False] * 80
    old_allowed = set(range(80)) | _handle_stow_contact_frames(legacy)
    assert _handle_stow_contact_frames(merged, opening) == old_allowed
    assert 129 in old_allowed and 130 not in old_allowed


def test_takeover_release_completion_waits_for_redispatch_instead_of_moving_base():
    fsm,_=release_fixture()
    fsm.stage_steps=torch.full((3,),500)
    fsm.release_restore_path.index[:]=6
    fsm.arm_stability=SimpleNamespace(update=lambda s,r:(torch.ones(len(r),dtype=torch.bool),None,None))
    fsm.q_closed=torch.zeros(3)
    fsm.release_endpoint_world=torch.zeros(3,3)
    fsm.release_endpoint_quat=torch.tensor([[1.,0.,0.,0.]]).expand(3,-1)
    fsm.release_stable_steps=torch.full((3,),9)
    fsm.dagger_cleanup_pending=torch.tensor([True,False,False])
    fsm._terminal_physical_conditions=lambda s,r:(torch.ones(len(r),dtype=torch.bool),{})
    fsm.record_acceptance=lambda *a,**k:None
    fsm.terminal_stage=Stage.PASS_THROUGH_DOORWAY
    moved=[]
    fsm.begin_move_to_panel_station=lambda s,r:moved.extend(r.tolist())
    state=dict(gripper_position=torch.zeros(3,1),ee_pos=fsm.release_endpoint_world,
               ee_orn=fsm.release_endpoint_quat)
    fsm.advance_stow_arm_and_close_gripper(state)
    assert moved==[2]
    assert fsm.stage[0].item()==int(Stage.STOW_ARM_AND_CLOSE_GRIPPER)
    assert fsm.release_stable_steps[0].item()==10


def test_only_locked_dagger_reapproach_can_finish_stow_without_unlock():
    fsm,_=release_fixture()
    fsm.stage_steps=torch.full((3,),500)
    fsm.release_restore_path.index[:]=6
    fsm.arm_stability=SimpleNamespace(update=lambda s,r:(torch.ones(len(r),dtype=torch.bool),None,None))
    fsm.q_closed=torch.zeros(3)
    fsm.release_endpoint_world=torch.zeros(3,3)
    fsm.release_endpoint_quat=torch.tensor([[1.,0.,0.,0.]]).expand(3,-1)
    fsm.release_stable_steps=torch.full((3,),9)
    fsm.dagger_cleanup_pending=torch.tensor([True,False,True])
    fsm.dagger_reapproach_pending=torch.tensor([True,False,False])
    fsm._terminal_physical_conditions=lambda s,r:(torch.ones(len(r),dtype=torch.bool),{})
    fsm.handle_unlocked=lambda s,r:torch.zeros(len(r),dtype=torch.bool)
    fsm.record_acceptance=lambda *a,**k:None
    fsm.begin_move_to_panel_station=lambda *a:pytest.fail('withdrawal must not start panel motion')
    state=dict(gripper_position=torch.zeros(3,1),ee_pos=fsm.release_endpoint_world,
               ee_orn=fsm.release_endpoint_quat)
    fsm.advance_stow_arm_and_close_gripper(state)
    assert fsm.release_stable_steps.tolist()==[10,9,0]
    # The exception still requires the actual arm/gripper to finish.
    fsm.release_stable_steps[0]=9
    state['gripper_position'][0]=-.1
    fsm.advance_stow_arm_and_close_gripper(state)
    assert fsm.release_stable_steps[0]==0
