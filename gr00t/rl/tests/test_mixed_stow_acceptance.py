"""Real stow advancement/diagnostics with sparse, simultaneously mixed stages."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
from gr00t.rl.scripts.doorman_auto_open import Stage

@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('lock_source', ['native', 'doorman'])
@pytest.mark.parametrize('initial_count,pull_count',[(5,1),(1,5),(2,2),(6,0),(0,6)])
def test_mixed_stow_vector_thresholds_keep_owner_and_stage(device,lock_source,initial_count,pull_count):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    fsm=TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.device=torch.device(device);fsm.Stage=Stage;fsm.num_envs=9;fsm.pull_door=True
    fsm.terminal_stage=Stage.PASS_THROUGH_DOORWAY
    fsm.stage=torch.full((9,),int(Stage.PRESS_HANDLE),device=device,dtype=torch.int64)
    selected=torch.tensor([0,2,3,5,6,8],device=device)[:initial_count+pull_count]
    fsm.stage[selected[:initial_count]]=int(Stage.STOW_ARM_AND_CLOSE_GRIPPER)
    fsm.stage[selected[initial_count:]]=int(Stage.STOW_ARM_AFTER_PULL)
    original_stage=fsm.stage.clone()
    fsm.release_restore_path=SimpleNamespace(length=torch.arange(9,device=device,dtype=torch.int32)*7+50, complete=lambda rows:torch.ones(len(rows),device=device,dtype=torch.bool))
    thresholds=fsm.release_restore_path.length.clamp_min(50).long()
    fsm.stage_steps=thresholds.clone().to(torch.int32)
    fsm.stage_steps[selected[0]]-=1  # A row below its own threshold must not complete.
    original_steps=fsm.stage_steps.clone()
    fsm.stage_visit=torch.ones((9,max(Stage)+1),device=device,dtype=torch.int32)
    fsm._acceptance={}
    fsm.q_closed=torch.zeros(9,device=device)
    fsm.release_endpoint_world=torch.zeros(9,3,device=device)
    fsm.release_endpoint_quat=torch.tensor([1.,0.,0.,0.],device=device).expand(9,-1).clone()
    fsm.release_stable_steps=torch.full((9,),9,device=device,dtype=torch.int32)
    def physical(state,rows):
        passed=torch.ones(len(rows),device=device,dtype=torch.bool)
        return passed,{'physical_vector':(passed,passed.float(),'>=',torch.full((len(rows),),.5,device=device))}
    fsm._terminal_physical_conditions=physical
    fsm.arm_stability=SimpleNamespace(update=lambda state,rows:(torch.ones(len(rows),device=device,dtype=torch.bool),None,None))
    arrivals={'follow':[],'gap':[]}
    def arrive(kind,target,rows):
        arrivals[kind]=rows.cpu().tolist();fsm.stage[rows]=int(target)
    fsm.begin_follow_wall_to_panel=lambda state,rows:arrive('follow',Stage.FOLLOW_WALL_TO_PANEL,rows)
    fsm.begin_move_to_gap_station=lambda state,rows:arrive('gap',Stage.MOVE_TO_GAP_STATION,rows)
    state={'ee_pos':fsm.release_endpoint_world.clone(),'ee_orn':fsm.release_endpoint_quat.clone(),'gripper_position':torch.zeros(9,1,device=device)}
    unlocked = torch.arange(9, device=device) % 2 == 0
    if lock_source == 'native':
        state['door_latch_locked'] = ~unlocked
    else:
        fsm.latch_joint_idx = 2
        fsm.press_handle_latch_threshold_m = torch.full((9,), .02, device=device)
        state['door_joint_position'] = torch.zeros(9, 3, device=device)
        state['door_joint_position'][unlocked, 2] = .03
    completed=fsm.advance_stow_arm_and_close_gripper(state)
    expected=selected[1:]
    expected_gap=expected[(original_stage[expected]==int(Stage.STOW_ARM_AND_CLOSE_GRIPPER)) & unlocked[expected]].cpu().tolist()
    expected_follow=expected[original_stage[expected]==int(Stage.STOW_ARM_AFTER_PULL)].cpu().tolist()
    assert arrivals=={'follow':expected_follow,'gap':expected_gap}
    assert completed.cpu().tolist()==expected_gap
    for row in selected.cpu().tolist():
        stage=int(original_stage[row]);report=fsm.acceptance_diagnostics(row,stage)
        assert report['minimum_stage_steps']['threshold']==float(thresholds[row])
        assert report['minimum_stage_steps']['current']==bool(original_steps[row]>=thresholds[row])
        assert report['physical_vector']['threshold']==.5
        assert report['physical_vector']['current']
        if stage == int(Stage.STOW_ARM_AND_CLOSE_GRIPPER):
            assert report['door_unlocked']['current'] == bool(unlocked[row])
            if not unlocked[row]:
                assert fsm.release_stable_steps[row] == 0
    ignored=torch.tensor([i for i in range(9)if i not in selected.cpu().tolist()],device=device,dtype=torch.long)
    assert torch.equal(fsm.stage_steps[ignored],original_steps[ignored])
    for entry in fsm._acceptance.values():assert not entry['updated'][ignored].any()
