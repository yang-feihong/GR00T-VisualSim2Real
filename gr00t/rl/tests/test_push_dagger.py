"""Push takeover decisions, single model visits, and preservation of useful state."""
from enum import IntEnum
from types import SimpleNamespace as NS
import math

import pytest
import torch

from gr00t.rl.data_collection.dagger_schedule import StageSchedule
from gr00t.rl.data_collection.dagger import validate_dagger_task
from gr00t.rl.auto_open.dagger_takeover import PushTakeover
from gr00t.rl.auto_open.dagger_panel import enough_progress
from gr00t.rl.auto_open.dagger_contacts import unexpected_contacts


def test_reached_stage_keeps_its_model_window_when_door_angle_regresses():
    schedule = StageSchedule(7, .02, start_mode='model', model_seconds=(10., 10.))
    assert schedule.update(0, 0)[0]
    assert schedule.update(1, 10)[0]
    deadline = schedule.deadline
    assert schedule.update(0, 20) == (True, None)
    assert schedule.stage == 0 and schedule.deadline == deadline
    assert schedule.used == [True, False, False]
    assert schedule.update(0, deadline) == (False, 'timer')
    assert schedule.update(1, deadline + 1)==(True,'model_start')
    assert schedule.update(2, deadline + 2)==(True,None)
    assert schedule.stage == 1 and schedule.used == [True, True, False]


@pytest.mark.parametrize('camera_mode',['none','dual'])
@pytest.mark.parametrize('mode',['SYNC','RTC'])
def test_factory_supports_canonical_and_video_recording_with_live_inference_cameras(
        monkeypatch,tmp_path,camera_mode,mode):
    import argparse
    from gr00t.rl.data_collection.dagger import add_dagger_arguments,create_dagger
    parser=argparse.ArgumentParser();add_dagger_arguments(parser)
    args=parser.parse_args(['--dagger','--dagger_mode',mode])
    args.collection_camera_mode=camera_mode;args.disable_rgb_cameras=False
    args.output_dir=tmp_path;args.dataset_dir=tmp_path/'shards'
    args.task_kind='door';args.door_motion='push'
    captured={}
    def factory(runner,seeds,**options):captured.update(options);return 'session'
    monkeypatch.setattr('gr00t.rl.auto_open.dagger_session.PushDaggerSession',factory)
    assert create_dagger(args,object(),[0,1])=='session'
    assert captured['mode']==mode and captured['dataset_root']==args.dataset_dir


@pytest.mark.parametrize('camera_mode,disabled',[('none',True),('dual',True),('six',False)])
def test_factory_rejects_missing_or_unsupported_inference_cameras(camera_mode,disabled):
    from gr00t.rl.data_collection.dagger import create_dagger
    args=NS(dagger=True,task_kind='door',door_motion='push',
        collection_camera_mode=camera_mode,disable_rgb_cameras=disabled)
    with pytest.raises(ValueError,match='inference cameras'):
        create_dagger(args,object(),[0])


class Stage(IntEnum):
    APPROACH_HANDLE=1; GRASP_HANDLE=5; PRESS_HANDLE=6; OPEN_DOOR_WITH_HANDLE=7
    RESET_HANDLE=8; STOW_ARM_AND_CLOSE_GRIPPER=11
    MOVE_TO_PANEL_STATION=12; MOVE_TO_PANEL_STANDOFF=13; PUSH_PANEL_OPEN=14
    PASS_THROUGH_DOORWAY=17; SUCCESS=18; FAILURE=19


def test_model_language_uses_live_lock_and_handle_station_in_selected_row_order():
    task=PushTakeover(range(4),.1,.2,lambda event:None)
    fsm=NS(handle_unlocked=lambda state,rows:~state['door_latch_locked'][rows])
    station=torch.tensor([False,True,False,False])
    checked=[]
    def handle_station(fsm,state,rows):
        checked.append(rows.tolist())
        return station[rows]
    task.handle_station=handle_station
    state={'door_latch_locked':torch.tensor([True,True,False,True])}
    rows=torch.tensor([2,1,0])
    assert task.instructions(fsm,state,rows)==[
        'Enter the room','Open the door','Approach the door handle']
    assert checked==[[1,0]]  # Unlocked doors never require a handle station.
    station[0]=True
    state['door_latch_locked'][1]=False
    assert task.instructions(fsm,state,rows)==[
        'Enter the room','Enter the room','Open the door']
    assert checked[-1]==[0]


def test_each_stage_has_one_model_interval_then_expert_finishes():
    schedule=StageSchedule(7,.02,start_mode='model',model_seconds=(.1,.1))
    for phase,start in enumerate((0,20,40)):
        assert schedule.update(phase,start)[0]
        assert schedule.update(phase,start+4)[0]
        assert schedule.update(phase,start+5)==(False,'timer')
        assert not schedule.update(phase,start+500)[0]
    assert schedule.used==[True,True,True]


def test_model_visit_ignores_live_milestones_until_its_timer_ends():
    s=StageSchedule(1,.02,start_mode='expert',expert_seconds=(.1,.1),model_seconds=(.2,.2))
    assert not s.update(0,0)[0]
    assert s.update(0,5)==(True,'model_start')
    assert s.update(1,10)==(True,None)
    assert s.deadline==15 and s.stage==0
    assert s.update(2,18)==(False,'expert_stage_start')
    assert s.update(2,23)==(True,'model_start')
    assert s.deadline==33
    assert s.update(3,24)==(True,None)
    assert s.update(3,33)==(False,'complete')


def test_model_complete_in_same_stage_returns_to_expert_without_reusing_the_visit():
    schedule=StageSchedule(1,.02,start_mode='model',model_seconds=(10.,10.))
    assert schedule.update(0,0)[0]
    assert schedule.update(0,1,model_complete=True)==(False,'model_complete')
    assert not schedule.update(0,2)[0]
    assert schedule.used[0]


@pytest.mark.parametrize('start_mode',['model','expert'])
@pytest.mark.parametrize('cause',['model_complete','timer','collision'])
def test_visit_end_at_new_stage_uses_the_new_stage_start_policy(start_mode,cause):
    schedule=StageSchedule(1,.02,start_mode=start_mode,expert_seconds=(.1,.1),
                           model_seconds=(10.,10.))
    schedule.update(0,0)
    assert schedule.update(0,5)[0]
    flags={} if cause=='timer' else {cause:True}
    if cause=='timer':schedule.deadline=6
    active,reason=schedule.update(1,6,**flags)
    assert active==(start_mode=='model')
    assert reason==('model_start' if active else 'expert_stage_start')
    assert schedule.used[1]==active


def test_collision_ends_visit_including_at_stage_boundary():
    s=StageSchedule(1,.02,start_mode='model',model_seconds=(10.,10.))
    assert s.update(0,0)[0]
    assert s.update(1,1,collision=True)==(True,'model_start')
    assert s.update(1,2,collision=True)==(False,'collision')
    assert not s.update(1,100)[0]
    assert s.used==[True,True,False]
    assert s.update(2,101)[0]
    assert s.update(1,102)[0]  # The current phase-3 visit survives a door-angle dip.
    assert s.stage == 2 and s.used == [True, True, True]
    assert s.update(1,103,collision=True) == (False, 'collision')
    assert not s.update(1,104)[0] and not s.update(2,105)[0]


def test_expert_can_complete_stage_before_scheduled_model_visit():
    s=StageSchedule(1,.02,start_mode='expert',expert_seconds=(1.,1.))
    assert not s.update(0,0)[0]
    assert not s.update(1,5)[0]
    assert not s.used[0]
    assert s.update(1,55)[0]


@pytest.mark.parametrize('task,motion',[('pick_external','push'),('pick_basket','push'),('door','pull')])
def test_other_dagger_entries_are_explicitly_unsupported(task,motion):
    with pytest.raises(ValueError,match='push-door'):
        validate_dagger_task(NS(dagger=True,task_kind=task,door_motion=motion))
    validate_dagger_task(NS(dagger=False,task_kind=task,door_motion=motion))


def task_fixture(monkeypatch, phase, held, at_handle=True, latch=False):
    monkeypatch.setattr('gr00t.rl.auto_open.handle_constraints.fingertip_axis_coverage',
        lambda f,s,rr:(s.get('test_axis_coverage',torch.zeros(f.num_envs,dtype=torch.bool))[rr],
                        torch.zeros(len(rr),2,2)))
    events=[]
    fsm=NS(num_envs=1,device='cpu',Stage=Stage,stage=torch.tensor([1]),
        through_arm_only=torch.zeros(1,dtype=torch.bool),
        panel_contact_plan_valid=torch.tensor([False]),base_hold_nominal_xy=torch.zeros(1,2),
        base_hold_nominal_yaw=torch.zeros(1),handle_joint_idx=1,hinge_idx=0,latch_joint_idx=2,
        press_handle_latch_threshold_m=torch.tensor([.005]),
        turn_target_hinge_angle=torch.zeros(1),turn_gap_angle=torch.tensor([.1]),
        turn_gap_acceptance_angle=torch.tensor([.08]))
    state=dict(handle_finger_contact_forces_w=torch.tensor([[[0.,0.,5. if held else 0.],[0.,0.,0.]]]),
               door_latch_locked=torch.tensor([not latch]),
               root_states=torch.tensor([[0.,0.,.5,1.,0.,0.,0.]]),
               door_joint_position=torch.tensor([[.1 if phase else .02,.3,.01 if latch else 0.]]))
    def transition(rows,stage):
        fsm.stage[rows]=int(stage);events.append(stage.name)
    fsm.transition=transition
    def press(state,rows):
        fsm.turn_target_hinge_angle[rows]=fsm.turn_gap_angle[rows]
        transition(rows,Stage.PRESS_HANDLE)
    fsm.begin_press_handle=press
    from types import MethodType
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    fsm.handle_unlocked=MethodType(TensorDoorFSM.handle_unlocked,fsm)
    fsm.begin_handle_operation=MethodType(TensorDoorFSM.begin_handle_operation,fsm)
    fsm._initialize_handle_turn=lambda state,rows:None
    fsm.hinge_axis_sign=torch.ones(1)
    fsm._begin_handle_recovery=lambda state,rows,stage:(events.append('recover_handle')
        if stage==Stage.PRESS_HANDLE else transition(rows,stage))
    fsm.begin_open_door_with_handle=lambda state,rows:transition(rows,Stage.OPEN_DOOR_WITH_HANDLE)
    fsm.begin_reset_handle=lambda state,rows,**kwargs:transition(rows,Stage.RESET_HANDLE)
    fsm.begin_pass_through_doorway=lambda rows:transition(rows,Stage.PASS_THROUGH_DOORWAY)
    def middle(rows):
        fsm.through_arm_only[rows]=True
        transition(rows,Stage.PASS_THROUGH_DOORWAY)
        events.append("middle_preset")
    fsm.begin_middle_after_crossing=middle
    planner=NS(execute_plan=lambda method,fsm,state,rows:events.append(method))
    task=PushTakeover([7],math.radians(5),math.radians(15),lambda row:None)
    task.objective=lambda fsm,state:phase
    task.handle_station=lambda fsm,state,rows,**kwargs:torch.tensor([at_handle])
    task.panel_base=lambda fsm,state,rows:dict(ready=torch.ones(len(rows),dtype=torch.bool),
                                             fits=torch.ones(len(rows),dtype=torch.bool))
    task._approach=lambda *args:events.append('approach')
    task._stowed=lambda f,s,r:torch.ones(len(r),dtype=torch.bool)
    monkeypatch.setattr('gr00t.rl.auto_open.joint_grasp_execution.handle_grasp_state',
                        lambda *args:(torch.tensor([held]),None,None))
    def cleanup_state(fsm,state,rows):
        from gr00t.rl.auto_open.grasp_geometry import handle_contact_bearing
        forces=state.get('handle_finger_contact_forces_w',torch.zeros(fsm.num_envs,2,3))
        occupied=state.get('test_pocket_occupied',torch.zeros(fsm.num_envs,dtype=torch.bool))
        return handle_contact_bearing(forces[rows]).any(-1),occupied[rows]
    monkeypatch.setattr('gr00t.rl.auto_open.joint_grasp_execution.handle_cleanup_state',cleanup_state)
    return task,fsm,planner,state,events


def test_reentry_replans_complete_release_stow_from_current_state(monkeypatch):
    from types import MethodType
    from gr00t.rl.auto_open.tensor_stage_planning import GPUStagePlanningMixin
    from gr00t.rl.robot_control.motion_targets import PaddedPathBank
    task,fsm,planner,state,events=task_fixture(monkeypatch,1,False)
    fsm.stage_steps=torch.zeros(1,dtype=torch.long)
    fsm.release_restore_path=PaddedPathBank(1,4,'cpu')
    fsm.release_restore_path.length[:]=4
    fsm.release_restore_path.index[:]=2
    fsm.stage[:]=int(Stage.STOW_ARM_AND_CLOSE_GRIPPER)
    def new_restore(f,s,r):
        if not len(r):return
        events.append(('new_restore',s['door_joint_position'][r].clone()))
        f.release_restore_path.length[r]=3
        f.transition(r,Stage.STOW_ARM_AND_CLOSE_GRIPPER)
    planner._plan_joint_restore=new_restore
    planner.plan_restore=MethodType(GPUStagePlanningMixin.plan_restore,planner)
    monkeypatch.setattr('gr00t.rl.auto_open.dagger_panel.plan_takeover_panel',
        lambda *a,**k:(torch.tensor([False]),torch.tensor([0]),torch.tensor([0.])))
    task._stowed=lambda *a:torch.tensor([False])
    planner.execute_plan=lambda method,f,s,r:getattr(planner,method)(f,s,r)
    task.resume(836,fsm,planner,state)
    fresh=[e for e in events if isinstance(e,tuple)]
    assert len(fresh)==1 and fresh[0][0]=='new_restore'
    torch.testing.assert_close(fresh[0][1],state['door_joint_position'])
    assert fsm.release_restore_path.length.item()==3
    assert fsm.release_restore_path.index.item()==0


def test_reentry_discards_all_motion_rows_without_erasing_command_history():
    from gr00t.rl.auto_open.takeover_plans import invalidate_expert_motion, MOTION_BANKS, PLAN_FLAGS
    from gr00t.rl.robot_control.motion_targets import PaddedPathBank
    from gr00t.rl.auto_open.handle_recovery import HandleCommandRecovery
    from gr00t.rl.auto_open.grasp_feedback import GraspHeightFeedback
    fsm=NS(handle_command_recovery=HandleCommandRecovery(3,'cpu'),
           grasp_feedback=GraspHeightFeedback(3,'cpu'),
           ee_command_world=torch.randn(3,3),ee_command_valid=torch.ones(3,dtype=torch.bool),
           release_handoff=torch.full((3,),2))
    command=fsm.ee_command_world.clone()
    for name in MOTION_BANKS:
        bank=PaddedPathBank(3,4,'cpu');bank.length[:]=4;bank.index[:]=2
        setattr(fsm,name,bank)
    for name in PLAN_FLAGS:setattr(fsm,name,torch.ones(3,dtype=torch.bool))
    fsm.handle_command_recovery.active[:]=True
    fsm.handle_command_recovery.streak[:]=7
    fsm.grasp_feedback.side[:]=2
    planner=NS(pull_open_cache={'valid':torch.ones(3,dtype=torch.bool)})
    invalidate_expert_motion(fsm,planner,torch.tensor([1]))
    for name in MOTION_BANKS:
        assert getattr(fsm,name).length.tolist()==[4,0,4]
        assert getattr(fsm,name).index.tolist()==[2,0,2]
    for name in PLAN_FLAGS:assert getattr(fsm,name).tolist()==[True,False,True]
    assert fsm.handle_command_recovery.active.tolist()==[True,False,True]
    assert fsm.handle_command_recovery.streak.tolist()==[7,0,7]
    assert fsm.grasp_feedback.side.tolist()==[2,0,2]
    assert planner.pull_open_cache['valid'].tolist()==[True,False,True]
    torch.testing.assert_close(fsm.ee_command_world,command)
    assert fsm.ee_command_valid.all()


def test_reentry_registry_covers_every_fsm_motion_bank():
    """A new bank must not silently escape the expert re-entry lifetime."""
    import ast
    from pathlib import Path
    from gr00t.rl.auto_open.takeover_plans import MOTION_BANKS
    source=Path(__file__).parents[1]/'auto_open'
    owned=set()
    for name in ('tensor_fsm.py','joint_grasp_execution.py','runtime.py','tensor_planning.py'):
        for node in ast.walk(ast.parse((source/name).read_text())):
            if not isinstance(node,ast.Assign) or not isinstance(node.value,ast.Call):continue
            constructor=node.value.func
            if not isinstance(constructor,ast.Name) or constructor.id not in ('PaddedPathBank','BasePoseTrajectory','CoupledPosePathBank'):continue
            for target in node.targets:
                if isinstance(target,ast.Attribute):owned.add(target.attr)
    assert owned==set(MOTION_BANKS)


@pytest.mark.parametrize('phase,held,station,latch,handle_angle,expected',[
    (0,False,True,False,.3,'plan_grasp'),
    (0,False,False,False,.3,'approach'),
    (0,True,True,False,.3,'recover_handle'),
    (1,True,True,True,.3,'plan_pose_path'),
    (1,True,True,True,.3,'plan_pose_path'),
    (1,True,True,True,0.,'plan_restore'),
    (2,False,False,True,0.,'plan_doorway_traversal'),
])
def test_repeated_takeover_reenters_each_planner_even_when_stage_unchanged(
        monkeypatch,phase,held,station,latch,handle_angle,expected):
    task,fsm,planner,state,events=task_fixture(monkeypatch,phase,held,station,latch)
    state['door_joint_position'][:,1]=handle_angle
    task.resume(822,fsm,planner,state)
    assert events.count(expected)==1
    task.resume(836,fsm,planner,state)
    assert events.count(expected)==2
    assert not hasattr(fsm, "release_restore_ready")


@pytest.mark.parametrize('held,latch,expected',[(False,False,'plan_grasp'),
    (True,False,'recover_handle'),(True,True,'OPEN_DOOR_WITH_HANDLE')])
def test_handle_entry_uses_current_grasp_and_latch(monkeypatch,held,latch,expected):
    task,fsm,planner,state,events=task_fixture(monkeypatch,int(latch),held,latch=latch)
    if latch:
        fsm.turn_gap_acceptance_angle[:]=.2
    task.resume(5,fsm,planner,state)
    assert expected in events
    assert 'plan_restore' not in events
    if latch:
        assert 'plan_pose_path' in events


def test_locked_bad_station_relocates_even_with_a_grasp(monkeypatch):
    task,fsm,planner,state,events=task_fixture(monkeypatch,0,True,at_handle=False)
    task.resume(5,fsm,planner,state)
    assert events==['RESET_HANDLE','plan_pose_path']
    assert task.reapproach.item() and task.cleanup.item()


@pytest.mark.parametrize('latch', [False, True])
def test_positive_gap_with_grasp_finishes_opening_margin(monkeypatch, latch):
    task,fsm,planner,state,events=task_fixture(monkeypatch,1,True,at_handle=False,latch=latch)
    fsm.turn_gap_acceptance_angle[:]=.15
    fsm.turn_gap_angle[:]=.2
    task.resume(5,fsm,planner,state)
    assert ('recover_handle' in events)==(not latch)
    assert ('plan_pose_path' in events)==latch
    assert 'plan_restore' not in events and not task.cleanup.any()
    assert ('OPEN_DOOR_WITH_HANDLE' in events)==latch


def test_positive_gap_without_grasp_does_not_regrab_for_margin(monkeypatch):
    task,fsm,planner,state,events=task_fixture(monkeypatch,1,False)
    fsm.turn_gap_acceptance_angle[:]=.15
    fsm.stage_steps=torch.zeros(1,dtype=torch.long)
    fsm.panel_arrival_path=NS(clear=lambda rows:None)
    fsm.begin_move_to_panel_station=lambda state,rows:events.append('move_to_panel_station')
    monkeypatch.setattr('gr00t.rl.auto_open.dagger_panel.plan_takeover_panel',
        lambda *args,**kw:(torch.tensor([False]),torch.tensor([0]),torch.tensor([0.])))
    task._stowed=lambda *args:torch.tensor([True])
    task.resume(5,fsm,planner,state)
    assert events==['MOVE_TO_PANEL_STANDOFF','move_to_panel_station']
    assert not task.cleanup.any()


@pytest.mark.parametrize('handle_angle,expected',[(.3,'RESET_HANDLE'),(0.,'plan_restore')])
def test_grasp_at_completion_margin_uses_existing_handle_cleanup(monkeypatch,handle_angle,expected):
    task,fsm,planner,state,events=task_fixture(monkeypatch,1,True)
    state['door_joint_position'][:,1]=handle_angle
    fsm.turn_gap_acceptance_angle[:]=state['door_joint_position'][:,0]
    task.resume(5,fsm,planner,state)
    assert expected in events and 'PRESS_HANDLE' not in events
    assert task.cleanup.all()


@pytest.mark.parametrize('stage',[Stage.PRESS_HANDLE,Stage.OPEN_DOOR_WITH_HANDLE])
def test_crossing_minimum_gap_keeps_formal_handle_operation(monkeypatch,stage):
    task,fsm,planner,state,events=task_fixture(monkeypatch,1,True)
    task._initialize(fsm);task.last_objective[:]=0;fsm.stage[:]=stage
    task.expert_boundary(5,fsm,planner,state)
    assert events==[] and fsm.stage.item()==int(stage)
    assert task.last_objective.item()==1


def test_pull_objective_keeps_strict_eight_cm_minimum_not_opening_margin():
    measured=torch.tensor([.08-1e-6,.08,.08+1e-6,0.,0.])
    seen={}
    def measure(angles,rows):
        seen['angles']=angles;seen['rows']=rows
        return measured[rows]
    fsm=NS(num_envs=5,device='cpu',pull_door=True,hinge_idx=0,hinge_axis_sign=-torch.ones(5),
        turn_gap_minimum_clearance=torch.full((5,),.08),turn_gap_acceptance_angle=torch.ones(5),
        gap_clearance=NS(measure=measure),
        _doorway_open=lambda state,rows:torch.tensor([False,False,False,True,True]),
        _dog_tail_clearance=lambda state,rows:torch.tensor([-1.,-1.,-1.,-1.,1.]))
    state={'door_joint_position':torch.full((5,1),.01)}
    task=PushTakeover(range(5),.1,.2,lambda row:None)
    assert task.objective(fsm,state).tolist()==[0,0,1,2,3]
    torch.testing.assert_close(seen['angles'],torch.full((5,),-.01))
    assert seen['rows'].tolist()==list(range(5))


@pytest.mark.parametrize('native_lock',[False,True])
def test_push_objective_accepts_unlock_without_any_geometric_gap(native_lock):
    from types import MethodType
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    fsm=NS(num_envs=5,device='cpu',pull_door=False,latch_joint_idx=1,
        press_handle_latch_threshold_m=torch.full((5,),.005),
        _doorway_open=lambda state,rows:torch.tensor([False,False,False,True,False]),
        _dog_tail_clearance=lambda state,rows:torch.tensor([-1.,-1.,-1.,-1.,1.]))
    fsm.handle_unlocked=MethodType(TensorDoorFSM.handle_unlocked,fsm)
    state={'door_joint_position':torch.tensor([[0.,0.],[0.,.005],[0.,.006],[0.,0.],[0.,0.]])}
    if native_lock:
        # Native lock memory takes priority over the instantaneous latch joint.
        state['door_joint_position'][:,1]=0.
        state['door_latch_locked']=torch.tensor([True,False,False,True,True])
    task=PushTakeover(range(5),.1,.2,lambda row:None)
    assert task.objective(fsm,state).tolist()==[0,1,1,2,3]


@pytest.mark.parametrize('held,expected', [
    (False,['MOVE_TO_PANEL_STANDOFF','move_to_panel_station']),
    (True,['OPEN_DOOR_WITH_HANDLE','plan_pose_path']),
])
def test_seed6_unlocked_zero_gap_keeps_grasp_only_for_opening_margin(monkeypatch,held,expected):
    task,fsm,planner,state,events=task_fixture(monkeypatch,0,held,latch=True)
    fsm.pull_door=False
    fsm.gap_clearance=NS(measure=lambda angles,rows:torch.zeros_like(angles))
    fsm.turn_gap_minimum_clearance=torch.zeros(1)
    state['door_joint_position'][:,0]=.0567464158
    fsm._doorway_open=lambda state,rows:torch.tensor([False])
    fsm._dog_tail_clearance=lambda state,rows:torch.tensor([-1.])
    task.objective=lambda f,s:PushTakeover.objective(task,f,s)
    fsm.stage_steps=torch.zeros(1,dtype=torch.long)
    fsm.panel_arrival_path=NS(clear=lambda rows:None)
    fsm.begin_move_to_panel_station=lambda state,rows:events.append('move_to_panel_station')
    monkeypatch.setattr('gr00t.rl.auto_open.dagger_panel.plan_takeover_panel',
        lambda *args,**kw:(torch.tensor([False]),torch.tensor([0]),torch.tensor([0.])))
    task._stowed=lambda *args:torch.tensor([True])
    target=fsm.turn_gap_angle.clone()
    acceptance=fsm.turn_gap_acceptance_angle.clone()
    task.resume(1046,fsm,planner,state)
    assert events==expected
    assert not task.cleanup.any()
    torch.testing.assert_close(fsm.turn_gap_angle,target)
    torch.testing.assert_close(fsm.turn_gap_acceptance_angle,acceptance)


@pytest.mark.parametrize('minimum',[0.,.08])
def test_minimum_gap_requires_strictly_more_than_push_or_pull_floor(minimum):
    from gr00t.rl.auto_open.gap_clearance_scene import minimum_handle_gap_open
    gaps=torch.tensor([minimum-1e-6,minimum,minimum+1e-6,float('nan')])
    fsm=NS(hinge_idx=0,hinge_axis_sign=torch.ones(4),
        turn_gap_minimum_clearance=torch.full((4,),minimum),
        gap_clearance=NS(measure=lambda angles,rows:gaps[rows]))
    assert minimum_handle_gap_open(fsm,{'door_joint_position':torch.zeros(4,1)},
        torch.arange(4)).tolist()==[False,False,True,False]


def test_reentry_approach_rejections_are_attributed_to_planning(monkeypatch):
    from gr00t.rl.robot_control.stages import TensorStageLifecycle
    class Fsm(TensorStageLifecycle):
        pass
    fsm = Fsm()
    fsm.Stage = Stage
    fsm.num_envs = 2
    fsm.device = 'cpu'
    fsm.stage = torch.full((2,), int(Stage.RESET_HANDLE))
    fsm.stage_steps = torch.zeros(2, dtype=torch.long)
    fsm.failure_from_stage = torch.zeros(2, dtype=torch.long)
    fsm.failure_code = torch.zeros(2, dtype=torch.long)
    fsm.handle_body_idx = fsm.hinge_idx = 0
    fsm.handle_center_local = torch.zeros(2, 3)
    fsm.station_xy = torch.zeros(2, 2)
    fsm.hinge_axis_sign = torch.ones(2)
    fsm.door_normal = torch.tensor([[1., 0., 0.]]).repeat(2, 1)
    fsm.hinge_world = torch.zeros(2, 3)
    def timeline():
        return NS(poses=torch.zeros(2, 1, 3), velocities=torch.zeros(2, 1, 3),
                  length=torch.zeros(2, dtype=torch.long), index=torch.zeros(2, dtype=torch.long),
                  first_segment_end=torch.zeros(2, dtype=torch.long))
    fsm.approach_trajectory = timeline()
    fsm.coupled_approach_ee = NS(install_tensor=lambda *args: None)
    fsm.env = NS(coupled_approach_hi_positions=torch.zeros(2, 1, 3),
                 coupled_approach_hi_orientations=torch.zeros(2, 1, 4))
    fsm.install_approach_station = lambda *args, **kwargs: None
    fsm.reset_base_arrival = lambda *args: None
    report = dict(body_route_available=torch.tensor([False, True]))
    admitted = torch.tensor([False, False])
    monkeypatch.setattr('gr00t.rl.auto_open.approach_planning.plan_approach',
        lambda *args, **kwargs: (torch.zeros(2, 3), None, admitted, None,
                                (timeline(), None, admitted, report)))
    body = torch.zeros(2, 1, 7)
    body[:, :, 3] = 1.
    state = dict(door_body_state_w=body, door_joint_position=torch.zeros(2, 1))
    task = PushTakeover([0, 1], .1, .2, lambda event: None)
    task._approach(fsm, NS(), state, torch.tensor([0, 1]))
    assert fsm.failure_code.tolist() == [56, 57]
    assert fsm.failure_is_planning.tolist() == [True, True]
    assert fsm.failure_from_stage.tolist() == [int(Stage.APPROACH_HANDLE)] * 2
    assert fsm.failure_detected_stage.tolist() == [int(Stage.APPROACH_HANDLE)] * 2
    assert fsm._planning_failure_stages is None


@pytest.mark.parametrize('angle,expected',[(0.,['plan_restore']),
    (.3,['RESET_HANDLE','plan_pose_path'])])
def test_passage_entry_finishes_handle_cleanup_before_traversal(monkeypatch,angle,expected):
    task,fsm,planner,state,events=task_fixture(monkeypatch,2,True)
    state['door_joint_position'][:,1]=angle
    task.resume(5,fsm,planner,state)
    assert events==expected


@pytest.mark.parametrize('phase',[1,2,3])
@pytest.mark.parametrize('angle',[.4347062110900879,.609677791595459,.05])
def test_single_jaw_handle_load_requires_return_even_without_valid_grasp(monkeypatch,phase,angle):
    task,fsm,planner,state,events=task_fixture(monkeypatch,phase,False)
    state['door_joint_position'][:,1]=angle
    state['handle_finger_contact_forces_w']=torch.tensor([[[0.,0.,0.],[-42.55115,52.297287,-90.343666]]])
    task.resume(1433,fsm,planner,state)
    assert events==['RESET_HANDLE','plan_pose_path']
    assert task.cleanup.item()


@pytest.mark.parametrize('phase',[1,2,3])
def test_flat_handle_with_residual_contact_requires_release_before_next_task(monkeypatch,phase):
    task,fsm,planner,state,events=task_fixture(monkeypatch,phase,False)
    state['door_joint_position'][:,1]=0.
    state['handle_finger_contact_forces_w']=torch.tensor([[[0.,0.,0.],[0.,0.,5.]]])
    task.resume(5,fsm,planner,state)
    assert events==['plan_restore'] and task.cleanup.item()


def test_open_occupied_pocket_requires_release_without_inventing_a_grasp(monkeypatch):
    task,fsm,planner,state,events=task_fixture(monkeypatch,1,False)
    state['test_pocket_occupied']=torch.tensor([True])
    task.resume(5,fsm,planner,state)
    assert events==['plan_restore'] and task.cleanup.item()


def test_completion_boundary_waits_for_existing_cleanup(monkeypatch):
    task,fsm,planner,state,events=task_fixture(monkeypatch,3,False)
    task._initialize(fsm);task.cleanup[:]=True;fsm.stage[:]=int(Stage.RESET_HANDLE)
    task.expert_boundary(5,fsm,planner,state)
    assert not events and fsm.stage.item()==int(Stage.RESET_HANDLE)
    fsm.stage[:]=int(Stage.STOW_ARM_AND_CLOSE_GRIPPER)
    fsm.release_stable_steps=torch.tensor([10])
    task.expert_boundary(6,fsm,planner,state)
    assert events==['PASS_THROUGH_DOORWAY','middle_preset']


def test_mixed_takeover_batch_keeps_residual_handle_rows_out_of_panel_and_passage(monkeypatch):
    task,fsm,planner,state,_=task_fixture(monkeypatch,1,False)
    n=8
    for owner in (fsm,state):
        values=vars(owner) if owner is fsm else owner
        for name,value in list(values.items()):
            if isinstance(value,torch.Tensor):
                values[name]=value.repeat(n,*([1]*(value.ndim-1)))
    fsm.num_envs=n;fsm.stage_steps=torch.zeros(n,dtype=torch.long)
    phases=torch.tensor([1,1,2,2,1,1,3,3])
    task.objective=lambda *a:phases
    task._stowed=lambda f,s,r:torch.ones(len(r),dtype=torch.bool)
    fsm.begin_move_to_panel_station=lambda s,r:fsm.transition(r,Stage.MOVE_TO_PANEL_STATION)
    monkeypatch.setattr('gr00t.rl.auto_open.dagger_panel.plan_takeover_panel',lambda p,f,s,r,**k:
        (torch.zeros(len(r),dtype=torch.bool),torch.zeros(len(r),dtype=torch.long),torch.zeros(len(r))))
    state['handle_finger_contact_forces_w']=torch.zeros(n,2,3)
    state['handle_finger_contact_forces_w'][[0,2,6],1,2]=10.
    state['test_pocket_occupied']=torch.tensor([False,False,False,False,True,False,False,False])
    calls=[]
    planner.execute_plan=lambda method,f,s,r:calls.append((method,r.tolist()))
    task.resume(1714,fsm,planner,state,torch.tensor([0,1,2,3,4,6,7]))
    assert calls==[('plan_pose_path',[0,2,6]),('plan_restore',[4]),('plan_doorway_traversal',[3])]
    assert fsm.stage[[0,2,6]].tolist()==[int(Stage.RESET_HANDLE)]*3
    assert fsm.stage[1].item()==int(Stage.MOVE_TO_PANEL_STATION)
    assert fsm.stage[3].item()==int(Stage.PASS_THROUGH_DOORWAY)
    assert fsm.stage[7].item()==int(Stage.PASS_THROUGH_DOORWAY)
    assert fsm.through_arm_only[7]
    assert fsm.stage[5].item()==int(Stage.APPROACH_HANDLE)
    assert task.cleanup.tolist()==[True,False,True,False,True,False,True,False]


def test_passage_entry_without_grasp_reuses_traversal_planner(monkeypatch):
    task,fsm,planner,state,events=task_fixture(monkeypatch,2,False)
    task.resume(5,fsm,planner,state)
    assert events==['PASS_THROUGH_DOORWAY','plan_doorway_traversal']


def test_whole_robot_crossed_uses_middle_preset_without_coupled_planning(monkeypatch):
    task,fsm,planner,state,events=task_fixture(monkeypatch,3,False)
    task.resume(5,fsm,planner,state)
    assert events==['PASS_THROUGH_DOORWAY','middle_preset']


def test_panel_can_finish_b_with_less_remaining_angle_than_threshold():
    fsm=NS(doorway_projection=NS(gap=lambda stop,rows:torch.ones_like(stop)))
    result=dict(stop=torch.tensor([.2]),start=torch.tensor([.19]),accepted=torch.tensor([True]))
    assert enough_progress(fsm,torch.tensor([0]),result,.2).item()
    result['accepted'][:]=False
    assert not enough_progress(fsm,torch.tensor([0]),result,.2).item()


def test_collision_trigger_reuses_formal_expected_contact_and_penetration_rules():
    def contact(robot,scene,penetration=0.):
        return dict(body_a_path='/World/envs/env_0/Robot/'+robot,
            body_b_path='/World/envs/env_0/'+scene,max_contact_force=10.,
            max_normal_impulse=.02,max_penetration_depth=penetration)
    assert not unexpected_contacts([contact('link06','Door/door_handle')],before_passage=True)
    assert not unexpected_contacts([contact('gripperMover','Door/door_panel')],before_passage=True)
    assert unexpected_contacts([contact('link03','Door/door_panel')],before_passage=True)
    assert unexpected_contacts([contact('link06','Door/door_panel',.004)],before_passage=True)


@pytest.mark.parametrize('mode', ['SYNC', 'RTC'])
def test_stage_session_restarts_protocol_only_after_expert_completes_stage(monkeypatch,tmp_path,mode):
    from gr00t.rl.tests.test_dagger_tensor_parallel import setup_tensor_session
    session,runner,state,buffers,fsm,phase,resumes=setup_tensor_session(monkeypatch,tmp_path,mode,n=1,
        model_seconds=.1,model_min_seconds=.1,start_mode='expert',expert_seconds=(.04,.04),admission_seconds=.02)
    try:
        assert not session.use_model(0,state,fsm,None,buffers).any()
        assert session.use_model(2,state,fsm,None,buffers).all()
        first=session.io.clients[0]
        session.command(2,state,fsm,buffers)
        assert session.actions.index.tolist()==[1]
        session.last_dispatch=(torch.tensor([[9.,8.,7.]]),torch.tensor([[1.,0.,0.,0.]]))
        assert not session.use_model(7,state,fsm,None,buffers).any()
        assert first.closed and resumes[-1][0]==7
        assert session.command_expert(7,state,fsm,buffers).all()
        torch.testing.assert_close(buffers.ee_cart,torch.tensor([[9.,8.,7.]]))
        assert not session.command_expert(8,state,fsm,buffers).any()
        assert not session.use_model(10,state,fsm,None,buffers).any()
        phase[:]=1
        assert not session.use_model(11,state,fsm,None,buffers).any()
        assert session.use_model(13,state,fsm,None,buffers).all()
        assert session.io.clients[0] is not first
        assert session.actions.sequence.tolist()==[-1] and session.actions.index.tolist()==[0]
        session.command(13,state,fsm,buffers)
        assert session.actions.source_step.tolist()==[13]
    finally:session.close()


@pytest.mark.parametrize('current,best,expected',[(10.,30.,'retained'),(2.,20.,'adjusted'),(2.,10.,'reposition')])
def test_panel_double_threshold_retains_or_adjusts_to_original_best(monkeypatch,current,best,expected):
    import gr00t.rl.auto_open.dagger_panel as panel
    calls=[]
    planner=NS()
    monkeypatch.setattr(panel,'current_candidate',lambda *args:dict(kind='current'))
    monkeypatch.setattr(panel,'search_candidates',lambda *args:dict(kind='best'))
    def forecast(*args,**kw):
        kind=kw['candidate_bank']['kind'];calls.append(kind)
        value=current if kind=='current' else best
        return dict(stop=torch.tensor([math.radians(value)]),start=torch.tensor([0.]),accepted=torch.tensor([True]))
    planner._panel_contact_context=lambda *args,**kw:()
    planner._forecast_panel_push=forecast
    monkeypatch.setattr(panel,'install_result',lambda *args:calls.append('installed'))
    fsm=NS(panel_contact_plan_valid=torch.tensor([False]),
        panel_arrival_path=NS(clear=lambda rows:None),
        doorway_projection=NS(gap=lambda angle,rows:torch.full_like(angle,-1.)))
    ready,choice,_=panel.plan_takeover_panel(planner,fsm,{},torch.tensor([0]),
        keep_progress=math.radians(5),adjust_progress=math.radians(15))
    assert choice.item()=={'reposition':0,'retained':1,'adjusted':2}[expected] and ready.item()==(expected!='reposition')
    assert calls==(['current','installed'] if expected=='retained' else
                   ['current','best','installed'] if expected=='adjusted' else ['current','best'])



def test_current_panel_point_is_not_restricted_to_new_candidate_sampling_grid():
    from gr00t.rl.auto_open.dagger_panel import current_candidate
    planner=NS(gpu_stage_constants=dict(panel_standoff_target_clearance=torch.tensor([.03]),
        panel_hinge_to_free_edge=torch.tensor([1.]),panel_bottom_z=torch.tensor([0.]),panel_top_z=torch.tensor([2.])))
    fsm=NS(grasp_orientation_tolerance=torch.tensor([.01]),depth_axis_local=torch.tensor([[1.,0.,0.]]),hinge_world=torch.zeros(1,3),panel_station_moving_body=0)
    p=torch.tensor([[.03,.123,1.117]])
    # Tool depth already points into the panel; this point is between strata
    # and closer to the hinge than the conservative new-point search subset.
    q=torch.tensor([[0.,0.,0.,1.]])
    context=(p,q,torch.tensor([[1.,0.,0.]]),torch.tensor([[0.,1.,0.]]),torch.zeros(1,1,3),None)
    state=dict(ee_pos=p,ee_orn=q,robot_body_state_w=torch.tensor([[[.03,.123,1.117,0.,0.,0.,1.]]]))
    bank=current_candidate(planner,fsm,state,torch.tensor([0]),context)
    assert bank['geometry_valid'].item()
    assert bank['targets'].dtype==torch.float64
    assert bank['targets'][0,0,1].item()==pytest.approx(.123)
    assert bank['targets'][0,0,2].item()==pytest.approx(1.117)


@pytest.mark.parametrize('surface_hit',[True,False])
def test_single_current_point_uses_formal_arc_forecast_without_resampling_or_failure(monkeypatch,surface_hit):
    from gr00t.rl.auto_open.tensor_stage_planning import GPUStagePlanningMixin
    from gr00t.rl.auto_open.dagger_panel import current_candidate
    monkeypatch.setattr('gr00t.rl.auto_open.panel_push_forecast.panel_candidate_bank',
                        lambda *args,**kw:pytest.fail('A supplied point must not be resampled'))
    class Planner(GPUStagePlanningMixin):
        def _stage_candidate_ik(self,fsm,state,rows,positions,orientations):
            return torch.ones(len(rows),dtype=torch.bool),None,None,None
        def _inverse_pose_bank(self,fsm,state,rows,positions,orientations,lengths):
            assert len(rows)==1
            owner,sample=torch.where(torch.arange(positions.shape[1])[None]<lengths[:,None])
            return NS(position_error=torch.zeros(len(owner),3),orientation_error=torch.zeros(len(owner),3),
                      arm_joint_positions=torch.zeros(len(owner),6)),owner,sample
    p=Planner();p.joint_limits=torch.tensor([[-3.,3.]]*6);p.path_diagnostics=[]
    p.gpu_stage_constants=dict(panel_standoff_target_clearance=torch.tensor([.03]),
        panel_hinge_to_free_edge=torch.tensor([1.]),panel_bottom_z=torch.tensor([0.]),panel_top_z=torch.tensor([2.]))
    p.joint_grasp_scene=NS(update=lambda state:None,mesh_groups=[],
        body=torch.tensor([[[0.,0.,0.,1.,0.,0.,0.]]],dtype=torch.float64),
        box_groups=[(0,torch.tensor([[[-.02,.5 if surface_hit else 2.,1.]]],dtype=torch.float64),
                       torch.eye(3,dtype=torch.float64)[None,None],torch.tensor([[[.02,.5,1.]]],dtype=torch.float64))])
    fsm=NS(grasp_orientation_tolerance=torch.tensor([.01]),device=torch.device('cpu'),pull_door=False,hinge_axis_sign=torch.tensor([1.]),
        depth_axis_local=torch.tensor([[1.,0.,0.]]),hinge_world=torch.zeros(1,3),hinge_idx=0,
        panel_body_idx=0,panel_station_moving_body=0,push_comfort_reach_radius=torch.tensor([.6]),
        through_goal_hinge=torch.tensor([math.pi/4]),
        env=NS(get_goal_center_offset_local=lambda:torch.zeros(1,3)),
        fail=lambda *args:pytest.fail('An evaluated candidate failure must not terminate the episode'))
    target=torch.tensor([[.03,.35,1.]]);q=torch.tensor([[0.,0.,0.,1.]])
    context=(target,q,torch.tensor([[1.,0.,0.]]),torch.tensor([[0.,1.,0.]]),torch.zeros(1,1,3),torch.tensor([[1.4,1.6]]))
    state=dict(root_states=torch.tensor([[0.,0.,.5,1.,0.,0.,0.]]),door_joint_position=torch.zeros(1,1),
        arm_joint_control_mask=torch.tensor([False]),ee_pos=target,ee_orn=q,
        robot_body_state_w=torch.tensor([[[.03,.35,1.,0.,0.,0.,1.]]]))
    bank=current_candidate(p,fsm,state,torch.tensor([0]),context)
    result=p._forecast_panel_push(fsm,state,torch.tensor([0]),*context,candidate_bank=bank,evaluate_only=True)
    assert result['accepted'].item()==surface_hit
    if surface_hit:
        assert result['stop'].item()==pytest.approx(math.pi/4)
    assert not hasattr(fsm,'push_planned_stop_hinge')


def test_selected_double_precision_forecast_installs_formal_command_context():
    from gr00t.rl.auto_open.dagger_panel import install_result
    from gr00t.rl.auto_open.tensor_stage_planning import GPUStagePlanningMixin
    class Planner(GPUStagePlanningMixin):
        def _record_stats(self,*args,**kwargs):pass
    p=Planner();p.gpu_stage_constants=dict(panel_push_preload=torch.tensor([.004]),
                                         panel_standoff_target_clearance=torch.tensor([.03]))
    fsm=NS(device='cpu',push_planned_stop_hinge=torch.zeros(1),panel_push_tip_offset_local=torch.zeros(1,3),
        panel_push_tip_surface_world=torch.zeros(1,3),panel_push_tip_hinge_angle=torch.zeros(1),
        panel_contact_target_world=torch.zeros(1,3),panel_contact_command_target_world=torch.zeros(1,3),
        panel_contact_command_orientation_world=torch.zeros(1,4),panel_contact_plan_valid=torch.tensor([False]),
        ee_command_valid=torch.tensor([True]),ee_command_world=torch.zeros(1,3),ee_orientation_command=torch.zeros(1,4),
        panel_arrival_path=NS(length=torch.tensor([2]),positions=torch.zeros(1,2,3),orientations=torch.tensor([[[1.,0.,0.,0.]]*2])))
    bank=dict(quats=torch.tensor([[[1.,0.,0.,0.]]],dtype=torch.float64),
        tip_offset=torch.zeros(1,1,3,dtype=torch.float64),tip_surface=torch.tensor([[[0.,.3,1.]]],dtype=torch.float64),
        targets=torch.tensor([[[.03,.3,1.]]],dtype=torch.float64))
    result=dict(rows=torch.tensor([0]),selected=torch.tensor([0]),bank=bank,
                stop=torch.tensor([.2],dtype=torch.float64),start=torch.tensor([.1],dtype=torch.float64),
                normal=torch.tensor([[1.,0.,0.]],dtype=torch.float64))
    install_result(p,fsm,{},result)
    assert fsm.panel_contact_plan_valid.item()
    assert fsm.push_planned_stop_hinge.item()==pytest.approx(.2)
    torch.testing.assert_close(fsm.panel_contact_target_world,torch.tensor([[-.004,.3,1.]]))


def test_dagger_cli_defaults_to_sync_and_keeps_rtc_selectable():
    import argparse
    from gr00t.rl.data_collection.dagger import add_dagger_arguments
    parser = argparse.ArgumentParser()
    add_dagger_arguments(parser)
    assert parser.parse_args([]).dagger_mode == 'SYNC'
    assert parser.parse_args(['--dagger_mode', 'RTC']).dagger_mode == 'RTC'


@pytest.mark.parametrize('scheduling',['SYNC','RTC'])
@pytest.mark.parametrize('branch,phase,held,at_handle',[
    ('approach',0,False,False),('grasp',0,False,True),('press_recovery',0,True,True),
    ('continue_open',1,True,True),('reset',1,True,True),('release',1,True,True),
    ('panel_keep',1,False,True),('panel_adjust',1,False,True),
    ('panel_reposition',1,False,True),('panel_stowed',1,False,True),
    ('through',2,False,True),('through_release',2,True,True),('complete',3,False,True)])
def test_all_takeover_dispatches_keep_the_previous_physical_command(monkeypatch,scheduling,branch,phase,held,at_handle):
    task,fsm,planner,state,events=task_fixture(monkeypatch,phase,held,at_handle=at_handle)
    fsm.env=NS()
    fsm.ee_command_world=torch.zeros(1,3);fsm.ee_orientation_command=torch.zeros(1,4)
    fsm.ee_command_valid=torch.zeros(1,dtype=torch.bool)
    previous=torch.tensor([[.35,.1,1.3]])
    orientation=torch.tensor([[.9238795,0.,.3826834,0.]])
    state.update(ee_pos=torch.zeros(1,3),ee_orn=torch.tensor([[1.,0.,0.,0.]]),
        ee_goal_cart_world=torch.full((1,3),.2),ee_goal_orn_quat_world=orientation.clone(),
        ee_reference_cart_world=previous.clone(),ee_reference_orn_quat_world=orientation.clone(),
        ee_reference_valid=torch.tensor([True]),arm_joint_control_mask=torch.tensor([False]))
    if branch in ('release','through_release'):state['door_joint_position'][:,1]=0
    if branch=='press_recovery':state['door_latch_locked'][:]=True
    if branch=='continue_open':
        fsm.turn_gap_acceptance_angle[:]=.15
        state['door_latch_locked'][:]=False
    if branch.startswith('panel_'):
        fsm.panel_arrival_path=NS(clear=lambda rows:None)
        fsm.stage_steps=torch.zeros(1,dtype=torch.long)
        accepted=branch in ('panel_keep','panel_adjust')
        choice=1 if branch=='panel_keep' else (2 if branch=='panel_adjust' else 0)
        monkeypatch.setattr('gr00t.rl.auto_open.dagger_panel.plan_takeover_panel',lambda *a,**k:
            (torch.tensor([accepted]),torch.tensor([choice]),torch.tensor([.2])))
        task._stowed=lambda *a:torch.tensor([branch=='panel_stowed'])
        fsm.begin_move_to_panel_station=lambda *a:events.append('panel_station')
        if branch=='panel_keep':
            planner.gpu_stage_constants={'geometry':{}}
            fsm.panel_contact_normal_sign=torch.ones(1)
            fsm.panel_push_tip_surface_world=torch.zeros(1,3)
            monkeypatch.setattr('gr00t.rl.auto_open.geometry._batched_panel_finger_clearance_gpu',lambda *a,**k:torch.zeros(1))
            monkeypatch.setattr('gr00t.rl.auto_open.panel_readiness.panel_standoff_measurement',lambda *a,**k:
                dict(sample=torch.tensor([True]),gripper_closed=torch.tensor([True])))
            fsm.begin_push_panel_open=lambda *a:events.append('push_panel')
    task.resume(394,fsm,planner,state)
    torch.testing.assert_close(fsm.ee_command_world,previous)
    torch.testing.assert_close(fsm.ee_orientation_command,orientation)
    torch.testing.assert_close(state['ee_reference_cart_world'],previous)
    assert fsm.ee_command_valid.item()
    expected=dict(approach='approach',grasp='plan_grasp',press_recovery='recover_handle',
        continue_open='plan_pose_path',reset='plan_pose_path',release='plan_restore',
        panel_keep='push_panel',panel_adjust='MOVE_TO_PANEL_STANDOFF',
        panel_reposition='plan_restore',panel_stowed='panel_station',
        through='plan_doorway_traversal',through_release='plan_restore',complete='middle_preset')
    assert expected[branch] in events


@pytest.mark.parametrize('stowed',[False,True])
def test_unaligned_a_not_b_cannot_try_retaining_or_adjusting_arm_point(monkeypatch,stowed):
    task,fsm,planner,state,events=task_fixture(monkeypatch,1,False)
    task.panel_base=lambda f,s,r:dict(ready=torch.zeros(len(r),dtype=torch.bool),fits=torch.ones(len(r),dtype=torch.bool))
    monkeypatch.setattr('gr00t.rl.auto_open.dagger_panel.plan_takeover_panel',lambda *a,**k:pytest.fail('arm forecast before base admission'))
    task._stowed=lambda *a:torch.tensor([stowed])
    fsm.begin_move_to_panel_station=lambda s,r:fsm.transition(r,Stage.MOVE_TO_PANEL_STATION)
    task.resume(1197,fsm,planner,state)
    assert events==['MOVE_TO_PANEL_STATION' if stowed else 'plan_restore']
    if stowed:
        task.expert_boundary(1198,fsm,planner,state)
        assert len(events)==1  # Do not restart station movement every control tick.
    else:
        assert task.cleanup.item()
        fsm.stage[:]=int(Stage.STOW_ARM_AND_CLOSE_GRIPPER)
        fsm.release_stable_steps=torch.tensor([10])
        task._stowed=lambda *a:torch.tensor([True])
        task.expert_boundary(1200,fsm,planner,state)
        assert events[-1]=='MOVE_TO_PANEL_STATION'
        assert not task.cleanup.item()


def test_unaligned_held_grasp_cleans_up_before_any_base_motion(monkeypatch):
    task,fsm,planner,state,events=task_fixture(monkeypatch,1,True)
    fsm.turn_gap_acceptance_angle[:]=.2
    task.panel_base=lambda f,s,r:dict(ready=torch.tensor([False]),fits=torch.tensor([True]))
    task.resume(1197,fsm,planner,state)
    assert events==['RESET_HANDLE','plan_pose_path']
    assert task.cleanup.item()


def test_impossible_aligned_dog_width_reports_explicit_failure_without_planning(monkeypatch):
    task,fsm,planner,state,events=task_fixture(monkeypatch,1,False)
    task.panel_base=lambda f,s,r:dict(ready=torch.tensor([False]),fits=torch.tensor([False]))
    fsm.fail=lambda rows,code:events.append(('failure',rows.tolist(),code))
    task.resume(1197,fsm,planner,state)
    assert events==[('failure',[0],63)]


def test_mixed_panel_admission_batches_ready_move_stow_and_impossible_rows(monkeypatch):
    task,fsm,planner,state,events=task_fixture(monkeypatch,1,False)
    for owner in (vars(fsm),state):
        for name,value in list(owner.items()):
            if isinstance(value,torch.Tensor):owner[name]=value.repeat(4,*([1]*(value.ndim-1)))
    fsm.num_envs=4;fsm.stage_steps=torch.zeros(4,dtype=torch.long)
    ready=torch.tensor([True,False,False,False]);fits=torch.tensor([True,True,True,False])
    task.panel_base=lambda f,s,r:dict(ready=ready[r],fits=fits[r])
    def fail(rows,code):
        events.append(('fail',rows.tolist(),code));fsm.stage[rows]=int(Stage.FAILURE)
    fsm.fail=fail
    fsm.begin_move_to_panel_station=lambda s,r:events.append(('move',r.tolist()))
    task._stowed=lambda f,s,r:r==1
    planner.execute_plan=lambda method,f,s,r:events.append((method,r.tolist()))
    def forecast(p,f,s,r,**kwargs):
        events.append(('forecast',r.tolist()))
        return torch.ones(len(r),dtype=torch.bool),torch.full((len(r),),2),torch.ones(len(r))
    monkeypatch.setattr('gr00t.rl.auto_open.dagger_panel.plan_takeover_panel',forecast)
    task.resume(1197,fsm,planner,state)
    assert ('fail',[3],63) in events
    assert ('forecast',[0]) in events
    assert ('move',[1]) in events
    assert ('plan_restore',[2]) in events
    assert fsm.stage[3]==int(Stage.FAILURE)
    assert task.cleanup.tolist()==[False,False,True,False]


def test_crossed_middle_settling_does_not_restart_on_each_expert_boundary(monkeypatch):
    task,fsm,planner,state,events=task_fixture(monkeypatch,3,False)
    task.resume(5,fsm,planner,state)
    events.clear()
    for step in range(6,70):
        task.expert_boundary(step,fsm,planner,state)
    assert not events
    # A real clearance loss must return to the existing joint traversal.
    task.objective=lambda *args:2
    task.expert_boundary(70,fsm,planner,state)
    assert events==['PASS_THROUGH_DOORWAY','plan_doorway_traversal']


@pytest.mark.parametrize('clearance,expected',[
    (-.001,['PASS_THROUGH_DOORWAY','plan_doorway_traversal']),
    (0.,['PASS_THROUGH_DOORWAY','middle_preset']),
    (.001,['PASS_THROUGH_DOORWAY','middle_preset']),
])
def test_takeover_zero_clearance_selects_hold_or_full_traversal(monkeypatch,clearance,expected):
    task,fsm,planner,state,events = task_fixture(monkeypatch,2,False)
    fsm.pull_door = False
    fsm._doorway_open = lambda state,rows: torch.ones(len(rows),dtype=torch.bool)
    fsm._dog_tail_clearance = lambda state,rows: torch.full((len(rows),),clearance)
    task.objective = lambda f,s: PushTakeover.objective(task,f,s)
    task.resume(5,fsm,planner,state)
    assert events == expected


def test_expert_boundary_does_not_cut_short_active_traversal_after_crossing(monkeypatch):
    task,fsm,planner,state,events = task_fixture(monkeypatch,2,False)
    task.resume(5,fsm,planner,state)
    assert events == ['PASS_THROUGH_DOORWAY','plan_doorway_traversal']
    events.clear()
    task.objective = lambda *args: 3
    for step in range(6,70):
        task.expert_boundary(step,fsm,planner,state)
    assert not events
    assert not fsm.through_arm_only.any()


@pytest.mark.parametrize('contact', ['bearing', 'pocket'])
@pytest.mark.parametrize('angle', [0., .049, .05, -.05, .3])
def test_locked_reapproach_waits_for_release_and_stow(monkeypatch, contact, angle):
    task,fsm,planner,state,events=task_fixture(monkeypatch,0,False,at_handle=False)
    state['door_joint_position'][:,1]=angle
    if contact=='bearing':
        state['handle_finger_contact_forces_w']=torch.tensor([[[0.,0.,0.],[0.,0.,60.]]])
    else:
        state['test_pocket_occupied']=torch.tensor([True])
    task.resume(1068,fsm,planner,state)
    if contact=='pocket':
        assert events==['approach'] and not task.cleanup.item()
        return
    assert events==(['RESET_HANDLE','plan_pose_path'] if abs(angle)>=.05 else ['plan_restore'])
    assert task.cleanup.item() and fsm.dagger_cleanup_pending.item()
    assert 'approach' not in events and 'plan_grasp' not in events
    # The shared release stage has not completed; no redispatch is allowed.
    fsm.stage[:]=int(Stage.STOW_ARM_AND_CLOSE_GRIPPER)
    fsm.release_stable_steps=torch.tensor([9])
    task.expert_boundary(1100,fsm,planner,state)
    assert 'approach' not in events
    # Once B withdrawal finishes, approach directly even if phase/station
    # checks would now select another action.
    state.pop('handle_finger_contact_forces_w',None)
    state.pop('test_pocket_occupied',None)
    fsm.release_stable_steps[:]=10
    task.expert_boundary(1101,fsm,planner,state)
    assert events[-1]=='approach' and not task.cleanup.item()


def test_reapproach_after_handle_release_does_not_require_stowing(monkeypatch):
    task,fsm,planner,state,events=task_fixture(monkeypatch,0,False,at_handle=False)
    task._stowed=lambda *args:pytest.fail('released handle reapproach must not check stow readiness')
    task.resume(7,fsm,planner,state)
    assert events==['approach'] and not task.cleanup.item()


@pytest.mark.parametrize('bearing,pocket,covers,expected',[
    (True,False,False,'recover_handle'),  # seed8211: one loaded jaw, no closed capture.
    (False,True,False,'recover_handle'),
    (True,False,True,'plan_grasp'),
    (False,True,True,'plan_grasp'),
    (False,False,False,'plan_grasp'),
])
def test_locked_ready_arm_branch_uses_contact_and_tip_coverage_only(
        monkeypatch,bearing,pocket,covers,expected):
    task,fsm,planner,state,events=task_fixture(monkeypatch,0,False)
    state['handle_finger_contact_forces_w']=torch.tensor([[[0.,0.,23.498 if bearing else 0.],[0.,0.,0.]]])
    state['test_pocket_occupied']=torch.tensor([pocket])
    state['test_axis_coverage']=torch.tensor([covers])
    task.resume(476,fsm,planner,state)
    assert events==[expected]
    assert not task.cleanup.any() and not task.reapproach.any()


def test_locked_station_queries_only_current_point_at_eighty_percent():
    calls=[]
    task=PushTakeover([0],.1,.2,calls.append)
    # A retained formal approval must not bypass this current-point check.
    fsm=NS(num_envs=1,device='cpu',handle_body_idx=0,
        handle_station_approved=torch.tensor([True]),handle_station_anchor=torch.zeros(1,3),
        handle_center_local=torch.zeros(1,3),hinge_axis_sign=torch.ones(1),hinge_idx=0,
        door_normal=torch.tensor([[1.,0.,0.]]),hinge_world=torch.tensor([[0.,1.,0.]]))
    body=torch.tensor([[[0.,0.,1.,1.,0.,0.,0.]]])
    state=dict(door_body_state_w=body,door_joint_position=torch.zeros(1,1),
        root_states=torch.tensor([[.85,.07,.5,0.,0.,0.,1.]]))
    def contains(coordinates,*,rows,minimum_rate):
        assert coordinates.shape==(1,3) and rows.tolist()==[0]
        assert minimum_rate==.8
        calls.append('current_point')
        return torch.tensor([False])
    task.distribution=NS(contains=contains,
        contains_with_margin=lambda *a,**k:pytest.fail('locked takeover must not probe neighbours'))
    assert task.handle_station(fsm,state,torch.tensor([0]),locked=True).tolist()==[False]
    assert calls[0]=='current_point'


def test_locked_withdrawal_continues_directly_to_approach_without_redispatch(monkeypatch):
    task,fsm,planner,state,events=task_fixture(monkeypatch,0,False,at_handle=False)
    state['door_joint_position'][:,1]=0.
    state['handle_finger_contact_forces_w']=torch.tensor([[[0.,0.,23.5],[0.,0.,0.]]])
    task.resume(476,fsm,planner,state)
    assert events==['plan_restore']
    fsm.stage[:]=int(Stage.STOW_ARM_AND_CLOSE_GRIPPER)
    fsm.release_stable_steps=torch.tensor([10])
    task.objective=lambda *args:1
    task.handle_station=lambda *a,**k:pytest.fail('B continuation must not recheck station')
    task.resume=lambda *a,**k:pytest.fail('B continuation must not redispatch')
    task.expert_boundary(700,fsm,planner,state)
    assert events==['plan_restore','approach']
    assert not task.cleanup.any() and not task.reapproach.any()


def test_press_commands_keep_gripper_closed_throughout_the_stage():
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    fsm=TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage=Stage;fsm.stage=torch.tensor([int(Stage.PRESS_HANDLE)])
    fsm.q_closed=torch.tensor([0.]);fsm.turn_path=object()
    fsm._base_hold_command=lambda *a:None
    fsm._command_handle_recovery=lambda s,r,b:r
    fsm.arm_trajectory=lambda *a:None
    targets=[]
    fsm.gripper_target=lambda r,t,b:targets.append(t.clone())
    for _ in range(5):
        fsm.command_press_handle({},None)
    assert len(targets)==5 and all(torch.equal(t,torch.zeros(1))for t in targets)
