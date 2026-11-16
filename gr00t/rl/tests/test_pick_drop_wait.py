"""Dropped-object waiting holds the robot; settled exits reuse normal planners."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.pick.stages import PickStage as S
from gr00t.rl.pick.tensor_fsm import TensorPickFSM
from gr00t.rl.pick.tensor_planning import TensorPickPlanningCoordinator
from gr00t.rl.pick.approach_station import approach_station
from gr00t.rl.robot_control.execution import TensorCommandBuffers
from gr00t.rl.robot_control.motion_math import _euler_xyz_quat
from gr00t.rl.tests.test_pick_grasp_rules import boxes
from gr00t.rl.tests.test_pick_tensor_fsm import batch


def waiting(monkeypatch, count=1, basket=False):
    env,controls,state=batch(monkeypatch,count=count)
    for c in controls:
        c.object_support_points=boxes([[.06,.06,.06]],'cpu')[0]
        if basket:
            c.basket=SimpleNamespace(boxes=torch.tensor([[[0.,0.,.2]]*8]),
                floor_lower=torch.tensor([-2.,-2.,0.]),floor_upper=torch.tensor([2.,2.,.2]))
    if basket:
        state['distractor_states']=torch.empty(count,0,13)
    fsm=TensorPickFSM(env,controls);planner=TensorPickPlanningCoordinator(controls)
    fsm.stage.fill_(int(S.LIFT_OBJECT));fsm.workflow_retries[:]=1
    fsm.transition(fsm.rows,S.RECOVER_DROPPED_OBJECT)
    planner.begin_drop_recovery(fsm,state,fsm.rows)
    return env,controls,state,fsm,planner


@pytest.mark.parametrize('basket',[False,True])
def test_wait_commands_closed_gripper_fixed_entry_joints_and_zero_base(monkeypatch,basket):
    env,_,state,fsm,planner=waiting(monkeypatch,basket=basket)
    before=state['dof_pos'][:,env.arm_joint_ids].clone()
    entry=fsm.last_ee_command_world.clone()
    # Pose/target drift must not start Cartesian feedback or walking.
    state['ee_pos'][:,0]+=.04
    state['root_states'][:,0]+=.2
    def forbidden(*a,**kw):pytest.fail('Waiting must not plan, track a Cartesian path or move the base')
    monkeypatch.setattr(fsm,'base_target',forbidden)
    monkeypatch.setattr(fsm,'arm_trajectory',forbidden)
    monkeypatch.setattr(fsm.command_compensation,'apply',forbidden)
    monkeypatch.setattr(planner,'_external_scene_geometry',forbidden)
    buffers=TensorCommandBuffers.from_env(env);buffers.base[:]=.3
    for _ in range(3):
        fsm.command(state,buffers)
        assert buffers.base.eq(0).all() and buffers.arm_joint_mode.all()
        assert buffers.gripper.eq(0).all()
        torch.testing.assert_close(buffers.arm_joint,before)
        torch.testing.assert_close(fsm.last_ee_command_world,entry)


@pytest.mark.parametrize('basket',[False,True])
def test_wait_requires_closed_jaws_and_settled_object_but_no_retreat_height(monkeypatch,basket):
    env,_,state,fsm,_=waiting(monkeypatch,basket=basket)
    state['ee_pos'][:,2]=.08  # No 30cm rise or clearance requirement remains.
    state['dof_pos'][:,env.gripper_joint_ids]=-.8
    for _ in range(70):events=fsm.advance(state)
    assert not len(events.get('recover_dropped_object_complete',[]))
    state['dof_pos'][:,env.gripper_joint_ids]=0
    for _ in range(45):
        state['object_state'][:,0]+=.005
        events=fsm.advance(state)
        assert not len(events.get('recover_dropped_object_complete',[]))
    for _ in range(80):
        events=fsm.advance(state)
        if len(events.get('recover_dropped_object_complete',[])):break
    assert events['recover_dropped_object_complete'].tolist()==[0]
    assert fsm.stage.tolist()==[int(S.RECOVER_DROPPED_OBJECT)]  # coordinator chooses the next stage


def align_station(controls,state):
    roots=state['root_states'];target=state['object_state']
    target[:,:2]=roots[:,:2]+torch.tensor([1.,0.])
    station,_=approach_station(roots[:,:2],target[:,:2],torch.zeros(len(roots)),
        torch.tensor([c.episode['seed'] for c in controls]),controls[0].collision.base_outline_points)
    distance=(target[:,:2]-station[:,:2]).norm(dim=-1)
    target[:,:2]=roots[:,:2]+torch.stack((distance,torch.zeros_like(distance)),-1)
    roots[:,3:7]=_euler_xyz_quat(torch.stack((distance*0,distance*0,station[:,2]),-1))


def test_settled_batch_routes_by_current_target_position_yaw_and_base_stability(monkeypatch):
    _,controls,state,fsm,planner=waiting(monkeypatch,count=4)
    align_station(controls,state)
    # Old cached station must have no influence on deciding whether to approach.
    fsm.hold_xy[:]=999
    state['object_state'][1,0]+=.5
    state['root_states'][2,3:7]=_euler_xyz_quat(torch.tensor([[0.,0.,1.]]))[0]
    fsm.base_stability_confirmed[:]=True;fsm.base_stability_confirmed[3]=False
    calls={}
    monkeypatch.setattr(planner,'plan_move_to_grasp',lambda f,s,r:calls.setdefault('align',r.tolist()))
    monkeypatch.setattr(planner,'plan_approach',lambda f,s,r:calls.setdefault('approach',r.tolist()))
    planner.finish_drop_recovery(fsm,state,fsm.rows)
    assert calls=={'align':[0],'approach':[1,2,3]}
    assert fsm.stage.tolist()==[int(S.MOVE_TO_GRASP),int(S.APPROACH_OBJECT),int(S.APPROACH_OBJECT),int(S.APPROACH_OBJECT)]


def test_recovery_updates_base_stability_from_current_zero_command_wait(monkeypatch):
    env,_,state,fsm,_=waiting(monkeypatch)
    buffers=TensorCommandBuffers.from_env(env)
    state['root_states'][:,7]=.1
    for _ in range(30):fsm.command(state,buffers)
    assert not fsm.base_stability_confirmed.any()
    state['root_states'][:,7]=0
    for _ in range(30):fsm.command(state,buffers)
    assert fsm.base_stability_confirmed.all()
    assert buffers.base.eq(0).all()


def test_basket_wait_dispatches_normal_alignment_without_walking(monkeypatch):
    _,_,state,fsm,planner=waiting(monkeypatch,basket=True)
    called=[]
    monkeypatch.setattr(planner,'plan_move_to_grasp',lambda f,s,r:called.extend(r.tolist()))
    def forbidden(*a,**kw):pytest.fail('Basket pick has no base approach')
    monkeypatch.setattr(planner,'plan_approach',forbidden)
    planner.plan_events(fsm,state,{'recover_dropped_object_complete':fsm.rows})
    assert called==[0] and fsm.stage.tolist()==[int(S.MOVE_TO_GRASP)]


@pytest.mark.parametrize('arrived',[False,True])
def test_wait_completion_event_dispatches_shared_next_stage(monkeypatch,arrived):
    env,controls,state,fsm,planner=waiting(monkeypatch)
    align_station(controls,state)
    if not arrived:
        state['object_state'][:,0]+=.5
    planner.begin_drop_recovery(fsm,state,fsm.rows)
    calls=[]
    monkeypatch.setattr(planner,'plan_move_to_grasp',lambda f,s,r:calls.append(('align',r.tolist())))
    monkeypatch.setattr(planner,'plan_approach',lambda f,s,r:calls.append(('approach',r.tolist())))
    buffers=TensorCommandBuffers.from_env(env)
    for _ in range(90):
        fsm.command(state,buffers)
        events=fsm.advance(state)
        if len(events.get('recover_dropped_object_complete',[])):
            planner.plan_events(fsm,state,events)
            break
    expected=S.MOVE_TO_GRASP if arrived else S.APPROACH_OBJECT
    assert fsm.stage.tolist()==[int(expected)]
    assert calls==[('align' if arrived else 'approach',[0])]
    assert fsm.workflow_retries.tolist()==[1]


def test_direct_alignment_refreshes_support_height_without_an_approach(monkeypatch):
    from gr00t.rl.pick import tensor_planning
    _,_,state,fsm,planner=waiting(monkeypatch)
    fsm.support_z[:]=.52
    state['object_state'][:,2]=.03
    scene=SimpleNamespace(select=lambda rows:scene)
    planner.carry_geometry=scene
    monkeypatch.setattr(planner,'_external_scene_geometry',lambda *a:scene)
    captured=[]
    def plan(local,*a,**kw):
        captured.append(local['support_z'].clone())
        return (local['ee_pos'][:,None],local['ee_orn'][:,None],torch.ones(len(local['ee_pos']),dtype=torch.long)),dict(pregrasp_orientation_world_wxyz=local['ee_orn'])
    monkeypatch.setattr(tensor_planning,'plan_rule_grasp',plan)
    monkeypatch.setattr(planner,'_install_arm_path',lambda f,s,r,*a,**kw:torch.ones(len(r),dtype=torch.bool))
    fsm.transition(fsm.rows,S.MOVE_TO_GRASP)
    planner.plan_move_to_grasp(fsm,state,fsm.rows)
    torch.testing.assert_close(captured[0],torch.zeros(1),atol=1e-6,rtol=0)
    torch.testing.assert_close(fsm.initial_object_z,state['object_state'][:,2])
