"""Lift arrival retries reuse the current target pose and normal planners."""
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


def retry_ready(monkeypatch, count=1, basket=False):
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
    return env,controls,state,fsm,planner


def align_station(controls,state):
    roots=state['root_states'];target=state['object_state']
    target[:,:2]=roots[:,:2]+torch.tensor([1.,0.])
    station,_=approach_station(roots[:,:2],target[:,:2],torch.zeros(len(roots)),
        torch.tensor([c.episode['seed'] for c in controls]),controls[0].collision.base_outline_points)
    distance=(target[:,:2]-station[:,:2]).norm(dim=-1)
    target[:,:2]=roots[:,:2]+torch.stack((distance,torch.zeros_like(distance)),-1)
    roots[:,3:7]=_euler_xyz_quat(torch.stack((distance*0,distance*0,station[:,2]),-1))


def test_settled_batch_routes_by_current_target_position_yaw_and_base_stability(monkeypatch):
    _,controls,state,fsm,planner=retry_ready(monkeypatch,count=4)
    align_station(controls,state)
    # Old cached station must have no influence on deciding whether to approach.
    fsm.hold_xy[:]=999
    state['object_state'][1,0]+=.5
    state['root_states'][2,3:7]=_euler_xyz_quat(torch.tensor([[0.,0.,1.]]))[0]
    fsm.base_stability_confirmed[:]=True;fsm.base_stability_confirmed[3]=False
    calls={}
    monkeypatch.setattr(planner,'plan_move_to_grasp',lambda f,s,r:calls.setdefault('align',r.tolist()))
    monkeypatch.setattr(planner,'plan_approach',lambda f,s,r:calls.setdefault('approach',r.tolist()))
    planner.retry_pick(fsm,state,fsm.rows)
    assert calls=={'align':[0],'approach':[1,2,3]}
    assert fsm.stage.tolist()==[int(S.MOVE_TO_GRASP),int(S.APPROACH_OBJECT),int(S.APPROACH_OBJECT),int(S.APPROACH_OBJECT)]


def test_basket_retry_dispatches_normal_alignment_without_walking(monkeypatch):
    _,_,state,fsm,planner=retry_ready(monkeypatch,basket=True)
    called=[]
    monkeypatch.setattr(planner,'plan_move_to_grasp',lambda f,s,r:called.extend(r.tolist()))
    def forbidden(*a,**kw):pytest.fail('Basket pick has no base approach')
    monkeypatch.setattr(planner,'plan_approach',forbidden)
    planner.plan_events(fsm,state,{'retry_pick_plan':fsm.rows})
    assert called==[0] and fsm.stage.tolist()==[int(S.MOVE_TO_GRASP)]


def test_direct_alignment_refreshes_support_height_without_an_approach(monkeypatch):
    from gr00t.rl.pick import tensor_planning
    _,_,state,fsm,planner=retry_ready(monkeypatch)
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
