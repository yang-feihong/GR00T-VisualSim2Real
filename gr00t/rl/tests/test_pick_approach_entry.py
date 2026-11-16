"""Every grasp attempt enters the same approach planner from measured state."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.pick import tensor_planning
from gr00t.rl.pick.tensor_fsm import TensorPickFSM
from gr00t.rl.pick.tensor_planning import TensorPickPlanningCoordinator
from gr00t.rl.tests.test_pick_tensor_fsm import batch
from gr00t.rl.tests.test_pick_grasp_rules import boxes


def setup(monkeypatch, count=1):
    env, controls, state = batch(monkeypatch, count=count)
    for c in controls:
        c.object_support_points = boxes([[.06,.06,.06]], 'cpu')[0]
    fsm=TensorPickFSM(env,controls)
    planner=TensorPickPlanningCoordinator(controls)
    scene=SimpleNamespace(select=lambda rows:rows)
    planner.carry_geometry=scene
    monkeypatch.setattr(planner,'_external_scene_geometry',lambda *a:scene)
    return env,controls,state,fsm,planner


def test_identical_live_states_have_identical_paths_for_first_and_second_attempt(monkeypatch):
    env,controls,state,fsm,planner=setup(monkeypatch,2)
    fsm.workflow_retries[:]=torch.tensor([0,1])
    # Deliberately stale episode descriptors must not be planning inputs.
    controls[0].episode.update(base_xy=[99,99],base_yaw=2.,support_z=100.)
    controls[1].episode.update(seed=controls[0].episode['seed'],base_xy=[-99,-99],support_z=-100.)
    requests=[]
    def route(env,live,geometry,ground,rows,start,initial,target,height,seeds,outline):
        torch.testing.assert_close(initial,live['root_states'][rows,:2])
        torch.testing.assert_close(target,live['object_state'][rows,:2])
        torch.testing.assert_close(height,torch.zeros(2),atol=1e-6,rtol=0)
        destination=start+start.new_tensor([.4,0,0])
        return destination,destination[:,None],torch.ones(2,dtype=torch.bool),{}
    def gaze(roots,joints,target,*args,**kwargs):
        requests.append(target.clone())
        return state['ee_pos'][:,None].expand(-1,roots.shape[1],-1),state['ee_orn'][:,None].expand(-1,roots.shape[1],-1),{'valid':torch.ones(2,dtype=torch.bool)}
    monkeypatch.setattr(tensor_planning,'plan_pick_approach',route)
    monkeypatch.setattr(tensor_planning,'plan_approach_gaze_batch',gaze)
    planner.plan_approach(fsm,state,fsm.rows)
    assert len(requests)==1 and not fsm.failure_code.any()
    torch.testing.assert_close(fsm.base_path.poses[0],fsm.base_path.poses[1])
    torch.testing.assert_close(fsm.arm_path.positions[0],fsm.arm_path.positions[1])
    torch.testing.assert_close(fsm.arm_path.orientations[0],fsm.arm_path.orientations[1])
    assert fsm.base_path.length[0]==fsm.base_path.length[1]
    assert fsm.arm_path.length[0]==fsm.arm_path.length[1]
    assert planner.planning_events['approach_object_plan']=='plan_approach'


@pytest.mark.parametrize('attempt',[0,1])
def test_route_rejection_does_not_publish_arm_plan_or_revive_failed_row(monkeypatch,attempt):
    _,_,state,fsm,planner=setup(monkeypatch)
    fsm.workflow_retries.fill_(attempt)
    before=fsm.arm_path.positions.clone()
    monkeypatch.setattr(tensor_planning,'plan_pick_approach',lambda env,live,g,ground,rows,start,*args:(start,start[:,None],torch.zeros(1,dtype=torch.bool),{}))
    def forbidden(*args,**kwargs):pytest.fail('Rejected approach must not request gaze')
    monkeypatch.setattr(tensor_planning,'plan_approach_gaze_batch',forbidden)
    planner.plan_approach(fsm,state,fsm.rows)
    assert fsm.failure_code.tolist()==[23]
    assert fsm.stage.tolist()==[int(fsm.Stage.FAILURE)]
    torch.testing.assert_close(fsm.arm_path.positions,before)


def test_empty_approach_does_not_read_geometry(monkeypatch):
    planner=TensorPickPlanningCoordinator([SimpleNamespace(geometry=None)])
    planner.plan_approach(None,None,torch.empty(0,dtype=torch.long))
