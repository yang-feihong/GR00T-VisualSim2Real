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
    torch.testing.assert_close(fsm.coupled_approach_ee.positions[0],fsm.coupled_approach_ee.positions[1])
    torch.testing.assert_close(fsm.coupled_approach_ee.orientations[0],fsm.coupled_approach_ee.orientations[1])
    assert fsm.base_path.length[0]==fsm.base_path.length[1]
    assert fsm.coupled_approach_ee.length[0]==fsm.coupled_approach_ee.length[1]
    assert planner.planning_events['approach_object_plan']=='plan_approach'


@pytest.mark.parametrize('attempt',[0,1])
def test_route_rejection_does_not_publish_arm_plan_or_revive_failed_row(monkeypatch,attempt):
    _,_,state,fsm,planner=setup(monkeypatch)
    fsm.workflow_retries.fill_(attempt)
    before=fsm.coupled_approach_ee.positions.clone()
    monkeypatch.setattr(tensor_planning,'plan_pick_approach',lambda env,live,g,ground,rows,start,*args:(start,start[:,None],torch.zeros(1,dtype=torch.bool),{}))
    def forbidden(*args,**kwargs):pytest.fail('Rejected approach must not request gaze')
    monkeypatch.setattr(tensor_planning,'plan_approach_gaze_batch',forbidden)
    planner.plan_approach(fsm,state,fsm.rows)
    assert fsm.failure_code.tolist()==[23]
    assert fsm.stage.tolist()==[int(fsm.Stage.FAILURE)]
    torch.testing.assert_close(fsm.coupled_approach_ee.positions,before)


def test_empty_approach_does_not_read_geometry(monkeypatch):
    planner=TensorPickPlanningCoordinator([SimpleNamespace(geometry=None)])
    planner.plan_approach(None,None,torch.empty(0,dtype=torch.long))


@pytest.mark.parametrize('target_dtype', [torch.float32, torch.float64])
def test_held_place_promotes_measured_pose_without_changing_values_or_unselected_rows(monkeypatch, target_dtype):
    _, controls, state, fsm, planner = setup(monkeypatch, count=3)
    fsm.start_held = True
    points = boxes([[.06, .06, .06]] * 3, 'cpu')
    fsm.transfer = SimpleNamespace(points=points, point_mask=torch.ones(points.shape[:2], dtype=torch.bool))
    for c in controls:
        c.episode['external_support'] = {'object_position': [1., 0., .45], 'support_z': .42}
    state['ee_pos'] = torch.tensor([[.36, .02, .42], [.41, .03, .51], [.55, -.01, .62]])
    fsm.target = fsm.target.to(target_dtype)
    assert state['ee_pos'].dtype == torch.float32
    original = fsm.target.clone()
    rows = torch.tensor([2, 0])

    def route(env, live, geometry, ground, selected, start, *args, **kwargs):
        assert kwargs['carried_corners'].shape == (3, 1, 8, 3)
        end = start + start.new_tensor([.4, 0, 0])
        return end, end[:, None], torch.ones(len(selected), dtype=torch.bool), {}

    def forbidden(*args, **kwargs):
        pytest.fail('Held placement must retain joint carrying rather than plan a gaze motion')

    monkeypatch.setattr(tensor_planning, 'plan_pick_approach', route)
    monkeypatch.setattr(tensor_planning, 'plan_approach_gaze_batch', forbidden)
    planner.plan_approach(fsm, state, rows)
    assert torch.equal(fsm.target[rows], state['ee_pos'][rows].to(target_dtype))
    assert torch.equal(fsm.target[1], original[1])
    assert fsm.approach_gaze_valid[rows].all()


def test_basket_place_approaches_external_support_and_keeps_filtered_gaze_target(monkeypatch):
    _, controls, state, fsm, planner = setup(monkeypatch, count=3)
    fsm.basket = object()
    fsm.place_enabled = True
    ground = torch.tensor([10., 20., 30.])
    fsm.command_compensation.ground_z[:] = ground
    destinations = torch.tensor([[2., 1., 10.45], [4., 2., 20.25], [6., 3., 30.65]])
    support_z = ground + torch.tensor([.42, .22, .62])
    for row, c in enumerate(controls):
        c.episode['external_support'] = {
            'object_position': destinations[row].tolist(),
            'support_z': float(support_z[row]),
        }
    # A thin basket object above 60cm would fail the external grasp gate.
    state['object_state'][:, :3] = torch.tensor([.05, .02, .64])
    def forbidden(*args, **kwargs):
        pytest.fail('Basket placement approach must not classify the carried object as an external grasp')
    monkeypatch.setattr(planner, 'current_approach_profile', forbidden)
    planner.external_geometry = SimpleNamespace(with_target=forbidden)
    rows = torch.tensor([2, 0])
    def route(env, live, geometry, ground_z, selected, start, initial, target, height, seeds, outline):
        torch.testing.assert_close(selected, rows)
        torch.testing.assert_close(target, destinations[rows, :2])
        torch.testing.assert_close(height, support_z[rows] - ground[rows])
        end = start + start.new_tensor([.4, 0, 0])
        return end, end[:, None], torch.tensor([False, True]), {}
    gaze_targets = []
    def gaze(roots, joints, target, *args, **kwargs):
        gaze_targets.append(target.clone())
        count = roots.shape[1]
        return (
            state['ee_pos'][:1, None].expand(-1, count, -1),
            state['ee_orn'][:1, None].expand(-1, count, -1),
            {'valid': torch.ones(1, dtype=torch.bool)},
        )
    monkeypatch.setattr(tensor_planning, 'plan_pick_approach', route)
    monkeypatch.setattr(tensor_planning, 'plan_approach_gaze_batch', gaze)
    monkeypatch.setattr(planner, '_install_arm_path', lambda *a, **k: torch.ones(1, dtype=torch.bool))
    planner.plan_approach(fsm, state, rows)
    assert fsm.failure_code.tolist() == [0, 0, 23]
    torch.testing.assert_close(gaze_targets[0], destinations[:1])
    torch.testing.assert_close(fsm.approach_target[:1], destinations[:1])
    torch.testing.assert_close(fsm.support_z[rows], support_z[rows])
    assert fsm.base_path.length[0] > 1
    assert fsm.base_path.length[2] == 0
