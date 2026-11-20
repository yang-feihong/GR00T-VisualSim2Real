"""Pregrasp uses the shared EE search and admits only collision-checked routes."""

import pytest
import torch

from gr00t.rl.auto_open.pregrasp_routes import PregraspRouteGeometry, plan_pregrasp_route
from gr00t.rl.robot_control.scene_collision import BoxSceneCollision
from gr00t.rl.tests.test_pregrasp_reachability import _gpu_pregrasp_case


def test_no_route_fails_only_blocked_rows_without_publishing_a_fallback(monkeypatch):
    planner, fsm, state, calls, failures = _gpu_pregrasp_case(monkeypatch=monkeypatch)
    planner.test_blocked_rows=torch.tensor([0])
    planner.plan_grasp(fsm,state,torch.tensor([0,1]))
    assert failures==[(0,47)]
    assert fsm.grasp_path.length[0]==0
    assert fsm.grasp_path.length[1]>0
    assert fsm.arm_align_path.length.sum()==0


def jaw_scene():
    obstacle = BoxSceneCollision(torch.tensor([[[.3, 0., .5]]]),
                                 torch.eye(3).reshape(1, 1, 3, 3),
                                 torch.tensor([[[.05, .05, .05]]]))
    geometry=PregraspRouteGeometry(obstacle, torch.tensor([0]),
        torch.tensor([[[.08, 0., 0.], [.08, .03, 0.]]], dtype=torch.float64),
        torch.eye(3, dtype=torch.float64).expand(1, 2, 3, 3),
        torch.full((1, 2, 3), .01, dtype=torch.float64))

    from gr00t.rl.robot_control.convex_mesh_collision import ConvexParts,OriginalMeshScene
    signs=geometry.centers.new_tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    vertices=geometry.centers[:,:,None]+signs[None,None]*geometry.halves[:,:,None]
    geometry.obstacles=OriginalMeshScene(obstacle,ConvexParts([vertices[:,j] for j in range(2)]))
    return geometry


def test_jaw_geometry_detects_obstacle_even_when_ee_point_is_outside():
    scene = jaw_scene()
    p = torch.tensor([[[.22, 0., .5], [0., 0., .5]]], dtype=torch.float64)
    q = p.new_tensor([1., 0., 0., 0.]).expand(1, 2, 4)
    gap = scene.gripper_clearance(scene, p, q, maximum_distance_m=.0061)
    assert gap[0, 0] < 0 and gap[0, 1] >= .006
    selected = scene.select(torch.tensor([0, 0]))
    torch.testing.assert_close(selected.clearance(p.expand(2, -1, -1), q.expand(2, -1, -1),
                                                 .0061, None), gap.expand(2, -1))


def test_inherited_jaw_contact_has_signed_clearance_and_becomes_free():
    scene = jaw_scene()
    p = torch.tensor([[[.162, 0., .5], [.155, 0., .5], [.15, 0., .5]]], dtype=torch.float64)
    q = p.new_tensor([1., 0., 0., 0.]).expand(1, 3, 4)
    gap = scene.clearance(p, q, .0061, None)
    assert -.003 < gap[0, 0] < -.001
    assert .004 < gap[0, 1] < .006
    assert gap[0, 2] >= .006


def test_resampled_and_published_jaw_paths_use_timed_contact_departure(monkeypatch):
    from gr00t.rl.auto_open.pregrasp_routes import sampled_pregrasp_route_clear
    scene=jaw_scene()
    monkeypatch.setattr(PregraspRouteGeometry, 'from_state', lambda *args: scene)
    q=torch.tensor([1.,0.,0.,0.],dtype=torch.float64).expand(1,3,4)
    p=torch.tensor([[[.162,0.,.5],[.164,0.,.5],[.15,0.,.5]]],dtype=torch.float64)
    args=(None, {}, torch.tensor([0]), {}, p, q, torch.tensor([3]))
    assert sampled_pregrasp_route_clear(*args,dt=.3).item()
    assert not sampled_pregrasp_route_clear(*args,dt=1.).item()
    p[0,1,0]=.15; p[0,2,0]=.162
    assert not sampled_pregrasp_route_clear(*args,dt=.3).item()


def test_pregrasp_adapter_calls_shared_search_with_fixed_base_and_original_target(monkeypatch):
    from gr00t.rl.auto_open import pregrasp_routes
    roots = torch.zeros(2, 13); roots[:, 3] = 1
    p = torch.tensor([[.1, 0., .5], [.2, 0., .5]])
    q = roots[:, 3:7]
    bodies = torch.zeros(2, 2, 13); bodies[..., 3] = 1; bodies[..., :3] = p[:, None]
    state = dict(root_states=roots, ee_pos=p, ee_orn=q, dof_pos=torch.zeros(2, 8),
                 robot_body_state_w=bodies)
    geometry = dict(fixed_body_idx=0, moving_body_idx=1,
                    fixed_points=torch.tensor([[-.01, -.01, -.01], [.01, .01, .01]]),
                    moving_points=torch.tensor([[-.01, -.01, -.01], [.01, .01, .01]]))
    signs=torch.tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)],dtype=torch.float64)*.01
    geometry['fixed_convex_parts']=(signs,);geometry['moving_convex_parts']=(signs,)
    end = p[1:] + .1
    def search(local, target, target_q, limits, collision, scene, *, dt):
        torch.testing.assert_close(local['root_states'], roots[1:].double())
        torch.testing.assert_close(target, end.double())
        torch.testing.assert_close(target_q, q[1:].double())
        assert local['arm_joint_positions'].shape == (1, 6)
        assert collision is scene and dt == .02
        return 'shared result'
    monkeypatch.setattr(pregrasp_routes, 'plan_ee_path', search)
    assert plan_pregrasp_route(object(), state, torch.tensor([1]), geometry, end, q[1:],
                              torch.arange(6), torch.zeros(6, 2)) == 'shared result'


@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_published_retract_cannot_inherit_contact_from_replaced_reference_zero(monkeypatch,dtype):
    from gr00t.rl.auto_open.pregrasp_routes import sampled_pregrasp_route_clear
    scene=jaw_scene()
    monkeypatch.setattr(PregraspRouteGeometry,'from_state',lambda *args:scene)
    q=torch.tensor([1.,0.,0.,0.],dtype=dtype).expand(1,3,4)
    p=torch.tensor([[[.162,0.,.5],[.155,0.,.5],[.15,0.,.5]]],dtype=dtype)
    state=dict(ee_pos=p.new_tensor([[.15,0.,.5]]),ee_orn=q[:,0])
    args=(None,state,torch.tensor([0]),{},p,q,torch.tensor([3]))
    # Treating the colliding published first reference as measured grants
    # initial contact grace incorrectly. The real measured pose is clear.
    assert sampled_pregrasp_route_clear(*args,dt=.3).item()
    assert not sampled_pregrasp_route_clear(*args,dt=.3,measured_start=True).item()
    state['ee_pos']=p[:,0]
    assert sampled_pregrasp_route_clear(*args,dt=.3,measured_start=True).item()
    # Adding measured sample zero must not shift the one-second deadline.
    p[0,1,0]=.162
    assert not sampled_pregrasp_route_clear(*args,dt=1.,measured_start=True).item()


def test_shared_search_routes_jaws_around_scene_obstacle(monkeypatch):
    from types import SimpleNamespace
    from gr00t.rl.robot_control import pose_planning
    from gr00t.rl.robot_control.ee_planning import check_edges
    from gr00t.rl.robot_control.motion_planning import plan_ee_path

    scene = jaw_scene()
    start = torch.tensor([[0., 0., .5]], dtype=torch.float64)
    end = start + start.new_tensor([.6, 0., 0.])
    q = start.new_tensor([[1., 0., 0., 0.]])
    state = dict(ee_pos=start, ee_orn=q, root_states=start.new_zeros(1, 13),
                 arm_joint_positions=start.new_zeros(1, 6))
    monkeypatch.setattr(pose_planning, 'solve_pose_grid', lambda p, *a, **kw: SimpleNamespace(
        position_error=torch.zeros_like(p), orientation_error=torch.zeros_like(p),
        arm_joint_positions=p.new_zeros(*p.shape[:-1], 6)))
    monkeypatch.setattr(pose_planning, 'validate_pose_path', lambda p, *a, **kw:
                        (torch.ones(len(p), dtype=torch.bool), {}))
    assert not check_edges(state, start, q, end, q, None, scene, scene).item()
    nodes, quats, lengths, found = plan_ee_path(state, end, q, start.new_tensor([[-3., 3.]] * 6),
                                               scene, scene, node_sampler=_detour_nodes, node_refiner=None)
    assert found.item() and lengths.item() > 2
    torch.testing.assert_close(nodes[:, 0], start)
    torch.testing.assert_close(nodes[:, lengths.item() - 1], end)
    for edge in range(lengths.item() - 1):
        assert check_edges(state, nodes[:, edge], quats[:, edge], nodes[:, edge + 1],
                           quats[:, edge + 1], None, scene, scene).item()


def test_obstacle_snapshot_includes_panel_only_when_requested(monkeypatch):
    from types import SimpleNamespace
    from gr00t.rl.auto_open import approach_planning, geometry
    seen = []
    monkeypatch.setattr(geometry, '_resolved_door_prim_path', lambda env, row: '/door')
    monkeypatch.setattr(approach_planning, 'authored_subtree_collision',
                        lambda *a, **kw: seen.append(kw['predicate']) or object())
    env = SimpleNamespace(num_envs=1, scene=SimpleNamespace(env_origins=torch.zeros(1, 3)),
                          sim=SimpleNamespace(stage=SimpleNamespace(GetPrimAtPath=lambda p: p)))
    approach_planning.approach_scene_collision(env)
    approach_planning.approach_scene_collision(env, include_panel=True)
    assert seen == [approach_planning._approach_obstacle, None]


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_room_mesh_obstacles_are_checked_with_jaw_boxes(device):
    from gr00t.rl.robot_control.scene_collision import MeshSceneCollision
    from gr00t.rl.robot_control.triangle_collision import TriangleCollision
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    triangles = torch.tensor([[[.3, -1., 0.], [.3, 1., 0.], [.3, 1., 1.]],
                              [[.3, -1., 0.], [.3, 1., 1.], [.3, -1., 1.]]], device=device)
    obstacles = MeshSceneCollision([TriangleCollision(triangles, device)],
                                   torch.tensor([0], device=device), torch.zeros(1, 3, device=device))
    reference = jaw_scene()
    scene = PregraspRouteGeometry(obstacles, reference.rows.to(device), reference.centers.to(device),
                                  reference.axes.to(device), reference.halves.to(device))
    from gr00t.rl.robot_control.convex_mesh_collision import ConvexParts,OriginalMeshScene
    signs=scene.centers.new_tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    vertices=scene.centers[:,:,None]+signs[None,None]*scene.halves[:,:,None]
    scene.obstacles=OriginalMeshScene(obstacles,ConvexParts([vertices[:,j] for j in range(2)]))
    p = torch.tensor([[[.22, 0., .5], [0., 0., .5]]], dtype=torch.float64, device=device)
    q = p.new_tensor([1., 0., 0., 0.]).expand(1, 2, 4)
    gap = scene.clearance(p, q, .0061, None)
    assert gap[0, 0] < 0 and gap[0, 1] >= .006



def test_collision_in_resampled_reference_fails_before_publication(monkeypatch):
    planner, fsm, state, calls, failures = _gpu_pregrasp_case(monkeypatch=monkeypatch)
    # A rejected complete route never publishes a pregrasp or partial grasp.
    planner.test_blocked_rows=torch.tensor([0,1])
    planner.plan_grasp(fsm,state,torch.tensor([0,1]))
    assert failures==[(0,47),(1,47)]
    assert fsm.grasp_path.length.sum()==0
    assert fsm.arm_align_path.length.sum()==0


def _detour_nodes(state, end, end_q, limits):
    start = state['ee_pos']
    delta = end - start
    points = torch.stack((start + delta / 3 + start.new_tensor([0., .2, 0.]),
                          start + 2 * delta / 3 + start.new_tensor([0., .2, 0.])), 1)
    return points.repeat(1, 4, 1), end_q[:, None].expand(-1, 8, -1)
