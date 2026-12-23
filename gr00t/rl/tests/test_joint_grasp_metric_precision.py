"""Sparse grasp diagnostics accept the route solver's collision precision."""
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize('metric_dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_route_metrics_promote_into_sparse_planning_diagnostics(monkeypatch, metric_dtype, device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from gr00t.rl.auto_open import joint_grasp, joint_grasp_endpoint, grasp_kinematics, ee_endpoint_route

    n, capacity = 3, 2
    start = torch.tensor([[.3, 0., .9]] * n, dtype=torch.float64, device=device)
    orientation = start.new_tensor([[1., 0., 0., 0.]]).expand(n, -1)
    eligible = torch.tensor([[True], [False], [True]], device=device)

    def endpoints(model, scene, lever, rows, center, rotation, *args):
        return (center[:, None], rotation[:, None], start.new_zeros(n, 1),
                eligible.clone(), torch.ones_like(eligible), start.new_ones(n, 1))

    monkeypatch.setattr(joint_grasp_endpoint, 'solve_grasp_endpoints', endpoints)
    monkeypatch.setattr(grasp_kinematics, 'endpoint_inverse', lambda p, *args:
                        (torch.ones(len(p), dtype=torch.bool, device=device), p.new_zeros(len(p), 6)))
    scene = SimpleNamespace(room=None)

    def route(model, scene, lever, state, rows, goal, rotation, aperture, *args, **kwargs):
        assert rows.tolist() == [0, 2]
        scene._ee_gradient_last_metrics = dict(
            initial_obstacle_cost=torch.tensor([1.25, 2.5], dtype=metric_dtype, device=device),
            final_obstacle_cost=torch.tensor([.125, .25], dtype=metric_dtype, device=device))
        guide = SimpleNamespace(inverse_witness=goal.new_zeros(2, capacity, 6),
            main_objective_evaluations=torch.tensor([3, 4], device=device),
            aperture_objective_evaluations=torch.tensor([1, 2], device=device),
            mesh_valid=torch.ones(2, dtype=torch.bool, device=device),
            inverse_valid=torch.ones(2, dtype=torch.bool, device=device))
        return (goal[:, None].expand(-1, capacity, -1),
                rotation[:, None].expand(-1, capacity, -1),
                aperture[:, None].expand(-1, capacity), torch.full((2,), capacity, device=device),
                torch.ones(2, dtype=torch.bool, device=device), guide)

    monkeypatch.setattr(ee_endpoint_route, 'plan_endpoint_route', route)
    roots = start.new_zeros(n, 13)
    roots[:, 3] = 1.
    state = dict(ee_goal_cart_world=start, ee_goal_orn_quat_world=orientation,
                 gripper_command=start.new_zeros(n, 1), root_states=roots,
                 dof_pos=start.new_zeros(n, 6))
    result = joint_grasp.plan_joint_grasp(state, torch.arange(n, device=device), SimpleNamespace(), scene,
        start + .01, start.new_tensor([[0., 1., 0.]]).expand(n, -1),
        start.new_full((n,), .01), start.new_full((n,), .08),
        start.new_full((n,), -1.), start.new_zeros(n), orientation, torch.arange(6, device=device),
        start.new_tensor([[-3., 3.]] * 6), capacity=capacity,
        door_normal=start.new_tensor([[-1., 0., 0.]]).expand(n, -1), panel_body_index=0)

    assert result.valid.tolist() == [True, False, True]
    torch.testing.assert_close(result.diagnostics['red_refinement_before'],
                               start.new_tensor([1.25, 0., 2.5]))
    torch.testing.assert_close(result.diagnostics['red_refinement_after'],
                               start.new_tensor([.125, 0., .25]))
