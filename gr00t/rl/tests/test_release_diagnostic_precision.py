"""Release diagnostics preserve counts, predicates, and floating measurements."""
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_restore_records_numeric_metrics_without_boolean_coercion(monkeypatch, device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from gr00t.rl.auto_open import ee_release
    from gr00t.rl.auto_open.tensor_stage_planning import GPUStagePlanningMixin

    planner = GPUStagePlanningMixin()
    planner._sample_gpu_retract = lambda fsm, state, rows: rows
    planner.path_diagnostics = []
    planner.retract_scene = SimpleNamespace(_ee_release_last_metrics=dict(
        main_objective_evaluations=20, aperture_objective_evaluations=8,
        mesh_clear=torch.tensor([True, False], device=device),
        residual=torch.tensor([.125, .25], dtype=torch.float64, device=device)))
    rows = torch.tensor([1, 0], device=device)
    origin = torch.zeros(2, 3, device=device)
    rotation = origin.new_tensor([[1., 0., 0., 0.]]).expand(2, -1)
    fsm = SimpleNamespace(active_arm_retract_pose_local=origin.new_zeros(2, 6),
        env=SimpleNamespace(get_goal_reference_quat=lambda: rotation,
                            get_goal_reference_origin=lambda: origin,
                            get_goal_center_offset_local=lambda: origin),
        fail=lambda rows, code: None)

    def rejected(*args):
        return (origin.double()[:, None].expand(-1, 3, -1),
                rotation.double()[:, None].expand(-1, 3, -1),
                origin.double(), torch.full((2,), 3, device=device),
                torch.zeros(2, dtype=torch.bool, device=device), torch.zeros_like(rows))

    monkeypatch.setattr(ee_release, 'plan_release_route', rejected)
    planner._plan_joint_restore(fsm, {}, rows)
    label, owners, metrics = planner.path_diagnostics[-1]
    assert label == 'joint_release_gates'
    assert owners.tolist() == [1, 0]
    for key, expected in [('main_objective_evaluations', 20), ('aperture_objective_evaluations', 8)]:
        assert metrics[key].dtype == torch.int64
        assert metrics[key].item() == expected
    assert metrics['mesh_clear'].dtype == torch.bool
    assert metrics['mesh_clear'].tolist() == [True, False]
    assert metrics['residual'].dtype == torch.float64
    assert metrics['residual'].tolist() == [.125, .25]
