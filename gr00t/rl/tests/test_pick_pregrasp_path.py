"""Generation without post-plan gates; insertion uses the accepted, measured pose."""

from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.robot_control import ee_planning
from gr00t.rl.tests.test_auto_open_pregrasp_routes import _detour_nodes

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])






@pytest.mark.parametrize("device", DEVICES)
def test_generation_checks_reachable_detours(monkeypatch, device):
    from gr00t.rl.robot_control import pose_planning

    start = torch.tensor([[0, 0, 0.5], [0, 0, 0.5]], device=device)
    end = start + start.new_tensor([0.6, 0, 0])
    q = start.new_tensor([[1, 0, 0, 0]]).expand(2, -1)
    state = dict(ee_pos=start, ee_orn=q, root_states=start.new_zeros(2, 13), arm_joint_positions=start.new_zeros(2, 6))

    class Scene:
        supports_query_mask = True

        def __init__(self, blocked):
            self.blocked = blocked

        def select(self, rows):
            return Scene(self.blocked[rows])

    def clearance(scene, p, q, **kwargs):
        distance = (p - p.new_tensor([0.3, 0, 0.5])).norm(dim=-1) - 0.08
        return torch.where(scene.blocked[:, None], distance, 1.0)

    inverse_requests = []
    def solve(p, q, *a, **kw):
        inverse_requests.append(p.shape)
        return SimpleNamespace(position_error=torch.zeros_like(p),
            orientation_error=torch.zeros_like(p),
            arm_joint_positions=p.new_zeros(*p.shape[:-1], 6))
    monkeypatch.setattr(pose_planning, "solve_pose_grid", solve)
    monkeypatch.setattr(pose_planning, "validate_pose_path",
        lambda p, *a, **kw: (torch.ones(len(p), device=p.device, dtype=torch.bool), {}))
    scene = Scene(torch.tensor([True, False], device=device))
    collision = SimpleNamespace(gripper_clearance=clearance)
    p, orn, lengths, found = ee_planning.plan_ee_path(
        state, end, q, start.new_tensor([[-3, 3]] * 6), collision, scene, node_sampler=_detour_nodes, node_refiner=None
    )
    assert found.all()
    assert inverse_requests
    assert lengths[0] > 2 and lengths[1] == 2
    torch.testing.assert_close(p[:, 0], start.double())
    torch.testing.assert_close(p[:, -1], end.double())
    for row in range(2):
        n = int(lengths[row])
        for edge in range(n - 1):
            assert ee_planning.check_edges(
                {k: v[row : row + 1] for k, v in state.items()},
                p[row : row + 1, edge],
                orn[row : row + 1, edge],
                p[row : row + 1, edge + 1],
                orn[row : row + 1, edge + 1],
                None,
                collision,
                scene.select(torch.tensor([row], device=device)),
            ).all()
