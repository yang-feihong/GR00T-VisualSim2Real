"""Rejected panel candidate slots must never consume roadmap searches."""
from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.auto_open.ee_stage_routes import sample_target_route


@pytest.mark.parametrize('eligible', [[False, True, False, True], [False] * 4])
def test_unqualified_slots_skip_route_search_and_keep_output_indices(eligible):
    calls = []
    p0 = torch.tensor([[.1, .2, 1.], [.3, .4, 1.]], dtype=torch.float64)
    q0 = torch.tensor([[1., 0., 0., 0.]] * 2, dtype=torch.float64)
    state = dict(ee_pos=p0, ee_orn=q0, ee_goal_cart_world=p0,
                 ee_goal_orn_quat_world=q0)
    rows = torch.tensor([0, 1, 1, 0])
    end = torch.tensor([[.5, .2, 1.], [.6, .4, 1.], [.7, .4, 1.], [.8, .2, 1.]], dtype=torch.float64)
    end_q = q0[rows]
    mask = torch.tensor(eligible)

    def route(state, rr, target, orientation):
        calls.append((rr.clone(), target.clone()))
        return (torch.stack((p0[rr], target), 1),
                torch.stack((q0[rr], orientation), 1),
                torch.full_like(rr, 2), torch.ones_like(rr, dtype=torch.bool))

    planner = SimpleNamespace(
        planning_environment=SimpleNamespace(dt=.02), _retract_route=route,
        pull_geometry=SimpleNamespace(_sample=lambda p, q, n: (p, q, n, torch.zeros_like(n, dtype=torch.bool))),
        _retract_route_clear=lambda state, rr, *args: torch.ones_like(rr, dtype=torch.bool))
    p, q, n, found = sample_target_route(planner, state, rows, end, end_q, 8, eligible=mask)
    assert len(calls) == int(mask.any())
    if mask.any():
        torch.testing.assert_close(calls[0][0], rows[mask])
        torch.testing.assert_close(calls[0][1], end[mask])
        # Filtering preserves each admitted candidate's exact original route.
        old_p, old_q, old_n, old_found = sample_target_route(planner, state, rows, end, end_q, 8)
        for new, old in [(p, old_p), (q, old_q), (n, old_n), (found, old_found)]:
            torch.testing.assert_close(new[mask], old[mask])
    assert not found[~mask].any()
    assert (n[~mask] == 1).all()
    torch.testing.assert_close(p[~mask], p0[rows[~mask], None].expand(-1, 8, -1))
    torch.testing.assert_close(q[~mask], q0[rows[~mask], None].expand(-1, 8, -1))
