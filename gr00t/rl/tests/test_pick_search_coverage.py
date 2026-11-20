"""Coverage and grasp-mode contracts for the fixed-budget wrist bank."""
import math
import torch

from gr00t.rl.robot_control.precision import planning_tensor
from gr00t.rl.pick import pregrasp_search as search
from gr00t.rl.pick.insertion import nominal_insertion_direction


def candidates(monkeypatch, top, sensitive, *, coincident=False):
    n = len(top)
    roots = torch.zeros(n, 13)
    roots[:, 3] = 1
    obj = roots.clone()
    obj[:, 0] = 0 if coincident else .5
    obj[:, 2] = .5
    q = roots[:, 3:7].clone()
    q[torch.tensor(top)] = torch.tensor([math.sqrt(.5), 0, math.sqrt(.5), 0])
    state = dict(root_states=roots, object_state=obj, ee_pos=roots[:, :3], ee_orn=q)
    profile = dict(top_allowed=torch.tensor(top), direction_sensitive=torch.tensor(sensitive),
                   top_long_axis_graspable_size=torch.ones(n, dtype=torch.bool),
                   top_short_axis_graspable_size=torch.ones(n, dtype=torch.bool))
    points = torch.cartesian_prod(torch.tensor([-.03, .03]), torch.tensor([-.02, .02]),
                                 torch.tensor([-.02, .02]))[None].expand(n, -1, -1)
    result = search.pose_candidates(state, points, torch.ones(n, 8, dtype=torch.bool),
                                    torch.zeros(n), q, profile, None, None)
    return result, q


def test_fixed_budget_modes_and_normalization_in_mixed_batch(monkeypatch):
    (p, q, allowed), _ = candidates(monkeypatch, [True, False, True, False],
                                               [False, False, True, True])
    assert p.shape == (4, search.CANDIDATE_COUNT, 3) and q.shape == (4, search.CANDIDATE_COUNT, 4)
    assert allowed.shape == (4, search.CANDIDATE_COUNT)
    torch.testing.assert_close(q.norm(dim=-1), planning_tensor(torch.ones(4, search.CANDIDATE_COUNT)))
    axis = nominal_insertion_direction(q.flatten(0, 1)).reshape(4, search.CANDIDATE_COUNT, 3)
    assert (axis[[0,2],:,2] == -1).all()
    assert (axis[[1,3],:,2] == 0).all()
    assert allowed.any(-1).all()




def test_body_directed_lean_is_finite_for_coincident_xy(monkeypatch):
    (_, q, _), _ = candidates(monkeypatch, [True], [False], coincident=True)
    assert torch.isfinite(q).all()
    torch.testing.assert_close(q.norm(dim=-1), planning_tensor(torch.ones(1, search.CANDIDATE_COUNT)))
