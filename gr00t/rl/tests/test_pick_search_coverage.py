"""Coverage and grasp-mode contracts for the fixed-budget wrist bank."""
import math
import torch

from gr00t.rl.robot_control.precision import planning_tensor, command_tensor
from gr00t.rl.pick import pregrasp_search as search
from gr00t.rl.pick.insertion import nominal_insertion_direction


def candidates(monkeypatch, top, sensitive, *, coincident=False):
    n = len(top)
    roots = torch.zeros(n, 13)
    roots[:, 3] = 1
    obj = roots.clone()
    obj[:, 0] = 0 if coincident else 1
    obj[:, 2] = .8
    q = roots[:, 3:7].clone()
    q[torch.tensor(top)] = torch.tensor([math.sqrt(.5), 0, math.sqrt(.5), 0])
    state = dict(root_states=roots, object_state=obj, ee_pos=roots[:, :3], ee_orn=q)
    def start(s, points, mask, orientation, *args, **kwargs):
        return s['object_state'][:, :3] - .08 * nominal_insertion_direction(orientation), {}
    monkeypatch.setattr(search, 'insertion_start', start)
    profile = dict(top_allowed=torch.tensor(top), direction_sensitive=torch.tensor(sensitive),
                   top_long_axis_graspable_size=torch.ones(n, dtype=torch.bool),
                   top_short_axis_graspable_size=torch.ones(n, dtype=torch.bool))
    points = torch.cartesian_prod(torch.tensor([-.03, .03]), torch.tensor([-.02, .02]),
                                 torch.tensor([-.04, .04]))[None].expand(n, -1, -1)
    result = search.pose_candidates(state, points, torch.ones(n, 8, dtype=torch.bool),
                                    torch.zeros(n), q, profile, None, None, .08)
    return result, q


def test_fixed_budget_modes_and_normalization_in_mixed_batch(monkeypatch):
    (p, q, allowed), _ = candidates(monkeypatch, [True, False, True, False],
                                               [False, False, True, True])
    assert p.shape == (4, 135, 3) and q.shape == (4, 135, 4)
    assert allowed.shape == (4, 135)
    torch.testing.assert_close(q.norm(dim=-1), planning_tensor(torch.ones(4, 135)))
    axis = nominal_insertion_direction(q.flatten(0, 1)).reshape(4, 135, 3)
    torch.testing.assert_close(axis[[0, 2], :, 2], planning_tensor(-torch.ones(2, 135)))
    torch.testing.assert_close(axis[[1, 3], :, 2], planning_tensor(torch.zeros(2, 135)))


def test_top_keeps_small_tilt_ring_and_adds_body_directed_lean(monkeypatch):
    (_, q, allowed), nominal = candidates(monkeypatch, [True, True], [False, True])
    q = q[:, ::5]
    phi = torch.arange(8) * math.pi / 4
    tilt = torch.stack((phi*0, phi.cos(), phi.sin()), -1)
    delta = torch.cat((torch.full((8, 1), math.cos(math.pi/24)),
                       tilt * math.sin(math.pi/24)), -1)
    expected = search._quat_multiply(nominal[:, None], delta[None])
    torch.testing.assert_close(q[:, 9:17], planning_tensor(expected))
    forward = search._quat_rotate(q[:, 8], torch.tensor([1., 0, 0]))
    torch.testing.assert_close(forward[:, 0], planning_tensor(torch.full((2,), .5)))
    torch.testing.assert_close(forward[:, 1], planning_tensor(torch.zeros(2)), atol=1e-6, rtol=0)
    assert allowed[:, 8*5:9*5].all()
    # Sensitive faces use the original zero/pi heading pair, plus valid leans.
    torch.testing.assert_close(q[1, 0], planning_tensor(nominal[1]))
    assert not torch.allclose(q[1, 2], q[1, 3])


def test_body_directed_lean_is_finite_for_coincident_xy(monkeypatch):
    (_, q, _), _ = candidates(monkeypatch, [True], [True], coincident=True)
    assert torch.isfinite(q).all()
    torch.testing.assert_close(q.norm(dim=-1), planning_tensor(torch.ones(1, 135)))


def test_sensitive_side_refill_is_defined_in_the_support_frame(monkeypatch):
    (_, q, allowed), _ = candidates(monkeypatch, [False], [True])
    forward = search._quat_rotate(q[:, ::5][:, 2:6], torch.tensor([1.,0,0]))
    expected = -torch.sin(torch.tensor([[15.,0.,30.,15.]])*math.pi/180)
    torch.testing.assert_close(forward[...,2], planning_tensor(expected), atol=1e-6, rtol=0)
    assert allowed[:,10:30].all()
