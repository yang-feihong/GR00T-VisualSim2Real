"""Sparse EE screening has bounded collision work and preserves row ownership."""
from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.robot_control import ee_planning


@pytest.mark.parametrize('masked', [False, True])
@pytest.mark.parametrize('normalized_linear', [False, True])
def test_screen_queries_five_reference_samples_in_bounded_batches(monkeypatch, masked, normalized_linear):
    count = 259  # Two complete batches and a tail; repeated scene owners are valid.
    ids = torch.arange(count) % 11
    p0 = torch.zeros(count, 3, dtype=torch.float64)
    p0[:, 0] = 1000000 + ids * .3
    p0[:, 2] = .5
    p1 = p0.clone()
    p1[:, 0] += torch.linspace(0, 1.1, count)
    q0 = p0.new_tensor([1, 0, 0, 0]).expand(count, 4).clone()
    angle = (torch.arange(count) % 5).double() * .2
    q1 = q0.clone()
    q1[:, 0], q1[:, 3] = angle.cos(), angle.sin()
    state = dict(ee_pos=p0.clone(), ee_orn=q0, root_states=p0.new_zeros(count, 13),
                 arm_joint_positions=p0.new_zeros(count, 6))
    state['ee_pos'][::3, 0] -= .001

    class Geometry:
        supports_query_mask = masked
        def __init__(self, owners): self.owners = owners
        def select(self, rows): return Geometry(self.owners[rows])

    calls = []
    def clearance(geometry, p, q, **kwargs):
        calls.append(p.shape[:2])
        assert p.dtype == q.dtype == torch.float64
        assert p.shape[1] == 5
        if masked: assert kwargs['query_mask'].shape == p.shape[:2]
        local_x = p[..., 0] - (1000000 + geometry.owners[:, None] * .3)
        return torch.where((local_x > .03) & (local_x < .12), .004, .009)

    collision = SimpleNamespace(gripper_clearance=clearance)
    args = (state, p0, q0, p1, q1, None, collision, Geometry(ids))
    monkeypatch.setattr(ee_planning, 'EDGE_QUERY_BATCH_SIZE', count)
    expected = ee_planning.check_edges(*args, screen_only=True, normalized_linear=normalized_linear)
    calls.clear()
    monkeypatch.setattr(ee_planning, 'EDGE_QUERY_BATCH_SIZE', 128)
    actual = ee_planning.check_edges(*args, screen_only=True, normalized_linear=normalized_linear)
    assert calls == [(128, 5), (128, 5), (3, 5)]
    assert expected.any() and not expected.all()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize('inverse_probe', [False, True])
def test_full_direct_checks_share_bound_and_preserve_known_endpoints(monkeypatch, inverse_probe):
    from gr00t.rl.robot_control import pose_planning
    count = 259
    p0 = torch.zeros(count, 3, dtype=torch.float64)
    p0[:, 0] = torch.arange(count) * .3
    p0[:, 2] = .5
    q = p0.new_tensor([1, 0, 0, 0]).expand(count, 4)
    p1 = p0.clone();p1[:, 1] += .04
    roots = p0.new_zeros(count, 13);roots[:, 0] = torch.arange(count)
    state = dict(ee_pos=p0, ee_orn=q, root_states=roots, arm_joint_positions=p0.new_zeros(count, 6))
    known = torch.ones(count, 2, dtype=torch.bool)
    calls = []
    def clearance(geometry, p, q, **kwargs):
        calls.append(p.shape[:2])
        return p.new_full(p.shape[:2], .009)
    def inverse(p, q, lengths, root, joints, limits, **kwargs):
        # Make outcomes depend on original owner, so reordered/sliced inputs
        # cannot silently produce the same all-true output.
        return root[:, 0].remainder(3) != 1, {}
    monkeypatch.setattr(pose_planning, 'validate_pose_path', inverse)
    args = (state, p0, q, p1, q, None, SimpleNamespace(gripper_clearance=clearance), None)
    monkeypatch.setattr(ee_planning, 'EDGE_QUERY_BATCH_SIZE', count)
    expected = ee_planning.check_edges(*args, inverse_probe=inverse_probe, known_endpoints=known)
    calls.clear()
    monkeypatch.setattr(ee_planning, 'EDGE_QUERY_BATCH_SIZE', 128)
    actual = ee_planning.check_edges(*args, inverse_probe=inverse_probe, known_endpoints=known)
    assert calls == [(128, 513), (128, 513), (3, 513)]
    assert expected.any() and not expected.all()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize('limit_by_points', [False, True])
def test_pregrasp_batches_keep_all_candidates_and_geometry_owners(monkeypatch, limit_by_points):
    from gr00t.rl.pick import rule_grasp, reference_placement
    n = 9
    ids = torch.arange(n, dtype=torch.float64)
    roots = torch.zeros(n, 13, dtype=torch.float64); roots[:, 0] = ids; roots[:, 3] = 1
    state = dict(root_states=roots, object_state=roots.clone(), ee_pos=roots[:, :3].clone())
    state['ee_pos'][:, 2] = .5
    points = torch.zeros(n, 2, 3, dtype=torch.float64); points[:, :, 0] = ids[:, None]
    class Geometry:
        def __init__(self, owners): self.owners = owners
        def select(self, rows): return Geometry(self.owners[rows])
    calls = []
    def profile(points, mask, *args, **kwargs):
        calls.append(len(points))
        flags = torch.ones(len(points), dtype=torch.bool)
        return dict(top_allowed=flags, side_allowed=~flags, mode_available=flags,
                    preferred_mode=torch.zeros(len(points), dtype=torch.long))
    def orientation(state, *args):
        return roots.new_tensor([1, 0, 0, 0]).expand(len(state['ee_pos']), 4), {'mode':state['root_states'][:, 0].long()}
    def start(state, *args, **kwargs):
        detail = {}
        if (state['root_states'][:, 0] >= 4).any(): detail['endpoint_centering_iterations'] = 6
        return state['ee_pos'].clone(), detail
    def search(state, points, mask, ground, q, profile, limits, collision, geometry, dt, **kwargs):
        local_ids = state['root_states'][:, 0]
        assert torch.equal(geometry.owners, local_ids)
        assert torch.equal(kwargs['target_geometry'].owners, local_ids)
        assert torch.equal(points[:, 0, 0], local_ids)
        # A complete per-environment candidate result survives regrouping.
        return (state['ee_pos'][:, None].expand(-1, 5, -1), q[:, None].expand(-1, 5, -1),
                local_ids.long()+1), {'candidate_ids': local_ids[:, None].expand(-1, 135)}
    monkeypatch.setattr(rule_grasp, 'placement_profile', profile)
    monkeypatch.setattr(rule_grasp, 'grasp_orientation', orientation)
    monkeypatch.setattr(rule_grasp, 'search_pregrasp', search)
    monkeypatch.setattr('gr00t.rl.pick.straight_insertion.insertion_start', start)
    monkeypatch.setattr(reference_placement, 'target_volume_centers', lambda p,m,o:o[:, :3])
    monkeypatch.setattr(reference_placement, 'center_reference_position', lambda p,q,c:(p, torch.zeros_like(p)))
    geometry = Geometry(ids)
    args = (state, points, torch.ones(n, 2, dtype=torch.bool), torch.zeros(n), None, None, geometry, .02)
    monkeypatch.setattr(rule_grasp, 'PREGRASP_BATCH_SIZE', n)
    expected = rule_grasp.plan_rule_grasp(*args, target_geometry=geometry, force_top_down=True)
    calls.clear()
    monkeypatch.setattr(rule_grasp, 'PREGRASP_BATCH_SIZE', n if limit_by_points else 4)
    if limit_by_points:monkeypatch.setattr(rule_grasp, 'PREGRASP_POINT_BUDGET', 4*27*2)
    actual = rule_grasp.plan_rule_grasp(*args, target_geometry=geometry, force_top_down=True)
    assert calls == [4, 4, 1]
    for a, b in zip(actual[0], expected[0]):torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert actual[1].keys() == expected[1].keys()
    for key in expected[1]:
        if torch.is_tensor(expected[1][key]):torch.testing.assert_close(actual[1][key], expected[1][key], atol=0, rtol=0)
        else:assert actual[1][key] == expected[1][key]
