from types import SimpleNamespace as NS

import pytest
import torch

from gr00t.rl.pick import place_routes as search
from gr00t.rl.pick.task_config import MIDDLE_PRESET


@pytest.mark.parametrize('top', [False, True])
def test_bank_contains_125_unique_orientations_with_physical_heading_axis(top):
    from gr00t.rl.robot_control.motion_math import _euler_xyz_quat
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    # Include a nonzero reference heading and arbitrary side wrist roll.
    q0 = _euler_xyz_quat(torch.tensor([[0.0 if top else .37, torch.pi/2 if top else 0., .63]], dtype=torch.float64))
    q, angles = search.release_angle_bank(q0, torch.tensor([top]))
    assert q.shape == (1, 125, 4)
    assert angles.shape == (125, 3)
    assert len(torch.unique(angles, dim=0)) == 125
    torch.testing.assert_close(q.norm(dim=-1), torch.ones(1, 125, dtype=torch.float64))
    # No two quaternions represent the same rotation (including q and -q).
    gram = (q[0] @ q[0].T).abs()
    assert (gram.masked_fill(torch.eye(125, dtype=torch.bool), 0) < 1-1e-8).all()
    assert angles[:, 0].unique().tolist() == [-90., -45., 0., 45., 90.]
    assert angles[:, 1].unique().tolist() == [-20., -10., 0., 10., 20.]
    assert angles[:, 2].unique().tolist() == [-20., -10., 0., 10., 20.]
    zero_tilt = (angles[:, 1:] == 0).all(-1)
    forward = _quat_rotate(q[:, zero_tilt], q.new_tensor([1., 0., 0.]))[0]
    if top:
        torch.testing.assert_close(forward[:, 2], -torch.ones(5, dtype=q.dtype))
        heading_axis = _quat_rotate(q[:, zero_tilt], q.new_tensor([0., 0., 1.]))[0]
    else:
        torch.testing.assert_close(forward[:, 2], torch.zeros(5, dtype=q.dtype))
        heading_axis = forward
    measured = torch.atan2(heading_axis[:, 1], heading_axis[:, 0])
    expected = .63 + angles[zero_tilt, 0]*torch.pi/180
    torch.testing.assert_close(torch.cos(measured), torch.cos(expected))
    torch.testing.assert_close(torch.sin(measured), torch.sin(expected))


def test_mixed_top_side_batch_matches_individual_calls():
    q0 = torch.tensor([[2**-.5, 0., 2**-.5, 0.], [1., 0., 0., 0.]], dtype=torch.float64)
    mode = torch.tensor([True, False])
    bank, angles = search.release_angle_bank(q0, mode)
    for index in range(2):
        single, a = search.release_angle_bank(q0[index:index+1], mode[index:index+1])
        torch.testing.assert_close(bank[index], single[0])
        torch.testing.assert_close(angles, a)


@pytest.mark.parametrize('block', ['none', 'position', 'orientation', 'limits', 'closed', 'open', 'footprint', 'route', 'timing', 'reachability', 'sweep', 'all'])
def test_batch_hard_constraints_and_middle_only_selection(monkeypatch, block):
    from gr00t.rl.pick import transfer
    from gr00t.rl.robot_control import ee_planning
    n, capacity = 3, 4
    roots = torch.zeros(n, 13); roots[:, 3] = 1
    state = dict(root_states=roots, ee_pos=torch.zeros(n, 3),
        ee_orn=roots[:, 3:7], object_state=roots.clone(), dof_pos=torch.zeros(n, 7))
    rows = torch.tensor([2, 0])  # Candidate expansion must preserve nontrivial scene ownership.
    class Geometry:
        def select(self, indices):
            return self
    class Model:
        def gripper_clearance(self, scene, p, q, **kw):
            result = p.new_full(p.shape[:2], .006)
            if block == 'open': result[:, 0] = .00599
            return result
    fsm = NS(env=NS(arm_joint_ids=torch.arange(6), gripper_joint_ids=[6], dt=.02),
        arm_path=NS(capacity=capacity), command_compensation=NS(ground_z=torch.zeros(n)),
        ee_path_start=lambda s, owner:(s['ee_pos'][owner]+.01, s['ee_orn'][owner]))
    runtime = NS(fsm=fsm, points=torch.zeros(n, 8, 3), point_mask=torch.ones(n, 8, dtype=torch.bool),
        scene=lambda *a:Geometry())
    coordinator = NS(controllers=[NS(collision=Model(), limits=torch.tensor([[-3., 3.]]).repeat(6, 1))])
    calls = dict(ik=0, closed=0, route=0, retime=0, reach=0, sweep=0)
    def footprint(*args):
        result = torch.ones(2, 125, dtype=torch.bool)
        if block == 'footprint': result[:, 0] = False
        if block == 'all': result[:] = False
        return result
    monkeypatch.setattr(search, 'placement_footprint_inside', footprint)
    def solve(p, q, root, joints, limits, **kw):
        calls['ik'] += 1
        assert p.shape == (2, 125, 3)
        torch.testing.assert_close(p, p[:, :1].expand_as(p))
        position = torch.zeros_like(p); rotation = torch.zeros_like(p)
        arm = p.new_tensor(MIDDLE_PRESET).expand(2, 125, 6).clone()
        arm[:, :, 0] += torch.arange(125).to(p)*.01
        # Prefer candidate0 relative to middle even though current joints are allzero.
        if block == 'position': position[:, 0, 0] = .00401
        if block == 'orientation': rotation[:, 0, 0] = .000101
        if block == 'limits': arm[:, 0, 0] = 3.001
        return NS(position_error=position, orientation_error=rotation, arm_joint_positions=arm)
    monkeypatch.setattr(search, 'solve_pose_grid', solve)
    def closed(self, scene, p, q, **kw):
        calls['closed'] += 1
        result = p.new_full(p.shape[:2], .006)
        if block == 'closed': result[:, 0] = .00599
        return result
    monkeypatch.setattr(transfer.CarriedCollision, 'gripper_clearance', closed)
    def route(local, end, q, *a, **kw):
        calls['route'] += 1
        torch.testing.assert_close(local['ee_pos'], end.new_full((len(end), 3), .01))
        assert len(end) == (250 if block in ['none', 'route', 'timing', 'reachability', 'sweep'] else 248)
        p = end[:, None].expand(-1, capacity, -1).clone()
        # Identify each path by angle quaternion; first candidate is identity.
        valid = torch.ones(len(end), dtype=torch.bool)
        if block == 'route': valid[q[:, 0] == 1] = False
        return p, q[:, None].expand(-1, capacity, -1).clone(), None, valid
    monkeypatch.setattr(search, 'plan_ee_path', route)
    def timed(p, q, *a, **kw):
        calls['retime'] += 1
        valid = torch.ones(len(p), dtype=torch.bool)
        if block == 'timing': valid[q[:, 0, 0] == 1] = False
        return (p, q, torch.full((len(p),), capacity)), valid
    monkeypatch.setattr(search, 'retime_grasp_approach_batch', timed)
    def sweep(collision, scene, p, q, *a, initial_state=None):
        assert initial_state is not None
        assert initial_state['contact_ee_pos'].shape == p[:,0].shape
        assert initial_state['contact_ee_orn'].shape == q[:,0].shape
        calls['sweep'] += 1
        return q[:, 0, 0] != 1 if block == 'sweep' else torch.ones(len(p), dtype=torch.bool)
    monkeypatch.setattr(ee_planning, 'sampled_ee_contact_clear', sweep)
    def reachable(p, q, *a, **kw):
        calls['reach'] += 1
        valid = q[:, 0, 0] != 1 if block == 'reachability' else torch.ones(len(p), dtype=torch.bool)
        return valid, {}
    monkeypatch.setattr(search, 'validate_pick_pose_path', reachable)
    base = torch.tensor([[.1, .2, .5], [.3, .4, .6]])
    path, valid, report = search.plan_release_search(runtime, coordinator, state, rows, state['ee_orn'],
        torch.zeros(n, 3), torch.zeros(n), base, torch.zeros(2, dtype=torch.bool))
    if block == 'all':
        assert not valid.any()
        assert calls == dict(ik=1, closed=1, route=0, retime=0, reach=0, sweep=0)
        assert report['selected_release_candidate'].tolist() == [-1, -1]
        assert (report['release_middle_joint_cost'] == -1).all()
        return
    assert valid.all()
    assert calls == dict(ik=1, closed=1, route=1, retime=1, reach=1, sweep=1)
    assert report['selected_release_candidate'].tolist() == ([0, 0] if block == 'none' else [1, 1])
    torch.testing.assert_close(path[0][:, -1], base.double())
    assert 'release_height_raise_m' not in report
    assert 'release_path_attempts' not in report
