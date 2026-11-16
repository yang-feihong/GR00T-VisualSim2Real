"""Inward lift alternatives keep continuous commands and held-object clearance."""

from types import SimpleNamespace
import pytest
import torch

from gr00t.rl.robot_control import pose_planning
from gr00t.rl.pick.lift import plan_continuous_lift
from gr00t.rl.pick.lift_routes import plan_reachable_lift
from gr00t.rl.tests.test_pick_batched_grasp_inverse import fake_inverse

DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


def inputs(device):
    physical = torch.tensor([[.2, 0, .75], [.4, 0, .75]], device=device, dtype=torch.float64)
    command = physical - physical.new_tensor([0, 0, .025])
    q = physical.new_tensor([1, 0, 0, 0]).expand(2, -1)
    root = physical.new_zeros(2, 13)
    root[:, 3] = 1
    obj = root.clone()
    obj[:, :3] = physical - physical.new_tensor([0, 0, .1])
    state = dict(ee_pos=physical, ee_orn=q, root_states=root, object_state=obj,
                 arm_joint_positions=physical.new_zeros(2, 6),
                 arm_joint_limits=physical.new_tensor([[-3, 3]] * 6),
                 gripper_aperture=physical.new_tensor([.03, .04]))
    extra = dict(toward_mount=physical.new_tensor([[1, 0], [1, 0]]),
                 minimum_object_height=physical.new_full((2,), .75), capacity=2048,
                 object_points=physical.new_zeros(2, 2, 3),
                 object_mask=torch.ones(2, 2, device=device, dtype=torch.bool))
    return state, command, physical, q, physical.new_zeros(2), .02, extra


@pytest.mark.parametrize('device', DEVICES)
def test_selects_reachable_payload_clear_candidate_and_keeps_clear_straight_candidate(monkeypatch, device):
    state, command, physical, q, ground, dt, extra = inputs(device)
    def solve(p, q, **kw):
        r = fake_inverse(p, q, **kw)
        r.position_error[(p[:, 2] > .84) & (p[:, 0] < .24), 0] = .02
        return r
    monkeypatch.setattr(pose_planning, 'solve_pose_targets', solve)
    seen = []
    def gripper(scene, p, q, aperture, **kw):
        seen.append(aperture)
        return p.new_full(p.shape[:-1], .1)
    def held(p, q, points, **kw):
        assert kw['local_point_mask'].shape == points.shape[:-1]
        blocked = (p[..., 2] > .85) & (p[..., 0] < .275)
        return torch.where(blocked, -.001, .1)
    scene = SimpleNamespace(rigid_surface_clearance=held)
    scene.select = lambda rows: scene
    collision = SimpleNamespace(gripper_pose_clearance=gripper)
    straight = plan_continuous_lift(state, command, physical, q, ground, dt,
                                  end_xy=physical[:, :2], end_orientation=q, capacity=2048,
                                  minimum_object_height=extra['minimum_object_height'])[0]
    path, intended, d = plan_reachable_lift(state, command, physical, q, ground, dt,
                                          collision=collision, geometry=scene, **extra)
    torch.testing.assert_close(d['lift_route_selected_offset_m'][0], command.new_tensor([.10, 0]))
    assert d['lift_route_selected_candidate'][1] == 0
    assert d['lift_route_search_found'].all()
    torch.testing.assert_close(path[0][:, 0], command)
    torch.testing.assert_close(path[0][1], straight[0][1])
    assert path[2][1] == straight[2][1]
    assert seen and all(torch.all((a == .03) | (a == .04)) for a in seen)
    n = int(path[2][0])
    assert float(path[0][0, n - 1, 0]) == pytest.approx(.30, abs=1e-6)
    assert path[0][0, n - 1, 2] >= .862 - 1e-6
    assert path[0][0, :n, 2].diff().min() >= 0
    assert path[0][0, :n].diff(dim=0).norm(dim=-1).max() / dt <= .05001
    torch.testing.assert_close(path[1][0], q[0].expand_as(path[1][0]))


@pytest.mark.parametrize('device', DEVICES)
def test_reachable_straight_candidate_still_checks_geometry_and_searches_around_obstacle(monkeypatch, device):
    monkeypatch.setattr(pose_planning, 'solve_pose_targets', fake_inverse)
    state, command, physical, q, ground, dt, extra = inputs(device)
    seen = []
    def held(p, q, points, **kw):
        seen.append(kw['query_mask'].clone())
        blocked = (p[..., 2] > .85) & (p[..., 0] < .275)
        return torch.where(blocked, -.001, .1)
    scene = SimpleNamespace(rigid_surface_clearance=held)
    scene.select = lambda rows: scene
    collision = SimpleNamespace(gripper_pose_clearance=lambda scene,p,q,aperture,**kw:p.new_full(p.shape[:-1],.1))
    path, _, d = plan_reachable_lift(state, command, physical, q, ground, dt,
                                   collision=collision, geometry=lambda:scene, **extra)
    assert seen and all(mask[:, 0].all() for mask in seen)
    assert d['lift_route_search_found'].all()
    assert not d['lift_route_candidate_valid'][0, 0]
    torch.testing.assert_close(d['lift_route_selected_offset_m'][0], command.new_tensor([.10, 0]))
    assert d['lift_route_selected_candidate'][1] == 0
    assert 'lift_route_nominal_reachable' not in d
    torch.testing.assert_close(path[0][:, 0], command)


@pytest.mark.parametrize('obstacle', ['gripper', 'payload'])
def test_initial_path_is_checked_for_every_candidate(monkeypatch, obstacle):
    monkeypatch.setattr(pose_planning, 'solve_pose_targets', fake_inverse)
    state, command, physical, q, ground, dt, extra = inputs('cpu')
    def clearance(p):
        blocked = (p[..., 2] > .76) & (p[..., 2] < .78)
        return torch.where(blocked, -.001, .1)
    scene = SimpleNamespace(rigid_surface_clearance=lambda p,q,points,**kw:
                            clearance(p) if obstacle == 'payload' else p.new_full(p.shape[:-1],.1))
    scene.select = lambda rows:scene
    collision = SimpleNamespace(gripper_pose_clearance=lambda scene,p,q,aperture,**kw:
                                clearance(p) if obstacle == 'gripper' else p.new_full(p.shape[:-1],.1))
    path, _, d = plan_reachable_lift(state, command, physical, q, ground, dt,
                                   collision=collision, geometry=scene, **extra)
    assert not d['lift_route_search_found'].any()
    assert d['lift_route_selected_candidate'].eq(-1).all()
    assert d['lift_route_candidate_evaluated'].all()
    assert not d['lift_route_candidate_valid'].any()
    assert path[2].eq(1).all()
    torch.testing.assert_close(path[0][:, 0],command)


@pytest.mark.parametrize('blocked', [False, True])
def test_rotating_lift_is_reachable_and_checks_rotated_gripper(monkeypatch, blocked):
    state, command, physical, q, ground, dt, extra = inputs('cpu')
    def solve(p, q, **kw):
        r = fake_inverse(p, q, **kw)
        r.position_error[(p[:, 2] > .84) & (q[:, 3] < .04), 0] = .02
        return r
    monkeypatch.setattr(pose_planning, 'solve_pose_targets', solve)
    scene = SimpleNamespace(rigid_surface_clearance=lambda p, q, points, **kw: p.new_full(p.shape[:-1], .1))
    scene.select = lambda rows: scene
    def gripper(scene, p, q, aperture, **kw):
        return torch.where(q[..., 3] > .03, -.001 if blocked else .1, .1)
    collision = SimpleNamespace(gripper_pose_clearance=gripper)
    path, reference, d = plan_reachable_lift(state, command, physical, q, ground, dt,
                                           collision=collision, geometry=scene, **extra)
    assert d['lift_route_search_found'].all() == (not blocked)
    assert d['lift_route_rotation_candidates_axis_deg'].shape == (2, 357, 2)
    if not blocked:
        assert (d['lift_route_selected_rotation_axis_deg'][:, 1] > 0).all()
        torch.testing.assert_close(path[0][:, 0], command)
        torch.testing.assert_close(path[1][:, 0], q)
        for row in range(2):
            n=int(path[2][row]);rotation=path[1][row,:n].double()
            assert not torch.allclose(rotation[1], rotation[0], atol=1e-7, rtol=0)
            rotation=rotation/rotation.norm(dim=-1,keepdim=True)
            angle=2*(rotation[1:]*rotation[:-1]).sum(-1).abs().clamp(0,1).acos()
            assert angle.max()/dt <= .2501
            assert path[0][row,:n].diff(dim=0).norm(dim=-1).max()/dt <= .05001


def test_pitching_held_object_keeps_required_center_height(monkeypatch):
    state, command, physical, q, ground, dt, extra = inputs('cpu')
    state['object_state'][:, 0] = physical[:, 0] + .2
    def solve(p,q,**kw):
        r=fake_inverse(p,q,**kw)
        r.position_error[(p[:,2]>.84) & (q[:,2]<=0),0]=.02
        return r
    monkeypatch.setattr(pose_planning,'solve_pose_targets',solve)
    scene=SimpleNamespace(rigid_surface_clearance=lambda p,q,points,**kw:p.new_full(p.shape[:-1],.1))
    scene.select=lambda rows:scene
    collision=SimpleNamespace(gripper_pose_clearance=lambda scene,p,q,aperture,**kw:p.new_full(p.shape[:-1],.1))
    path,reference,d=plan_reachable_lift(state,command,physical,q,ground,dt,collision=collision,geometry=scene,**extra)
    assert d['lift_route_search_found'].all()
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    end=path[2]-1;owners=torch.arange(2)
    relative=state['object_state'][:,:3]-state['ee_pos']
    final_z=reference[owners,end,2]+_quat_rotate(path[1][owners,end],relative)[:,2]
    assert (final_z>=extra['minimum_object_height']).all()
    torch.testing.assert_close(d['target_object_height_world_m'],final_z)
    torch.testing.assert_close(d['required_object_height_world_m'],extra['minimum_object_height'])
    assert (d['rotation_height_compensation_m'] > .012).all()


@pytest.mark.parametrize('obstacle', ['gripper', 'payload'])
@pytest.mark.parametrize('pattern', ['separating', 'deepening', 'reentering', 'stuck'])
def test_inherited_contact_escape_is_shared_by_all_lift_candidates(monkeypatch, obstacle, pattern):
    monkeypatch.setattr(pose_planning, 'solve_pose_targets', fake_inverse)
    state, command, physical, q, ground, dt, extra = inputs('cpu')
    def distance(p):
        rise = p[..., 2] - .75
        gap = -.001 + rise
        if pattern == 'deepening':
            gap = torch.where((rise > .005) & (rise < .015), -.003, gap)
        elif pattern == 'reentering':
            gap = torch.where((rise > .02) & (rise < .03), -.0005, gap)
        elif pattern == 'stuck':
            gap = torch.full_like(gap, -.001)
        # Force row zero to choose an inward candidate despite a reachable
        # straight lift; that candidate must get the same start-contact rule.
        return torch.where((p[..., 2] > .85) & (p[..., 0] < .275), -.002, gap)
    scene = SimpleNamespace(rigid_surface_clearance=lambda p,q,points,**kw:
                            distance(p) if obstacle == 'payload' else p.new_full(p.shape[:-1], .1))
    scene.select = lambda rows: scene
    collision = SimpleNamespace(gripper_pose_clearance=lambda scene,p,q,aperture,**kw:
                                distance(p) if obstacle == 'gripper' else p.new_full(p.shape[:-1], .1))
    _, _, d = plan_reachable_lift(state, command, physical, q, ground, dt,
                                 collision=collision, geometry=scene, **extra)
    if pattern == 'separating':
        assert d['lift_route_search_found'].all()
        torch.testing.assert_close(d['lift_route_selected_offset_m'][0], command.new_tensor([.10, 0]))
        assert d['lift_route_selected_candidate'][1] == 0
    else:
        assert not d['lift_route_search_found'].any()
        assert d['lift_route_candidate_evaluated'].all()


@pytest.mark.parametrize('gaps, expected', [
    ([-.001, -.003, -.002, .001, .006], True),
    ([.003, .002, .001, .002, .006], True),
    ([-.001, .001, -.001, .002, .006], False),
    ([.001, -.001, .001, .002, .006], False),
    ([-.001, -.001, -.001, -.001, -.001], False),
    ([-.001, -.001, -.001, -.001, .006], True),
])
def test_lift_contact_grace_allows_initial_contact_until_one_second(gaps, expected):
    from gr00t.rl.pick.lift_routes import _lift_contact_departure
    values = torch.tensor([gaps])
    active = torch.ones_like(values, dtype=torch.bool)
    assert bool(_lift_contact_departure(values, active, .25)[0]) == expected
