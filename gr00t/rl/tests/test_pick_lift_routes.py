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
    physical = torch.tensor([[.2, 0, .75], [.4, 0, .75]], device=device)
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
    extra = dict(end_xy=physical[:, :2] + physical.new_tensor([.02, 0]),
                 toward_mount=physical.new_tensor([[1, 0], [1, 0]]),
                 minimum_object_height=physical.new_full((2,), .75), capacity=2048,
                 object_points=physical.new_zeros(2, 2, 3),
                 object_mask=torch.ones(2, 2, device=device, dtype=torch.bool))
    return state, command, physical, q, physical.new_zeros(2), .02, extra


@pytest.mark.parametrize('device', DEVICES)
def test_chooses_reachable_route_clear_of_held_object_and_preserves_good_route(monkeypatch, device):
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
    nominal = plan_continuous_lift(state, command, physical, q, ground, dt,
                                  end_xy=extra['end_xy'], capacity=2048,
                                  minimum_object_height=extra['minimum_object_height'])[0]
    path, intended, d = plan_reachable_lift(state, command, physical, q, ground, dt,
                                          collision=collision, geometry=scene, **extra)
    torch.testing.assert_close(d['lift_route_selected_offset_m'][0], command.new_tensor([.08, 0]))
    assert d['lift_route_selected_candidate'][1] == 0
    assert d['lift_route_search_found'].all()
    torch.testing.assert_close(path[0][:, 0], command)
    torch.testing.assert_close(path[0][1], nominal[0][1])
    assert path[2][1] == nominal[2][1]
    assert all(torch.all(a == .03) for a in seen)
    n = int(path[2][0])
    assert float(path[0][0, n - 1, 0]) == pytest.approx(.28, abs=1e-6)
    assert path[0][0, n - 1, 2] >= .862 - 1e-6
    assert path[0][0, :n, 2].diff().min() >= 0
    assert path[0][0, :n].diff(dim=0).norm(dim=-1).max() / dt <= .05001
    torch.testing.assert_close(path[1][0], q[0].expand_as(path[1][0]))


@pytest.mark.parametrize('device', DEVICES)
def test_nominal_route_does_not_build_geometry_or_move_further(monkeypatch, device):
    monkeypatch.setattr(pose_planning, 'solve_pose_targets', fake_inverse)
    state, command, physical, q, ground, dt, extra = inputs(device)
    def forbidden():
        pytest.fail('An already executable nominal lift must remain unchanged')
    path, _, d = plan_reachable_lift(state, command, physical, q, ground, dt,
                                   collision=None, geometry=forbidden, **extra)
    assert d['lift_route_selected_candidate'].tolist() == [0, 0]
    end = path[0][torch.arange(2, device=device), path[2] - 1]
    torch.testing.assert_close(end[:, :2], extra['end_xy'])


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
            early=reference[row,:n,2] <= physical[row,2]+.04
            torch.testing.assert_close(rotation[early],q[row].double().expand(int(early.sum()),-1))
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
