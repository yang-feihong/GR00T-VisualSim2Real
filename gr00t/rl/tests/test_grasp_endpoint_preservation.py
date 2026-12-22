"""An admitted grasp target must survive interpolation and optimization exactly."""
from gr00t.rl.auto_open import gripper_soft_region
from types import SimpleNamespace as NS

import pytest
import torch


@pytest.fixture(params=['cpu', 'cuda'])
def device(request):
    if request.param == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    return request.param


def targets(device):
    # Float32 quaternion produced by the task's pitch construction. Normalizing
    # it again changes the dominant component by one float32 ULP.
    q = torch.tensor([-.018067635595798492, 6.631351538999297e-7,
                      -.999836802482605, 3.6696957977255806e-5], device=device)
    q = torch.stack((q, -q)).double()
    start = q.new_tensor([[-927.1, 192.1, .8], [127.1, -64.2, .82]]).float().double()
    end = start + q.new_tensor([[-.7, .2, .12], [-.5, .12, .1]])
    end = end.float().double()
    initial = q.new_zeros(2)
    opened = q.new_full((2,), -1.0471975803375244)
    closed = q.new_tensor([-.11300325393676758, -.2]).float().double()
    return start, end, q, initial, opened, closed


def assert_boundaries(result, start, end, q, initial, closed):
    p, qq, a, length = result
    assert (length < p.shape[1]).all()
    assert torch.equal(p[:, 0], start)
    assert torch.equal(qq[:, 0], q)
    assert torch.equal(a[:, 0], initial)
    terminal = torch.arange(p.shape[1], device=p.device)[None] >= length[:, None]-1
    assert torch.equal(p[terminal], end[:, None].expand_as(p)[terminal])
    assert torch.equal(qq[terminal], q[:, None].expand_as(qq)[terminal])
    assert torch.equal(a[terminal], closed[:, None].expand_as(a)[terminal])


def test_initial_route_preserves_admitted_target_and_start(device):
    from gr00t.rl.auto_open.ee_initial_route import initial_grasp_route
    start, end, q, initial, opened, closed = targets(device)
    result = initial_grasp_route(start, q, end, q, initial, opened, closed,
                                 dt=.02, capacity=1024)
    assert_boundaries(result, start, end, q, initial, closed)


@pytest.fixture(scope='module')
def contact_reconstruction():
    import json
    from pathlib import Path
    return json.loads((Path(__file__).parent/'data/doorman_seed6_contact_reconstruction.json').read_text())


@pytest.fixture(scope='module')
def reconstructed_hand():
    from gr00t.rl.robot_control.geometry import read_gripper_colliders
    return read_gripper_colliders()



@pytest.mark.parametrize('case_index', [0, 1], ids=['push_seed6', 'pull_seed6'])
def test_reconstructed_seed6_contact_survives_route_interpolation(
        device, case_index, contact_reconstruction, reconstructed_hand, monkeypatch):
    from gr00t.rl.tests.joint_grasp_test_support import skip_configuration_search
    skip_configuration_search(monkeypatch)
    from gr00t.rl.auto_open.joint_grasp import GripperContactModel
    from gr00t.rl.auto_open.joint_grasp_lever import LeverSurfaces
    from gr00t.rl.auto_open.grasp_geometry import contact_pair_geometry
    from gr00t.rl.auto_open import joint_grasp, joint_grasp_endpoint, ee_gradient_route
    from gr00t.rl.auto_open import grasp_kinematics
    from gr00t.rl.robot_control import pose_planning

    f = contact_reconstruction
    tensor = lambda value: torch.tensor(value, device=device, dtype=torch.float64)
    state = dict(ee_pos=tensor([f['model_ee_position']]),
                 ee_orn=tensor([f['model_ee_orientation']]),
                 robot_body_state_w=tensor([f['model_body_poses_wxyz']]),
                 gripper_position=tensor([[f['model_reference_angle']]]))
    model = GripperContactModel.from_state(state, reconstructed_hand,
        dict(fixed_body_idx=0, moving_body_idx=1, tcp_body_idx=2))
    lever = LeverSurfaces([f['handle_points']], 0, device)
    lever.pose = tensor([f['handle_pose']])
    rows = torch.tensor([0], device=device)
    end, eq, ea = (tensor([f[key]]) for key in
                  ('selected_position', 'selected_orientation', 'selected_aperture_rad'))

    def held(p, q, a):
        fg, mg, fn, mn, points = lever.gaps(rows, model, p, q, a, return_points=True)
        opposed, clamping = contact_pair_geometry(points, fn, mn)
        # Target-selection contact predicate; scene and IK are covered separately.
        return opposed & clamping & (fg.abs() < .0005) & (mg.abs() < .0002)

    assert held(end, eq, ea).all()
    case = f['cases'][case_index]
    # Historical counters establish that endpoint, dense route geometry and IK
    # passed. Hold those admissions fixed and exercise actual interpolation.
    # The trajectory stage must preserve the target without readmitting it.
    yes = torch.ones((1, 1), device=device, dtype=torch.bool)
    scene = NS(room=object())
    def select_target(target_model, target_scene, *args):
        assert target_model is model
        assert target_scene is not scene
        assert target_scene.room is None
        assert scene.room is not None
        return end[:, None], eq[:, None], ea[:, None], yes.clone(), yes.clone(), tensor([[.006037]])
    monkeypatch.setattr(joint_grasp_endpoint, 'solve_grasp_endpoints', select_target)
    monkeypatch.setattr(grasp_kinematics, 'endpoint_inverse', lambda *args:
        (yes[:, 0].clone(), tensor([[0.]*6])))
    monkeypatch.setattr(pose_planning, 'validate_pose_path', lambda pp, *args, **kwargs:
        (torch.ones(len(pp), device=device, dtype=torch.bool), {}))
    monkeypatch.setattr(joint_grasp, 'grasp_route_geometry', lambda m, s, r, p, *args, **kwargs:
        (torch.ones(p.shape[:2], device=device, dtype=torch.bool), {}))
    monkeypatch.setattr(ee_gradient_route, 'optimize_route', lambda p, q, a, length, *args, **kwargs:
        (p, q, a, length))
    # No independent endpoint admission may be appended by the planner.
    # Boundary-reference reads inside geometry/optimization are tested separately.
    original_gaps = lever.gaps
    monkeypatch.setattr(lever, 'gaps', lambda *args, **kwargs: pytest.fail('duplicate endpoint contact admission'))
    state.update(ee_goal_cart_world=tensor([case['start_position']]),
        ee_goal_orn_quat_world=tensor([case['start_orientation']]),
        gripper_command=tensor([[case['initial_aperture_rad']]]),
        root_states=tensor([[0.]*13]), dof_pos=tensor([[0.]*6]))
    plan = joint_grasp.plan_joint_grasp(state, rows, model,
        scene, end, tensor([[0., 1., 0.]]), tensor([.01149]), tensor([.0674]),
        tensor([-1.0471975803375244]), tensor([0.]), eq,
        torch.arange(6, device=device), tensor([[-3., 3.]]*6),
        lever=lever, capacity=1024, door_normal=tensor([[1., 0., 0.]]), panel_body_index=1)
    from gr00t.rl.auto_open.ee_initial_route import GRASP_ROUTE_CANDIDATE_COUNT
    assert plan.diagnostics['geometry_routes'].item() == GRASP_ROUTE_CANDIDATE_COUNT
    assert plan.diagnostics['inverse_routes'].item() == GRASP_ROUTE_CANDIDATE_COUNT
    assert plan.valid.all()
    assert plan.diagnostics['closure_monotone'].all()
    monkeypatch.setattr(lever, 'gaps', original_gaps)
    assert held(plan.positions[:, -1], plan.orientations[:, -1], plan.apertures[:, -1]).all()
    assert torch.equal(plan.orientations[:, -1], eq)
