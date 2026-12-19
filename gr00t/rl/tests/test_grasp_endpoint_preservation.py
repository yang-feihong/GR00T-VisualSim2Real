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


def test_optimizer_preserves_admitted_target_and_start(device, monkeypatch):
    from gr00t.rl.auto_open import ee_gradient_route as module
    from gr00t.rl.auto_open import ee_red_box_cover, ee_red_boxes_gpu
    from gr00t.rl.auto_open.ee_initial_route import initial_grasp_route

    class Cover:
        local_axes = [1., 0., 0., 0.]
        stats = {'cell_m': .003}
        angle_step = .01
        points = torch.zeros(1, 3, device=device)

        @property
        def halves(self):
            return self.select_boxes(self.points.new_zeros(1,1))[2]
        @property
        def weights(self):
            return self.select_boxes(self.points.new_zeros(1,1))[1]

        def select_boxes(self, angles):
            p = angles.new_zeros(*angles.shape, 1, 3)
            return p, angles.new_ones(*angles.shape, 1), torch.full_like(p, .001)

    class Scene:
        def __init__(self, *args):
            pass

        def overlap(self, p, q, local, halves, axes):
            return (local.new_full(local.shape[:-1], .03),
                    torch.zeros_like(local), torch.zeros_like(local))

    monkeypatch.setattr(ee_red_box_cover, 'build_box_cover', lambda model: Cover())
    monkeypatch.setattr(ee_red_boxes_gpu, 'PackedRedBoxScene', Scene)
    monkeypatch.setattr(gripper_soft_region, 'soft_scene', lambda scene, *args: scene)
    start, end, q, initial, opened, closed = targets(device)
    p, qq, a, length = initial_grasp_route(start, q, end, q, initial, opened, closed,
                                          dt=.02, capacity=1024)
    # Supply exact admitted endpoint commands independently of the retimer, so
    # this test also catches changes introduced by the optimizer's own resample.
    qq[:] = q[:, None]
    result = module.optimize_route(p, qq, a, length,
        torch.arange(2, device=device), None, NS(room=None), opened, closed,
        dt=.02, capacity=1024, panel_index=1, iterations=0)
    assert_boundaries(result, start, end, q, initial, closed)


@pytest.mark.parametrize('failure', [None, 'geometry', 'ik', 'reopening', 'invalid'])
def test_full_certificate_checks_arrival_without_readmitting_endpoint(device, monkeypatch, failure):
    from gr00t.rl.auto_open import grasp_certification as cert
    from gr00t.rl.auto_open import grasp_kinematics, joint_grasp_endpoint, joint_grasp_precheck
    from gr00t.rl.auto_open.joint_grasp import JointGraspPlan
    # Ragged paths: a failed endpoint or padding must not reject an admitted target.
    rows = torch.tensor([2, 0], device=device)
    p = torch.zeros(2, 5, 3, device=device)
    q = torch.zeros(2, 5, 4, device=device); q[..., 0] = 1
    a = torch.tensor([[0., -.2, -.3, -.3, -.3], [0., -.2, -.3, -.4, -.4]], device=device)
    if failure == 'reopening': a[0, 1] = .2
    length = torch.tensor([3, 4], device=device)
    valid = torch.ones(2, device=device, dtype=torch.bool)
    if failure == 'invalid': valid[0] = False
    plan = JointGraspPlan(p, q, a, length, valid, {})
    expected = torch.arange(5, device=device)[None] < (length-1)[:, None]
    calls = []
    def geometry(model, scene, owners, pp, qq, aa, *args, **kwargs):
        assert torch.equal(owners, rows)
        assert torch.equal(kwargs['query_mask'], expected)
        calls.append('geometry')
        clear = torch.ones(2, 5, device=device, dtype=torch.bool)
        if failure == 'geometry': clear[0, 1] = False
        return clear, {}
    def inverse(pp, qq, lengths, *args, **kwargs):
        assert torch.equal(kwargs['checked_mask'], expected)
        calls.append('ik')
        reachable = torch.ones(2, device=device, dtype=torch.bool)
        if failure == 'ik': reachable[0] = False
        return reachable, {}
    def forbidden(*args, **kwargs):
        pytest.fail('trajectory certificate readmitted the endpoint')
    monkeypatch.setattr(cert, 'grasp_route_geometry', geometry)
    monkeypatch.setattr(cert, 'validate_pose_path', inverse)
    def continuation(pp, qq, lengths, *args, **kwargs):
        assert failure == 'ik'
        assert torch.equal(kwargs['checked_mask'], expected[:1])
        return torch.zeros(len(pp), device=device, dtype=torch.bool), {}
    monkeypatch.setattr(cert, 'validate_grasp_continuation', continuation)
    monkeypatch.setattr(grasp_kinematics, 'endpoint_inverse', forbidden)
    monkeypatch.setattr(joint_grasp_precheck, 'grasp_followup_inverse', forbidden)
    monkeypatch.setattr(joint_grasp_endpoint, 'endpoint_clearances', forbidden)
    handle = p.new_zeros(3, 1, 13); handle[..., 3] = 1
    g = dict(handle_center_local=p.new_zeros(3, 3), handle_axis_local=p.new_zeros(3, 3),
             handle_half_length=p.new_ones(3), handle_radius=p.new_ones(3))
    planner = NS(joint_grasp_model=object(), joint_grasp_scene=object(),
                 joint_grasp_lever=NS(gaps=forbidden), gpu_stage_constants={'geometry': g},
                 arm_joint_ids=torch.arange(6, device=device), joint_limits=p.new_tensor([[-3., 3.]]*6))
    fsm = NS(handle_body_idx=0, env=NS(dt=.02))
    state = dict(door_body_state_w=handle, root_states=p.new_zeros(3, 13), dof_pos=p.new_zeros(3, 6))
    result = cert.certify_grasp(planner, fsm, state, rows, plan)
    assert result.tolist() == [failure is None, True]
    assert calls == ['geometry', 'ik']
