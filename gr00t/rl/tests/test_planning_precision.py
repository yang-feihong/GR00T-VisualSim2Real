"""Door and pick share planning, mesh-local backend and publication precision."""
from types import SimpleNamespace as NS

import pytest
import torch

from gr00t.rl.robot_control.precision import (
    planning_tensor, command_pose_path, PLANNING_DTYPE, COMMAND_DTYPE,
)


def test_planning_conversion_preserves_masks_indices_and_live_inputs():
    source = dict(position=torch.tensor([[634.4775390625, 0., .5]]),
                  mask=torch.tensor([True]), rows=torch.tensor([4]))
    result = planning_tensor(source)
    assert result['position'].dtype == PLANNING_DTYPE
    assert source['position'].dtype == COMMAND_DTYPE
    assert result['mask'] is source['mask'] and result['rows'] is source['rows']
    result['position'][0, 0] += .00001
    assert source['position'][0, 0] == 634.4775390625


def test_shared_inverse_promotes_inputs_and_returns_double_for_both_callers(monkeypatch):
    from gr00t.rl.robot_control.pose_planning import solve_pose_targets
    from legged_gym.utils import ee_steady_inverse_gpu as inverse
    seen = []
    def solve(p, q, **kwargs):
        assert p.dtype == q.dtype == torch.float64
        assert all(x.dtype == torch.float64 for x in kwargs.values() if torch.is_tensor(x))
        seen.append(p)
        return NS(command_position_world=p, arm_joint_positions=kwargs['initial_arm_joint_positions'])
    monkeypatch.setattr(inverse, 'batched_steady_ee_inverse_no_gravity', solve)
    for dtype in (torch.float32, torch.float64):
        p = torch.zeros(1, 3, dtype=dtype)
        q = p.new_tensor([[1, 0, 0, 0]])
        result = solve_pose_targets(p, q, base_position_world=p,
            base_orientation_world_xyzw=q, initial_arm_joint_positions=p.new_zeros(1, 6),
            joint_limits=p.new_tensor([[-3, 3]] * 6))
        assert result.arm_joint_positions.dtype == result.command_position_world.dtype == PLANNING_DTYPE
    assert len(seen) == 2


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_shared_ee_entry_keeps_float64_through_callbacks_without_changing_inputs(monkeypatch, dtype):
    from gr00t.rl.robot_control import ee_planning
    p = torch.tensor([[634.4775390625, 0, .5]], dtype=dtype)
    q = p.new_tensor([[1, 0, 0, 0]])
    state = dict(ee_pos=p, ee_orn=q, root_states=p.new_zeros(1, 13),
                 arm_joint_positions=p.new_zeros(1, 6))
    def check(local, start, start_q, end, end_q, limits, *args, **kwargs):
        assert all(x.dtype == PLANNING_DTYPE for x in local.values())
        assert start.dtype == end.dtype == start_q.dtype == end_q.dtype == limits.dtype == PLANNING_DTYPE
        return torch.ones(1, dtype=torch.bool)
    monkeypatch.setattr(ee_planning, 'check_edges', check)
    result = ee_planning.plan_ee_path(state, p + .1, q, p.new_tensor([[-3, 3]] * 6), None, None)
    assert result[0].dtype == result[1].dtype == PLANNING_DTYPE
    assert state['ee_pos'].dtype == dtype
    torch.testing.assert_close(result[0][:, 0], p.double(), atol=0, rtol=0)


def test_quantized_command_validation_reference_keeps_physical_calibration():
    p = torch.tensor([[[634.4775490625, 0., .501234567]]], dtype=torch.float64)
    q = p.new_tensor([[[1., 0., 0., 0.]]])
    physical = p + p.new_tensor([0, 0, .025])
    command, rotation, reference = command_pose_path(p, q, physical)
    assert command.dtype == rotation.dtype == COMMAND_DTYPE
    assert reference.dtype == PLANNING_DTYPE
    assert not torch.equal(command.double(), p)
    torch.testing.assert_close(reference-command.double(), physical-p, atol=1e-13, rtol=0)


def test_pick_checks_exact_quantized_path_before_installing(monkeypatch):
    from gr00t.rl.pick import tensor_planning as module
    from gr00t.rl.robot_control.motion_targets import PaddedPathBank
    planner = object.__new__(module.TensorPickPlanningCoordinator)
    planner.carry_diagnostics = []
    p = torch.tensor([[[634.4775490625, 0., .5], [634.4875490625, 0., .5]]], dtype=torch.float64)
    q = p.new_tensor([[[1, 0, 0, 0]]]).expand(1, 2, 4)
    checked = []
    def validate(positions, orientations, *args, **kwargs):
        assert positions.dtype == orientations.dtype == COMMAND_DTYPE
        checked.append((positions.clone(), orientations.clone()))
        return torch.tensor([True]), {}
    monkeypatch.setattr(module, 'validate_pick_pose_path', validate)
    fsm = NS(stage=torch.tensor([0]), arm_path=PaddedPathBank(1, 2, 'cpu'),
             env=NS(arm_joint_ids=torch.arange(6), dof_pos_limits=torch.tensor([[-3, 3]]*6)),
             fail=lambda rows, code: None)
    state = dict(root_states=torch.zeros(1, 13), dof_pos=torch.zeros(1, 6))
    fsm.hold_physical_ready=torch.zeros(1,dtype=torch.bool)
    fsm.restart_motion_observation=lambda rows:None
    accepted = planner._install_arm_path(fsm, state, torch.tensor([0]), p, q, torch.tensor([2]), label='pregrasp')
    assert accepted.all() and len(checked) == 1
    assert torch.equal(fsm.arm_path.positions, checked[0][0])
    assert torch.equal(fsm.arm_path.orientations, checked[0][1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='offline GPU collision backend')
@pytest.mark.parametrize('backend', ['native', 'packet'])
def test_collision_preserves_submillimeter_local_geometry_at_large_world_origins(backend):
    from gr00t.rl.scene.scene_geometry import static_scene_geometry
    from gr00t.rl.scene.batched_geometry import BatchedSceneGeometry
    points = torch.tensor([[-2., -2., 0.], [2., -2., 0.], [2., 2., 0.], [-2., 2., 0.]])
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]])
    scene = static_scene_geometry(points.numpy(), faces.numpy(), device='cuda', backend=backend)
    origin = torch.tensor([[1000000.123456789, -2000000.987654321, 3000000.123456789]],
                          dtype=torch.float64, device='cuda')
    q = origin.new_tensor([[.9238795325112867, .3826834323650898, 0., 0.]])
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    local = origin.new_tensor([[[.1, .2, .00602], [.1, .2, .00598]]])
    frames = q[:, None].expand(1, 2, 4)
    world = origin[:, None] + _quat_rotate(frames, local)
    high = BatchedSceneGeometry([scene], torch.tensor([0], device='cuda'), origin, q)
    low = BatchedSceneGeometry([scene], torch.tensor([0], device='cuda'), origin*0)
    aperture_point = origin.new_zeros(1, 3)
    expected = low.rigid_surface_clearance(local, frames.new_tensor([1,0,0,0]).expand_as(frames),
        aperture_point, check_rays=False, maximum_distance_m=.007)
    actual = high.rigid_surface_clearance(world, frames, aperture_point, check_rays=False, maximum_distance_m=.007)
    assert actual.dtype == expected.dtype == PLANNING_DTYPE
    torch.testing.assert_close(actual, expected, atol=2e-8, rtol=0)
    assert (actual >= .006).tolist() == [[True, False]]
    torch.testing.assert_close(high.distances(world), expected, atol=2e-8, rtol=0)
    target = origin[:, None] + _quat_rotate(frames, local + local.new_tensor([0,0,-.02]))
    hit, normal, distance = high.rays(world, target)
    torch.testing.assert_close(distance, expected, atol=2e-8, rtol=0)
    torch.testing.assert_close(hit, origin[:, None]+_quat_rotate(frames, local*local.new_tensor([1,1,0])), atol=2e-8, rtol=0)
    # Selected packets must discard cached identity frames of the original batch.
    selected = high.select(torch.tensor([0,0], device='cuda'))
    torch.testing.assert_close(selected.distances(world.expand(2,-1,-1)), expected.expand(2,-1), atol=2e-8, rtol=0)


def test_refiner_with_single_precision_caller_keeps_shared_inverse_records_double(monkeypatch):
    from dataclasses import fields
    from gr00t.rl.robot_control.ee_pose_nodes import refine_pose_nodes
    from gr00t.rl.robot_control import kinematics, pose_planning
    from legged_gym.utils.ee_steady_inverse_gpu import BatchedSteadyEeInverseResult
    def result(p, q):
        arm = p.new_zeros(*p.shape[:-1], 6)
        return BatchedSteadyEeInverseResult(p.clone(), q.clone(), arm, arm.clone(),
            torch.zeros_like(p), torch.zeros_like(p), torch.ones(p.shape[:-1],dtype=torch.bool))
    def fk(base, orientation, joints):
        return base.new_zeros(len(base), 3), torch.eye(3,dtype=base.dtype).expand(len(base),3,3), None
    monkeypatch.setattr(kinematics, 'b2z1_gripper_pose_and_jacobian', fk)
    monkeypatch.setattr(pose_planning, 'solve_pose_targets', lambda p,q,**kw: result(p,q))
    p = torch.zeros(1, 3, 3)
    q = p.new_tensor([1,0,0,0]).expand(1,3,4)
    inverse = result(p.double(), q.double())
    inverse.position_error[:,1,0] = .01  # Interior proposal needs projection.
    roots = p.new_zeros(1,13);roots[:,3]=1
    pp, qq, rr = refine_pose_nodes(dict(root_states=roots,
        arm_joint_positions=p.new_zeros(1,6)), p,q,inverse,p.new_tensor([[-3,3]]*6))
    assert pp.dtype == qq.dtype == PLANNING_DTYPE
    for f in fields(rr):
        value=getattr(rr,f.name)
        assert value.dtype == (torch.bool if f.name=='exact' else PLANNING_DTYPE)
    assert rr.position_error[:,1].eq(0).all()


def test_normalization_preserves_caller_diagnostics_sink():
    from gr00t.rl.robot_control.precision import planning_precision
    @planning_precision
    def candidate(value, *, diagnostics):
        assert value.dtype == PLANNING_DTYPE
        diagnostics['point'] = value
    out = {}
    candidate(torch.ones(1), diagnostics=out)
    assert out['point'].dtype == PLANNING_DTYPE
