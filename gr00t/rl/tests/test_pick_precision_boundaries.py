"""Float32 live state must accept double planning and cached asset geometry."""

from types import SimpleNamespace as NS

import torch
import pytest


@pytest.mark.parametrize('device', ['cpu','cuda'])
def test_tilt_geometry_stays_double_before_command_quantization(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA required')
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.pick.motion_frame import PickMotionFrame
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    from gr00t.rl.robot_control.precision import command_tensor
    fsm = TensorPickFSM.__new__(TensorPickFSM)
    rows = torch.tensor([0],device=device)
    origin = torch.tensor([[634.4775,0.,0.]],device=device)
    q = origin.new_tensor([[1.,0.,0.,0.]])
    fsm.motion_frame = PickMotionFrame(NS(get_goal_reference_origin=lambda:origin,
        get_goal_reference_quat=lambda:q),lambda rows:torch.ones_like(rows,dtype=torch.bool))
    fsm.basket = NS()
    body = torch.tensor([[.1,-.05,.3]],device=device,dtype=torch.float64)
    fsm.pregrasp_anchor_body = body.clone()
    fsm.pregrasp_anchor_native = body.clone()
    fsm.pregrasp_tilt_ready = torch.ones(1,device=device,dtype=torch.bool)
    root = torch.zeros(1,13,device=device)
    root[:,:3] = origin
    angle = origin.new_tensor(.003)
    root[:,3] = angle.cos();root[:,4] = angle.sin()
    state = {'root_states':root}
    offset = fsm.pregrasp_tilt_offset(state,rows)
    assert offset.dtype == torch.float64
    torch.testing.assert_close(offset,_quat_rotate(root[:,3:7].double(),body)-body,atol=1e-12,rtol=0)
    target = body.float()
    published = command_tensor(target.double()+offset)
    assert published.dtype == root.dtype == torch.float32
    assert fsm.pregrasp_anchor_body.dtype == fsm.pregrasp_anchor_native.dtype == torch.float64


def test_geometric_frame_uses_double_frame_before_large_world_subtraction():
    from gr00t.rl.pick.motion_frame import PickMotionFrame
    origin = torch.tensor([[634.4775,-512.625,0.]])
    angle = torch.tensor(.413)
    q = torch.tensor([[angle.cos(),0.,0.,angle.sin()]])
    frame = PickMotionFrame(NS(get_goal_reference_origin=lambda:origin,
        get_goal_reference_quat=lambda:q),lambda rows:torch.ones_like(rows,dtype=torch.bool))
    rows = torch.tensor([0])
    delta = torch.tensor([[.000001,.00002,.004]],dtype=torch.float64)
    world = origin.double()+delta
    _,rotation = frame.pose(rows,dtype=torch.float64)
    assert rotation.dtype == torch.float64
    local = frame.point(rows,world)
    reconstructed = frame.point(rows,local,to_world=True)
    assert local.dtype == reconstructed.dtype == torch.float64
    torch.testing.assert_close(reconstructed,world,atol=1e-12,rtol=0)
    torch.testing.assert_close(local.norm(dim=-1),delta.norm(dim=-1),atol=1e-12,rtol=0)


def test_approach_installs_double_station_and_gaze_in_float_commands(monkeypatch):
    from gr00t.rl.pick import tensor_planning as planning
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.tests.test_pick_tensor_fsm import batch

    env, controllers, state = batch(monkeypatch)
    fsm = TensorPickFSM(env, controllers)
    planner = planning.TensorPickPlanningCoordinator(controllers)
    count = env.num_envs
    scene = NS(select=lambda rows: scene)
    monkeypatch.setattr(planner, '_external_scene_geometry', lambda *args: scene)
    planner.external_geometry = None
    planner.carry_geometry = scene
    controllers[0].collision.base_outline_points = torch.zeros(2, 3)
    monkeypatch.setattr(planner, 'current_approach_profile', lambda *args: {
        'mode_available': torch.ones(count, dtype=torch.bool),
        'object_top_above_ground_m': torch.full((count,), .5),
        'object_height_m': torch.full((count,), .1)})

    def route(*args):
        start = args[5].double()
        end = start + start.new_tensor([.1, .03, .2])
        return end, end[:, None], torch.ones(count, dtype=torch.bool), {}

    monkeypatch.setattr(planning, 'plan_pick_approach', route)
    monkeypatch.setattr(planning, 'plan_approach_gaze_batch', lambda roots, *args, **kwargs:
        (roots[..., :3].double(), roots[..., 3:7].double(),
         {'valid': torch.ones(count, dtype=torch.bool)}))
    monkeypatch.setattr(planning, 'validate_pick_pose_path', lambda p, *args, **kwargs:
        (torch.ones(len(p), dtype=torch.bool), {}))
    planner.plan_approach(fsm, state, fsm.rows)
    assert fsm.hold_xy.dtype == fsm.hold_yaw.dtype == torch.float32
    assert fsm.arm_path.positions.dtype == torch.float32
    assert torch.isfinite(fsm.arm_path.positions).all()
    torch.testing.assert_close(fsm.hold_xy, state['root_states'][:, :2] + torch.tensor([.1, .03]))


def test_withdrawal_retains_double_plans_until_publication(monkeypatch):
    from gr00t.rl.pick import placement_exit as exits

    state = {'ee_pos': torch.tensor([[.4, 0., .6]]),
             'ee_orn': torch.tensor([[1., 0., 0., 0.]]),
             'root_states': torch.tensor([[0., 0., .55, 1., 0., 0., 0., 0., 0., 0., 0., 0., 0.]])}
    runtime = NS(fsm=NS(device='cpu', arm_path=NS(capacity=3)), external=torch.zeros(1, 3))
    coordinator = NS(controllers=[NS(collision=object())])

    def check(runtime, coordinator, local, owners, end, q):
        positions = end.double()[:, None].expand(-1, 3, -1).clone()
        return ((positions, q.double()[:, None].expand(-1, 3, -1),
                 torch.full((len(end),), 3, dtype=torch.long)),
                torch.ones(len(end), dtype=torch.bool), {'gap': end.double()[:, 2]})

    monkeypatch.setattr(exits, 'check_withdrawal_paths', check)
    path, valid, report = exits.plan_withdrawal(runtime, coordinator, state, torch.tensor([0]))
    assert valid.all() and path[0].dtype == path[1].dtype == torch.float64
    assert state['ee_pos'].dtype == torch.float32
    torch.testing.assert_close(path[0][0, -1], torch.tensor([.42, 0., .6], dtype=torch.float64))


def test_arm_world_points_promote_cached_single_precision_assets():
    from gr00t.rl.pick.collision import ArmCollisionSamples

    model = ArmCollisionSamples.__new__(ArmCollisionSamples)
    model.parts = [(0, torch.tensor([[.1, .2, .3], [-.1, 0., 0.]]))]
    roots = torch.zeros(2, 13, dtype=torch.float64)
    roots[:, 3] = 1
    joints = torch.zeros(2, 6, dtype=torch.float64)
    points = model.world_points(roots, joints)
    assert points.dtype == torch.float64 and model.parts[0][1].dtype == torch.float32
    origin, rotation = model.link_transforms(roots, joints)[0]
    expected = (rotation @ model.parts[0][1].double().T).transpose(-1, -2) + origin[:, None]
    torch.testing.assert_close(points, expected)


@pytest.mark.parametrize('frames', [5, 13])
def test_gaze_normalizes_live_inputs_before_inverse_and_collision(monkeypatch, frames):
    from gr00t.rl.pick import gaze
    from gr00t.rl.tests.test_pick_batched_gaze import inputs, install_reference_tools

    roots, joints, target, limits = inputs('cpu')
    roots = roots[:, :1].expand(-1, frames, -1).clone()
    collision, _ = install_reference_tools(monkeypatch)
    original = collision.clearance
    seen = []

    def check(geometry, roots, joints, **kwargs):
        seen.append((roots.dtype, joints.dtype))
        return original(geometry, roots, joints, **kwargs)

    collision.clearance = check
    p, q, report = gaze.plan_approach_gaze_batch(roots, joints, target, limits, .02,
        collision, torch.tensor([0, 10, 20]), torch.zeros(3, 3))
    assert seen and set(seen) == {(torch.float64, torch.float64)}
    assert p.dtype == q.dtype == torch.float64
    assert roots.dtype == torch.float32 and report['valid'].dtype == torch.bool


def test_place_goal_accepts_double_geometry_without_widening_runtime(monkeypatch):
    from gr00t.rl.pick import transfer, place_routes

    state = {'ee_pos': torch.tensor([[.4, 0., .6]]),
             'ee_orn': torch.tensor([[1., 0., 0., 0.]]),
             'root_states': torch.tensor([[0., 0., .55, 1., 0., 0., 0.]]),
             'object_state': torch.tensor([[.5, 0., .6, 1., 0., 0., 0.]])}
    runtime = NS(fsm=NS(num_envs=1, command_compensation=NS(ground_z=torch.zeros(1))),
                 to_basket=False, points=torch.zeros(1, 2, 3), point_mask=torch.ones(1, 2, dtype=torch.bool),
                 external=torch.tensor([[.6, .2, .5]], dtype=torch.float64),
                 external_z=torch.tensor([.5], dtype=torch.float64), external_top=torch.ones(1, dtype=torch.bool),
                 place_goal=torch.zeros(1, 3))
    monkeypatch.setattr(transfer, 'placement_profile', lambda *args: {})
    monkeypatch.setattr(transfer, 'grasp_orientation', lambda *args: (state['ee_orn'], {}))
    monkeypatch.setattr(transfer, 'release_pose', lambda *args, **kwargs: (runtime.external, runtime.points))
    monkeypatch.setattr(place_routes, 'plan_release_search', lambda *args: (None, None, {}))
    transfer.plan_place_batch(runtime, NS(controllers=[NS(collision=object())]), state, torch.tensor([0]))
    torch.testing.assert_close(runtime.place_goal, runtime.external.float())


def test_gripper_cache_handles_mixed_precision_asset_sources():
    from gr00t.rl.pick.collision import ArmCollisionSamples

    model = ArmCollisionSamples.__new__(ArmCollisionSamples)
    model.gripper_surface = [torch.tensor([[.1, 0., 0.]], dtype=torch.float64),
                             torch.tensor([[.2, 0., .1]], dtype=torch.float32)]
    fixed, moving = model._gripper_local_surfaces(torch.zeros(1, 3, dtype=torch.float64))
    assert fixed.dtype == moving.dtype == torch.float64
    assert torch.isfinite(model._combined_gripper_surface).all()
