"""Fixed-curve full-robot clearance correction and dynamic panel endpoint."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.auto_open.follow_wall_clearance import (
    FOLLOW_MARGIN, monotone_wall_offsets, prepare_follow_wall, panel_limited_sample,
    FollowScene, freeze_follow_geometry,
)
from gr00t.rl.robot_control.pose_collision import RobotPoseCollision
from gr00t.rl.robot_control.scene_collision import BoxSceneCollision
from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory


def geometry(panel_x=.8):
    # The forward arm collider reaches the panel before the trunk.
    centers = torch.tensor([[[0., 0., 0.], [.2, 0., 0.]]])
    model = SimpleNamespace(local_boxes=lambda q: (centers, torch.eye(3).expand(1, 2, 3, 3)),
        half=torch.tensor([[.08, .08, .08], [.05, .05, .05]]), nonfoot=torch.tensor([True, True]))
    state = dict(root_states=torch.tensor([[0., 0., .5, 1., 0., 0., 0.]]), dof_pos=torch.zeros(1, 1))
    scene = SimpleNamespace(update=lambda state: None)
    scene.panel = BoxSceneCollision(torch.tensor([[[panel_x, 0., .5]]]),
        torch.eye(3).expand(1, 1, 3, 3), torch.tensor([[[.02, 2., 2.]]]))
    from gr00t.rl.auto_open.joint_grasp_scene import GraspScene
    scene.panel_clear = lambda *args, **kw: GraspScene.panel_clear(scene, *args, **kw)
    scene.room = None
    scene.mesh_groups = []
    scene.moving_with_panel = torch.tensor([[True]])
    scene.body = torch.tensor([[[0., 0., 0., 1., 0., 0., 0.]]])
    scene.box_groups = [(0, scene.panel.centers, scene.panel.axes, scene.panel.half)]
    env = SimpleNamespace(_shared_robot_collision_model=model)
    return env, state, scene


def enter_follow(fsm, state, rows):
    checker = RobotPoseCollision.from_env(fsm.env, state,
        FollowScene(fsm.pull_station_scene, panel_index=fsm.panel_body_idx))
    checker.margin = checker.margin.new_tensor(FOLLOW_MARGIN)
    freeze_follow_geometry(fsm, checker, rows)


def test_offsets_inherit_prefix_max_and_preserve_curve():
    # Requirements recede after the second waypoint; offset must stay outward.
    class Checker:
        def clear(self, rows, pose):
            need = torch.where(pose[:, 0] < .5, 0., torch.where(pose[:, 0] < 1.5, .025, .005))
            return pose[:, 1] >= need
    poses = torch.tensor([[[0., 0., .1], [1., 0., .2], [2., 0., .3], [2., 0., .3]]])
    fixed, offsets, valid = monotone_wall_offsets(Checker(), torch.tensor([0]), poses,
        torch.tensor([3]), torch.tensor([[0., 1.]]))
    assert valid.all()
    torch.testing.assert_close(offsets[0], torch.tensor([0., .03, .03, .03], dtype=offsets.dtype))
    torch.testing.assert_close(fixed[..., [0, 2]], poses[..., [0, 2]].to(fixed))


@pytest.mark.parametrize('initial_unsafe', [True, False])
def test_impossible_or_unsafe_start_is_rejected(initial_unsafe):
    class Checker:
        def clear(self, rows, pose):
            return torch.zeros(len(rows), dtype=torch.bool) if initial_unsafe else pose[:, 0] < .5
    poses = torch.tensor([[[0., 0., 0.], [1., 0., 0.]]])
    _, _, valid = monotone_wall_offsets(Checker(), torch.tensor([0]), poses,
        torch.tensor([2]), torch.tensor([[0., 1.]]), max_shift=.03)
    assert not valid.any()


def test_full_robot_includes_arm_and_uses_anisotropic_padding():
    env, state, scene = geometry(.32)
    checker = RobotPoseCollision.from_env(env, state, scene.panel)
    checker.margin = checker.margin.new_tensor(FOLLOW_MARGIN)
    rows = torch.tensor([0])
    # Arm max X .25: at panel X .32 the physical gap is .05, boundary rejected.
    assert not checker.clear(rows, torch.zeros(1, 3)).item()
    scene.panel.centers[..., 0] = .34
    assert checker.clear(rows, torch.zeros(1, 3)).item()


def test_rotating_arm_drives_monotone_wall_correction():
    env, state, _ = geometry()
    wall = BoxSceneCollision(torch.tensor([[[0., -.15, .5]]]),
        torch.eye(3).expand(1, 1, 3, 3), torch.tensor([[[2., .02, 2.]]]))
    checker = RobotPoseCollision.from_env(env, state, wall)
    checker.margin = checker.margin.new_tensor(FOLLOW_MARGIN)
    poses = torch.tensor([[[0., .1, 0.], [0., .1, -1.5707963], [0., .1, 0.]]])
    fixed, offset, valid = monotone_wall_offsets(checker, torch.tensor([0]), poses,
        torch.tensor([3]), torch.tensor([[0., 1.]]))
    assert valid.all() and offset[0, 1] > .06
    assert offset[0, 2] == offset[0, 1]
    assert checker.clear(torch.zeros(3, dtype=torch.long), fixed[0]).all()


def test_panel_endpoint_stops_before_arm_and_resumes_without_replanning():
    env, state, scene = geometry()
    bank = BasePoseTrajectory(1, 'cpu', capacity=8)
    bank.length[:] = 5
    bank.poses[0, :5, 0] = torch.tensor([0., .2, .4, .6, .8])
    bank.velocities[0, :4, 0] = .25
    fsm = SimpleNamespace(env=env, pull_station_scene=scene, panel_body_idx=0, pull_base_trajectory=bank, dt=.02, pull_follow_route_geometry=None,
        fail=lambda rows, code: None if not len(rows) else pytest.fail("unsafe endpoint"))
    original = bank.poses.clone()
    rows = torch.tensor([0])
    enter_follow(fsm, state, rows)
    for _ in range(3):
        reference, velocity, held, safe = panel_limited_sample(fsm, state, rows)
    assert reference[0, 0] == pytest.approx(.4)
    assert held.all() and safe.all() and not velocity.any()
    assert bank.index.item() == 2
    scene.panel.centers[..., 0] = 2.
    _, _, held, _ = panel_limited_sample(fsm, state, rows)
    assert not held.any() and bank.index.item() == 3
    assert torch.equal(original, bank.poses)


def test_precompute_retimes_and_certifies_published_samples(monkeypatch):
    import gr00t.rl.auto_open.follow_wall_clearance as module
    class Checker:
        margin = torch.zeros(3)
        def clear(self, rows, pose):
            return pose[:, 1] >= (pose[:, 0]-.05).clamp_min(0)*.2
    monkeypatch.setattr(module.RobotPoseCollision, 'from_env', lambda *a: Checker())
    monkeypatch.setattr(module, 'freeze_follow_geometry', lambda *a: None)
    bank = BasePoseTrajectory(1, 'cpu', capacity=128)
    rows = torch.tensor([0])
    bank.install(rows, torch.zeros(1, 3), torch.tensor([[[.2, 0., 0.]]]), .02)
    failures = []
    fsm = SimpleNamespace(pull_station_scene=SimpleNamespace(update=lambda s: None, room=None),
        env=None, pull_base_trajectory=bank, door_normal=torch.tensor([[0., 1., 0.]]),
        dt=.02, num_envs=1, fail=lambda r, c: failures.extend(r.tolist()))
    prepare_follow_wall(fsm, {}, rows)
    assert not failures
    active = bank.poses[0, :bank.length.item()]
    assert Checker().clear(torch.zeros(len(active), dtype=torch.long), active).all()
    assert (active[1:, 1] >= active[:-1, 1]).all()
    assert (bank.velocities[0, :bank.length.item(), :2].norm(dim=-1) <= .25001).all()
    assert not active[0].any()


def test_vertical_padding_is_2p5cm():
    env, state, _ = geometry()
    obstacle = BoxSceneCollision(torch.tensor([[[0., 0., .63]]]),
        torch.eye(3).expand(1, 1, 3, 3), torch.tensor([[[.02, .02, .02]]]))
    checker = RobotPoseCollision.from_env(env, state, obstacle)
    checker.margin = checker.margin.new_tensor(FOLLOW_MARGIN)
    # Trunk top .58, obstacle bottom .61: 3 cm is safe vertically.
    assert checker.clear(torch.tensor([0]), torch.zeros(1, 3)).item()
    obstacle.centers[..., 2] = .62
    assert not checker.clear(torch.tensor([0]), torch.zeros(1, 3)).item()


def test_retiming_new_samples_receive_outward_correction(monkeypatch):
    import gr00t.rl.auto_open.follow_wall_clearance as module
    class Checker:
        margin = torch.zeros(3)
        def clear(self, rows, pose):
            # Both original vertices are safe. Retiming inserts a point in
            # this narrow band, requiring another correction for owner 1.
            need = (rows == 1) & (pose[:, 0] > .004) & (pose[:, 0] < .006)
            return ~need | (pose[:, 1] >= .005)
    monkeypatch.setattr(module.RobotPoseCollision, 'from_env', lambda *a: Checker())
    monkeypatch.setattr(module, 'freeze_follow_geometry', lambda *a: None)
    bank = BasePoseTrajectory(2, 'cpu', capacity=32)
    bank.length[:] = 2
    bank.poses[:, 1:, 0] = .01
    rows = torch.tensor([0, 1])
    failures = []
    fsm = SimpleNamespace(pull_station_scene=SimpleNamespace(update=lambda s: None, room=None),
        env=None, pull_base_trajectory=bank, door_normal=torch.tensor([[0., 1.], [0., 1.]]),
        dt=.02, num_envs=2, fail=lambda r, c: failures.extend(r.tolist()))
    prepare_follow_wall(fsm, {}, rows)
    assert not failures
    for row in rows:
        active = bank.poses[row, :bank.length[row]]
        assert Checker().clear(row.expand(len(active)), active).all()
        assert (active[1:, 1] >= active[:-1, 1]).all()
        assert not active[0].any()
    assert not fsm.pull_follow_wall_offset_max[0]
    assert fsm.pull_follow_wall_offset_max[1] == pytest.approx(.01)




def test_static_wall_adapter_excludes_panel_but_keeps_frame():
    from gr00t.rl.auto_open.follow_wall_clearance import FollowScene
    env, state, _ = geometry()
    scene = SimpleNamespace(room=None, mesh_groups=[],
        moving_with_panel=torch.tensor([[True, False]]),
        body=torch.tensor([[[0., 0., .5, 1., 0., 0., 0.],
                            [2., 0., .5, 1., 0., 0., 0.]]]),
        box_groups=[(i, torch.zeros(1, 1, 3), torch.eye(3).expand(1, 1, 3, 3),
                     torch.full((1, 1, 3), .1)) for i in range(2)])
    checker = RobotPoseCollision.from_env(env, state, FollowScene(scene))
    checker.margin = checker.margin.new_tensor(FOLLOW_MARGIN)
    assert checker.clear(torch.tensor([0]), torch.zeros(1, 3)).item()
    scene.body[0, 1, 0] = .2
    assert not checker.clear(torch.tensor([0]), torch.zeros(1, 3)).item()









def arrival_fields(fsm):
    from gr00t.rl.auto_open.control import APPROACH_ARRIVAL
    fsm.device = torch.device('cpu')
    fsm.base_command_previous = torch.zeros(1, 3)
    fsm.base_arrival_confirmed = torch.zeros(1, dtype=torch.bool)
    fsm.base_stability_confirmed = torch.zeros(1, dtype=torch.bool)
    for name in ('base_arrival_settle_steps', 'base_arrival_max_settle_steps', 'base_stability_steps'):
        setattr(fsm, name, torch.zeros(1, dtype=torch.int32))
    for name in ('inner_distance', 'outer_distance', 'inner_yaw', 'outer_yaw', 'max_linear_speed', 'max_angular_speed'):
        setattr(fsm, 'base_arrival_'+name, torch.zeros(1))
    fsm.base_arrival_required_frames = torch.zeros(1, dtype=torch.int32)
    fsm.through_min_base_height = torch.tensor([.4])
    fsm.reset_base_arrival(torch.tensor([0]), APPROACH_ARRIVAL)












@pytest.mark.parametrize("distance", [.01, .025])
def test_actual_panel_noise_does_not_cancel_shared_braking_but_still_blocks_completion(distance):
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    arrival_fields(fsm)
    fsm.pull_door = True
    fsm.Stage = SimpleNamespace(FOLLOW_WALL_TO_PANEL=24, MOVE_TO_GAP_STATION=20)
    fsm.stage = torch.tensor([24]);fsm.stage_steps = torch.zeros(1, dtype=torch.long)
    from gr00t.rl.auto_open.control import FOLLOW_WALL_ARRIVAL
    fsm.reset_base_arrival(torch.tensor([0]), FOLLOW_WALL_ARRIVAL)
    fsm.pull_station_xy = torch.tensor([[distance, 0.]])
    fsm.pull_station_yaw = torch.zeros(1)
    fsm.pull_follow_velocity = torch.zeros(1, 3)
    fsm.pull_follow_holding = torch.tensor([True])
    fsm.pull_follow_panel_clear = torch.tensor([False])
    fsm.pull_base_trajectory = SimpleNamespace()
    fsm.update_pull_panel_station = lambda state, rows: None
    fsm.hinge_idx = 0;fsm.turn_release_max_hinge_speed = torch.tensor([.04])
    fsm.pending_station_distance = torch.zeros(1);fsm.pending_yaw_error = torch.zeros(1)
    fsm.base_hold_nominal_xy = torch.zeros(1, 2);fsm.base_hold_nominal_yaw = torch.zeros(1)
    fsm.align_panel_arm_joint_target = torch.zeros(1, 6);fsm.q_closed = torch.zeros(1)
    fsm.arm_joint_target = fsm.gripper_target = lambda *args: None
    state = dict(root_states=torch.tensor([[0., 0., .5, 1., 0., 0., 0., 0., 0., 0., 0., 0., 0.]]),
        door_joint_velocity=torch.zeros(1, 1))
    buffers = SimpleNamespace(base=torch.zeros(1, 3))
    for _ in range(25):
        fsm.command_gap_or_wall_station(state, buffers)
        assert not buffers.base.any()
    assert fsm.base_arrival_confirmed.item() and fsm.base_stability_confirmed.item()
    fsm._doorway_open = lambda state, rows: torch.zeros(len(rows), dtype=torch.bool)
    fsm.record_acceptance = lambda *args: None
    assert not len(fsm.advance_follow_wall_to_panel(state))
    assert fsm.stage.item() == 24




def follow_fixture(panel_x=.8, positions=(0., .2, .4, .6, .8)):
    env, state, scene = geometry(panel_x)
    bank = BasePoseTrajectory(1, 'cpu', capacity=128)
    bank.length[:] = len(positions)
    bank.poses[0, :len(positions), 0] = torch.tensor(positions)
    bank.velocities[0, :len(positions)-1, 0] = .25
    failures = []
    fsm = SimpleNamespace(env=env, pull_station_scene=scene, panel_body_idx=0,
        pull_base_trajectory=bank, dt=.02, pull_follow_route_geometry=None,
        fail=lambda r, c: failures.extend(r.tolist()))
    enter_follow(fsm, state, torch.tensor([0]))
    return fsm, state, scene, bank, failures


@pytest.mark.parametrize('settle_steps', [0, 1, 24, 25])
@pytest.mark.parametrize('progress', [.002, .02, .05])
def test_target_advances_without_stopping_or_minimum_progress_gate(settle_steps, progress):
    fsm, state, scene, bank, failures = follow_fixture(2., (0., progress, 2*progress))
    fsm.base_arrival_settle_steps = torch.tensor([settle_steps])
    fsm.base_arrival_confirmed = torch.tensor([settle_steps == 25])
    fsm.base_stability_confirmed = torch.tensor([settle_steps == 25])
    fsm.reset_base_arrival = lambda *a: pytest.fail('target updates must not reset arrival')
    reference, velocity, holding, clear = panel_limited_sample(fsm, state, torch.tensor([0]))
    assert reference[0, 0] == pytest.approx(progress)
    assert bank.index.item() == 1 and not holding.item() and clear.item()
    assert velocity[0, 0] > 0 and not failures
    assert fsm.base_arrival_settle_steps.item() == settle_steps


def test_opening_and_closing_panel_never_rewinds_published_target():
    fsm, state, scene, bank, failures = follow_fixture()
    original = bank.poses.clone()
    rows = torch.tensor([0])
    references = []
    for panel_x in [.8, .8, .8, .4, 2., .8, 2.]:
        scene.panel.centers[..., 0] = panel_x
        reference, velocity, holding, clear = panel_limited_sample(fsm, state, rows)
        references.append(float(reference[0, 0]))
    # When the panel closes onto the old target, a clear next candidate still
    # advances: the old target is no longer an additional publication gate.
    assert references == pytest.approx([.2, .4, .4, .6, .8, .8, .8])
    assert not failures
    assert torch.equal(bank.poses, original)


def test_panel_block_holds_current_target_instead_of_retreating():
    fsm, state, scene, bank, failures = follow_fixture(2., (0., .05, .1, .15, .2))
    rows = torch.tensor([0])
    for _ in range(3):
        reference, *_ = panel_limited_sample(fsm, state, rows)
    assert reference[0, 0] == pytest.approx(.15)
    scene.panel.centers[..., 0] = .4
    reference, velocity, holding, clear = panel_limited_sample(fsm, state, rows)
    assert bank.index.item() == 3 and reference[0, 0] == pytest.approx(.15)
    assert holding.item() and not velocity.any() and clear.item()
    assert not failures


def test_cannot_jump_over_blocked_sample_to_later_clear_pose():
    fsm, state, scene, bank, failures = follow_fixture(.385, (0., .01, .02, .8))
    for _ in range(8):
        reference, _, holding, _ = panel_limited_sample(fsm, state, torch.tensor([0]))
    assert reference[0, 0] == pytest.approx(.01)
    assert bank.index.item() == 1 and holding.item() and not failures


def test_panel_safety_uses_requested_margin_without_accumulating_stop_reserves():
    fsm, state, scene, bank, failures = follow_fixture(.385, (0., .01, .02, .03))
    rows = torch.tensor([0])
    reference, _, _, clear = panel_limited_sample(fsm, state, rows)
    assert reference[0, 0] == pytest.approx(.01) and clear.item()
    state['root_states'][0, 0] = .085
    for _ in range(5):
        reference, _, holding, clear = panel_limited_sample(fsm, state, rows)
        assert bank.index.item() == 1 and holding.item() and not clear.item()
    assert not hasattr(fsm, 'pull_follow_endpoint_retries')
    assert not failures


def test_initial_panel_contact_can_depart_but_cannot_be_renewed():
    fsm, state, scene, bank, failures = follow_fixture(-.08, (0., .035, .07, .105, .14, .175))
    rows = torch.tensor([0])
    for _ in range(4):
        reference, *_ = panel_limited_sample(fsm, state, rows)
    assert reference[0, 0] == pytest.approx(.14)
    # This pair has separated at the published target. Returning the panel
    # cannot create a fresh grace period, even though the actual base lags.
    scene.panel.centers[..., 0] = .0
    reference, velocity, holding, clear = panel_limited_sample(fsm, state, rows)
    assert reference[0, 0] == pytest.approx(.14)
    assert holding.item() and not velocity.any() and not clear.item()
    assert not failures


def test_initial_panel_grace_expires_even_if_the_target_is_held():
    fsm, state, scene, bank, _ = follow_fixture(-.08, (0., .001, .002))
    rows = torch.tensor([0])
    panel_limited_sample(fsm, state, rows)
    fsm.pull_follow_panel_elapsed[:] = 1.
    _, velocity, holding, clear = panel_limited_sample(fsm, state, rows)
    assert bank.index.item() == 1 and holding.item() and not velocity.any() and not clear.item()


def test_candidate_departure_uses_stage_clock_without_rechecking_current_reference():
    fsm, state, scene, bank, _ = follow_fixture(-.08, (0., .012, .024))
    centers, axes = fsm.env._shared_robot_collision_model.local_boxes(None)
    centers[:, 1, 0] = 2.  # Isolate the initially overlapping trunk/panel pair.
    enter_follow(fsm, state, torch.tensor([0]))
    scene.panel.centers[..., 0] = .21
    # No published-reference query ends the original exemption. The candidate
    # still uses the existing stage-entry clock and inherited pair identity.
    reference, velocity, holding, clear = panel_limited_sample(fsm, state, torch.tensor([0]))
    assert bank.index.item() == 1 and reference[0, 0].item() == pytest.approx(.012)
    assert not holding.item() and velocity.any() and clear.item()


def test_only_unpublished_candidates_are_checked_even_when_current_target_is_blocked():
    fsm, state, scene, bank, _ = follow_fixture(.2, (0., .6, .7))
    state['root_states'][0, 0] = -1.  # Actual robot is clear independently.
    fsm.pull_follow_panel_elapsed[:] = 1.  # No departure exemption.
    frozen = fsm.pull_follow_route_geometry
    query = frozen.clear_pairs
    checked = []

    def candidates_only(rows, poses):
        checked.extend(poses[:, 0].tolist())
        return query(rows, poses)

    frozen.clear_pairs = candidates_only
    rows = torch.tensor([0])
    reference, _, holding, safe = panel_limited_sample(fsm, state, rows)
    assert bank.index.item() == 1 and not holding.item() and safe.item()
    assert reference[0, 0].item() == pytest.approx(.6)
    scene.panel.centers[..., 0] = .6  # Old target is blocked; next is also blocked.
    reference, velocity, holding, safe = panel_limited_sample(fsm, state, rows)
    assert bank.index.item() == 1 and holding.item() and safe.item()
    assert reference[0, 0].item() == pytest.approx(.6) and not velocity.any()
    assert checked == pytest.approx([.6, .7])

    bank.index[:] = 2  # No new candidate remains at the route endpoint.
    frozen.clear_pairs = lambda *args: pytest.fail('published endpoint must not be rechecked')
    reference, velocity, holding, safe = panel_limited_sample(fsm, state, rows)
    assert reference[0, 0].item() == pytest.approx(.7)
    assert bank.index.item() == 2 and holding.item() and not velocity.any() and safe.item()


def test_initial_wall_deficit_uses_shared_departure_without_moving_start():
    from gr00t.rl.auto_open.follow_wall_clearance import wall_sample_acceptance
    env, state, _ = geometry()
    wall = BoxSceneCollision(torch.tensor([[[0., -.14, .5]]]),
        torch.eye(3).expand(1, 1, 3, 3), torch.tensor([[[2., .02, 2.]]]))
    checker = RobotPoseCollision.from_env(env, state, wall)
    checker.margin = checker.margin.new_tensor(FOLLOW_MARGIN)
    poses = torch.tensor([[[0., 0., 0.], [0., .02, 0.], [0., .04, 0.]]])
    assert not checker.clear(torch.tensor([0]), poses[:, 0]).item()
    fixed, offsets, valid = monotone_wall_offsets(checker, torch.tensor([0]), poses,
        torch.tensor([3]), torch.tensor([[0., 1.]]), dt=.1)
    assert valid.item() and not offsets.any()
    torch.testing.assert_close(fixed[:, 0], poses[:, 0].to(fixed), rtol=0, atol=0)
    assert wall_sample_acceptance(checker, torch.tensor([0]), fixed, torch.tensor([3]), .1).all()
    # Once separated, recontact is not a fresh initial deficit.
    recontact = torch.cat((poses, poses[:, :1]), 1)
    assert not wall_sample_acceptance(checker, torch.tensor([0]), recontact, torch.tensor([4]), .1).all()
    lingering = poses.clone(); lingering[0, 1, 1] = .001
    assert not wall_sample_acceptance(checker, torch.tensor([0]), lingering, torch.tensor([3]), 1.).all()


def test_precompute_preserves_real_start_with_initial_wall_deficit():
    from gr00t.rl.auto_open.follow_wall_clearance import wall_sample_acceptance
    env, state, scene = geometry()
    scene.moving_with_panel = torch.tensor([[True, False]])
    scene.body = scene.body.expand(1, 2, 7).clone()
    scene.box_groups.append((1, torch.tensor([[[0., -.14, .5]]]),
        torch.eye(3).expand(1, 1, 3, 3), torch.tensor([[[2., .02, 2.]]])))
    bank = BasePoseTrajectory(1, 'cpu', capacity=128)
    rows = torch.tensor([0])
    bank.install(rows, torch.zeros(1, 3), torch.tensor([[[0., .08, 0.]]]), .02)
    failures = []
    env.get_invariant_goal_reference_origin = lambda: torch.zeros(1, 3)
    fsm = SimpleNamespace(env=env, pull_station_scene=scene, pull_base_trajectory=bank,
        panel_body_idx=0, pull_follow_route_geometry=None, door_normal=torch.tensor([[0., 1.]]), dt=.02, num_envs=1,
        fail=lambda r, c: failures.extend(r.tolist()))
    prepare_follow_wall(fsm, state, rows)
    assert not failures and not bank.poses[0, 0].any()
    assert bank.poses[0, bank.length.item()-1, 1] == pytest.approx(.08)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_named_mesh_distance_pairs_match_aggregate_and_keep_both_colliders(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from gr00t.rl.robot_control.triangle_collision import TriangleCollision
    from gr00t.rl.robot_control.scene_collision import MeshSceneCollision
    from gr00t.rl.tests.test_scene_distance_margin import box
    corners, _ = box([0, 0, .5], [.08, .06, .05], device=device)
    # Both triangles collide, so a pair query must not stop after finding the first.
    vertices = corners.new_tensor([[.1,-2,-1],[.1,2,-1],[.1,0,2],
                                  [-.1,-2,-1],[-.1,2,-1],[-.1,0,2]])
    geo = TriangleCollision(vertices, device, face_groups=[0, 1], group_count=2)
    scene = MeshSceneCollision([geo], torch.tensor([0], device=device), corners.new_zeros(1, 3))
    rows = torch.tensor([0], device=device)
    for x in (0., .2, .5):
        cloud = corners[None, None].clone()
        cloud[..., 0] += x
        margin = corners.new_tensor(FOLLOW_MARGIN)
        pairs, strict = scene.clear_distance_margin(rows, cloud, margin, return_pairs=True)
        aggregate = scene.clear_distance_margin(rows, cloud, margin)
        assert torch.equal(strict & pairs.all(-1), aggregate)
        if x == 0.:
            assert not pairs.any() and strict.all()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_mesh_initial_grace_cannot_lend_its_identity_to_a_different_wall(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from gr00t.rl.auto_open.follow_wall_clearance import FollowScene, wall_sample_acceptance
    from gr00t.rl.robot_control.triangle_collision import TriangleCollision
    from gr00t.rl.robot_control.scene_collision import MeshSceneCollision
    env, state, _ = geometry()
    state = {key: value.to(device) for key, value in state.items()}
    model = env._shared_robot_collision_model
    center, axes = model.local_boxes(None)
    model.local_boxes = lambda q: (center.to(device), axes.to(device))
    model.half = model.half.to(device); model.nonfoot = model.nonfoot.to(device)
    vertices = torch.tensor([[-2.,-.12,-1.],[2.,-.12,-1.],[0.,-.12,2.],
                             [-2.,.5,-1.],[2.,.5,-1.],[0.,.5,2.]], device=device)
    geo = TriangleCollision(vertices, device, face_groups=[0, 1], group_count=2)
    room = MeshSceneCollision([geo], torch.tensor([0], device=device), vertices.new_zeros(1, 3))
    scene = SimpleNamespace(room=room, mesh_groups=[], box_groups=[])
    checker = RobotPoseCollision.from_env(env, state, FollowScene(scene))
    checker.margin = checker.margin.new_tensor(FOLLOW_MARGIN)
    rows = torch.tensor([0], device=device)
    path = torch.tensor([[[0.,0.,0.],[0.,.04,0.]]], device=device)
    assert wall_sample_acceptance(checker, rows, path, rows.new_tensor([2]), .1).all()
    # End clear on the far side of the second wall; the intervening new
    # collision must still reject despite the first wall's starting exemption.
    crossing = torch.tensor([[[0.,0.,0.],[0.,.04,0.],[0.,.5,0.],[0.,.8,0.]]], device=device)
    assert not wall_sample_acceptance(checker, rows, crossing, rows.new_tensor([4]), .1).all()


def test_partial_environment_entries_keep_independent_progress_and_contact_clocks():
    env, state, scene = geometry(.4)
    state = {key: value.repeat(2, *([1]*(value.ndim-1))) for key, value in state.items()}
    model = env._shared_robot_collision_model
    center, axes = model.local_boxes(None)
    model.local_boxes = lambda q: (center.expand(len(q), -1, -1), axes.expand(len(q), -1, -1, -1))
    scene.body = scene.body.repeat(2, 1, 1)
    scene.box_groups = [(index, center.repeat(2, 1, 1), axes.repeat(2, 1, 1, 1), half.repeat(2, 1, 1))
                        for index, center, axes, half in scene.box_groups]
    scene.body[1, 0, 0] = 1.  # Only environment 1 has room for forward motion.
    scene.moving_with_panel = scene.moving_with_panel.repeat(2, 1)
    bank = BasePoseTrajectory(2, 'cpu', capacity=8)
    bank.length[:] = 4
    bank.poses[:, :4, 0] = torch.tensor([0., .2, .4, .6])
    bank.velocities[:, :3, 0] = .25
    fsm = SimpleNamespace(env=env, pull_station_scene=scene, panel_body_idx=0,
        pull_base_trajectory=bank, dt=.02, pull_follow_route_geometry=None)
    enter_follow(fsm, state, torch.tensor([1]))
    panel_limited_sample(fsm, state, torch.tensor([1]))
    assert fsm.pull_follow_panel_elapsed.tolist() == [0., .02]
    frozen_row1 = fsm.pull_follow_route_geometry.corners[1].clone()
    enter_follow(fsm, state, torch.tensor([0]))
    torch.testing.assert_close(fsm.pull_follow_route_geometry.corners[1], frozen_row1)
    panel_limited_sample(fsm, state, torch.tensor([0]))
    reference, _, _, _ = panel_limited_sample(fsm, state, torch.tensor([0, 1]))
    assert bank.index.tolist() == [0, 2]
    torch.testing.assert_close(reference[:, 0], torch.tensor([0., .4]))
    torch.testing.assert_close(fsm.pull_follow_panel_elapsed, torch.tensor([.04, .04], dtype=torch.float64))


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_live_leg_pose_does_not_move_fixed_route_endpoint_but_actual_collision_blocks_completion(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    env, state, scene = geometry(1.)
    model = env._shared_robot_collision_model
    model.names = ['trunk', 'FL_foot']
    model.body_indices = torch.tensor([0, 1], device=device)
    model.half = torch.tensor([[.08, .08, .08], [.01, .01, .01]], device=device)
    model.nonfoot = model.nonfoot.to(device)
    def boxes(q):
        centers = q.new_tensor([[[0., 0., 0.], [.3, 0., 0.]]]).expand(len(q), -1, -1).clone()
        centers[:, 1, 0] += q[:, 0]
        return centers, torch.eye(3, device=device).expand(len(q), 2, 3, 3)
    model.local_boxes = boxes
    state = {key: value.to(device) for key, value in state.items()}
    state['root_states'][0, 0] = .52
    scene.body = scene.body.to(device)
    scene.moving_with_panel = scene.moving_with_panel.to(device)
    scene.box_groups = [(i, c.to(device), a.to(device), h.to(device))
                        for i, c, a, h in scene.box_groups]
    bank = BasePoseTrajectory(1, device, capacity=8)
    bank.length[:] = 3
    bank.poses[0, :3, 0] = bank.poses.new_tensor([.52, .56, .565])
    bank.velocities[0, :2, 0] = .25
    fsm = SimpleNamespace(env=env, pull_station_scene=scene, panel_body_idx=0,
        pull_base_trajectory=bank, dt=.02, pull_follow_route_geometry=None)
    rows = torch.tensor([0], device=device)
    enter_follow(fsm, state, rows)
    frozen = fsm.pull_follow_route_geometry.corners.clone()
    state['dof_pos'][0, 0] = .08
    live_checker = RobotPoseCollision.from_env(env, state, fsm.pull_follow_route_geometry.obstacles)
    live_checker.margin = live_checker.margin.new_tensor(FOLLOW_MARGIN)
    assert not live_checker.clear(rows, bank.poses[rows, 1]).item()
    reference, _, holding, clear = panel_limited_sample(fsm, state, rows)
    assert reference[0, 0].item() == pytest.approx(.56) and not holding.item() and clear.item()
    torch.testing.assert_close(fsm.pull_follow_route_geometry.corners, frozen, rtol=0, atol=0)
    # A measured physical deficit is still an independent completion veto.
    state['dof_pos'][0, 0] = .2
    reference, _, holding, clear = panel_limited_sample(fsm, state, rows)
    assert reference[0, 0].item() == pytest.approx(.565) and holding.item() and not clear.item()
    torch.testing.assert_close(fsm.pull_follow_route_geometry.corners, frozen, rtol=0, atol=0)




@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_panel_target_requires_10cm_but_acceptance_keeps_5cm_and_never_retreats(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from copy import copy
    env, state, scene = geometry(.8)
    state = {key: value.to(device) for key, value in state.items()}
    model = env._shared_robot_collision_model
    centers, axes = model.local_boxes(None)
    model.local_boxes = lambda q: (centers.to(device), axes.to(device))
    model.half = model.half.to(device); model.nonfoot = model.nonfoot.to(device)
    scene.body = scene.body.to(device)
    scene.moving_with_panel = scene.moving_with_panel.to(device)
    scene.box_groups = [(i, c.to(device), a.to(device), h.to(device))
                        for i, c, a, h in scene.box_groups]
    panel_center = scene.box_groups[0][1]
    bank = BasePoseTrajectory(1, device, capacity=4)
    bank.length[:] = 3; bank.poses[0, :3, 0] = bank.poses.new_tensor([0., .46, .5])
    bank.velocities[0, :2, 0] = .25
    fsm = SimpleNamespace(env=env, pull_station_scene=scene, panel_body_idx=0,
        pull_base_trajectory=bank, dt=.02, pull_follow_route_geometry=None)
    rows = torch.tensor([0], device=device)
    enter_follow(fsm, state, rows)
    old_gate = copy(fsm.pull_follow_route_geometry)
    old_gate.margin = old_gate.margin.new_tensor(FOLLOW_MARGIN)
    # Arm front .71, panel front .78:7cm passes the unchanged5cm gate,
    # but is not enough for publishing a new10cm selection target.
    assert old_gate.clear(rows, bank.poses[rows, 1]).item()
    reference, velocity, holding, safe = panel_limited_sample(fsm, state, rows)
    assert bank.index.item() == 0 and reference[0, 0].item() == 0.
    assert holding.item() and not velocity.any() and safe.item()
    panel_center[..., 0] = .85  #12cm now permits the next reference.
    reference, velocity, holding, safe = panel_limited_sample(fsm, state, rows)
    assert bank.index.item() == 1 and reference[0, 0].item() == pytest.approx(.46)
    assert not holding.item() and velocity.any() and safe.item()
    panel_center[..., 0] = .8  #7cm at the existing reference:hold, never retreat.
    reference, velocity, holding, safe = panel_limited_sample(fsm, state, rows)
    assert bank.index.item() == 1 and reference[0, 0].item() == pytest.approx(.46)
    assert holding.item() and not velocity.any() and safe.item()
