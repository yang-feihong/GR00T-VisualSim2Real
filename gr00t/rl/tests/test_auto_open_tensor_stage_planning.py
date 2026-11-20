"""Shared planner math and FSM installation without a simulator."""

import ast
import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gr00t.rl.robot_control.motion_targets import PaddedPathBank
from gr00t.rl.tests.auto_open_pregrasp_reference import grasp_followup_samples
from gr00t.rl.auto_open.joint_grasp_precheck import grasp_followup_pose_family
from gr00t.rl.auto_open.tensor_stage_planning import (
    GPUStagePlanningMixin,
    align_vectors,
    panel_handle_height_mask,
    path_samples,
    pregrasp_pitch_constants,
    retract_pose_samples,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_empty_pull_open_request_does_not_require_pull_configuration(device):
    from gr00t.rl.auto_open.tensor_planning import TensorPlanningCoordinator

    planner = TensorPlanningCoordinator.__new__(TensorPlanningCoordinator)
    planner.plan_pull_open(SimpleNamespace(), {}, torch.empty(0, dtype=torch.int64, device=device))


@pytest.mark.parametrize("device", DEVICES)
def test_panel_candidates_keep_entire_jaws_clear_of_handle(device):
    height = torch.tensor([[0.80, 1.00, 1.05, 1.10]], device=device, dtype=torch.float64)
    jaw = torch.tensor([[-0.06, 0.04]], device=device, dtype=torch.float64)
    handle = torch.tensor([[0.93, 0.96]], device=device, dtype=torch.float64)
    # The EE at 1.00 m is above the handle, but its lower jaw still overlaps.
    valid = panel_handle_height_mask(height, jaw, handle)
    assert valid.tolist() == [[True, False, True, True]]
    shifted = panel_handle_height_mask(height + 8.0, jaw, handle + 8.0)
    assert torch.equal(valid, shifted)
    batched = panel_handle_height_mask(height.repeat(3, 1), jaw.repeat(3, 1), handle.repeat(3, 1))
    assert torch.equal(batched, valid.repeat(3, 1))


@pytest.mark.parametrize("device", DEVICES)
def test_panel_handle_height_margin_and_current_handle_band(device):
    height = torch.tensor([[1.00, 1.00]], device=device, dtype=torch.float64)
    jaw = torch.tensor([[-0.04, 0.04]], device=device, dtype=torch.float64)
    band = torch.tensor([[0.90, 0.955]], device=device, dtype=torch.float64)
    assert not panel_handle_height_mask(height, jaw, band).any()
    assert panel_handle_height_mask(height, jaw, band, clearance_m=0.0).all()
    lower_handle = band - 0.10
    assert panel_handle_height_mask(height, jaw, lower_handle).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("hinge_sign", [-1, 1])
def test_followup_family_matches_reference_all_stages(device, hinge_sign):
    dtype = torch.float64
    inputs = dict(
        grasp_position_world=[0.56, 0.12, 0.7],
        grasp_orientation_world=[1.0, 0, 0, 0],
        handle_axle_world=[0.48, 0.12, 0.72],
        handle_axis_world=[0.0, 1, 0],
        hinge_world=[0.1, -0.3, 0.7],
        hinge_rotation_rad=hinge_sign * 0.12,
        handle_start_angle_rad=0.13,
        handle_target_angle_rad=0.78,
    )
    reference = grasp_followup_samples(**inputs)
    values = [torch.tensor(value, device=device, dtype=dtype)[None] for value in inputs.values()]
    position, orientation, owner = grasp_followup_pose_family(*values)
    np.testing.assert_allclose(position.cpu(), reference["reachability_positions"], atol=2.0e-7)
    np.testing.assert_allclose(
        orientation.cpu(), reference["reachability_orientations"], atol=2.0e-7
    )
    assert torch.equal(owner, torch.zeros_like(owner))


@pytest.mark.parametrize("device", DEVICES)
def test_followup_family_ragged_candidates_and_quaternion_signs(device):
    p = torch.tensor([[0.5, 0, 0.7], [0.5, 0.1, 0.8]], device=device, dtype=torch.float64)
    q = torch.tensor([[1.0, 0, 0, 0], [-1.0, 0, 0, 0]], device=device, dtype=torch.float64)
    axis = torch.tensor([[0.0, 1, 0]], device=device, dtype=torch.float64).expand(2, -1)
    scalar = torch.tensor([0.1, 0.2], device=device, dtype=torch.float64)
    pos, quat, owner = grasp_followup_pose_family(
        p + 0.01, -q, p, axis, p - 0.3, scalar, scalar * 0, scalar + 0.6
    )
    assert torch.isfinite(pos).all() and torch.isfinite(quat).all()
    assert torch.all(owner[1:] >= owner[:-1])
    torch.testing.assert_close(
        torch.linalg.vector_norm(quat, dim=-1), torch.ones_like(owner, dtype=quat.dtype)
    )


@pytest.mark.parametrize("device", DEVICES)
def test_path_sampling_preserves_start_rules_and_lengths(device):
    p = torch.zeros((2, 3), device=device, dtype=torch.float64)
    end = p.clone()
    end[:, 0] = torch.tensor([0.01, 0.014], device=device, dtype=p.dtype)
    q = torch.tensor([[1.0, 0, 0, 0]], device=device, dtype=torch.float64).expand(2, -1)
    pos, quat, lengths = path_samples(p, end, q, -q, 50)
    assert lengths.tolist() == [5, 7]
    torch.testing.assert_close(
        pos[:, 0, 0], torch.full((2,), 0.002, device=device, dtype=pos.dtype)
    )
    torch.testing.assert_close(pos[torch.arange(2, device=device), lengths - 1], end)
    assert torch.isfinite(quat).all()
    pos, _, lengths = path_samples(p, end, q, q, 50, steps=torch.tensor([35, 49], device=device))
    assert lengths.tolist() == [36, 50]
    torch.testing.assert_close(pos[:, 0], p)


@pytest.mark.parametrize("device", DEVICES)
def test_retract_draws_bounds_uniform_volume_and_batch_invariance(device):
    base = torch.zeros((2, 6), device=device)
    radius = torch.tensor([0.1, 0.2], device=device)
    bound = torch.tensor([0.04, 0.08], device=device)
    seeds, entries = torch.tensor([12, 39], device=device), torch.tensor([0, 1], device=device)
    samples = retract_pose_samples(base, radius, bound, seeds, entries, 0, 4096)
    norms = torch.linalg.vector_norm(samples[..., :3], dim=-1)
    assert (norms <= radius[:, None]).all()
    assert (samples[..., 3:].abs() <= bound[:, None, None]).all()
    torch.testing.assert_close(
        (norms / radius[:, None]).pow(3).mean(-1),
        torch.full((2,), 0.5, device=device, dtype=torch.float64),
        atol=0.025,
        rtol=0,
    )
    subset = retract_pose_samples(base[1:], radius[1:], bound[1:], seeds[1:], entries[1:], 64)
    torch.testing.assert_close(subset, samples[1:, 64:128], rtol=0, atol=0)
    assert not torch.equal(samples[0], samples[1])


@pytest.mark.parametrize("device", DEVICES)
def test_alignment_opposite_parallel_and_oblique_match_reference(device):
    source = torch.tensor([[1.0, 0, 0], [0.0, 1, 0], [1.0, 1, 0]], device=device)
    target = torch.tensor([[-1.0, 0, 0], [0.0, 1, 0], [0.0, 0, 1]], device=device)
    q = torch.tensor([[1.0, 0, 0, 0]], device=device).expand(3, -1)
    actual = align_vectors(source, target, q)
    expected = np.array([[0, 0, 0, 1], [1, 0, 0, 0], [np.sqrt(0.5), 0.5, -0.5, 0]])
    np.testing.assert_allclose(actual.cpu(), expected, atol=2.0e-7)


class Planner(GPUStagePlanningMixin):
    def __init__(self, device):
        self.pregrasp_environment = SimpleNamespace(dt=.02)
        self.path_diagnostics = []
        self.calls = []
        from gr00t.rl.auto_open.pull_entry_gpu import PullEntryGPU
        self.pull_geometry = SimpleNamespace(max_samples=512)
        self.pull_geometry._sample = lambda *args: PullEntryGPU._sample(self.pull_geometry, *args)

        identity = torch.tensor([[1., 0., 0., 0.]], device=device, dtype=torch.float64)
        tips = torch.tensor([[0., 0., -.04], [0., 0., -.03]], device=device, dtype=torch.float64)
        self.joint_grasp_model = SimpleNamespace(
            pivot=torch.zeros(3, device=device, dtype=torch.float64),
            _endpoint_tip_boxes=(tips, -tips),
            moving_pose=lambda angles: identity.expand(len(angles), -1),
        )
        self.handle_height_bounds = torch.tensor([[.80, .82], [.91, .93], [1.02, 1.04]], device=device)
        self.joint_grasp_lever = SimpleNamespace(
            update=lambda state: None,
            world_height_bounds=lambda rows: self.handle_height_bounds[rows],
        )
        self.gpu_stage_constants = {
        }

    def _retract_route(self, state, rows, end, end_q):
        return (torch.stack((state['ee_pos'][rows], end), 1),
                torch.stack((state['ee_orn'][rows], end_q), 1),
                torch.full_like(rows, 2), torch.ones_like(rows, dtype=torch.bool))

    def _retract_route_clear(self, state, rows, positions, orientations, lengths, **kwargs):
        return torch.ones_like(rows, dtype=torch.bool)

    def _closing_retract_clear(self, fsm, state, rows, positions, orientations, lengths):
        return self._retract_route_clear(state, rows, positions, orientations, lengths,
                                         measured_start=True)

    def _release_path_clear(self, state, rows, *args):
        return torch.ones_like(rows,dtype=torch.bool)

    def _record_stats(self, label, requests, errors=None):
        self.calls.append((label, requests, errors))

    def _inverse_pose_bank(self, fsm, state, rows, position, orientation, lengths):
        owner, sample = torch.where(
            torch.arange(position.shape[1], device=fsm.device)[None] < lengths[:, None]
        )
        return (
            SimpleNamespace(
                command_position_world=position[owner, sample] + 0.001,
                command_orientation_world_wxyz=orientation[owner, sample],
                position_error=torch.zeros((len(owner), 3), device=fsm.device),
                orientation_error=torch.zeros((len(owner), 3), device=fsm.device),
            ),
            owner,
            sample,
        )


def make_fsm(device):
    stage = SimpleNamespace(
        RELEASE_HANDLE=1,
        STOW_ARM_AND_CLOSE_GRIPPER=3,
        STOW_ARM_AFTER_PULL=4,
        STOW_ARM_AFTER_PUSH=5,
    )
    fsm = SimpleNamespace(
        device=device,
        Stage=stage,
        stage=torch.zeros(3, device=device, dtype=torch.int64),
        stage_steps=torch.zeros(3, device=device, dtype=torch.int64),
        release_stable_steps=torch.ones(3, device=device),
        release_open_target_world=torch.zeros((3, 3), device=device),
        q_open=torch.full((3,), -torch.pi/3, device=device),
        hinge_world=torch.tensor([[0., -0.5, 0.], [0., 0.5, 0.], [0., -0.5, 0.]], device=device),
        initial_door_root=torch.zeros((3, 3), device=device),
        door_forward=torch.tensor([[-1., 0., 0.]], device=device).expand(3, -1),
        door_normal=torch.tensor([[1.0, 0, 0]], device=device).expand(3, -1),
    )
    fsm.failed = []
    fsm.fail = lambda rows, code: fsm.failed.append((rows.clone(), code))
    fsm.transition = lambda rows, stage: fsm.stage.index_fill_(0, rows, stage)
    for name in ("release_open_path", "release_restore_path"):
        setattr(fsm, name, PaddedPathBank(3, 512, device))
    state = {
        "ee_pos": torch.tensor([[0.,0.,.8],[0.,0.,.9],[0.,0.,1.]],device=device),
        "ee_orn": torch.tensor([[1.0, 0, 0, 0]], device=device).expand(3, -1),
        "gripper_position": torch.zeros(3,1,device=device),
    }
    return fsm, state


@pytest.mark.parametrize("device", DEVICES)
def test_pull_push_retraction_reuses_entry_inverse_restore(device):
    planner = Planner(device)
    fsm, state = make_fsm(device)
    fsm.pull_door = True
    rows = torch.tensor([2, 0], device=device)
    calls = []

    def restore(selected_fsm, selected_state, selected_rows):
        assert selected_fsm is fsm and selected_state is state
        assert (fsm.stage[selected_rows] == fsm.Stage.STOW_ARM_AFTER_PULL).all()
        calls.append(selected_rows.clone())

    planner.plan_restore = restore
    planner._sample_gpu_retract = lambda *args: pytest.fail("double retract sampling")
    planner.plan_push_retract(fsm, state, rows)
    assert len(calls) == 1
    torch.testing.assert_close(calls[0], rows)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("entry_stage", ["RELEASE_HANDLE","STOW_ARM_AND_CLOSE_GRIPPER","STOW_ARM_AFTER_PULL","STOW_ARM_AFTER_PUSH"])
@pytest.mark.parametrize("drop_candidate", [True, False])
@pytest.mark.parametrize("reject_at", [None, "route", "sampled", "published"])
def test_restore_publishes_certified_measured_start_without_old_push_command(
    device, entry_stage, drop_candidate, reject_at
):
    planner = Planner(device)
    fsm, state = make_fsm(device)
    rows = torch.tensor([2, 0], device=device)
    selected = rows[:1] if drop_candidate else rows
    planner._sample_gpu_retract = lambda *args: selected
    fsm.env = SimpleNamespace(
        get_goal_reference_origin=lambda: torch.zeros((3, 3), device=device),
        get_goal_reference_quat=lambda: torch.tensor(
            [[1., 0., 0., 0.]], device=device
        ).expand(3, -1),
        get_goal_center_offset_local=lambda: torch.zeros((3, 3), device=device),
    )
    fsm.active_arm_retract_pose_local = torch.tensor(
        [[.3, 0., .8, 0., 0., 0.]], device=device
    ).repeat(3, 1)
    fsm.ee_command_world = torch.tensor(
        [[.5, -.1, 1.], [.4, 0., .9], [.6, .1, 1.1]], device=device
    )
    fsm.ee_orientation_command = torch.tensor(
        [[.8, .6, 0., 0.]], device=device
    ).repeat(3, 1)
    fsm.release_endpoint_world = torch.zeros((3, 3), device=device)
    fsm.release_endpoint_quat = torch.zeros((3, 4), device=device)
    fsm.arm_stability = SimpleNamespace(clear=lambda rows: None)
    fsm.stage[:] = getattr(fsm.Stage,entry_stage)
    previous_position = fsm.ee_command_world.clone()
    previous_orientation = fsm.ee_orientation_command.clone()
    if reject_at == "route":
        route = planner._retract_route
        def blocked_route(*args):
            points, quats, lengths, found = route(*args)
            return points, quats, lengths, torch.zeros_like(found)
        planner._retract_route = blocked_route
    checks = []
    def check_sampled(state, rows, positions, orientations, lengths, *, measured_start=False):
        checks.append(positions.clone())
        assert measured_start == (len(checks) == 2)
        rejected = "published" if measured_start else "sampled"
        return torch.full_like(rows, reject_at != rejected, dtype=torch.bool)
    planner._retract_route_clear = check_sampled
    planner.plan_restore(fsm, state, rows)
    path = fsm.release_restore_path
    if reject_at:
        assert any(code == 44 and torch.equal(failed, selected)
                   for failed, code in fsm.failed)
        assert not fsm.release_endpoint_world.any()
        assert not fsm.stage_steps.any()
        if reject_at != "published":
            assert not path.length.any()
        assert len(checks) == {"route":0,"sampled":1,"published":2}[reject_at]
        return
    assert len(checks) == 2
    expected_stage = fsm.Stage.STOW_ARM_AND_CLOSE_GRIPPER if entry_stage == "RELEASE_HANDLE" else getattr(fsm.Stage, entry_stage)
    assert (fsm.stage[selected] == expected_stage).all()
    # The fake inverse perturbs positions by 1 mm. Retain that published,
    # rechecked reference, never an unrelated old pushing command.
    torch.testing.assert_close(path.positions[selected, 0], state["ee_pos"][selected] + .001)
    torch.testing.assert_close(path.orientations[selected, 0], state["ee_orn"][selected])
    assert path.length[1] == 0
    if drop_candidate:
        assert path.length[0] == 0
    torch.testing.assert_close(fsm.ee_command_world, previous_position, rtol=0, atol=0)
    torch.testing.assert_close(fsm.ee_orientation_command, previous_orientation, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_release_installs_tensor_bank_without_legacy_installers(device, monkeypatch):
    planner = Planner(device)
    fsm, state = make_fsm(device)
    rows = torch.tensor([2, 0], device=device)
    monkeypatch.setattr(
        PaddedPathBank,
        "install",
        lambda *args: pytest.fail("legacy per-env install"),
        raising=False,
    )
    planner.plan_release_open(fsm, state, rows)
    assert fsm.release_open_path.length.tolist() == [36, 0, 36]
    torch.testing.assert_close(
        fsm.release_open_path.positions[rows, 35, 2], planner.handle_height_bounds[rows].mean(-1) + 0.001
    )
    torch.testing.assert_close(fsm.release_open_target_world[rows, 2], planner.handle_height_bounds[rows].mean(-1))
    assert fsm.stage.tolist() == [1, 0, 1]
@pytest.mark.parametrize("device", DEVICES)
def test_path_capacity_failure_does_not_truncate(device):
    planner = Planner(device)
    fsm, state = make_fsm(device)
    fsm.release_open_path = PaddedPathBank(3, 10, device)
    planner.plan_release_open(fsm, state, torch.tensor([1], device=device))
    assert fsm.release_open_path.length.sum() == 0
    assert any(code == 44 and rows.tolist() == [1] for rows, code in fsm.failed)


@pytest.mark.parametrize("device", DEVICES)
def test_release_centers_on_current_handle_despite_ee_height_drift(device):
    planner = Planner(device)
    fsm, state = make_fsm(device)
    state["ee_pos"][:, 2] = torch.tensor([0.60, 1.50, 0.20], device=device)
    planner.plan_release_open(fsm, state, torch.arange(3, device=device))
    expected = planner.handle_height_bounds.mean(-1)
    torch.testing.assert_close(fsm.release_open_target_world[:, 2], expected)
    torch.testing.assert_close(fsm.release_open_target_world[:, :2], state["ee_pos"][:, :2])
    torch.testing.assert_close(fsm.release_open_path.positions[torch.arange(3,device=device),fsm.release_open_path.length-1,2], expected + 0.001)


@pytest.mark.parametrize("device", DEVICES)
def test_release_tracks_handle_geometry_height_and_rejects_missing_geometry(device):
    planner = Planner(device)
    fsm, state = make_fsm(device)
    planner.handle_height_bounds[:, :] += .07
    planner.handle_height_bounds[1] = torch.nan
    planner.plan_release_open(fsm, state, torch.arange(3, device=device))
    expected = planner.handle_height_bounds[[0, 2]].mean(-1)
    torch.testing.assert_close(fsm.release_open_target_world[[0, 2], 2], expected)
    assert fsm.release_open_path.length[1] == 0
    assert any(code == 44 and rows.tolist() == [1] for rows, code in fsm.failed)


def test_runtime_has_no_host_materialization_or_controller_access():
    tree = ast.parse(inspect.getsource(GPUStagePlanningMixin))
    for method in tree.body[0].body:
        if not isinstance(method, ast.FunctionDef) or method.name in {
            "initialize_gpu_stage_constants",
            "finalize_gpu_stage_diagnostics",
        }:
            continue
        for node in ast.walk(method):
            if isinstance(node, ast.Attribute):
                assert node.attr not in {"cpu", "numpy", "tolist", "item", "controllers"}, (
                    method.name
                )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("increment", [0.0, 0.02])
def test_pitch_increment_is_added_before_grasp_geometry(device, increment):
    from gr00t.rl.auto_open.target_noise import EpisodeTargetNoise, SemanticTargetNoiseConfig

    controller = SimpleNamespace(
        grasp_orientation_quat=np.array([1.0, 0, 0, 0], dtype=np.float32),
        center_standoff_ee_world=np.array([0.6, 0, 0.7], dtype=np.float32),
        fixed_surface_target_z=0.73,
        fixed_inner_center_local=np.array([0.03, 0, 0.01], dtype=np.float32),
        grasp_center_pos=np.array([0.5, 0, 0.7], dtype=np.float32),
        handle_free_axis_world=np.array([0.0, 1, 0], dtype=np.float32),
        handle_upper_z=0.71,
        handle_lower_z=0.69,
        handle_half_length=0.08,
        open_template=dict(
            depth_axis=np.array([1.0, 0, 0]),
            separation_axis=np.array([0.0, 0, 1.0]),
            fixed_points=np.array([[0.02, -0.01, 0.01], [0.04, 0.01, 0.01]]),
            moving_points=np.array([[0.02, -0.01, -0.01], [0.04, 0.01, -0.01]]),
        ),
        target_noise=EpisodeTargetNoise(
            137,
            SemanticTargetNoiseConfig(
                grasp_depth_m=0.003,
                grasp_handle_axis_m=0.002,
                grasp_closing_m=0.001,
                pregrasp_pitch_increment_rad=0.02,
            ),
        ),
    )
    noise = controller.target_noise
    config = noise.config
    noise._samples["pose:grasp_chain"] = dict(
        semantic_position_delta=noise._signed_vector(
            "pose:grasp_chain:position",
            (config.grasp_depth_m, config.grasp_handle_axis_m, config.grasp_closing_m),
        ),
    )
    sample = controller.target_noise._samples["pose:grasp_chain"]
    cache = {}
    for key, value in dict(
        horizontal_orientation=controller.grasp_orientation_quat,
        center_standoff=controller.center_standoff_ee_world,
        fixed_surface_target_z=controller.fixed_surface_target_z,
        fixed_inner_center_local=controller.fixed_inner_center_local,
        grasp_center_pos=controller.grasp_center_pos,
        handle_free_axis_world=controller.handle_free_axis_world,
        outer_half_length=0.09,
        depth_axis=controller.open_template["depth_axis"],
        separation_axis=controller.open_template["separation_axis"],
        jaw_points=np.concatenate(
            (controller.open_template["fixed_points"], controller.open_template["moving_points"])
        ),
        grasp_position_noise=sample["semantic_position_delta"],
        pregrasp_pitch_increment_rad=increment,
    ).items():
        cache[key] = torch.tensor(np.asarray(value), dtype=torch.float32, device=device)[None]
    result = pregrasp_pitch_constants(
        cache, torch.tensor([0.0, 5.0, 10.0, 15.0, 20.0], device=device)
    )
    angle = np.deg2rad([0., 5., 10., 15., 20.]) + increment
    c, s = np.cos(angle), np.sin(angle)
    expected_q = np.column_stack((np.cos(angle / 2), np.zeros(5), np.sin(angle / 2), np.zeros(5)))
    nominal = np.column_stack((np.full(5, .6), np.zeros(5), .73 + .03 * s - .01 * c))
    depth, axis, closing = sample["semantic_position_delta"]
    delta = np.column_stack((depth * c + closing * s, np.full(5, axis), -depth * s + closing * c))
    expected = dict(nominal=nominal, nominal_q=expected_q, quat=expected_q,
                    position=nominal + delta)
    for key, value in expected.items():
        np.testing.assert_allclose(result[key].cpu()[0], value, atol=1.0e-7)
    np.testing.assert_allclose(result["actual_pitch_deg"].cpu()[0], np.rad2deg(angle), atol=2e-6)


def test_release_bypasses_collision_gates_before_and_after_ik():
    planner=Planner('cpu')
    fsm,state=make_fsm('cpu')
    def forbidden(*args,**kwargs):
        pytest.fail('release must not query collision or contact-departure gates')
    planner._release_path_clear=forbidden
    planner._retract_route_clear=forbidden
    planner._retract_route=forbidden
    rows=torch.tensor([2,0])
    planner.plan_release_open(fsm,state,rows)
    assert all(not rejected.numel() for rejected,_ in fsm.failed)
    assert fsm.release_open_path.length.tolist()==[36,0,36]
    assert fsm.stage.tolist()==[1,0,1]


def test_diagnostic_export_accepts_shared_scalars_and_preserves_selected_row_ownership():
    import json
    from gr00t.rl.auto_open.tensor_planning import TensorPlanningCoordinator
    planner=TensorPlanningCoordinator.__new__(TensorPlanningCoordinator)
    planner.finalize_gpu_stage_diagnostics=lambda:None
    planner.controllers=[SimpleNamespace(last_acceptance_diagnostics={}) for _ in range(3)]
    planner.path_diagnostics=[('route',torch.tensor([2,0]),dict(
        capacity=512,shared_zero_dim=torch.tensor(.02),lengths=torch.tensor([36,42])))]
    planner.stats={'errors':torch.tensor(0)}
    planner.finalize_diagnostics()
    assert planner.controllers[2].last_acceptance_diagnostics['route_inverse']['lengths']==36
    assert planner.controllers[0].last_acceptance_diagnostics['route_inverse']['lengths']==42
    assert planner.controllers[2].last_acceptance_diagnostics['route_inverse']['capacity']==512
    assert not planner.controllers[1].last_acceptance_diagnostics
    json.dumps([c.last_acceptance_diagnostics for c in planner.controllers])


def test_release_stage_diagnostics_export_after_planning_without_losing_records():
    from gr00t.rl.auto_open.tensor_planning import TensorPlanningCoordinator
    planner=Planner('cpu');fsm,state=make_fsm('cpu')
    planner.plan_release_open(fsm,state,torch.tensor([2,0]))
    planner.finalize_gpu_stage_diagnostics=lambda:None
    planner.controllers=[SimpleNamespace(last_acceptance_diagnostics={}) for _ in range(3)]
    planner.stats={'errors':torch.tensor(0)}
    TensorPlanningCoordinator.finalize_diagnostics(planner)
    for row in [2,0]:
        data=planner.controllers[row].last_acceptance_diagnostics['release_open_path_route_admission_inverse']
        assert data['admitted'] and data['capacity']==fsm.release_open_path.capacity
