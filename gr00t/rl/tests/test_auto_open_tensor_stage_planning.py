"""Shared planner math and FSM installation without a simulator."""

import ast
import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gr00t.rl.robot_control.motion_targets import PaddedPathBank
from gr00t.rl.tests.auto_open_pregrasp_reference import grasp_followup_samples, path_samples
from gr00t.rl.auto_open.joint_grasp_precheck import grasp_followup_pose_family
from gr00t.rl.auto_open.tensor_stage_planning import (
    GPUStagePlanningMixin,
    align_vectors,
    grasp_pitch_constants,
    retract_pose_samples,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_empty_pull_open_request_does_not_require_pull_configuration(device):
    from gr00t.rl.auto_open.tensor_planning import TensorPlanningCoordinator

    planner = TensorPlanningCoordinator.__new__(TensorPlanningCoordinator)
    planner.plan_pull_open(SimpleNamespace(), {}, torch.empty(0, dtype=torch.int64, device=device))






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
    pos, quat, lengths = path_samples(p, end, q, -q, 50, steps=torch.tensor([35, 49], device=device))
    assert lengths.tolist() == [36, 50]
    torch.testing.assert_close(pos[:, 0], p)
    torch.testing.assert_close(pos[torch.arange(2, device=device), lengths - 1], end)
    assert torch.isfinite(quat).all()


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
        self.planning_environment = SimpleNamespace(dt=.02)
        self.path_diagnostics = []
        self.calls = []
        from gr00t.rl.auto_open.pull_entry_gpu import PullEntryGPU
        self.pull_geometry = SimpleNamespace(max_samples=512)
        self.pull_geometry._sample = lambda *args: PullEntryGPU._sample(self.pull_geometry, *args)

        identity = torch.tensor([[1., 0., 0., 0.]], device=device, dtype=torch.float64)
        self.joint_grasp_model = SimpleNamespace(
            pivot=torch.zeros(3, device=device, dtype=torch.float64),
            moving_pose=lambda angles: identity.expand(len(angles), -1),
        )
        self.gpu_stage_constants = {
        }

    def _retract_route(self, state, rows, end, end_q, *, handle_cost=False):
        from gr00t.rl.robot_control.ee_commands import ee_command_start
        start,start_q=ee_command_start(state,rows)
        return (torch.stack((start, end), 1),
                torch.stack((start_q, end_q), 1),
                torch.full_like(rows, 2), torch.ones_like(rows, dtype=torch.bool))

    def _retract_route_clear(self, state, rows, positions, orientations, lengths, **kwargs):
        return torch.ones_like(rows, dtype=torch.bool)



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
        q_open=torch.full((3,), -torch.pi/3, device=device),
        hinge_world=torch.tensor([[0., -0.5, 0.], [0., 0.5, 0.], [0., -0.5, 0.]], device=device),
        initial_door_root=torch.zeros((3, 3), device=device),
        door_forward=torch.tensor([[-1., 0., 0.]], device=device).expand(3, -1),
        door_normal=torch.tensor([[1.0, 0, 0]], device=device).expand(3, -1),
    )
    fsm.failed = []
    fsm.fail = lambda rows, code: fsm.failed.append((rows.clone(), code))
    fsm.transition = lambda rows, stage: fsm.stage.index_fill_(0, rows, stage)
    for name in ("release_restore_path",):
        setattr(fsm, name, PaddedPathBank(3, 512, device))
    state = {
        "ee_pos": torch.tensor([[0.,0.,.8],[0.,0.,.9],[0.,0.,1.]],device=device),
        "ee_orn": torch.tensor([[1.0, 0, 0, 0]], device=device).expand(3, -1),
        "gripper_position": torch.zeros(3,1,device=device),
    }
    fsm.env=SimpleNamespace()
    fsm.release_restore_aperture_path=torch.zeros(3,512,device=device)
    fsm.release_handoff=torch.zeros(3,device=device,dtype=torch.long)
    fsm.release_restore_ready=torch.zeros(3,device=device,dtype=torch.bool)
    state['gripper_command']=state['gripper_position'].clone()
    state['ee_goal_cart_world']=state['ee_pos'].clone()
    state['ee_goal_orn_quat_world']=state['ee_orn'].clone()
    return fsm, state


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pull_door", [False, True])
def test_pull_push_retraction_reuses_entry_inverse_restore(device, pull_door):
    planner = Planner(device)
    fsm, state = make_fsm(device)
    fsm.pull_door = pull_door
    fsm.push_arm_detached = torch.zeros(3, device=device, dtype=torch.bool)
    fsm.push_recovery_settle_steps = torch.zeros(3, device=device, dtype=torch.long)
    rows = torch.tensor([2, 0], device=device)
    calls = []

    def restore(selected_fsm, selected_state, selected_rows):
        assert selected_fsm is fsm and selected_state is state
        assert (fsm.stage[selected_rows] == (fsm.Stage.STOW_ARM_AFTER_PULL if pull_door else fsm.Stage.STOW_ARM_AFTER_PUSH)).all()
        calls.append(selected_rows.clone())

    planner.plan_restore = restore
    planner._sample_gpu_retract = lambda *args: pytest.fail("double retract sampling")
    planner.plan_push_retract(fsm, state, rows)
    assert len(calls) == 1
    torch.testing.assert_close(calls[0], rows)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("release", [False, True])
@pytest.mark.parametrize("reject", [False, True])
@pytest.mark.parametrize("path_width", [272, 512, 768])
def test_joint_restore_installs_all_channels_and_preserves_unselected_rows(device, release, reject, path_width, monkeypatch):
    from gr00t.rl.auto_open import ee_release
    planner=Planner(device);fsm,state=make_fsm(device)
    rows=torch.tensor([2,0],device=device)
    planner._sample_gpu_retract=lambda *args:rows
    identity=state['ee_orn'].clone();zeros=state['ee_pos']*0
    fsm.env=SimpleNamespace(get_goal_reference_quat=lambda:identity,
        get_goal_reference_origin=lambda:zeros,get_goal_center_offset_local=lambda:zeros)
    fsm.active_arm_retract_pose_local=torch.zeros(3,6,device=device)
    fsm.release_endpoint_world=zeros.clone();fsm.release_endpoint_quat=identity.clone()
    fsm.arm_stability=SimpleNamespace(clear=lambda rows:None)
    fsm.release_restore_aperture_path[1]=.25
    untouched_aperture=fsm.release_restore_aperture_path[1].clone()
    state['ee_goal_cart_world']=state['ee_pos']+.1
    previous=state['ee_goal_cart_world'].clone();state['ee_pos']+=.5
    def plan(planner,fsm,state,rr,end,end_q):
        width=path_width
        p=previous[rr,None].expand(-1,width,-1).clone()
        q=identity[rr,None].expand(-1,width,-1).clone()
        a=torch.zeros(len(rr),width,device=device);a[:,1:10]=-.7
        return p,q,a,torch.full_like(rr,20),torch.full_like(rr,not reject,dtype=torch.bool),torch.full_like(rr,9)
    monkeypatch.setattr(ee_release,'plan_release_route',plan)
    if release:planner.plan_release_open(fsm,state,rows)
    else:planner.plan_restore(fsm,state,rows)
    assert fsm.release_restore_path.length[1]==0
    torch.testing.assert_close(fsm.release_restore_aperture_path[1,:512],untouched_aperture)
    assert fsm.release_restore_path.length[rows].tolist()==([0,0] if reject else [20,20])
    if reject:
        assert any(code==44 and torch.equal(rr,rows) for rr,code in fsm.failed)
        return
    torch.testing.assert_close(fsm.release_restore_path.positions[rows,0],previous[rows])
    assert fsm.release_restore_path.capacity>=path_width
    assert fsm.release_restore_aperture_path.shape[1]==fsm.release_restore_path.capacity
    assert fsm.release_restore_aperture_path[rows,9].tolist()==pytest.approx([-.7,-.7])
    if release:
        fsm.release_restore_path.index[rows]=9
        planner._plan_joint_restore=lambda *args,**kw:None
        planner.plan_restore(fsm,state,rows)
        assert fsm.release_restore_path.index[rows].tolist()==[9,9]
        assert not fsm.release_restore_ready.any()
    assert fsm.stage[rows].tolist()==[3,3]
    torch.testing.assert_close(state['ee_goal_cart_world'],previous)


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
    result = grasp_pitch_constants(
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
