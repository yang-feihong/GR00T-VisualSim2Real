from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
import torch

from gr00t.rl.robot_control.geometry import _quat_axis_angle_np, _quat_mul_np
from gr00t.rl.auto_open.pregrasp_reachability import (
    PREGRASP_SAMPLE_POSITION_STEP_M,
    PREGRASP_SAMPLE_ROTATION_STEP_RAD,
)
from gr00t.rl.tests.auto_open_pregrasp_reference import (
    grasp_followup_samples, select_pregrasp_candidate_from_errors,
)


@pytest.fixture(autouse=True)
def lowlevel_import_path(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "third_party/visual_wholebody_lowlevel")
    )


def _family(hinge_angle=0.17):
    return grasp_followup_samples(
        [0.65, 0.3, 0.9],
        [1.0, 0, 0, 0],
        handle_axle_world=[0.6, 0.3, 1.0],
        handle_axis_world=[1.0, 0, 0],
        hinge_world=[0.0, 0, 0],
        hinge_rotation_rad=hinge_angle,
        handle_start_angle_rad=0.0,
        handle_target_angle_rad=0.74,
    )


@pytest.mark.parametrize("hinge_angle", [-0.17, 0.17])
def test_pose_family_covers_three_rigid_rotations_with_bounded_spacing(hinge_angle):
    family = _family(hinge_angle)
    positions = family["reachability_positions"]
    quats = family["reachability_orientations"]
    labels = family["reachability_samples"]
    np.testing.assert_allclose(positions[0], [0.65, 0.3, 0.9])
    assert {s["stage"] for s in labels} == {
        "press_handle",
        "push_pull_door",
        "return_handle",
    }
    groups = {}
    for index, sample in enumerate(labels):
        groups.setdefault((sample["stage"], sample["press_branch_rad"]), []).append(index)
    assert len([key for key in groups if key[0] == "push_pull_door"]) == 3
    for (stage, branch), indices in groups.items():
        p, q = positions[indices], quats[indices]
        assert (
            np.linalg.norm(np.diff(p, axis=0), axis=1).max()
            <= PREGRASP_SAMPLE_POSITION_STEP_M + 1e-6
        )
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        steps = 2 * np.arccos(np.clip(abs((q[1:] * q[:-1]).sum(axis=1)), 0, 1))
        assert steps.max() <= PREGRASP_SAMPLE_ROTATION_STEP_RAD + 1e-6
        if stage == "push_pull_door":
            np.testing.assert_allclose(p[:, 2], p[0, 2], atol=1e-6)
            np.testing.assert_allclose(
                np.linalg.norm(p[:, :2], axis=1), np.linalg.norm(p[0, :2]), atol=1e-6
            )
            rotation = _quat_axis_angle_np([0, 0, 1], hinge_angle)
            np.testing.assert_allclose(q[-1], _quat_mul_np(rotation, q[0]), atol=1e-6)
        if stage == "return_handle":
            np.testing.assert_allclose(
                q[-1], _quat_axis_angle_np([0, 0, 1], hinge_angle), atol=1e-6
            )
    np.testing.assert_allclose(
        sorted({s["press_branch_rad"] for s in labels if s["stage"] == "push_pull_door"}),
        [np.deg2rad(31.5), (np.deg2rad(31.5) + 0.74) / 2, 0.74],
    )


def _candidate(pitch, count):
    return {
        "pitch_deg": pitch,
        "end_position": [0.03, 0, 0],
        "orientation": [1.0, 0, 0, 0],
        "reachability_positions": np.c_[np.arange(count), np.zeros((count, 2))],
        "reachability_orientations": np.array(
            [_quat_axis_angle_np([0, 0, 1], index * 0.01) for index in range(count)]
        ),
        "reachability_samples": [
            {"stage": "push_pull_door", "angle_rad": index * 0.01, "press_branch_rad": 0.74}
            for index in range(count)
        ],
    }


def test_ragged_selection_rejects_rotation_failure_and_preserves_pregrasp_target():
    candidates = [_candidate(0, 3), _candidate(5, 5)]
    selected, exact, diagnostics = select_pregrasp_candidate_from_errors(
        candidates, [[0, 0.005, 0], np.zeros(5)], [np.zeros(3), np.zeros(5)]
    )
    assert exact and selected["pitch_deg"] == 5
    assert selected["end_position"] == [0.03, 0, 0]
    assert diagnostics[0]["first_failure"]["stage"] == "push_pull_door"
    assert diagnostics[0]["first_failure"]["sample_index"] == 1
    assert [row["sample_count"] for row in diagnostics] == [3, 5]


def test_nonfinite_inverse_result_cannot_qualify_pitch():
    _, exact, diagnostics = select_pregrasp_candidate_from_errors(
        [_candidate(0, 2)], [[0, np.nan]], [[0, 0]]
    )
    assert not exact
    assert diagnostics[0]["first_failure"]["sample_index"] == 1


def _gpu_pregrasp_case(fail_all=False,monkeypatch=None):
    from gr00t.rl.auto_open.tensor_stage_planning import GPUStagePlanningMixin
    from gr00t.rl.robot_control.motion_targets import PaddedPathBank
    from gr00t.rl.auto_open.pull_entry_gpu import PullEntryGPU

    coordinator = GPUStagePlanningMixin()
    coordinator.path_diagnostics = []
    coordinator.gpu_stage_metadata = []
    coordinator._record_stats = lambda *args, **kwargs: None
    position = torch.tensor(
        [[[0.8, 0.3, 0.9], [0.8, 0.3, 0.91]], [[0.7, 0.3, 0.9], [0.7, 0.3, 0.91]]]
    )
    quat = torch.tensor([1.0, 0, 0, 0]).expand(2, 2, -1).clone()
    coordinator.gpu_stage_constants = {
        "position": position,
        "quat": quat,
        "selected_pitch": torch.zeros(2, dtype=torch.int64),
        "pitch_deg": torch.tensor([0.0, 5.0]),
        "actual_pitch_deg": torch.tensor([[0.0, 5.0], [0.0, 5.0]]),
        "pregrasp_pitch_increment_rad": torch.zeros(2),
        "nominal_q": quat,
        "nominal": position,
    }
    coordinator.arm_joint_ids=torch.arange(6)
    coordinator.joint_limits=torch.tensor([[-3.,3.]]*6)
    coordinator.joint_grasp_model=None
    coordinator.joint_grasp_scene=SimpleNamespace(update=lambda state:None)
    coordinator.joint_grasp_lever=SimpleNamespace(update=lambda state:None)
    waves=[]
    def joint(state,rows,*args,**kwargs):
        pitch=len(waves);waves.append(rows.clone())
        p=position[rows,pitch].clone();p[:,0]-=.15
        q=state['ee_orn'][rows]
        mask=kwargs['endpoint_filter'](p[:,None],q[:,None],
            torch.ones(len(rows),1,dtype=torch.bool),state['dof_pos'][rows,None,:6])[:,0]
        points=p[:,None].expand(-1,512,-1).clone();points[:,0]=state['ee_pos'][rows]
        blocked=getattr(coordinator,'test_blocked_rows',torch.empty(0,dtype=torch.long))
        mask &= ~torch.isin(rows,blocked)
        return SimpleNamespace(valid=mask,positions=points,
            orientations=q[:,None].expand(-1,512,-1),apertures=torch.zeros(len(rows),512),
            lengths=torch.full((len(rows),),2,dtype=torch.long),diagnostics={})
    assert monkeypatch is not None
    monkeypatch.setattr('gr00t.rl.auto_open.joint_grasp_precheck.plan_joint_grasp',joint)
    failures, calls = [], []
    fsm = SimpleNamespace(
        device="cpu",
        env=SimpleNamespace(dt=.02),
        q_open=torch.full((2,),-1.04719755),q_closed=torch.zeros(2),
        grasp_path=PaddedPathBank(2,512,"cpu"),
        grasp_feedback=SimpleNamespace(begin=lambda rows:None),grasp_closure_start=torch.zeros(2,dtype=torch.long),grasp_capture_seen=torch.zeros(2,dtype=torch.bool),grasp_aperture_path=torch.zeros(2,512),
grasp_settle_steps=torch.zeros(2,dtype=torch.long),
        Stage=SimpleNamespace(GRASP_HANDLE=5),
        panel_body_idx=0,
        handle_body_idx=1,
        handle_joint_idx=0,
        handle_joint_axis_panel_local=torch.tensor([[1.0, 0, 0]]).expand(2, -1),
        hinge_axis_sign=torch.tensor([-1.0, 1.0]),
        turn_gap_angle=torch.tensor([0.1, 0.2]),
        turn_gap_margin=torch.zeros(2),
        hinge_world=torch.zeros((2, 3)),
        arm_align_path=PaddedPathBank(2, 512, "cpu"),
        arm_align_desired_target_world=torch.zeros((2, 3)),
        stage_steps=torch.zeros(2, dtype=torch.int64),
        arm_stability=SimpleNamespace(clear=lambda rows: None),
        transition=lambda *args: None,
        fail=lambda rows, code: failures.extend((int(row), code) for row in rows),
    )
    bodies = torch.zeros((2, 2, 13))
    bodies[..., 3] = 1
    bodies[:, 1, :3] = torch.tensor([0.6, 0.3, 1.0])
    state = {
        "door_body_state_w": bodies,
        "door_joint_position": torch.zeros((2, 1)),
        "ee_pos": torch.tensor([[0.8, 0.3, 0.9], [0.7, 0.3, 0.9]]),
        "ee_orn": quat[:, 0],
        "root_states": torch.tensor([[0.,0.,.5,1.,0.,0.,0.,0.,0.,0.,0.,0.,0.]]*2),
        "dof_pos": torch.zeros(2,8),
    }
    state["robot_body_state_w"] = torch.zeros(2, 2, 13)
    state["robot_body_state_w"][..., :3] = state["ee_pos"][:, None]
    state["robot_body_state_w"][..., 3] = 1.0
    coordinator.gpu_stage_constants["geometry"] = {
        "fixed_body_idx": 0,
        "moving_body_idx": 1,
        "handle_body_idx": 1,
        "fixed_points": torch.zeros(1, 3),
        "moving_points": torch.zeros(1, 3),
        "handle_center_local": torch.zeros(2, 3),
        "handle_axis_local": torch.tensor([[0.0, 1.0, 0.0]]).repeat(2, 1),
        "handle_free_axis_local": torch.tensor([[0.0, 1.0, 0.0]]).repeat(2, 1),
        "handle_half_length": torch.full((2,), 0.05),
        "handle_radius": torch.full((2,), 0.01),
        "door_normal": torch.tensor([[1.0, 0.0, 0.0]]).repeat(2, 1),
    }
    coordinator.pull_geometry = SimpleNamespace(
        _sample=lambda p, q, n: PullEntryGPU._sample(SimpleNamespace(max_samples=512), p, q, n)
    )

    def inverse(fsm, state, rows, positions, orientations, lengths):
        owner, sample = torch.where(torch.arange(positions.shape[1])[None] < lengths[:, None])
        calls.append((rows.clone(), positions.clone(), orientations.clone(), lengths.clone()))
        error = torch.zeros((len(owner), 3))
        if fail_all:error[:,0]=.01
        elif len(calls)==1:error[0,0]=.01
        result = SimpleNamespace(
            arm_joint_positions=state["dof_pos"][rows[owner]][:,:6],
            position_error=error,
            orientation_error=torch.zeros_like(error),
            command_position_world=positions[owner, sample],
            command_orientation_world_wxyz=orientations[owner, sample],
        )
        return result, owner, sample

    coordinator._inverse_pose_bank = inverse
    def route(live, rows, end, end_q):
        return (torch.stack((live["ee_pos"][rows], end), 1),
                torch.stack((live["ee_orn"][rows], end_q), 1),
                torch.full_like(rows, 2), torch.ones_like(rows, dtype=torch.bool))
    coordinator._pregrasp_route = route
    coordinator._pregrasp_route_clear = lambda live, rows, *a: torch.ones_like(rows, dtype=torch.bool)
    return coordinator, fsm, state, calls, failures


def test_gpu_selection_submits_all_ragged_env_candidates_once(monkeypatch):
    coordinator, fsm, state, calls, failures = _gpu_pregrasp_case(monkeypatch=monkeypatch)
    coordinator.plan_pregrasp(fsm, state, torch.tensor([0, 1]))
    assert len(calls) == 2  # Two followup waves; no pregrasp FK or second plan.
    family_rows, family_positions, _, _ = calls[0]
    assert family_positions.shape[1:] == (1, 3)
    assert set(family_rows.tolist()) == {0, 1}
    assert coordinator.gpu_stage_constants["selected_pitch"].tolist() == [1, 0]
    torch.testing.assert_close(fsm.grasp_path.positions[:,0],state["ee_pos"])
    torch.testing.assert_close(fsm.grasp_path.positions[:,1],torch.tensor([[.65,.3,.91],[.55,.3,.9]]))
    assert fsm.arm_align_path.length.sum()==0
    assert not failures


def test_no_reachable_pitch_fails_without_installing_best_effort_path(monkeypatch):
    coordinator, fsm, state, calls, failures = _gpu_pregrasp_case(fail_all=True,monkeypatch=monkeypatch)
    coordinator.plan_pregrasp(fsm, state, torch.tensor([0, 1]))
    assert failures == [(0, 47), (1, 47)]
    assert len(calls) == 2
    assert fsm.grasp_path.length.sum() == 0


def test_pregrasp_controller_metadata_is_materialized_offline_only(monkeypatch):
    coordinator, fsm, state, _, _ = _gpu_pregrasp_case(monkeypatch=monkeypatch)
    controllers = []
    names = (
        "center_standoff_ee_world",
        "center_standoff_nominal_world",
    )
    for _ in range(2):
        controller = SimpleNamespace(
            pregrasp_pitch_deg=-1.0,
            target_noise=SimpleNamespace(config=SimpleNamespace(pregrasp_pitch_increment_rad=0.0)),
            open_template={"tip_capture_center": np.zeros(3, dtype=np.float32)},
        )
        for name in names:
            setattr(controller, name, np.zeros(3, dtype=np.float32))
        controllers.append(controller)
    coordinator.controllers = controllers
    coordinator.plan_pregrasp(fsm, state, torch.tensor([0, 1]))
    assert [c.pregrasp_pitch_deg for c in controllers] == [-1.0, -1.0]
    coordinator.finalize_gpu_stage_diagnostics()
    assert [c.pregrasp_pitch_deg for c in controllers] == [5.0, 0.0]
    assert controllers[0].pregrasp_pitch_diagnostics[0]["first_failure"]["sample_index"] == 0
    assert not controllers[0].pregrasp_pitch_diagnostics[0]["exact"]
    assert controllers[0].pregrasp_pitch_diagnostics[1]["exact"]
    for controller in controllers:
        for candidate in controller.pregrasp_pitch_diagnostics:
            assert len(candidate["position_errors_m"]) == candidate["sample_count"]
            assert len(candidate["orientation_errors"]) == candidate["sample_count"]
    assert not coordinator.gpu_stage_metadata


@pytest.mark.parametrize("residual,passes", [(0.0016, True), (0.0039, True), (0.0041, False)])
def test_door_pregrasp_candidate_and_selected_path_share_four_mm(residual, passes,monkeypatch):
    coordinator, fsm, state, _, failures = _gpu_pregrasp_case(monkeypatch=monkeypatch)
    original = coordinator._inverse_pose_bank

    def inverse(*args):
        result, owner, sample = original(*args)
        result.position_error.zero_()
        result.position_error[:, 0] = residual
        return result, owner, sample

    coordinator._inverse_pose_bank = inverse
    coordinator.plan_pregrasp(fsm, state, torch.tensor([0, 1]))
    assert (not failures) == passes
    assert bool((fsm.grasp_path.length > 0).all()) == passes
