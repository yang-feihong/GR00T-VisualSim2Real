import math
from types import SimpleNamespace

import torch
import pytest

from gr00t.rl.auto_open.panel_push_forecast import select_panel_arc


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('side', [-1., 1.])
def test_panel_surface_uses_local_cad_not_remote_trim_and_rejects_holes(device, side):
    from gr00t.rl.auto_open.panel_push_forecast import fit_panel_surface
    from gr00t.rl.robot_control.triangle_collision import TriangleCollision
    from gr00t.rl.robot_control.scene_collision import MeshSceneCollision
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    tensor = lambda v: torch.tensor(v, device=device, dtype=torch.float64)
    # Flat recessed panel at x=0, with raised trim at a different lateral point.
    triangles = tensor([[[0., -1., 0.], [0., 1., 0.], [0., 1., 2.]],
                        [[0., -1., 0.], [0., 1., 2.], [0., -1., 2.]],
                        [[.05, 2., 0.], [.05, 2.5, 0.], [.05, 2.5, 2.]]])
    triangles[..., 0] *= side
    mesh = TriangleCollision(triangles, device)
    pose = tensor([[0., 0., 0., 1., 0., 0., 0.],
                   [1200., -800., 0., 2**-.5, 0., 0., 2**-.5]])
    normal = _quat_rotate(pose[:, 3:7], tensor([[side, 0., 0.]]).expand(2, -1))
    local = tensor([[[.05, 0., 1.], [.05, 2.25, .5], [.05, 4., 1.]]]).expand(2, -1, -1)
    local = local.clone()
    local[..., 0] *= side
    surface = pose[:, None, :3] + _quat_rotate(pose[:, None, 3:7], local)
    bank = dict(tip_surface=surface.clone(), targets=surface + .03*normal[:, None],
                geometry_valid=torch.ones(2, 3, device=device, dtype=torch.bool))
    group = MeshSceneCollision([mesh], torch.zeros(2, device=device, dtype=torch.long), pose[:, :3])
    scene = SimpleNamespace(body=pose[:, None], mesh_groups=[(0, group)], box_groups=[])
    fit_panel_surface(bank, scene, torch.arange(2, device=device), normal, 0)
    assert bank['geometry_valid'].tolist() == [[True, True, False], [True, True, False]]
    shift = ((bank['tip_surface']-surface)*normal[:, None]).sum(-1)
    torch.testing.assert_close(shift[:, :2], tensor([[-.05, 0.], [-.05, 0.]]), atol=1e-7, rtol=0)
    torch.testing.assert_close(bank['targets']-bank['tip_surface'], .03*normal[:, None].expand(-1, 3, -1))


def test_panel_surface_analytic_box_hit_preserves_standoff():
    from gr00t.rl.auto_open.panel_push_forecast import fit_panel_surface
    bank = dict(tip_surface=torch.tensor([[[.1, 0., 1.]]], dtype=torch.float64),
                targets=torch.tensor([[[.13, 0., 1.]]], dtype=torch.float64),
                geometry_valid=torch.ones(1, 1, dtype=torch.bool))
    scene = SimpleNamespace(body=torch.tensor([[[0., 0., 0., 1., 0., 0., 0.]]], dtype=torch.float64),
        mesh_groups=[], box_groups=[(0, torch.tensor([[[0., 0., 1.]]], dtype=torch.float64),
        torch.eye(3, dtype=torch.float64)[None, None], torch.tensor([[[.02, 1., 1.]]], dtype=torch.float64))])
    fit_panel_surface(bank, scene, torch.tensor([0]), torch.tensor([[1., 0., 0.]], dtype=torch.float64), 0)
    torch.testing.assert_close(bank['tip_surface'], torch.tensor([[[.02, 0., 1.]]], dtype=torch.float64))
    torch.testing.assert_close(bank['targets'], torch.tensor([[[.05, 0., 1.]]], dtype=torch.float64))


def _pull_bank(batch=1, translate=0.0, far=False, mixed=False, horizontal_shift=0.0, **options):
    from gr00t.rl.auto_open.panel_push_forecast import panel_candidate_bank

    def tensor(value):
        return torch.tensor(value, dtype=torch.float64).expand(batch, -1).clone()

    root = tensor([[0.8, 0.4, 0.5, 1.0, 0.0, 0.0, 0.0]])
    if far:
        root[:, 0] += 3.0
    if mixed:
        root[1:, 0] += 1.5
    root[:, :2] += translate
    desired = tensor([[0.4, 0.45, 1.0]])
    desired[:, :2] += translate
    desired[:, 1] += horizontal_shift
    hinge = tensor([[0.0, 0.0, 0.0]])
    hinge[:, :2] += translate
    scalar = lambda x: torch.full((batch,), x, dtype=torch.float64)
    return panel_candidate_bank(
        desired,
        tensor([[0.0, 0.0, 0.0, 1.0]]),
        tensor([[1.0, 0.0, 0.0]]),
        tensor([[0.0, 1.0, 0.0]]),
        torch.tensor([[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]], dtype=torch.float64).expand(
            batch, -1, -1
        ),
        tensor([[1.0, 0.0, 0.0]]),
        hinge,
        root,
        tensor([[0.22, 0.0, 0.7]]),
        scalar(0.03),
        scalar(1.0),
        scalar(0.0),
        scalar(2.0),
        scalar(0.05),
        scalar(0.7),
        tensor([[1.3, 1.4]]),
        scalar(1.0),
        second_tip_local=torch.zeros(batch, 3, dtype=torch.float64),
        **options,
    )


def test_push_height_extension_preserves_original_uniform_layers():
    old = _pull_bank()
    extended = _pull_bank(height_upper_offset_m=0.30)
    assert extended["targets"].shape == (1, 693, 3)
    levels = torch.unique(extended["parameters"][..., 1])
    torch.testing.assert_close(levels, torch.linspace(-0.2, 0.3, 11, dtype=torch.float64))
    old_parameters = torch.round(old["parameters"][0] * 1.0e6).long()
    new_parameters = torch.round(extended["parameters"][0] * 1.0e6).long()
    matches = (old_parameters[:, None] == new_parameters[None]).all(-1)
    assert matches.any(-1).all()
    for name in ("targets", "quats", "geometry_valid"):
        torch.testing.assert_close(old[name][0], extended[name][0, matches.long().argmax(-1)])


def test_pull_bank_is_a_bounded_region_grid():
    bank = _pull_bank()
    assert bank["targets"].shape == (1, 567, 3)
    assert bank["geometry_valid"].any()
    assert bank["parameters"][..., 2].unique().tolist() == [
        -30.0,
        -20.0,
        -10.0,
        0.0,
        10.0,
        20.0,
        30.0,
    ]
    selected = bank["geometry_valid"][0]
    point = bank["targets"][0, selected]
    assert (
        torch.linalg.vector_norm(point[:, :2] - torch.tensor([1.0, 0.4]), dim=-1) <= 0.7 + 1.0e-10
    ).all()
    radius = bank["tip_surface"][0, selected, 1]
    assert (radius >= 0.20 - 1.0e-10).all() and (radius <= 0.95 + 1.0e-10).all()


def test_pull_region_grid_is_batch_and_origin_independent():
    single, batch, shifted = _pull_bank(), _pull_bank(3, mixed=True), _pull_bank(translate=128.0)
    for key in ("targets", "quats", "tip_offset", "tip_surface", "geometry_valid", "parameters"):
        torch.testing.assert_close(single[key][0], batch[key][0])
    for key in ("targets", "tip_surface"):
        expected = single[key].clone()
        expected[..., :2] += 128.0
        torch.testing.assert_close(expected, shifted[key])
    torch.testing.assert_close(single["geometry_valid"], shifted["geometry_valid"])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_horizontal_reference_does_not_change_candidates_or_order(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    with torch.device(device):
        original = _pull_bank()
        shifted = _pull_bank(horizontal_shift=.23)
    for key in ("targets", "quats", "tip_surface", "geometry_valid", "parameters", "radial_bounds"):
        torch.testing.assert_close(original[key], shifted[key], atol=1e-10, rtol=1e-10)


def test_horizontal_candidates_are_exactly_nine_uniform_stratum_midpoints():
    bank = _pull_bank()
    mask = (bank["parameters"][0, :, 1].abs() < 1e-12) & (bank["parameters"][0, :, 2] == 0.)
    radius = bank["targets"][0, mask, 1]
    assert len(radius) == 9
    lower, upper = bank["radial_bounds"][0, 3]
    expected = lower + (torch.arange(9, dtype=torch.float64) + .5) / 9 * (upper - lower)
    torch.testing.assert_close(radius, expected)


def test_pull_region_reports_empty_workspace_intersection():
    bank = _pull_bank(far=True)
    assert not bank["geometry_valid"].any()
    assert torch.isfinite(bank["targets"]).all()


def test_panel_search_is_small_and_yaw_bounded():
    bank = _pull_bank()
    assert bank["targets"].shape[1] == 567
    assert bank["parameters"][..., 2].abs().max() <= 30.0


def test_push_prefers_longest_arc_and_allows_existing_reposition_cycle():
    valid = torch.ones(2, 3, 12, dtype=torch.bool)
    lengths = torch.tensor([[2, 5, 7], [2, 2, 2]])
    angles = torch.deg2rad(torch.arange(11.0) + 8.0)[None, None].expand(2, 3, -1)
    selected, accepted, _, _ = select_panel_arc(
        valid,
        lengths,
        angles,
        torch.ones(2, 3, dtype=torch.bool),
        minimum_progress_rad=0.0,
        prefer_longest=True,
    )
    assert selected.tolist() == [2, 0]
    assert accepted.tolist() == [True, True]
    _, pull_accepted, _, _ = select_panel_arc(
        valid[1:], lengths[1:], angles[1:], torch.ones(1, 3, dtype=torch.bool)
    )
    assert not pull_accepted.any()


def test_push_does_not_waive_geometry_or_inverse_failure():
    angles = torch.deg2rad(torch.arange(4.0) + 8.0)[None, None]
    for geometry, valid in ((False, True), (True, False)):
        _, accepted, _, _ = select_panel_arc(
            torch.full((1, 1, 5), valid),
            torch.tensor([[2]]),
            angles,
            torch.tensor([[geometry]]),
            minimum_progress_rad=0.0,
            prefer_longest=True,
        )
        assert not accepted.any()


def test_future_joint_limit_rejects_point_only_candidate():
    valid = torch.ones(1, 2, 32, dtype=torch.bool)
    valid[0, 0, 8:] = False
    lengths = torch.full((1, 2), 32)
    angles = torch.deg2rad(torch.arange(31.0) + 40)[None, None].expand(1, 2, -1)
    selected, accepted, stop, complete = select_panel_arc(
        valid, lengths, angles, torch.ones(1, 2, dtype=torch.bool)
    )
    assert selected.item() == 1
    assert accepted.item() and complete.item()
    assert math.isclose(stop.item(), angles[0, 1, -1].item(), abs_tol=1.0e-6)


def test_joint_safe_prefix_retains_lead_margin_and_requires_progress():
    valid = torch.ones(2, 1, 32, dtype=torch.bool)
    valid[0, 0, 20:] = False
    valid[1, 0, 4:] = False
    angles = torch.deg2rad(torch.arange(31.0) + 40)[None, None].expand(2, 1, -1)
    _, accepted, stop, complete = select_panel_arc(
        valid, torch.full((2, 1), 32), angles, torch.ones(2, 1, dtype=torch.bool)
    )
    assert accepted.tolist() == [True, False]
    assert not complete.any()
    assert math.isclose(stop[0].item(), math.radians(54.0), abs_tol=1.0e-6)


def test_padding_does_not_reject_valid_workspace_exit_or_claim_full_goal():
    valid = torch.ones(1, 1, 32, dtype=torch.bool)
    valid[..., 15:] = False
    angles = torch.deg2rad(torch.arange(31.0) + 40)[None, None]
    _, accepted, _, complete = select_panel_arc(
        valid, torch.tensor([[15]]), angles, torch.ones(1, 1, dtype=torch.bool)
    )
    assert accepted.item() and not complete.item()


@pytest.mark.parametrize("radius", [0.36, 0.5])
@pytest.mark.parametrize("expanded", [False, True])
@pytest.mark.parametrize("recover_branch", [False, True])
def test_forecast_batches_uniform_candidates_when_full_arc_is_safe(radius,expanded,recover_branch,monkeypatch):
    from gr00t.rl.auto_open.tensor_stage_planning import GPUStagePlanningMixin
    from gr00t.rl.auto_open import panel_push_forecast as module
    original_bank=module.panel_candidate_bank
    observed_radii=[]
    def sampled_bank(*args,**kwargs):
        bank=original_bank(*args,**kwargs)
        observed_radii.append(float(args[14][0]))
        if expanded and observed_radii[-1]<=.5+1e-6:
            bank['geometry_valid'].zero_()
        return bank
    monkeypatch.setattr(module,'panel_candidate_bank',sampled_bank)
    force_calls=[]
    def recover(planner,fsm,state,rows,bank,original,*,force=False):
        force_calls.append(force)
        return original
    monkeypatch.setattr('gr00t.rl.auto_open.panel_joint_arrival.recover_joint_goals',recover)

    class Coordinator(GPUStagePlanningMixin):
        def _stage_candidate_ik(self, fsm, state, rows, positions, orientations):
            count = len(rows)
            return (
                torch.ones(count, dtype=torch.bool),
                torch.zeros(count),
                torch.zeros(count),
                torch.ones(count),
            )

        def _inverse_pose_bank(self, fsm, state, rows, positions, orientations, lengths):
            assert len(rows) == 693
            owner, sample = torch.where(torch.arange(positions.shape[1])[None] < lengths[:, None])
            count = len(owner)
            return (
                SimpleNamespace(
                    position_error=(torch.ones(count, 3) if recover_branch and not any(force_calls) else torch.zeros(count,3)),
                    orientation_error=torch.zeros(count, 3),
                    arm_joint_positions=torch.zeros(count, 6),
                ),
                owner,
                sample,
            )

    coordinator = Coordinator()
    coordinator.joint_limits = torch.tensor([[-3.0, 3.0]] * 6)
    coordinator.path_diagnostics = []
    coordinator.gpu_stage_constants = {
        "panel_push_preload": torch.tensor([0.004]),
        "panel_standoff_target_clearance": torch.tensor([0.03]),
        "panel_contact_edge_margin": torch.tensor([0.05]),
        "panel_hinge_to_free_edge": torch.tensor([1.0]),
        "panel_bottom_z": torch.tensor([0.0]),
        "panel_top_z": torch.tensor([2.0]),
    }
    failed = []
    fsm = SimpleNamespace(
        device=torch.device("cpu"),
        pull_door=False,
        hinge_axis_sign=torch.tensor([1.0]),
        depth_axis_local=torch.tensor([[1.0, 0.0, 0.0]]),
        hinge_world=torch.zeros(1, 3),
        hinge_idx=0,
        panel_body_idx=0,
        panel_station_moving_body=0,
        push_comfort_reach_radius=torch.tensor([0.7]),
        push_planned_stop_hinge=torch.zeros(1),
        panel_push_tip_offset_local=torch.zeros(1, 3),
        panel_push_tip_surface_world=torch.zeros(1, 3),
        panel_push_tip_hinge_angle=torch.zeros(1),
        env=SimpleNamespace(get_goal_center_offset_local=lambda: torch.zeros(1, 3)),
        fail=lambda rows, code: failed.extend(rows.tolist()),
    )
    from gr00t.rl.tests.test_auto_open_doorway_clearance import install_doorway
    install_doorway(fsm, 1)
    theta = math.radians(40.0)
    normal = torch.tensor([[math.cos(theta), math.sin(theta), 0.0]])
    tangent = torch.tensor([[-math.sin(theta), math.cos(theta), 0.0]])
    coordinator.joint_grasp_scene = SimpleNamespace(
        update=lambda state: None,
        body=torch.tensor([[[0., 0., 0., 1., 0., 0., 0.]]], dtype=torch.float64),
        mesh_groups=[],
        box_groups=[(0, (-.016*normal+.5*tangent+torch.tensor([[0., 0., 1.]]))[:, None].double(),
                     torch.stack((normal, tangent, torch.tensor([[0., 0., 1.]])), -1)[:, None].double(),
                     torch.tensor([[[.02, 1., 1.]]], dtype=torch.float64))],
    )
    desired = radius * tangent + 0.034 * normal
    desired[:, 2] = 1.0
    orientation = torch.tensor(
        [[math.cos((theta + math.pi) / 2), 0.0, 0.0, math.sin((theta + math.pi) / 2)]]
    )
    root = torch.tensor([[0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    rows, actual, _, _ = coordinator._forecast_panel_push(
        fsm,
        {"root_states": root, "door_joint_position": torch.tensor([[theta]]),
         "arm_joint_control_mask":torch.tensor([True]),
         "ee_pos": torch.zeros(1, 3),
         "ee_orn": torch.tensor([[1., 0., 0., 0.]]),
         "robot_body_state_w": torch.tensor([[[-.09796878695487976, -.025959869846701622,
               -.00816120021045208, 1., 0., 0., 0.]]])},
        torch.tensor([0]),
        desired,
        orientation,
        normal,
        tangent,
        torch.zeros(1, 1, 3),
        torch.tensor([[1.4, 1.6]]),
    )
    assert rows.tolist() == [0]
    assert not failed
    torch.testing.assert_close(actual[:, 2], desired[:, 2])
    distance_from_hinge = (actual * tangent).sum(-1)
    assert (distance_from_hinge >= .20).all() and (distance_from_hinge <= .70).all()
    assert (actual[:, :2].norm(dim=-1) <= (.7 if expanded or recover_branch else .5) + 1.0e-6).all()
    assert len(observed_radii)==(3 if recover_branch else 2 if expanded else 1)
    assert sum(force_calls)==int(recover_branch)
    assert abs(observed_radii[0]-.5)<1e-6
    if expanded or recover_branch:assert abs(observed_radii[1]-.7)<1e-6
    assert torch.allclose(fsm.push_planned_stop_hinge, fsm.through_goal_hinge, atol=1.0e-6)
    assert coordinator.path_diagnostics[-1][2]["candidate_geometry_valid"].any()


def test_workspace_truncated_arc_cannot_claim_goal_or_beat_a_complete_candidate():
    # Only the first candidate's prefix was evaluated before it left workspace.
    # All checked IK samples pass; that does not certify the final door angle.
    angles=torch.linspace(.8,1.5,8,dtype=torch.float64)[None,None].expand(1,2,-1)
    valid=torch.ones(1,2,9,dtype=torch.bool)
    lengths=torch.tensor([[6,9]])
    selected,accepted,stop,complete=select_panel_arc(valid,lengths,angles,torch.ones(1,2,dtype=torch.bool))
    assert accepted.item() and complete.item() and selected.item()==1
    assert stop.item()==1.5
    _,accepted,stop,complete=select_panel_arc(valid[:,:1],lengths[:,:1],angles[:,:1],torch.ones(1,1,dtype=torch.bool))
    assert accepted.item() and not complete.item()
    assert abs(stop.item()-(1.2-math.radians(4)))<1e-10
