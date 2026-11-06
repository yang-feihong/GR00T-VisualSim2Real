"""Static depth support, lateral relief and physical-height feedback contracts."""

from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.pick import insertion
from gr00t.rl.pick.closing import BilateralClosingFeedback
from gr00t.rl.pick.command_compensation import LowTargetCommandCompensation
from gr00t.rl.pick.pocket import ContactProfiles
from gr00t.rl.tests.test_pick_grasp_rules import boxes


def planar_profiles(monkeypatch, device="cpu"):
    profiles = ContactProfiles.__new__(ContactProfiles)
    profiles.maps = {}
    x = torch.linspace(-0.1, 0.12, 441, device=device)
    y = torch.linspace(-0.05, 0.05, 201, device=device)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    for name, z in [("fixed", -0.01), ("moving", 0.01)]:
        field = torch.zeros(1, 5, 201, 441, device=device)
        field[:, 0] = z
        field[:, 3] = 1 if name == "fixed" else -1
        field[:, 4] = ((xx >= 0.045) & (xx <= 0.10) & (yy.abs() <= 0.04)).float()
        profiles.maps[name] = field
    monkeypatch.setattr(insertion, "gripper_contact_profiles", lambda *a: profiles)
    monkeypatch.setattr(
        insertion,
        "gripper_pocket_geometry",
        lambda *a: {
            "front_x": torch.tensor(0.1, device=device),
            "back_x": torch.tensor(0.035, device=device),
            "open_angle": torch.tensor(torch.pi / 3, device=device),
        },
    )
    return profiles


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_opening_uses_hinge_radius_and_static_search_uses_the_commanded_aperture(
    monkeypatch, device
):
    planar_profiles(monkeypatch, device)
    state = {
        "ee_pos": torch.tensor([[0.0, 0.0, 0.5]], device=device),
        "ee_orn": torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device),
        "object_state": torch.tensor(
            [[0.25, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], device=device
        ),
    }
    points = boxes([[0.04, 0.03, 0.04]], device)
    mask = torch.ones(1, 8, dtype=torch.bool, device=device)
    state["open_angle"] = insertion.object_opening_angle(state, points, mask)
    torch.testing.assert_close(state["open_angle"], torch.asin(points.new_tensor([0.52])))
    apertures = []

    def clearance(scene, positions, orientations, angle, **kwargs):
        apertures.append(angle.clone())
        return angle.new_full(angle.shape, 0.02)

    _, _, report = insertion.search_insertion_depth(
        state,
        points,
        mask,
        collision=SimpleNamespace(gripper_pose_clearance=clearance),
        geometry=object(),
    )
    assert report["depth_search_found"].all() and report["depth_samples_m"].shape == (1, 50)
    torch.testing.assert_close(apertures[0], state["open_angle"][:, None].expand(-1, 50))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_deepest_of_50_with_root_and_environment_margins(monkeypatch, device):
    planar_profiles(monkeypatch, device)
    state = {
        "ee_pos": torch.tensor([[0.0, 0.0, 0.5]], device=device),
        "ee_orn": torch.tensor([[1.0, 0, 0, 0]], device=device),
        "object_state": torch.tensor(
            [[0.25, 0.01, 0.5, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]], device=device
        ),
    }
    p = boxes([[0.04, 0.03, 0.04]], device)
    m = torch.ones(1, 8, dtype=torch.bool, device=device)

    def clearance(g, positions, q, angle, **kwargs):
        # A support excludes the deepest half of the grid.
        return torch.where(positions[..., 0] < 0.16, 0.02, 0.0)

    _, align, d = insertion.search_insertion_depth(
        state, p, m, collision=SimpleNamespace(gripper_pose_clearance=clearance), geometry=object()
    )
    assert d["depth_samples_m"].shape == (1, 50)
    assert d["depth_search_found"].all()
    idx = int(d["depth_selected_index"][0])
    assert d["depth_valid"][0, idx] and not d["depth_valid"][0, idx + 1 :].any()
    assert abs(float(align[0, 0])) < 1e-6
    near = 0.25 - 0.02 - float(d["insertion_distance_m"][0])
    assert near >= 0.045 + 0.006 - 1e-6
    assert float(d["depth_samples_m"][0, 0]) == pytest.approx(0.25 - 0.02 - 0.1 + 0.0015)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_object_too_small_for_closed_jaws_has_no_static_bilateral_support(monkeypatch, device):
    planar_profiles(monkeypatch, device)
    s = {
        "ee_pos": torch.tensor([[0.0, 0.0, 0.5]], device=device),
        "ee_orn": torch.tensor([[1.0, 0, 0, 0]], device=device),
        "object_state": torch.tensor(
            [[0.25, 0.0, 0.5, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]], device=device
        ),
    }
    p = boxes([[0.03, 0.03, 0.006]], device)
    mask = torch.ones(1, 8, dtype=torch.bool, device=device)
    _, _, d = insertion.search_insertion_depth(s, p, mask)
    assert not d["depth_bilateral_support"].any()
    assert not d["depth_search_found"].any()


def test_first_contact_relief_moves_toward_contacted_jaw_and_pauses_closure(monkeypatch):
    from gr00t.rl.pick import closing

    monkeypatch.setattr(closing, "jaw_gaps", lambda *a: torch.tensor([[0.0, 0.015], [0.015, 0.0]]))
    f = BilateralClosingFeedback(2, "cpu")
    rows = torch.arange(2)
    f.begin(rows, torch.tensor([0.5, 0.5]))
    s = {
        "ee_pos": torch.zeros(2, 3),
        "ee_orn": torch.tensor([[1.0, 0, 0, 0]]).expand(2, -1),
        "object_state": torch.zeros(2, 13),
        "object_finger_forces": torch.zeros(2, 2, 3),
    }
    s["object_finger_forces"][0, 0, 2] = 1
    s["object_finger_forces"][1, 1, 2] = 1
    offset, command = f.update(
        rows, s, None, None, torch.tensor([0.5, 0.5]), 0.02
    )
    assert offset[0, 2] < 0 and offset[1, 2] > 0
    torch.testing.assert_close(command, torch.tensor([-0.5, -0.5]))


def test_below_30cm_feedback_accepts_persistent_height_error_and_translated_ground():
    f = LowTargetCommandCompensation(3, "cpu")
    f.ground_z[:] = torch.tensor([0, 3, 0.0])
    ref = torch.tensor([[0, 0, 0.25], [0, 0, 3.25], [0, 0, 0.31]])
    actual = ref + torch.tensor([0, 0, 0.065])
    rows = torch.arange(3)
    yes = torch.ones(3, dtype=torch.bool)
    for _ in range(350):
        command = f.apply(rows, ref, actual, adapt=yes, retain=yes, reset=~yes, dt=0.02)
        actual = command + torch.tensor([0, 0, 0.065])
    assert (actual[:2, 2] - ref[:2, 2]).abs().max() < 0.003
    assert f.bias[2] == 0
    torch.testing.assert_close(ref, torch.tensor([[0, 0, 0.25], [0, 0, 3.25], [0, 0, 0.31]]))


def test_debug_grasp_terminal_keeps_normal_lift_graph_outside_debug(monkeypatch):
    from gr00t.rl.pick.stages import configure_debug_terminal
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.tests.test_pick_tensor_fsm import batch

    env, controllers, _ = batch(monkeypatch)
    fsm = TensorPickFSM(env, controllers)
    with pytest.raises(ValueError):
        configure_debug_terminal(fsm, "GRASP_OBJECT", debug=False)
    assert configure_debug_terminal(fsm, "GRASP_OBJECT", debug=True) == "GRASP_OBJECT"
    assert fsm.stage_specs[fsm.Stage.GRASP_OBJECT].successors[0] == fsm.Stage.SUCCESS
    assert fsm.stage_specs[fsm.Stage.MOVE_TO_GRASP].successors[0] == fsm.Stage.AXIAL_INSERT


def test_measured_position_limits_lateral_command_lead(monkeypatch):
    from gr00t.rl.pick import closing

    monkeypatch.setattr(closing, "jaw_gaps", lambda *a: torch.tensor([[0.03, 0.001]]))
    feedback = BilateralClosingFeedback(1, "cpu")
    rows = torch.tensor([0])
    feedback.begin(rows, torch.tensor([0.5]))
    state = {
        "ee_pos": torch.zeros(1, 3),
        "ee_orn": torch.tensor([[1.0, 0, 0, 0]]),
        "object_state": torch.zeros(1, 13),
        "object_finger_forces": torch.zeros(1, 2, 3),
    }
    for _ in range(100):
        offset, command = feedback.update(
            rows,
            state,
            None,
            None,
            torch.tensor([0.5]),
            0.02,
            reference_position=state["ee_pos"],
        )
    assert 0 < offset[0, 2] <= 0.012001
    # A delayed arm must not accumulate a large shift or close unbalanced jaws.
    assert command[0] >= -0.512001


def test_bilateral_1N_touch_holds_without_mass_dependent_force_target(monkeypatch):
    from gr00t.rl.pick import closing

    monkeypatch.setattr(closing, "jaw_gaps", lambda *a: torch.zeros(1, 2))
    feedback = BilateralClosingFeedback(1, "cpu")
    rows = torch.tensor([0])
    feedback.begin(rows, torch.tensor([0.5]))
    state = {
        "ee_pos": torch.zeros(1, 3),
        "ee_orn": torch.tensor([[1.0, 0, 0, 0]]),
        "object_state": torch.zeros(1, 13),
        "object_finger_forces": torch.zeros(1, 2, 3),
    }
    state["object_finger_forces"][..., 2] = 1.0
    _, first = feedback.update(
        rows, state, None, None, torch.tensor([0.5]), 0.02
    )
    torch.testing.assert_close(first, torch.tensor([-0.5]))
    state["object_finger_forces"][..., 2] = 7.5
    _, second = feedback.update(
        rows, state, None, None, torch.tensor([0.5]), 0.02
    )
    torch.testing.assert_close(second, first)

@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_entry_depth_is_object_overlap_beyond_tip_not_ee_travel(monkeypatch, device):
    planar_profiles(monkeypatch, device)
    state = {
        "ee_pos": torch.tensor([[0., 0., .5]], device=device),
        "ee_orn": torch.tensor([[1., 0., 0., 0.]], device=device),
        "object_state": torch.tensor([[.25, 0., .5, 1., 0., 0., 0., 0., 0., 0., 0., 0.]], device=device),
    }
    points = boxes([[.04, .03, .04]], device)
    mask = torch.ones(1, 8, device=device, dtype=torch.bool)
    goal, _, report = insertion.search_insertion_depth(state, points, mask)
    expected = .1 - (state["object_state"][:, 0] - goal[:, 0] - .02)
    torch.testing.assert_close(report["object_entry_depth_m"], expected)
    torch.testing.assert_close(report["object_axis_extent_m"], expected.new_tensor([.04]))
    assert (report["object_entry_depth_m"] < report["insertion_distance_m"]).all()


@pytest.mark.parametrize("top", [False, True])
@pytest.mark.parametrize("tilt_degrees", [0.0, 20.0])
def test_wrist_tilt_does_not_rotate_insertion_translation(monkeypatch, top, tilt_degrees):
    from gr00t.rl.auto_open.motion_math import _quat_multiply
    from gr00t.rl.auto_open.planning_geometry import _quat_rotate

    planar_profiles(monkeypatch)
    pitch = torch.tensor([(90.0 if top else 0.0) * torch.pi / 360])
    nominal = torch.stack((pitch.cos(), pitch * 0, pitch.sin(), pitch * 0), -1)
    half = torch.tensor([tilt_degrees * torch.pi / 360])
    delta = torch.stack((half.cos(), half * 0, half.sin(), half * 0), -1)
    q = _quat_multiply(nominal, delta)
    axis = insertion.nominal_insertion_direction(nominal)
    ee = torch.tensor([[0.0, 0.0, 0.5]])
    obj = torch.zeros(1, 13)
    obj[:, :3] = ee + _quat_rotate(q, torch.tensor([[0.25, 0, 0]]))
    obj[:, 3:7] = q
    state = dict(ee_pos=ee, ee_orn=q, object_state=obj,
                 insertion_axis_world=axis, path_start_orn=nominal)
    points = boxes([[0.04, 0.03, 0.04]], "cpu")
    mask = torch.ones(1, 8, dtype=torch.bool)
    end, start, report = insertion.search_insertion_depth(state, points, mask)
    assert report["depth_search_found"].all()
    torch.testing.assert_close(report["insertion_axis_world"], axis)
    torch.testing.assert_close(
        ((start - ee) * axis).sum(-1), torch.zeros(1), atol=1e-7, rtol=0
    )
    torch.testing.assert_close(
        end - start, report["insertion_distance_m"][:, None] * axis
    )
    positions, orientations = insertion.insertion_path_samples(
        state, torch.tensor([0]), end, start
    )
    alignment_motion = positions[:, :65] - ee[:, None]
    torch.testing.assert_close(
        (alignment_motion * axis[:, None]).sum(-1), torch.zeros(1, 65), atol=1e-7, rtol=0
    )
    extension = positions[:, 65:]
    displacement = extension - extension[:, :1]
    transverse = displacement - (displacement * axis[:, None]).sum(-1, keepdim=True) * axis[:, None]
    torch.testing.assert_close(transverse, torch.zeros_like(transverse), atol=1e-7, rtol=0)
    torch.testing.assert_close(orientations[:, 65:], q[:, None].expand(-1, 65, -1))
    if top:
        assert (axis[:, 2] == -1).all()
        torch.testing.assert_close(extension[..., :2], start[:, None, :2].expand(-1, 65, -1))
    else:
        assert (axis[:, 2] == 0).all()
        torch.testing.assert_close(extension[..., 2], start[:, None, 2].expand(-1, 65))


@pytest.mark.parametrize("top", [False, True])
def test_every_tilted_depth_uses_transverse_alignment_and_fixed_extension(monkeypatch, top):
    from gr00t.rl.auto_open.planning_geometry import _quat_rotate

    planar_profiles(monkeypatch)
    half = torch.tensor([(90.0 if top else 0.0) * torch.pi / 360])
    q = torch.stack((half.cos(), half * 0, half.sin(), half * 0), -1)
    obj = torch.zeros(1, 13)
    ee = torch.tensor([[0.1, -0.2, 0.5]])
    obj[:, :3] = ee + _quat_rotate(q, torch.tensor([[0.25, 0, 0]]))
    obj[:, 3:7] = q
    state = dict(ee_pos=ee, ee_orn=q, object_state=obj)
    original = insertion.search_insertion_depth
    checked = []

    def inspect(candidate, points, mask, **options):
        end, start, report = original(candidate, points, mask, **options)
        axis = candidate["insertion_axis_world"]
        good = report["depth_search_found"]
        assert good.any()
        torch.testing.assert_close(
            ((start[good] - candidate["ee_pos"][good]) * axis[good]).sum(-1),
            torch.zeros(int(good.sum())), atol=1e-7, rtol=0,
        )
        torch.testing.assert_close(
            end[good] - start[good], report["insertion_distance_m"][good, None] * axis[good],
            atol=1e-7, rtol=0,
        )
        checked.append(len(axis))
        return end, start, report

    monkeypatch.setattr(insertion, "search_insertion_depth", inspect)
    points = boxes([[0.04, 0.03, 0.04]], "cpu")
    insertion.search_insertion_with_tilt(state, points, torch.ones(1, 8, dtype=torch.bool))
    assert checked == [65]
