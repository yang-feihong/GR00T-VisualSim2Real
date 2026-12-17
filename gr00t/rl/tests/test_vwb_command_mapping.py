"""Input mapping preserves reference ownership and separates intent from loss."""
from types import SimpleNamespace

import torch



def test_filtered_inverse_keeps_dc_calibration_and_nominal_step():
    from gr00t.rl.robot_control.vwb_command_mapping import VWBFilteredInverseInputMap
    rows = torch.arange(2)
    reference = torch.tensor([[.5, .1, .4], [.4, -.1, .6]], dtype=torch.float64)
    model = SimpleNamespace(env=SimpleNamespace(dt=.02), root=torch.zeros_like(reference),
                            filtered_position=torch.zeros_like(reference),
                            correction=torch.tensor([[1., 0., 0., 0.]]).expand(2, -1))
    mapping = VWBFilteredInverseInputMap(2, 'cpu', filter_s=.06)
    before = reference.clone()
    follow = torch.zeros(2, dtype=torch.bool)
    raw, _ = mapping.map_reference(model, rows, reference, reference, follow, reference+.003)
    torch.testing.assert_close(raw, reference+.003, atol=1e-15, rtol=0)
    raw, _ = mapping.map_reference(model, rows, reference, reference, follow, reference+.007)
    torch.testing.assert_close(mapping.offset, torch.full_like(reference, .004), atol=1e-15, rtol=0)
    # Filtering calibration cannot pace or replace the caller's next reference.
    jump = reference+.02
    next_raw, _ = mapping.map_reference(model, rows, jump, jump, follow, jump+.004)
    torch.testing.assert_close(next_raw-raw, torch.full_like(reference, .02), atol=1e-15, rtol=0)
    torch.testing.assert_close(reference, before, atol=0, rtol=0)
    for _ in range(80):
        mapping.map_reference(model, rows, jump, jump, follow, jump+.009)
    torch.testing.assert_close(mapping.offset, torch.full_like(reference, .009), atol=1e-11, rtol=0)


def test_filtered_inverse_reset_is_row_local_and_zero_filter_is_exact():
    from gr00t.rl.robot_control.vwb_command_mapping import VWBFilteredInverseInputMap
    rows = torch.arange(2)
    desired = torch.tensor([[.5, .1, .4], [.4, -.1, .6]], dtype=torch.float64)
    model = SimpleNamespace(env=SimpleNamespace(dt=.02), root=torch.zeros_like(desired),
                            filtered_position=torch.zeros_like(desired),
                            correction=torch.tensor([[1., 0., 0., 0.]]).expand(2, -1))
    follow = torch.zeros(2, dtype=torch.bool)
    mapping = VWBFilteredInverseInputMap(2, 'cpu', filter_s=.27)
    mapping.map_reference(model, rows, desired, desired, follow, desired+.003)
    mapping.reset(rows[:1])
    mapping.map_reference(model, rows, desired, desired, follow, desired+.007)
    torch.testing.assert_close(mapping.offset[0], torch.full((3,), .007, dtype=torch.float64), atol=1e-15, rtol=0)
    assert .003 < mapping.offset[1, 0] < .007
    mapping = VWBFilteredInverseInputMap(2, 'cpu', filter_s=0.)
    full = desired+.01
    raw, intended = mapping.map_reference(model, rows, desired, desired, follow, full)
    torch.testing.assert_close(raw, full, atol=0, rtol=0)
    torch.testing.assert_close(intended, desired, atol=0, rtol=0)
