"""Only real-clearance conditions may select the intact joint support."""
import torch

from gr00t.rl.auto_open import gap_stance_sampling as gap
from gr00t.rl.auto_open.stance_sampling import JointStanceDistribution


def test_all_clearances_preserve_complete_tuples_and_batch_independence():
    data = gap.distribution_data()
    points = torch.tensor(data['points'])
    rates = torch.tensor(data['train_rates_by_clearance'])
    assert (rates >= .95).sum(1).tolist() == [335, 449, 563, 659]
    assert data['condition_axes'] == ['free_jamb_clearance_m']
    for i, clearance in enumerate([.08, .12, .16, .20]):
        expected = points[rates[i] >= .95]
        draws = ((torch.arange(len(expected)) + .5) / len(expected))[None]
        for value in (clearance, clearance + .005):
            actual = gap.sample_gap_stances(draws, clearance_m=torch.tensor([value]))
            torch.testing.assert_close(actual[0], expected)
        selection = torch.arange(0, len(expected), 2)
        actual = gap.sample_gap_stances(draws[:, selection], clearance_m=torch.tensor([clearance]))
        torch.testing.assert_close(actual[0], expected[selection])
    draws = torch.tensor([[.1, .5, .9]]).expand(4, -1)
    clearances = torch.tensor([.08, .13, .18, .22])
    actual = gap.sample_gap_stances(draws, clearance_m=clearances)
    for i in range(4):
        torch.testing.assert_close(actual[i:i+1], gap.sample_gap_stances(
            draws[i:i+1], clearance_m=clearances[i:i+1]))


def test_margin_reuses_approach_sampler_with_current_condition():
    data = gap.distribution_data()
    points = torch.tensor(data['points'])
    starts = torch.tensor([[1.5, 0.], [1.5, 0.]])
    draws = torch.tensor([[.1, .5, .9], [.1, .5, .9]])
    actual = gap.sample_gap_stances(draws, starts, clearance_m=torch.tensor([.08, .20]))
    for row, index in enumerate([0, 3]):
        rates = torch.tensor(data['train_rates_by_clearance'][index])
        sampler = JointStanceDistribution.from_tuple_rates(points, rates,
            grid_axes=[torch.tensor(a) for a in data['rate_grid_axes']], grid_rates=rates)
        sampler.prefer_forward_margin(starts[row:row+1])
        expected, _, _ = sampler.sample(torch.zeros(3, dtype=torch.long), draws[row])
        torch.testing.assert_close(actual[row], expected)


def test_door_angle_does_not_select_support():
    draws = torch.tensor([[.1, .5, .9]])
    a = gap.sample_gap_stances(draws, clearance_m=torch.tensor([.12]), start_angle_deg=torch.tensor([5.]))
    b = gap.sample_gap_stances(draws, clearance_m=torch.tensor([.12]), start_angle_deg=torch.tensor([25.]))
    torch.testing.assert_close(a, b)


def test_invalid_measurements_have_no_support():
    actual = gap.sample_gap_stances(torch.full((5, 2), .5),
        clearance_m=torch.tensor([.079, float('nan'), .12, .12, .12]),
        start_angle_deg=torch.tensor([10., 10., 30.1, 10., 10.]),
        width_m=torch.tensor([1., 1., 1., 0., float('nan')]))
    assert torch.isnan(actual).all()
