"""Gap stations retain the joint support rather than filling its bounding box."""

import torch

from gr00t.rl.auto_open import gap_stance_sampling as gap
from gr00t.rl.auto_open.stance_sampling import JointStanceDistribution


def test_gap_does_not_mix_coordinates_or_sample_below_threshold(monkeypatch):
    monkeypatch.setattr(gap, 'distribution_data', lambda: dict(
        points=[[.4, .8, -95.], [.55, .7, -115.], [.75, .5, -150.]],
        train_rates=[1., .94, 1.]))
    uniform = (torch.arange(100) + .5).reshape(4, 25) / 100
    sampled = gap.sample_gap_stances(uniform)
    expected = torch.tensor([[.4, .8, -95.]]*50 + [[.75, .5, -150.]]*50)
    torch.testing.assert_close(sampled.reshape(-1, 3), expected)
    # Filling marginal ranges would invent combinations such as (.4, .5, -150).
    assert not ((sampled == torch.tensor([.4, .5, -150.])).all(-1)).any()


def test_published_gap_support_is_complete_and_batch_independent():
    data = gap.distribution_data()
    points = torch.tensor(data['points'])
    rates = torch.tensor(data['train_rates'])
    eligible = points[rates >= .95-1e-7]
    count = len(eligible)
    uniform = (torch.arange(count) + .5) / count
    torch.testing.assert_close(gap.sample_gap_stances(uniform), eligible)
    for selection in (torch.arange(0, count, 2), torch.arange(1, count, 2)):
        torch.testing.assert_close(gap.sample_gap_stances(uniform[selection]), eligible[selection])
    assert data['condition_axes'] == ['start_angle_deg']
    assert points[:, 0].min() < .535 and points[:, 0].max() > .565
    assert points[:, 2].min() < -120 and points[:, 2].max() > -110


def test_gap_reuses_approach_whole_tuple_selection(monkeypatch):
    points = torch.tensor([[.4, .8, -95.], [.55, .7, -115.], [.75, .5, -150.]])
    rates = torch.tensor([1., .96, 1.])
    monkeypatch.setattr(gap, 'distribution_data', lambda: dict(
        points=points.tolist(), train_rates=rates.tolist()))
    u = torch.tensor([.01, .4, .99])
    approach = JointStanceDistribution.from_tuple_rates(points, rates)
    expected, _, _ = approach.sample(torch.zeros(3, dtype=torch.long), u)
    torch.testing.assert_close(gap.sample_gap_stances(u), expected)


def test_runtime_gap_margin_uses_start_direction_without_changing_joint_table(monkeypatch):
    axes=[torch.linspace(0.,.2,5),torch.tensor([-.1,0.,.1]),torch.tensor([-4.,0.,4.])]
    points=torch.cartesian_prod(*axes)
    rates=torch.zeros(5,3,3);rates[1:4]=1.
    data=dict(points=points.tolist(),train_rates=rates.flatten().tolist(),
              rate_grid_axes=[a.tolist()for a in axes],rate_grid=rates.tolist())
    monkeypatch.setattr(gap,'distribution_data',lambda:data)
    draws=torch.full((2,1),.5)
    values=gap.sample_gap_stances(draws,torch.tensor([[.3,0.],[-.1,0.]]))
    torch.testing.assert_close(values[:,0,0],torch.tensor([.15,.05]))
    assert data['train_rates']==rates.flatten().tolist()
    torch.testing.assert_close(gap.sample_gap_stances(torch.tensor([.5])),points[(rates.flatten()>=.95).nonzero()[13]])


def test_published_bundle_margin_samples_remain_within_eligible_support():
    data = gap.distribution_data()
    uniform = torch.tensor([[.1, .5, .9]])
    result = gap.sample_gap_stances(uniform, torch.tensor([[1.5, 0.]]))
    eligible = torch.tensor(data['points'])[torch.tensor(data['train_rates']) >= .95-1e-7]
    assert torch.isfinite(result).all()
    assert (result[..., None, :] == eligible).all(-1).any(-1).all()


def test_unknown_json_field_vertices_do_not_certify_a_margin(monkeypatch):
    axes = [[0., .1, .2], [-.1, 0., .1], [-4., 0., 4.]]
    field = [[[None]*3 for _ in range(3)] for _ in range(3)]
    field[1][1][1] = 1.
    data = dict(points=[[.1, 0., 0.]], train_rates=[1.], rate_grid_axes=axes, rate_grid=field)
    monkeypatch.setattr(gap, 'distribution_data', lambda: data)
    torch.testing.assert_close(gap.sample_gap_stances(torch.tensor([[.5]]), torch.tensor([[.3, 0.]])),
                               torch.tensor([[[.1, 0., 0.]]]))
    assert field[0][0][0] is None


def test_all_published_conditions_sample_exact_intersection_and_floor_conservatively():
    data = gap.distribution_data()
    points = torch.tensor(data['points'])
    rates = torch.tensor(data['train_rates_by_start_angle'])
    assert (rates >= .95).sum(1).tolist() == [277, 348, 404, 448]
    for ai, angle in enumerate([5., 8., 10., 12.]):
        expected = points[rates[ai] >= .95]
        u = ((torch.arange(len(expected)) + .5) / len(expected))[None]
        for requested in [angle, angle + .5]:
            actual = gap.sample_gap_stances(u, start_angle_deg=torch.tensor([requested]))
            torch.testing.assert_close(actual[0], expected)
    # Different conditions in one batch must not share the first row's support.
    draws = torch.tensor([[.1, .5, .9]]).expand(4, -1)
    angle = torch.tensor([5., 9., 11., 30.])
    batched = gap.sample_gap_stances(draws, start_angle_deg=angle)
    for i in range(4):
        torch.testing.assert_close(batched[i:i+1], gap.sample_gap_stances(
            draws[i:i+1], start_angle_deg=angle[i:i+1]))


def test_outside_certified_angle_or_width_has_no_support():
    actual = gap.sample_gap_stances(torch.full((5, 2), .5),
        start_angle_deg=torch.tensor([4.9, 30.1, float('nan'), 5., 5.]),
        width_m=torch.tensor([1., 1., 1., .71, 1.26]))
    assert torch.isnan(actual).all()


def test_conditioned_margin_is_identical_to_shared_approach_sampler():
    data = gap.distribution_data()
    points = torch.tensor(data['points'])
    starts = torch.tensor([[1.5, 0.], [1.5, 0.]])
    angle = torch.tensor([5., 12.])
    draws = torch.tensor([[.1, .5, .9], [.1, .5, .9]])
    actual = gap.sample_gap_stances(draws, starts, start_angle_deg=angle)
    for row, index in enumerate([0, 3]):
        rates = torch.tensor(data['train_rates_by_start_angle'][index])
        sampler = JointStanceDistribution.from_tuple_rates(points, rates,
            grid_axes=[torch.tensor(a) for a in data['rate_grid_axes']], grid_rates=rates)
        sampler.prefer_forward_margin(starts[row:row+1])
        expected, _, _ = sampler.sample(torch.zeros(3, dtype=torch.long), draws[row])
        torch.testing.assert_close(actual[row], expected)
