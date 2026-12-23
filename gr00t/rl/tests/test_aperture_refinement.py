"""Physical opening reduction across a clipped plateau, without loss exchange."""
import pytest
import torch
from gr00t.rl.auto_open.aperture_refinement import (
    contract_opening, trim_opening_peak, opening_measures, subordinate_improvement,
    opening_timing_steps)


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_opening_delay_and_closing_advance_leave_opposite_edge_alone(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    times=torch.linspace(0,1,9,device=device)[None].expand(3,-1)
    u=torch.linspace(0,1,65,device=device)[None]
    peaks=u.new_tensor([.25,.5,.75])[:,None]
    raw=(u-peaks).abs()
    progress=raw.new_zeros(3,7,1)
    delay,advance=opening_timing_steps(raw,progress,times,.125)
    before=times[:,1:-1]<peaks;after=times[:,1:-1]>peaks
    assert (delay[before]<0).all() and (delay[~before]==0).all()
    assert (advance[after]>0).all() and (advance[~after]==0).all()
    assert delay.device==raw.device and advance.device==raw.device


def test_opening_delay_is_nonzero_when_first_control_is_already_on_plateau():
    raw=torch.full((3,65),-1.)
    raw[:,0]=raw[:,-1]=0
    times=raw.new_tensor([0.,.03125,.125,.25,.5,.75,.875,.96875,1.])[None].expand(3,-1)
    delay,advance=opening_timing_steps(raw,raw.new_zeros(3,7,1),times,.125)
    # All interior controls start past the first peak. Delaying the opening
    # must still cross the plateau back toward the closed source endpoint.
    assert (delay[:,0]<0).all()
    assert (delay!=0).any(-1).all() and (advance!=0).any(-1).all()


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_contraction_has_a_gradient_on_a_maximum_plateau(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    raw=torch.full((3, 65), -2., device=device, requires_grad=True)
    fraction=torch.zeros(3, 1, 1, device=device, requires_grad=True)
    clipped=raw.clamp_min(-1.)
    result=contract_opening(clipped, raw.new_full((3,), -.1), fraction)
    (-result).sum().backward()
    assert (raw.grad == 0).all()
    assert (fraction.grad < 0).all()
    contracted=contract_opening(clipped, raw.new_full((3,), -.1), fraction.detach()+.25)
    assert (contracted > result).all()
    assert (contracted <= -.1).all()


def test_opening_measures_exclude_padding_and_include_holding_time():
    a=torch.tensor([[0., -1., -1., 0., -10.], [0., -.5, 0., -10., -10.]])
    measures=opening_measures(a, torch.tensor([4, 3]), .1)
    torch.testing.assert_close(measures, torch.tensor([[1., .2, .3], [.5, .05, .2]]))


def test_peak_trimming_retains_escape_ramp_and_zero_retains_original_gradient():
    raw=torch.tensor([[0., -.2, -.8, -1., -1., -.4, 0.]], requires_grad=True)
    terminal=torch.zeros(1)
    identity=trim_opening_peak(raw, terminal, torch.zeros(1,1,1))
    identity.sum().backward()
    torch.testing.assert_close(raw.grad, torch.ones_like(raw))
    trimmed=trim_opening_peak(raw.detach(), terminal, torch.full((1,1,1),.25))
    torch.testing.assert_close(trimmed,torch.tensor([[0., -.2, -.75, -.75, -.75, -.4, 0.]]))


def test_opening_is_subordinate_to_avoidance_without_freezing_other_terms():
    primary=torch.tensor([[1., 0., 4.]]).expand(4, -1).clone()
    reference=primary.clone()
    primary[1, 0] += .0001
    primary[2, 1] = 1e-10
    primary[3, 2] += .0001
    opening=torch.tensor([[.5, 1., 2.]]).expand(4, -1)
    old=torch.tensor([[1., 2., 3.]]).expand(4, -1)
    assert subordinate_improvement(primary, opening, reference, old).tolist() == [True, False, True, True]


def test_exposure_reduction_cannot_buy_a_larger_peak_or_longer_open_duration():
    primary=torch.ones(4, 7)
    opening=torch.tensor([[.9, .9, .9], [1.1, .9, .9], [.9, .9, 1.1], [1., 1., 1.]])
    assert subordinate_improvement(primary, opening, primary, torch.ones_like(opening)).tolist() == [True, False, False, False]
