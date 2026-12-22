"""Timing freedom must not change boundaries, geometry or execution limits."""
import pytest
import torch
from gr00t.rl.auto_open.route_progress import monotone_progress, sample_progress


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_independent_channels_can_open_while_pose_waits(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    # Three environments have different waiting intervals in the same batch.
    pose = torch.tensor([[0., 0., .5, 1.], [0., .5, .5, 1.],
                         [0., .25, .75, 1.]], device=device)
    aperture = torch.tensor([[0., .5, 1., 1.], [0., .5, 1., 1.],
                             [0., .5, .75, 1.]], device=device)
    position = torch.linspace(0, 1, 5, device=device)[None, :, None].expand(3, -1, 3)
    angle = -torch.linspace(0, 1, 5, device=device)[None, :, None].expand(3, -1, -1)
    p = sample_progress(position, pose)
    a = sample_progress(angle, aperture)
    assert torch.equal(p[:, 0], position[:, 0])
    assert torch.equal(p[:, -1], position[:, -1])
    assert torch.equal(a[:, 0], angle[:, 0])
    assert torch.equal(a[:, -1], angle[:, -1])
    assert torch.equal(p[0, 0], p[0, 1]) and a[0, 1, 0] < a[0, 0, 0]
    assert torch.equal(p[1, 1], p[1, 2]) and a[1, 2, 0] < a[1, 1, 0]


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_progress_is_monotone_with_finite_nonzero_gradient(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    times = torch.tensor([[0., .25, .5, .75, 1.]], dtype=torch.float64, device=device)
    offset = torch.tensor([[[.15], [-.35], [-.05]]], device=device, requires_grad=True)
    progress = monotone_progress(offset, times, lambda value: value)
    assert progress[0, 0] == 0 and progress[0, -1] == 1
    assert (progress[:, 1:] >= progress[:, :-1]).all()
    curve = torch.arange(9., device=device)[None, :, None]
    sample_progress(curve, progress).sum().backward()
    assert torch.isfinite(offset.grad).all() and offset.grad.abs().sum() > 0


def test_progress_sampling_preserves_quaternion_representations():
    q = torch.tensor([[[1., 0., 0., 0.], [-1., 0., 0., 0.],
                       [1., 0., 0., 0.]]])
    progress = torch.tensor([[0., .25, .75, 1.]], requires_grad=True)
    result = sample_progress(q, progress, quaternion=True)
    assert torch.equal(result[:, 0], q[:, 0])
    assert torch.equal(result[:, -1], q[:, -1])
    torch.testing.assert_close(result.norm(dim=-1), torch.ones(1, 4))
    result.sum().backward()
    assert torch.isfinite(progress.grad).all()
