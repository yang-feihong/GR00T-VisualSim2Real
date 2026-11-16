"""Traversal extension remains independent of approach stance sampling."""

import pytest
import torch

from gr00t.rl.auto_open.control import through_forward_targets_gpu


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch.device(request.param)



def test_through_extension_is_forward_only_and_batch_independent(device):
    forward = torch.tensor([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]],device=device)
    nominal = forward*.85
    seeds = torch.arange(1700,1704,device=device)
    bounds = torch.tensor([.2, .2, .2, 0.], device=device)
    target, delta = through_forward_targets_gpu(nominal, forward, seeds, bounds)
    progress = ((target - nominal) * forward).sum(-1)
    assert torch.all(progress >= 0.)
    assert torch.all(progress <= bounds)
    assert torch.all(progress[:3] > 0.)
    torch.testing.assert_close(progress, delta)
    assert torch.equal(target[3], nominal[3])
    lateral = torch.stack((-forward[:, 1], forward[:, 0]), -1)
    torch.testing.assert_close(((target - nominal) * lateral).sum(-1), torch.zeros_like(delta))
    order = torch.tensor([2, 0], device=device)
    sparse_target, sparse_delta = through_forward_targets_gpu(
        nominal[order], forward[order], seeds[order], bounds[order],
    )
    torch.testing.assert_close(target[order], sparse_target, atol=0, rtol=0)
    torch.testing.assert_close(delta[order], sparse_delta, atol=0, rtol=0)
