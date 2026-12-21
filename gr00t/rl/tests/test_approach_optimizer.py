"""Verify the exact planning Adam policy against the established implementation."""
import pytest
import torch
from gr00t.rl.auto_open.approach_optimizer import JointAdam


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_fixed_adam_matches_torch_for_multiple_gradient_scales(device,dtype):
    generator=torch.Generator(device=device).manual_seed(19)
    initial=[torch.randn(3,11,3,device=device,dtype=dtype,generator=generator),
             torch.randn(3,12,6,device=device,dtype=dtype,generator=generator)]
    actual=[torch.nn.Parameter(x.clone())for x in initial]
    expected=[torch.nn.Parameter(x.clone())for x in initial]
    optimizer=JointAdam(actual,(.03,.025))
    reference=torch.optim.Adam([{'params':[expected[0]],'lr':.03},{'params':[expected[1]],'lr':.025}])
    scales=[0.,1e-6,.1,1.,100.]
    for step in range(64):
        optimizer.zero_grad(set_to_none=True);reference.zero_grad(set_to_none=True)
        for a,b in zip(actual,expected):
            gradient=torch.randn(a.shape,device=device,dtype=dtype,generator=generator)*scales[step%len(scales)]
            a.grad=gradient.clone();b.grad=gradient.clone()
        optimizer.step();reference.step()
        for a,b in zip(actual,expected):
            torch.testing.assert_close(a,b,rtol=2e-6,atol=2e-6)
