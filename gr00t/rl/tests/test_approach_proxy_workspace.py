"""Workspace packing must preserve every volume query and point derivative."""
import torch
import pytest
from gr00t.rl.robot_control.collision_proxy import ProxyBatch


@pytest.mark.parametrize("device",["cpu","cuda"])
def test_larger_workspace_preserves_values_and_gradients(device):
    generator=torch.Generator(device=device).manual_seed(41)
    proxy=ProxyBatch.__new__(ProxyBatch);proxy.layers=3
    proxy.fields=torch.randn(6,1,13,17,generator=generator,device=device)
    proxy.low=torch.tensor([[-.8,-.6]]*2,device=device)
    proxy.padded_scale=torch.tensor([[1.6,1.2]]*2,device=device)
    proxy.bands=torch.tensor([[[0.,.4],[.4,.8],[.8,1.2]]]*2,device=device)
    points=torch.rand(2,3,5,19,3,generator=generator,device=device)
    points[...,:2]-=.5
    results=[]
    for budget,checkpoint in ((128,True),(4096,True),(128,False),(4096,False)):
        proxy.volume_workspace_elements=budget
        proxy.checkpoint_volume_queries=checkpoint
        value=points.clone().requires_grad_()
        output=proxy.volume_gaps(value)
        output.sum().backward()
        results.append((output.detach(),value.grad))
    for value,gradient in results[1:]:
        torch.testing.assert_close(results[0][0],value,rtol=1e-6,atol=1e-6)
        torch.testing.assert_close(results[0][1],gradient,rtol=1e-6,atol=1e-6)
