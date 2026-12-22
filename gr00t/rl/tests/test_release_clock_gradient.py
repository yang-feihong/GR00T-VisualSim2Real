"""The proposal derivative must include aperture-driven clock changes."""
import torch
from gr00t.rl.auto_open.grasp_routes import retime_grasp_knots


def inputs():
    p=torch.tensor([[[0.,0.,0.],[.01,0.,0.],[.02,0.,0.]]],dtype=torch.float64)
    q=torch.tensor([[[1.,0.,0.,0.]]]*3,dtype=torch.float64).transpose(0,1)
    zero=p.new_zeros(1)
    return p,q,zero,p.new_full((1,),-1.0472)


def retime(p,q,a,live):
    zero=a.new_zeros(1)
    return retime_grasp_knots(p,q,zero,zero-1.0472,zero,dt=.02,capacity=None,
        aperture_knots=a,continuous_clock=True,differentiable_clock=live)


def test_differentiable_clock_keeps_published_values():
    p,q,zero,opened=inputs()
    p=torch.cat((p[:,:1],p),1)
    q=q[:,:1].expand(-1,4,-1).clone()
    a=p.new_tensor([[0.,-.12,-.31,0.]])
    ordinary=retime(p,q,a,False);live=retime(p,q,a,True)
    assert all(torch.equal(first,second) for first,second in zip(ordinary,live))


def test_aperture_rate_clock_spatial_derivative_matches_difference():
    p,q,zero,opened=inputs()
    angle=p.new_tensor(-.313,requires_grad=True)
    def value(x,live):
        a=torch.stack((x*0,x,x*0))[None]
        return retime(p,q,a,live)[0][0,10,0]
    output=value(angle,True)
    derivative,=torch.autograd.grad(output,angle)
    step=1e-4
    finite=(value(angle.detach()+step,False)-value(angle.detach()-step,False))/(2*step)
    assert derivative>0
    torch.testing.assert_close(derivative,finite,atol=2e-5,rtol=.005)


def test_identical_quaternions_and_stationary_segments_have_finite_gradients():
    p,q,zero,opened=inputs()
    p=p.detach().requires_grad_(True);q=q.detach().requires_grad_(True)
    a=p.new_tensor([[0.,-.313,0.]],requires_grad=True)
    outputs=retime(p,q,a,True)
    loss=outputs[0][:,10].sum()+outputs[1][:,10].sum()+outputs[2][:,10].sum()
    derivatives=torch.autograd.grad(loss,(p,q,a))
    assert all(torch.isfinite(value).all() for value in derivatives)
