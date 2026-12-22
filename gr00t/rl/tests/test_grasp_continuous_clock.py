"""Rate-bound continuous timing is independent of geometric subdivision count."""
import torch
from gr00t.rl.auto_open.grasp_routes import retime_grasp_knots


def test_continuous_clock_does_not_turn_dense_short_knots_into_wait_ticks():
    outputs=[]
    for width in [2,9,65,129]:
        u=torch.linspace(0,1,width,dtype=torch.float64)
        p=torch.zeros(1,width,3,dtype=torch.float64);p[0,:,0]=u*.04
        q=p.new_tensor([1.,0.,0.,0.]).expand(1,width,4).clone()
        angles=(-.2*u)[None]
        v=retime_grasp_knots(p,q,p.new_zeros(1),p.new_full((1,),-1.),p.new_full((1,),-.2),dt=.02,capacity=128,aperture_knots=angles,continuous_clock=True)
        pp,qq,a,length=v;count=int(length[0]);assert count in [21,22]
        assert (pp[0,:count].diff(dim=0).norm(dim=-1)<=.00200001).all()
        assert (a[0,:count].diff().abs()<=.0100001).all()
        assert torch.equal(pp[0,0],p[0,0].float().double())
        assert torch.equal(pp[0,count-1],p[0,-1].float().double())
        assert torch.equal(a[0,:1],p.new_zeros(1))
        outputs.append(pp[0,:21])
    for p in outputs[1:]:torch.testing.assert_close(p,outputs[0],atol=1e-8,rtol=0)


def test_identical_rounded_quaternion_does_not_create_fictitious_rotation_ticks():
    q=torch.tensor([.007744109258,.000453999994,.999969899654,-.000003515932],dtype=torch.float32).double().expand(1,65,4).clone()
    p=torch.zeros(1,65,3,dtype=torch.float64)
    a=p.new_full((1,65),-.1)
    pp,qq,aa,length=retime_grasp_knots(p,q,a[:,0],p.new_full((1,),-1.),a[:,-1],dt=.02,capacity=128,aperture_knots=a,continuous_clock=True)
    assert length.item()==1
    assert torch.equal(qq[0,0],q[0,0].float().double())
    assert aa[0,0]==a[0,0].float().double()


def test_final_fk_publication_rate_guard_checks_rotation_and_active_length():
    from gr00t.rl.auto_open.grasp_connection_search import published_rates_valid
    p=torch.zeros((2,3,3),dtype=torch.float64)
    theta=torch.tensor([[0.,.02515,1.],[0.,.0249,1.]],dtype=torch.float64)
    q=torch.zeros((2,3,4),dtype=torch.float64)
    q[...,0]=torch.cos(theta/2);q[...,3]=torch.sin(theta/2)
    a=torch.zeros((2,3),dtype=torch.float64)
    assert published_rates_valid(p,q,a,torch.tensor([2,2]),dt=.02).tolist()==[False,True]


def test_open_and_close_share_point8_publication_and_time_estimate():
    from gr00t.rl.auto_open.joint_route_guidance import smooth_execution_seconds
    # A stationary 0.8 rad opening or closing must take one second, rather
    # than the 1.6 seconds caused by the stale 0.5 rad/s internal cap.
    p=torch.zeros(2,2,3,dtype=torch.float64)
    q=p.new_tensor([1.,0.,0.,0.]).expand(2,2,4).clone()
    a=p.new_tensor([[0.,-.8],[-.8,0.]])
    torch.testing.assert_close(smooth_execution_seconds(p,q,a,.02),p.new_ones(2))
    pp,qq,aa,length=retime_grasp_knots(p,q,a[:,0],p.new_full((2,),-1.),a[:,-1],
        dt=.02,capacity=128,aperture_knots=a,continuous_clock=True)
    durations=(length-1)*.02
    assert ((durations>=.9999)&(durations<=1.04)).all()
    active=torch.arange(aa.shape[1]-1)[None]<(length-1)[:,None]
    steps=torch.where(active,aa.diff(dim=1).abs(),0.)
    assert (steps<=.016001).all()
    assert (steps.amax(-1)>.015).all()
    from gr00t.rl.auto_open.grasp_connection_search import published_rates_valid
    assert published_rates_valid(pp,qq,aa,length,dt=.02).all()


def test_final_rate_check_accepts_point8_in_both_directions_and_rejects_excess():
    from gr00t.rl.auto_open.grasp_connection_search import published_rates_valid
    p=torch.zeros(4,2,3,dtype=torch.float64)
    q=p.new_tensor([1.,0.,0.,0.]).expand(4,2,4).clone()
    a=p.new_tensor([[0.,-.016],[-.016,0.],[0.,-.0162],[-.0162,0.]])
    assert published_rates_valid(p,q,a,torch.full((4,),2),dt=.02).tolist()==[True,True,False,False]
