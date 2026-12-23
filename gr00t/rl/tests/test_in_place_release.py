"""The joint release curve must finish releasing before horizontal retreat."""
from types import SimpleNamespace as NS
import pytest
import torch


@pytest.fixture(params=['cpu', 'cuda:0'])
def device(request):
    if request.param.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    return request.param


def test_departure_uses_actual_xy_attitude_not_height_peak_or_fixed_fraction(device):
    from gr00t.rl.auto_open.release_constraints import release_departure_sample
    p=torch.zeros(3,21,3,device=device,dtype=torch.float64)
    p[:,:,2]=torch.linspace(1.,.95,21,device=device)
    for row,first in enumerate((5,11,19)):
        p[row,first:,0]=.001
    q=p.new_tensor([1.,0.,0.,0.]).expand(3,21,4).clone()
    length=torch.full((3,),21,device=device,dtype=torch.long)
    assert release_departure_sample(p,q,length).tolist()==[4,10,18]
    # Equivalent quaternion signs and inactive storage cannot start retreat.
    q[:,1::2]*=-1
    assert release_departure_sample(p,q,length).tolist()==[4,10,18]
    p[0,:,:2]=0.;p[0,8:,0]=.1;length[0]=8
    assert release_departure_sample(p,q,length)[0]==7
    q[1,3:]=p.new_tensor([.99995,0.,0.,.0099998])
    assert release_departure_sample(p,q,length)[1]==2


def test_retiming_keeps_constant_command_pose_exact_despite_quaternion_roundoff(device):
    from gr00t.rl.auto_open.grasp_routes import retime_grasp_knots
    p=torch.tensor([[[500.3,22.1,1.],[500.3,22.1,.98],[500.4,22.1,.98]]],device=device,dtype=torch.float64)
    q=p.new_tensor([.9800669,0.,0.,.1986694]).expand(1,3,4).clone()
    q[:,2]=p.new_tensor([.9553365,0.,0.,.2955202])
    a=p.new_tensor([[0.,-.3,0.]])
    rp,rq,ra,length=retime_grasp_knots(p,q,a[:,0],p.new_tensor([-1.]),a[:,-1],
        dt=.02,capacity=256,aperture_knots=a,continuous_clock=True)
    assert torch.equal(rp[:,:8,:2],rp[:,:1,:2].expand(-1,8,-1))
    assert torch.equal(rq[:,:8],rq[:,:1].expand(-1,8,-1))


@pytest.mark.parametrize('differentiable',[False,True])
def test_release_retiming_preserves_free_channels_without_projection(device,differentiable):
    from gr00t.rl.auto_open.joint_route_guidance import JointRouteGuide
    from gr00t.rl.auto_open.grasp_routes import retime_grasp_knots
    from gr00t.rl.auto_open.grasp_connection_search import published_rates_valid
    from gr00t.rl.auto_open.release_constraints import release_departure_sample
    u=torch.linspace(0,1,33,device=device,dtype=torch.float64)
    p=torch.stack((.08*(u-.1).clamp_min(0),u*0,1.-.025*torch.sin(u*torch.pi)),-1)[None].requires_grad_()
    turn=.1*(u-.2).clamp_min(0)
    q=torch.stack(((turn/2).cos(),u*0,u*0,(turn/2).sin()),-1)[None].requires_grad_()
    # Peak after departure and nonmonotone opening prefix remain free inputs.
    a=(-.4*torch.sin(u*torch.pi).square())[None].requires_grad_()
    options=dict(dt=.02,capacity=None,aperture_knots=a,continuous_clock=True,differentiable_clock=differentiable)
    boundary=release_departure_sample(p,q,torch.full((len(p),),p.shape[1],device=p.device,dtype=torch.long))
    expected=retime_grasp_knots(p,q,a[:,0],p.new_tensor([-1.]),a[:,-1],command_boundary=boundary,**options)
    guide=NS(in_place_release=True)
    result=JointRouteGuide.retime(guide,p,q,a[:,0],p.new_tensor([-1.]),a[:,-1],**options)
    for actual,reference in zip(result,expected):
        torch.testing.assert_close(actual,reference,rtol=0,atol=0)
    rp,rq,ra,length=result
    assert torch.equal(guide.release_phase_samples,release_departure_sample(rp,rq,length))
    assert guide.release_phase_samples[0] < ra[0].argmin()
    assert published_rates_valid(rp,rq,ra,length,dt=.02).all()
    if differentiable:
        (rp[:,:,2].sum()+rq[:,:,3].sum()+ra.sum()).backward()
        assert all(torch.isfinite(v.grad).all() for v in (p,q,a))
        assert p.grad[:,:,2].abs().sum()>0


def test_release_join_is_published_before_outgoing_motion(device):
    from gr00t.rl.auto_open.joint_route_guidance import JointRouteGuide
    p=torch.tensor([[[.3,.2,1.],[.3,.2,.983],[.4,.2,.983]]],device=device,dtype=torch.float64)
    q=p.new_tensor([1.,0.,0.,0.]).expand(1,3,4)
    a=p.new_tensor([[0.,-.21,0.]])
    guide=NS(in_place_release=True)
    rp,rq,ra,length=JointRouteGuide.retime(guide,p,q,a[:,0],p.new_tensor([-1.]),a[:,-1],
        dt=.02,capacity=256,aperture_knots=a,continuous_clock=True)
    at=guide.release_phase_samples[0]
    assert torch.equal(rp[0,at],p[0,1].float().double())
    assert ra[0,at]==a[0,1].float().double()


def test_certificate_rejects_contact_and_early_retreat_with_sparse_owners(device,monkeypatch):
    from gr00t.rl.auto_open.release_constraints import release_constraint_counts
    from gr00t.rl.tests.test_gripper_transit_geometry import model,obstacle
    from gr00t.rl.auto_open import gripper_soft_region,gripper_transit_geometry
    original_geometry=gripper_transit_geometry.GripperTransitGeometry
    # Preserve the real original-mesh collision query while adapting this
    # simple box fixture to the structured target-scene API.
    monkeypatch.setattr(gripper_soft_region,'soft_scene',lambda source,*args:
        NS(room=None,mesh_groups=[(2,'target')],box_groups=[],direct=source))
    monkeypatch.setattr(gripper_transit_geometry,'GripperTransitGeometry',lambda source,*args:
        original_geometry(source.direct,*args))
    monkeypatch.setattr(gripper_soft_region,'GripperSoftRegion',lambda *args:
        NS(distance_active=lambda p,q,a,length:torch.ones_like(a)))
    hand=model()
    for name in ('fixed_box_corners','moving_box_corners','pivot'):
        setattr(hand,name,getattr(hand,name).to(device))
    scene=obstacle([0.,0.,0.])
    scene.centers=scene.centers.to(device).expand(4,-1,-1).clone()
    scene.centers[2]=100.
    scene.axes=scene.axes.to(device).expand(4,-1,-1,-1).clone()
    scene.half=scene.half.to(device).expand(4,-1,-1).clone()
    p=torch.zeros(2,5,3,device=device,dtype=torch.float64)
    p[:,3:,0]=.1;p[:,1,2]=.005
    q=p.new_tensor([1.,0.,0.,0.]).expand(2,5,-1).clone()
    a=p.new_tensor([0.,-.1,-.2,-.1,0.]).expand(2,-1).clone()
    length=torch.full((2,),5,device=device,dtype=torch.long)
    guide=NS(scene=scene,rows=torch.arange(4,device=device),model=hand,lever=NS(handle_body_index=2),
             release_phase_samples=torch.full((4,),2,device=device,dtype=torch.long))
    owners=torch.tensor([2,0],device=device)
    count=release_constraint_counts(guide,p,q,a,length,owners=owners)
    assert count.tolist()==[0,1]  # Z motion is legal; inherited contact is not.
    p[1,2,2]=.02  # Clear at release; contact again during retreat is forbidden.
    assert release_constraint_counts(guide,p,q,a,length,owners=owners)[1]==0
    p[1,4]=0.
    # Latest specification requires contact-free transit in either direction;
    # a terminal-contact exemption cannot bypass this phase requirement.
    assert release_constraint_counts(guide,p,q,a,length,owners=owners)[1]>0
    a[0]=a.new_tensor([0.,-.1,-.05,-.3,0.])
    assert release_constraint_counts(guide,p,q,a,length,owners=owners)[0]==0
    p[0,1,0]=.001
    assert release_constraint_counts(guide,p,q,a,length,owners=owners)[0]>0


def test_panel_prefix_exemption_does_not_exempt_retreat_or_restart_grace(device):
    from gr00t.rl.auto_open.gripper_transit_geometry import GripperTransitGeometry
    from gr00t.rl.tests.test_gripper_transit_geometry import model,obstacle
    hand=model()
    for name in ('fixed_box_corners','moving_box_corners','pivot'):
        setattr(hand,name,getattr(hand,name).to(device))
    scene=obstacle([0.,0.,0.])
    for name in ('centers','axes','half'):
        setattr(scene,name,getattr(scene,name).to(device))
    rows=torch.tensor([0],device=device)
    p=torch.zeros(1,5,3,device=device,dtype=torch.float64)
    q=p.new_tensor([1.,0.,0.,0.]).expand(1,5,-1)
    g=GripperTransitGeometry(scene,rows,hand,p.new_zeros(1,5))
    length=rows+5;allow=rows==0;handoff=rows+2
    p[0,0,2]=.04;p[0,3:,2]=.04
    assert not g.departure_clear(p,q,length,.02,allow).item()
    assert g.departure_clear(p,q,length,.02,allow,ignored_prefix=handoff).item()
    p[0,3,2]=0.
    assert not g.departure_clear(p,q,length,.02,allow,ignored_prefix=handoff).item()
    # Real initial contact retains the original absolute clock. An ignored
    # clear sample cannot manufacture separation; nor can it renew the grace.
    p[0,0,2]=0.;p[0,1,2]=.04;p[0,2,2]=0.;p[0,3:,2]=.04
    assert g.departure_clear(p,q,length,.2,allow,ignored_prefix=rows+1).item()
    assert not g.departure_clear(p,q,length,.6,allow,ignored_prefix=rows+1).item()
    assert g.departure_clear(p,q,length,.6,allow,ignored_prefix=handoff).item()


def test_only_named_panel_is_partitioned_out_of_release_checks():
    from gr00t.rl.auto_open.release_constraints import departure_checks
    scene=NS(mesh_groups=[(4,'panel'),(7,'handle'),(9,'frame')],
             box_groups=[(4,'panel_box'),(11,'room_box')],room='room')
    nonhandle=NS(mesh_groups=[(4,'panel'),(9,'frame')],
                box_groups=scene.box_groups,room='room')
    h=torch.tensor([12,23])
    checks=departure_checks(scene,nonhandle,panel_index=4,handoff=h)
    assert checks[0][0].mesh_groups==[(7,'handle'),(9,'frame')]
    assert checks[1][0].mesh_groups==[(9,'frame')]
    assert checks[0][0].box_groups==[(11,'room_box')]
    assert checks[0][0].room=='room' and checks[0][2] is None
    for subset,_,ignored in checks[2:]:
        assert subset.mesh_groups==[(4,'panel')]
        assert subset.box_groups==[(4,'panel_box')]
        assert subset.room is None and ignored is h
    assert len(scene.mesh_groups)==3  # Source scene is unchanged.
