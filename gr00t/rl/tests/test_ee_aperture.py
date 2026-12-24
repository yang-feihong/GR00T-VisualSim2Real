"""Offline aperture semantics, phase handoff and original collision regressions."""
from types import SimpleNamespace as NS
import pytest
import torch
from gr00t.rl.auto_open.ee_aperture import (aperture_comfort, single_open_close,
                                             contract_opening, opening_measures)
from gr00t.rl.auto_open.ee_release import release_path_clear, release_aperture_seed


class Lever:
    def gaps(self, rows, model, p, q, angles, **kwargs):
        # A known physical 5cm/rad aperture gap, with owner-specific handles.
        moving=-angles*.05-.020+p[:,0]+rows*.001
        zero=torch.zeros_like(p)
        return moving*0,moving,zero,zero


def fixture(n=2,width=65):
    p=torch.zeros(n,width,3,dtype=torch.float64)
    q=torch.tensor([1.,0.,0.,0.],dtype=p.dtype).expand(n,width,4).clone()
    u=torch.linspace(0,1,width,dtype=p.dtype)[None]
    a=-torch.sin(torch.pi*u).expand(n,-1).clone()
    return p,q,a,torch.arange(n),torch.full((n,),-1.),torch.zeros(n)


def test_comfort_band_is_flat_not_minimum_opening_and_empty_space_is_free():
    p,q,a,rows,opened,closed=fixture()
    p[1,:,0]=1
    seed,band=aperture_comfort(p,q,a,rows,None,Lever(),opened,closed,grasp=False)
    # Away from fixed boundary blending: 6-12mm corresponds to .52-.64 rad.
    assert float(band['low'][0,32])==pytest.approx(-.64,abs=.001)
    assert float(band['high'][0,32])==pytest.approx(-.52,abs=.001)
    for value in [-.63,-.58,-.53]:
        cost=(band['low'][0,32]-value).clamp_min(0)+(value-band['high'][0,32]).clamp_min(0)
        assert cost==0
    assert (band['low'][1,1:-1]==-1).all()
    assert (band['high'][1,1:-1]==0).all()
    assert seed[:,0].tolist()==a[:,0].tolist()
    assert seed[:,-1].tolist()==closed.tolist()


def test_comfort_is_batch_invariant_with_sparse_repeated_scene_owners():
    p,q,a,_,opened,closed=fixture(3)
    rows=torch.tensor([4,1,4])
    seed,band=aperture_comfort(p,q,a,rows,None,Lever(),opened,closed,grasp=False)
    for i in range(3):
        s,b=aperture_comfort(p[i:i+1],q[i:i+1],a[i:i+1],rows[i:i+1],None,Lever(),opened[i:i+1],closed[i:i+1],grasp=False)
        torch.testing.assert_close(seed[i:i+1],s)
        torch.testing.assert_close(band['low'][i:i+1],b['low'])
        torch.testing.assert_close(band['high'][i:i+1],b['high'])


def test_capture_margin_fades_over_final_three_centimeters():
    p,q,a,rows,opened,closed=fixture(1)
    # Move in Y, leaving the synthetic gap unchanged while arc fades.
    p[0,:,1]=torch.linspace(0,.06,65)
    _,band=aperture_comfort(p,q,a,rows,None,Lever(),opened,closed,grasp=True)
    assert band['high'][0,48]>band['high'][0,16]
    assert band['high'][0,-1]==closed[0]


def test_single_cycle_keeps_boundaries_and_prevents_reopening_after_close():
    raw=torch.tensor([[0.,-.6,-.3,-.7,-.2,-.4,0.]])
    v=single_open_close(raw,torch.tensor([0.]),torch.tensor([0.]),torch.tensor([-1.]))[0]
    peak=int(v.argmin())
    assert (v[1:peak+1]<=v[:peak]).all()
    assert (v[peak+1:]>=v[peak:-1]).all()
    assert v[0]==v[-1]==0


def test_stationary_prefix_cannot_restart_initial_contact_grace():
    from gr00t.rl.tests.test_gripper_transit_geometry import model,obstacle,poses
    p,q=poses(55);p[:,:,0]=.005;p[:,21:,0]=torch.linspace(.006,.085,34)
    a=torch.zeros(1,55);length=torch.tensor([55]);rows=torch.tensor([0])
    handle=obstacle([0.,0.,0.]);nonhandle=obstacle([10.,0.,0.])
    assert release_path_clear(model(),handle,nonhandle,rows,p,q,a,length,.02).item()
    assert release_path_clear(model(),handle,handle,rows,p,q,a,length,.02).item()
    recontact=p.clone();recontact[:,45,0]=.005
    assert not release_path_clear(model(),handle,nonhandle,rows,recontact,q,a,length,.02).item()
    slow,sq=poses(155);slow[:,:,0]=.005;slow[:,121:,0]=torch.linspace(.006,.085,34)
    assert not release_path_clear(model(),handle,nonhandle,rows,slow,sq,torch.zeros(1,155),torch.tensor([155]),.02).item()


def test_release_configuration_cells_never_waive_room_or_frame(monkeypatch):
    import gr00t.rl.auto_open.ee_release as module
    p,q,a,rows,opened,closed=fixture(2,9)
    p[:,3:,0]=torch.linspace(.01,.1,6)
    class Geometry:
        def __init__(self,scene,rows,model,a):self.scene=scene;self.a=a
        def initial_contact_screen(self,p,q,allow_escape,initial_pose,**kwargs):
            return p[:,:,0]<=0
        def clear_at_margin(self,p,q,distance,mask):
            # Impossible narrow passage while moving; even removing the handle
            # cannot make a frame collision a valid configuration.
            return p[:,:,0]<=0
    monkeypatch.setattr(module,'GripperTransitGeometry',Geometry)
    band=dict(low=torch.full_like(a,-.7),high=torch.full_like(a,-.5))
    _,found=release_aperture_seed(p,q,a,rows,None,'full','nonhandle',opened,closed,band)
    assert not found.any()




def test_grasp_reserves_future_clearance_from_an_already_open_start():
    raw=torch.tensor([[-.95,0.,-.15,-.40,-.32,-.21]],requires_grad=True)
    v=single_open_close(raw,torch.tensor([-.95]),torch.tensor([-.21]),
                        torch.tensor([-1.0472]),preserve_future=True)
    # Empty space must not make a later 0.4-rad clearance requirement unusable.
    assert v[0,1].item()==pytest.approx(-.4)
    assert (v[0,1:]>=v[0,:-1]).all()
    assert v[0,0]==-.95 and v[0,-1]==-.21
    assert v[0,1:-1].min()>-.95  # no gratuitous full opening
    v[0,1:4].sum().backward()
    assert raw.grad[0,3]>0 and raw.grad.abs().sum()>0


def test_grasp_future_reservation_retains_one_cycle_and_sparse_batch_independence():
    raw=torch.tensor([[0.,-.3,-.2,-.5,-.1,0.],[-.9,0.,-.2,-.4,-.3,-.2]])
    initial=raw[:,0];terminal=raw[:,-1];opened=torch.full((2,),-1.)
    v=single_open_close(raw,initial,terminal,opened,preserve_future=True)
    for i in range(2):
        peak=int(v[i].argmin())
        assert (v[i,1:peak+1]<=v[i,:peak]).all()
        assert (v[i,peak+1:]>=v[i,peak:-1]).all()
        one=single_open_close(raw[i:i+1],initial[i:i+1],terminal[i:i+1],opened[i:i+1],preserve_future=True)
        torch.testing.assert_close(v[i:i+1],one)
    # The release optimizer still requests the original forward convention.
    old=single_open_close(raw,initial,terminal,opened)
    explicit=single_open_close(raw,initial,terminal,opened,preserve_future=False)
    torch.testing.assert_close(old,explicit)


def test_coarse_proposal_aperture_grid_retains_physical_clearance_band():
    p,q,a,rows,opened,closed=fixture(2)
    p[:,:,1]=torch.linspace(0,.08,65)
    fine,fb=aperture_comfort(p,q,a,rows,None,Lever(),opened,closed,grasp=True)
    coarse,cb=aperture_comfort(p,q,a,rows,None,Lever(),opened,closed,grasp=True,grid_size=33)
    # This physical linear fixture can be inverted exactly by both grids.
    torch.testing.assert_close(coarse,fine,atol=1e-7,rtol=0)
    torch.testing.assert_close(cb['low'],fb['low'],atol=1e-7,rtol=0)
    torch.testing.assert_close(cb['high'],fb['high'],atol=1e-7,rtol=0)
    with pytest.raises(ValueError):
        aperture_comfort(p,q,a,rows,None,Lever(),opened,closed,grasp=True,grid_size=1)


def test_initial_contact_comfort_fade_preserves_boundary_and_noncontact():
    p,q,a,rows,opened,closed=fixture(1)
    p[0,:,1]=torch.linspace(0,.12,65)
    old,_=aperture_comfort(p,q,a,rows,None,Lever(),opened,closed,grasp=True)
    faded,_=aperture_comfort(p,q,a,rows,None,Lever(),opened,closed,grasp=True,initial_contact_fade_m=.03)
    assert faded[0,0]==a[0,0] and faded[0,-1]==closed[0]
    assert faded[0,1]>old[0,1]
    torch.testing.assert_close(faded[:,20:],old[:,20:])
    p[:,:,0]=1
    normal,nb=aperture_comfort(p,q,a,rows,None,Lever(),opened,closed,grasp=True)
    same,sb=aperture_comfort(p,q,a,rows,None,Lever(),opened,closed,grasp=True,initial_contact_fade_m=.03)
    assert torch.equal(normal,same)
    assert all(torch.equal(nb[k],sb[k]) for k in ('low','high'))


def test_moving_only_query_matches_full_cad_gap_exactly():
    from gr00t.rl.tests.test_joint_grasp_geometry import robot_model
    from gr00t.rl.auto_open.joint_grasp_lever import LeverSurfaces
    model=robot_model();device=model.pivot.device
    random=torch.rand((2,41,3),generator=torch.Generator().manual_seed(718))*.24-.12
    lever=LeverSurfaces([v.numpy() for v in random],0,device)
    lever.pose=torch.zeros((2,7),device=device,dtype=torch.float64);lever.pose[:,3]=1
    rows=torch.tensor([1,0,1,1,0],device=device)
    p=torch.zeros((5,3),device=device,dtype=torch.float64)
    q=torch.zeros((5,4),device=device,dtype=torch.float64);q[:,0]=1
    angles=torch.linspace(-torch.pi/3,0,5,device=device,dtype=torch.float64)
    both=lever.gaps(rows,model,p,q,angles,maximum_distance=.08)[1]
    only=lever.moving_gap(rows,model,p,q,angles,maximum_distance=.08)
    assert torch.equal(only,both)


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
