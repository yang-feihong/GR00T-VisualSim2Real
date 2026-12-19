"""Physical start neighborhoods must survive convex-piece contact migration."""
import pytest
import torch
from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture


def corners(gaps, y=None):
    gaps=torch.as_tensor(gaps,dtype=torch.float64)
    signs=gaps.new_tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    center=torch.zeros((*gaps.shape,3),dtype=gaps.dtype)
    center[...,0]=gaps+.001
    if y is not None:center[...,1]=torch.as_tensor(y)
    return center[...,None,:]+.001*signs


class Planes:
    contact_part_bodies=torch.tensor([0,0])
    def __init__(self, actual=None):self.actual=actual
    def contact_start_corners(self, rows):
        return None if self.actual is None else self.actual[rows]
    def clear_pairs(self, rows, boxes, margin):
        near=boxes[...,0].amin(-1)>torch.as_tensor(margin)
        far=boxes[...,1].amax(-1)<1.-torch.as_tensor(margin)
        pairs=torch.stack((near,far),-1)
        return pairs,torch.isfinite(boxes).all((-1,-2))


def run(scene, poses, *, dt=.02, margin=0.):
    rows=torch.tensor([0]);history=SceneContactDeparture(scene,rows,poses[:,0],margin,poses.shape[1])
    for t in range(poses.shape[1]):history.observe(rows,torch.tensor([t]),poses[:,t],margin,dt)
    return history.sample_acceptance(torch.tensor([poses.shape[1]]),dt)


def test_adjacent_fixed_parts_can_transfer_contact_before_region_separates():
    # First part clears, then contacts again while its adjacent part still
    # carries the ORIGINAL local contact. This is not region recontact.
    path=torch.stack([corners([[-.002,.0006]]),corners([[.006,-.001]]),
                      corners([[-.00002,-.0005]]),corners([[.010,.010]])],1)
    assert run(Planes(),path).all()


def test_region_recontact_after_whole_region_separation_is_rejected():
    path=torch.stack([corners([[-.002,.0006]]),corners([[.010,.010]]),
                      corners([[-.00002,-.0005]]),corners([[.010,.010]])],1)
    assert not run(Planes(),path).all()


def test_measured_aperture_contact_not_lost_at_commanded_start():
    actual=corners([[-.002,.001963]])
    path=torch.stack([corners([[-.001,.003307]]),corners([[-.0005,.002991]]),
                      corners([[.010,.010]])],1)
    assert run(Planes(actual),path,margin=.003).all()


def test_new_obstacle_cannot_inherit_existing_plane_contact():
    path=torch.stack([corners([[-.002,.0006]]),corners([[-.001,-.001]],y=[1.1,1.1]),
                      corners([[.010,.010]])],1)
    assert not run(Planes(),path).all()


def test_far_component_of_same_rigid_body_does_not_join_local_region():
    path=torch.stack([corners([[-.002,.0006]],y=[0.,.1]),
                      corners([[-.001,.010]],y=[0.,.1]),
                      corners([[-.001,-.001]],y=[0.,.1]),
                      corners([[.010,.010]],y=[0.,.1])],1)
    assert not run(Planes(),path).all()


def test_one_second_deadline_is_not_renewed_by_part_transfer():
    path=torch.stack([corners([[-.002,.0006]]),corners([[.006,-.001]]),
                      corners([[-.00002,-.0005]]),corners([[.010,.010]])],1)
    assert not run(Planes(),path,dt=.5).all()


def test_distinct_physical_bodies_keep_separate_separation_histories():
    scene=Planes();scene.contact_part_bodies=torch.tensor([0,1])
    path=torch.stack([corners([[-.002,.0006]]),corners([[.010,-.001]]),
                      corners([[-.001,-.001]]),corners([[.010,.010]])],1)
    assert not run(scene,path).all()


def test_measured_scalar_contact_is_not_ended_by_virtual_first_reference():
    from gr00t.rl.robot_control.path_acceptance import contact_departure
    gap=torch.tensor([[.001,-.0001,.007]])
    mask=torch.ones_like(gap,dtype=torch.bool)
    assert not contact_departure(gap,mask,.02,endpoint_clearance_m=.006).item()
    assert contact_departure(gap,mask,.02,endpoint_clearance_m=.006,
                             initial_gaps=torch.tensor([-.002])).item()


def test_scalar_separation_tolerance_avoids_one_small_clearance_blip():
    from gr00t.rl.robot_control.path_acceptance import contact_departure
    gap=torch.tensor([[-.002,.0001,-.0001,.007]])
    assert contact_departure(gap,torch.ones_like(gap,dtype=torch.bool),.02,
                             endpoint_clearance_m=.006).item()


def test_analytic_parts_share_regions_without_borrowing_from_new_obstacle():
    from gr00t.rl.robot_control.contact_regions import regional_contact_departure
    gap=torch.tensor([[[[-.002,.1],[.0006,.1]],[[.006,.1],[-.001,.1]],
                       [[-.00002,.1],[-.0005,.1]],[[.010,.1],[.010,.1]]]])
    mask=torch.ones(1,4,dtype=torch.bool)
    start=corners([[-.002,.0006]])
    assert regional_contact_departure(gap,start,torch.tensor([0,0]),mask,.02).item()
    gap[0,1,0,1]=-.0001
    assert not regional_contact_departure(gap,start,torch.tensor([0,0]),mask,.02).item()


def test_original_plane_id_does_not_exempt_contact_elsewhere_on_large_plane():
    path=torch.stack([corners([[-.002,.0006]]),
                      corners([[-.002,-.001]],y=[.1,.1]),
                      corners([[.010,.010]],y=[.1,.1])],1)
    assert not run(Planes(),path).all()


def test_explicit_arrival_contact_keeps_its_existing_reverse_time_rule():
    scene=Planes()
    path=torch.stack([corners([[-.002,.0006]]),corners([[.01,.01]],y=[.1,.1]),
                      corners([[.01,.01]],y=[.99,.99]),corners([[.01,.01]],y=[1.,1.])],1)
    rows=torch.tensor([0]);h=SceneContactDeparture(scene,rows,path[:,0],0.,4,
                                                  terminal_corners=path[:,-1])
    for t in range(4):h.observe(rows,torch.tensor([t]),path[:,t],0.,.02)
    assert h.finish(torch.tensor([4]),.02).item()


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_batched_regions_keep_owner_masks_and_spatial_histories_independent(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    valid=torch.stack([corners([[-.002,.0006]]),corners([[.006,-.001]]),
                       corners([[-.00002,-.0005]]),corners([[.010,.010]])],1)
    paths=valid.expand(4,-1,-1,-1,-1).clone().to(device)
    paths[1,1:,:, :,1]+=.1
    paths[3,1]=corners([[.010,.010]]).to(device)[0]
    scene=Planes();rows=torch.arange(4,device=device)
    h=SceneContactDeparture(scene,rows,paths[:,0],0.,4,
                            allow_escape=torch.tensor([True,True,False,True],device=device))
    for t in range(4):h.observe(rows,torch.full_like(rows,t),paths[:,t],0.,.02)
    assert h.finish(torch.full_like(rows,4),.02).tolist()==[True,False,False,False]


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_pull_visibility_proposal_can_leave_real_start_but_not_cross_new_obstacle(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from gr00t.rl.auto_open.pull_entry_gpu import _polygon_halfspaces,_visible
    def box(x0,x1):
        return torch.tensor([[[x0,-.1],[x1,-.1],[x1,.1],[x0,.1]]],device=device,dtype=torch.float64)
    start=torch.tensor([[[0.,0.]]],device=device,dtype=torch.float64)
    end=torch.tensor([[[.5,0.]]],device=device,dtype=torch.float64)
    initial=[_polygon_halfspaces(box(-.05,.05))]
    assert not _visible(start,end,initial).item()
    assert _visible(start,end,initial,allow_start_contacts=True).item()
    extra=initial+[_polygon_halfspaces(box(.2,.3))]
    assert not _visible(start,end,extra,allow_start_contacts=True).item()


def test_separation_hysteresis_does_not_turn_clear_neighborhood_into_collision():
    # Confirm separation, then return near the surface without contacting it.
    # Hysteresis controls grace termination, never the collision predicate.
    path=torch.stack([corners([[-.002,.0006]]),corners([[.010,.010]]),
                      corners([[.0008,.0010]]),corners([[.010,.010]])],1)
    assert run(Planes(),path).all()


def test_actual_contact_alone_seeds_grace_when_command_first_sample_is_clear():
    actual=corners([[.010,.001963]])
    path=torch.stack([corners([[.010,.003307]]),corners([[.012,.002991]]),
                      corners([[.020,.010]])],1)
    assert run(Planes(actual),path,margin=.003).all()


class SplitPlane:
    """Two touching authored pieces; the second is clear at the start."""
    contact_part_bodies=torch.tensor([0])
    def __init__(self, *, same_body=True, known=True):
        self.same_body,self.known=same_body,known
    def contact_obstacle_bounds(self, rows):
        return torch.tensor([[[[-1.,-1.,-1.],[0.,0.,1.]],
                              [[-1.,0.,-1.],[0.,1.,1.]]]],device=rows.device).expand(len(rows),-1,-1,-1)
    def contact_obstacle_bodies(self, rows):
        if not self.known:return None
        return torch.tensor([[0,0 if self.same_body else 1]],device=rows.device).expand(len(rows),-1)
    def clear_pairs(self, rows, boxes, margin):
        xclear=boxes[...,0].amin(-1)>margin
        left=xclear|(boxes[...,1].amin(-1)>margin)
        right=xclear|(boxes[...,1].amax(-1)<-margin)
        return torch.stack((left,right),-1),torch.isfinite(boxes).all((-1,-2))


def split_path():
    return torch.stack([corners([[-.002]],y=[-.0041]),
                        corners([[-.001]],y=[-.0005]),
                        corners([[.010]],y=[-.0005])],1)


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_unseeded_neighbor_piece_inherits_frozen_physical_region(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    path=split_path().to(device);rows=torch.tensor([0],device=device)
    scene=SplitPlane();raw,_=scene.clear_pairs(rows,path[:,0],.003)
    assert raw.tolist()==[[[False,True]]]
    h=SceneContactDeparture(scene,rows,path[:,0],.003,3)
    assert h.regions.indices[0,0]==h.regions.indices[0,1]>=0
    for t in range(3):h.observe(rows,torch.full_like(rows,t),path[:,t],.003,.02)
    assert h.finish(torch.tensor([3],device=device),.02).item()


@pytest.mark.parametrize('same_body,known',[(False,True),(True,False)])
def test_touching_new_or_unidentified_obstacle_cannot_borrow_region(same_body,known):
    assert not run(SplitPlane(same_body=same_body,known=known),split_path(),margin=.003).all()


@pytest.mark.parametrize('change',['recontact','deadline','outside','endpoint'])
def test_migrated_pair_keeps_departure_history_and_clear_destination(change):
    path=split_path();dt=.02
    if change=='recontact':path=torch.cat((path,path[:,1:2],path[:,-1:]),1)
    if change=='deadline':dt=1.
    if change=='outside':path[:,1,:,:,1]+=.05
    if change=='endpoint':path=path[:,:2]
    assert not run(SplitPlane(),path,dt=dt,margin=.003).all()


def test_expanded_membership_does_not_grow_initial_patch_or_chain_to_distant_piece():
    from gr00t.rl.robot_control.contact_regions import InitialContactRegions
    start=corners([[-.002]],y=[-.0041]);bounds=SplitPlane().contact_obstacle_bounds(torch.tensor([0]))
    bounds=torch.cat((bounds,torch.tensor([[[[-1.,.05,-1.],[0.,1.,1.]]]])),1)
    regions=InitialContactRegions(torch.tensor([[[True,False,False]]]),start,torch.tensor([0]),
                                  bounds,obstacle_bodies=torch.zeros(1,3,dtype=torch.long))
    assert regions.allowed.tolist()==[[True,True,False]]
    # The seed alone defines this bound; adding a neighbor must not enlarge it.
    assert regions.patch_high[0,0,1]<.001


def test_unseeded_other_moving_body_cannot_join_and_ambiguous_regions_stay_separate():
    from gr00t.rl.robot_control.contact_regions import InitialContactRegions
    start=corners([[-.002,.004]])
    region=InitialContactRegions(torch.tensor([[[True],[False]]]),start,torch.tensor([0,1]))
    assert region.allowed.tolist()==[[True,False]]
    start=corners([[-.002,.01,-.002]],y=[-.02,0.,.02])
    start[:,1,:,1]*=30  # Broad carrier overlaps two distinct frozen patches.
    region=InitialContactRegions(torch.tensor([[[True],[False],[True]]]),start,torch.tensor([0,0,0]))
    assert region.indices[0,0]!=region.indices[0,2]
    assert region.allowed.tolist()==[[True,False,True]]


def test_physical_obstacle_ids_follow_pair_order_through_owner_and_distance_wrappers():
    from types import SimpleNamespace as NS
    from gr00t.rl.robot_control.contact_regions import authored_obstacle_bodies,authored_obstacle_bounds
    from gr00t.rl.robot_control.scene_collision import BoxSceneCollision,SelectedScene,DistanceScene
    centers=torch.zeros(2,1,3);axes=torch.eye(3)[None,None].expand(2,1,-1,-1);half=torch.ones(2,1,3)
    room=BoxSceneCollision(centers,axes,half)
    body=torch.zeros(2,10,7);body[...,3]=1
    scene=NS(room=room,body=body,mesh_groups=[],
             box_groups=[(4,centers.expand(-1,2,-1),axes.expand(-1,2,-1,-1),half.expand(-1,2,-1)),
                         (9,centers,axes,half),(4,centers,axes,half)])
    selected=SelectedScene(DistanceScene(scene),torch.tensor([1,0,1]))
    rows=torch.arange(3)
    ids=authored_obstacle_bodies(selected,rows)
    assert ids.tolist()==[[0,5,5,10,5]]*3
    assert authored_obstacle_bounds(selected,rows).shape==(3,5,2,3)


def test_boundary_screen_is_conservative_and_never_replaces_history():
    generator=torch.Generator().manual_seed(914)
    n,t=32,9
    gaps=torch.rand(n,t,2,generator=generator,dtype=torch.float64)*.03-.003
    gaps[:8]=torch.linspace(-.002,.02,t)[None,:,None]
    gaps[8:16]=torch.linspace(.02,-.002,t)[None,:,None]
    path=corners(gaps);rows=torch.arange(n)
    history=SceneContactDeparture(Planes(),rows,path[:,0],0.,t,
        terminal_corners=path[:,-1],allow_arrival=torch.ones(n,dtype=torch.bool))
    for k in range(t):history.observe(rows,torch.full((n,),k),path[:,k],0.,.2)
    dense=history.sample_acceptance(torch.full((n,),t),.2)
    assert dense.all(-1).sum()>=8
    for k in (0,2,4,6,8):
        screen=history.screen(rows,path[:,k],0.,torch.full((n,),k*.2),remaining_s=torch.full((n,),(t-1-k)*.2))
        assert not ((~screen)&dense.all(-1)).any()
    # Initial contact grace does not cover a different obstacle, even in a screen.
    initial=corners([[-.002,.0006]])
    h=SceneContactDeparture(Planes(),torch.tensor([0]),initial,0.,4)
    new=corners([[-.001,-.001]],y=[1.1,1.1])
    assert not h.screen(torch.tensor([0]),new,0.,torch.tensor([.1])).item()
