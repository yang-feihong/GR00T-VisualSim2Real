"""A fixed goal admits its final approach, never unrelated interior collisions."""
from gr00t.rl.auto_open import gripper_soft_region
from types import SimpleNamespace as NS
import pytest
import torch


@pytest.fixture(params=['cpu','cuda'])
def device(request):
    if request.param=='cuda' and not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    return request.param


def poses(device, widths=6):
    p=torch.zeros(1,widths,3,device=device,dtype=torch.float64)
    p[0,:,0]=torch.linspace(0,.1,widths,device=device)
    q=p.new_tensor([1.,0.,0.,0.]).expand(1,widths,4).clone()
    return p,q,torch.tensor([widths],device=device)


@pytest.mark.parametrize('extra_collision', [False,True])
def test_terminal_contact_is_allowed_but_unrelated_collision_is_not(device,extra_collision):
    from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture
    # Two obstacle identities. Only the first is present at the accepted goal.
    pair=torch.ones(1,5,2,device=device,dtype=torch.bool)
    pair[0,3:,0]=False
    if extra_collision: pair[0,3,1]=False
    def query(rows,boxes,margin):
        sample=boxes[:,0,0,0].long()
        return pair[rows,sample,None],torch.ones(len(rows),1,device=device,dtype=torch.bool)
    scene=NS(clear_pairs=query)
    boxes=torch.zeros(1,5,1,8,3,device=device);boxes[0,:,0,:,0]=torch.arange(5,device=device)[:,None]
    rows=torch.tensor([0],device=device)
    history=SceneContactDeparture(scene,rows,boxes[:,0],.003,5,terminal_corners=boxes[:,-1])
    history.observe(rows.expand(5),torch.arange(5,device=device),boxes[0],.003,.2)
    assert history.finish(torch.tensor([5],device=device),.2).item() is (not extra_collision)


def test_terminal_contact_cannot_exempt_an_earlier_collision_then_separation(device):
    from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture
    pair=torch.tensor([True,False,True,False,False],device=device)
    def query(rows,boxes,margin):
        return pair[boxes[:,0,0,0].long(),None,None],torch.ones(len(rows),1,device=device,dtype=torch.bool)
    boxes=torch.zeros(1,5,1,8,3,device=device);boxes[0,:,0,:,0]=torch.arange(5,device=device)[:,None]
    rows=torch.tensor([0],device=device)
    history=SceneContactDeparture(NS(clear_pairs=query),rows,boxes[:,0],.003,5,terminal_corners=boxes[:,-1])
    history.observe(rows.expand(5),torch.arange(5,device=device),boxes[0],.003,.2)
    result=history.sample_acceptance(torch.tensor([5],device=device),.2)
    assert not result[0,1] and result[0,3:].all()


@pytest.mark.parametrize('bad_middle', [False,True])
def test_goal_ik_residual_does_not_reject_arrival_but_middle_still_checked(device,monkeypatch,bad_middle):
    from gr00t.rl.robot_control import pose_planning as module
    p,q,length=poses(device)
    def inverse(pp,qq,*args,**kwargs):
        error=pp.new_zeros(*pp.shape)
        # Endpoint 10mm residual; penultimate command inherits up to 6mm.
        error[0,-1,0]=.010;error[0,-2,0]=.005
        if bad_middle: error[0,1,0]=.008
        return NS(position_error=error,orientation_error=torch.zeros_like(pp),
                  arm_joint_positions=pp.new_zeros(1,pp.shape[1],6))
    monkeypatch.setattr(module,'solve_pose_grid',inverse)
    mask=torch.arange(p.shape[1],device=device)[None]<length[:,None]-1
    good,_=module.validate_pose_path(p,q,length,p.new_zeros(1,13),p.new_zeros(1,6),p.new_tensor([[-3.,3.]]*6),
        checked_mask=mask,start_residual_fade_m=.05,terminal_residual_fade_m=.05)
    assert good.item() is (not bad_middle)
    strict,_=module.validate_pose_path(p,q,length,p.new_zeros(1,13),p.new_zeros(1,6),p.new_tensor([[-3.,3.]]*6),checked_mask=mask)
    assert not strict.item()


@pytest.mark.parametrize('bad_middle',[False,True])
def test_goal_handle_penetration_is_a_boundary_not_an_admission(device,monkeypatch,bad_middle):
    from gr00t.rl.auto_open import joint_grasp as module
    p,q,length=poses(device);a=p.new_zeros(p.shape[:2]);rows=torch.tensor([0],device=device)
    def values(pp):
        gap=pp.new_zeros(pp.shape[:-1]);x=pp[...,0]
        gap=torch.where(x>.09,-.001,gap)
        gap=torch.where((x>.07)&(x<.09),-.00055,gap)
        if bad_middle: gap=torch.where((x>.01)&(x<.03),-.002,gap)
        return gap
    def gaps(rows,model,pp,qq,aa,**kwargs):
        gap=values(pp);normal=torch.zeros_like(pp)
        return gap,gap,normal,normal
    def geometry(model,scene,rows,pp,qq,aa,*args,query_mask,**kwargs):
        gap=values(pp);clear=(gap>=-.0005)|~query_mask
        return clear,dict(scene_clear=torch.ones_like(clear),fixed_gap=gap,moving_gap=gap)
    monkeypatch.setattr(module,'trajectory_geometry',geometry)
    mask=torch.arange(p.shape[1],device=device)[None]<length[:,None]-1
    good,_=module.grasp_route_geometry(None,NS(),rows,p,q,a,p[:,0],p[:,0],p.new_ones(1),p.new_ones(1),length,.02,
        lever=NS(gaps=gaps),query_mask=mask)
    assert good.all().item() is (not bad_middle)
    assert good[0,-2:].all()




@pytest.mark.parametrize('dt',[.2,.6])
def test_terminal_scene_allowance_is_bounded_in_time_with_ragged_paths(device,dt):
    from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture
    pair=torch.ones(2,6,1,device=device,dtype=torch.bool)
    pair[0,3:]=False;pair[1,1:4]=False
    def query(rows,boxes,margin):
        times=boxes[:,0,0,0].long()
        return pair[rows,times,None],torch.ones(len(rows),1,device=device,dtype=torch.bool)
    boxes=torch.zeros(2,6,1,8,3,device=device);boxes[:,:,:, :,0]=torch.arange(6,device=device)[None,:,None,None]
    rows=torch.arange(2,device=device);length=torch.tensor([6,4],device=device)
    history=SceneContactDeparture(NS(clear_pairs=query),rows,boxes[:,0],.003,6,
        terminal_corners=boxes[rows,length-1])
    own,time=torch.where(torch.arange(6,device=device)[None]<length[:,None])
    history.observe(own,time,boxes[own,time],.003,dt)
    okay=history.sample_acceptance(length,dt)
    assert okay[0,3].item() is (dt==.2)
    assert okay[1,1].item() is (dt==.2)


@pytest.mark.parametrize('new_obstacle',[False,True])
def test_grasp_scene_gate_connects_to_fixed_colliding_goal(device,monkeypatch,new_obstacle):
    from gr00t.rl.auto_open import joint_grasp as module
    p,q,length=poses(device,5);a=p.new_zeros(1,5);rows=torch.tensor([0],device=device)
    pair=torch.ones(5,2,device=device,dtype=torch.bool);pair[3:,0]=False
    if new_obstacle:pair[3,1]=False
    def boxes(model,pp,qq,aa):
        return pp[...,None,None,:].expand(*pp.shape[:-1],1,8,3)
    def samples(pp):return (pp[...,0]*40).round().long()
    def clear(rows,bb,margin):return pair[samples(bb[:,0,0])].all(-1)[:,None]
    scene=NS(clear=clear,clear_pairs=lambda rows,bb,margin:(
        pair[samples(bb[:,0,0]),None],torch.ones(len(rows),1,device=device,dtype=torch.bool)))
    def raw(model,scene,rows,pp,qq,aa,*args,query_mask,**kwargs):
        clear=pair[samples(pp)].all(-1)
        return clear|~query_mask,dict(scene_clear=clear,fixed_gap=torch.zeros_like(aa),moving_gap=torch.zeros_like(aa))
    monkeypatch.setattr(module,'trajectory_geometry',raw)
    monkeypatch.setattr(module,'world_boxes',boxes)
    monkeypatch.setattr(module,'original_hand_scene',lambda model,scene:scene)
    mask=torch.tensor([[True,True,True,True,False]],device=device)
    good,_=module.grasp_route_geometry(None,scene,rows,p,q,a,p[:,0],p[:,0],p.new_ones(1),p.new_ones(1),length,.2,
        lever=None,query_mask=mask)
    assert good.all().item() is (not new_obstacle)
    assert good[0,-1]  # Its collision is a boundary reference, never a veto.


@pytest.mark.parametrize('bad', ['none', 'recontact', 'other_jaw', 'overstay'])
def test_initial_handle_contact_gets_departure_grace_without_hiding_new_contact(device,monkeypatch,bad):
    from gr00t.rl.auto_open import joint_grasp as module
    p,q,length=poses(device,7);a=p.new_zeros(1,7);rows=torch.tensor([0],device=device)
    fixed=p.new_tensor([[-.004,-.003,-.002,0.,0.,0.,0.]])
    moving=torch.zeros_like(fixed)
    if bad=='recontact':fixed[0,4]=-.003
    if bad=='other_jaw':moving[0,1]=-.003
    if bad=='overstay':fixed[0,:6]=-.003
    def raw(model,scene,rows,pp,qq,aa,*args,query_mask,**kwargs):
        contact=(fixed>=-.0005)&(moving>=-.0005)
        return contact|~query_mask,dict(scene_clear=torch.ones_like(query_mask),
            fixed_gap=fixed,moving_gap=moving)
    monkeypatch.setattr(module,'trajectory_geometry',raw)
    mask=torch.arange(7,device=device)[None]<6
    good,_=module.grasp_route_geometry(None,NS(),rows,p,q,a,p[:,0],p[:,0],p.new_ones(1),
        p.new_ones(1),length,.2,lever=None,query_mask=mask)
    assert good[0,0]  # Even a deeply penetrating starting contact is admitted.
    assert good.all().item() is (bad=='none')
