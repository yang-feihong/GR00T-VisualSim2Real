"""Continuous approach/open/close proposals and bounded lazy route selection."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.auto_open.grasp_routes import sample_grasp_route, ROUTE_OFFSETS


@pytest.mark.parametrize('route',range(len(ROUTE_OFFSETS)))
@pytest.mark.parametrize('dt',[.01,.02])
def test_open_late_while_moving_and_respect_both_rates(route,dt):
    start=torch.tensor([[0.,0.,1.],[2048.,0.,1.]],dtype=torch.float64)
    end=start+start.new_tensor([.7,0.,0.])
    q=start.new_tensor([[1.,0.,0.,0.]]).expand(2,-1)
    p,qq,a,length=sample_grasp_route(start,q,end,q,start.new_zeros(2),
        start.new_full((2,),-1.),start.new_full((2,),-.2),route,dt=dt,capacity=2048)
    for row in range(2):
        size=int(length[row]);pos=p[row,:size];angle=a[row,:size]
        first=int(torch.where(angle<-.001)[0][0])
        assert (pos[first]-end[row]).norm()<.122
        assert angle.min()<-.99
        assert float(angle.diff().abs().max())<=.5*dt+1e-6
        # Float32 world-coordinate quantization at 2048m adds <=0.25mm.
        steps=pos.diff(dim=0).norm(dim=-1)
        assert steps.max()<=.00175
        changing=angle.diff().abs()>.0001
        # A large world origin can quantize individual sub-mm references.
        if row==0:assert (steps[changing]>0).all()
        else:assert ((steps[1:]+steps[:-1])>0).all()
        assert steps[changing].sum()>.07
        torch.testing.assert_close(pos[0],start[row].float().double())
        torch.testing.assert_close(pos[-1],end[row].float().double())
        assert abs(float(angle[-1])+.2)<1e-6
        assert torch.isfinite(qq).all()


def test_capacity_never_coarsens_long_route():
    p=torch.tensor([[0.,0.,1.]],dtype=torch.float64);q=p.new_tensor([[1.,0.,0.,0.]])
    _,_,_,length=sample_grasp_route(p,q,p+2,q,p.new_zeros(1),p.new_full((1,),-1.),
        p.new_full((1,),-.2),0,dt=.02,capacity=128)
    assert length.item()>128


def test_side_corridor_replaces_blocked_direct_without_pregrasp(monkeypatch):
    import gr00t.rl.auto_open.joint_grasp as planner
    monkeypatch.setattr(planner,"original_hand_scene",lambda model,scene:scene)
    import gr00t.rl.robot_control.pose_planning as shared
    from gr00t.rl.tests.joint_grasp_test_support import install_endpoint_bank
    install_endpoint_bank(monkeypatch,torch.tensor([[[.4,0.,1.]]],dtype=torch.float64))
    monkeypatch.setattr(planner,'world_boxes',lambda model,p,q,a:p[...,None,None,:].expand(*p.shape[:-1],1,8,3))
    def clear(rows,corners,margin):
        x,y=corners[:,0,0,:2].unbind(-1)
        return (~((x>.16)&(x<.24)&(y.abs()<.025)))[:,None]
    queries=[]
    def inverse(p,q,**kw):
        queries.append(len(p))
        from gr00t.rl.tests.test_joint_grasp_timing import PoseResult
        return PoseResult(command_position_world=p,command_orientation_world_wxyz=q,
            position_error=torch.zeros_like(p),orientation_error=torch.zeros_like(p),
            arm_joint_positions=p.new_zeros((len(p),6)))
    monkeypatch.setattr(shared,'solve_pose_targets',inverse)
    p=torch.tensor([[0.,0.,1.]],dtype=torch.float64);q=p.new_tensor([[1.,0.,0.,0.]])
    state=dict(ee_pos=p,ee_orn=q,ee_goal_cart_world=p,ee_goal_orn_quat_world=q,
        gripper_command=p.new_zeros((1,1)),root_states=p.new_tensor([[0.,0.,.5,1.,0.,0.,0.,0.,0.,0.,0.,0.,0.]]),dof_pos=p.new_zeros((1,6)))
    result=planner.plan_joint_grasp(state,torch.tensor([0]),None,SimpleNamespace(clear=clear),
        p+.4,p.new_tensor([[0.,1.,0.]]),p.new_full((1,),.01),p.new_full((1,),.08),
        p.new_full((1,),-1.),p.new_zeros(1),q,torch.arange(6),p.new_tensor([[-3.,3.]]*6),
        capacity=1024,door_normal=p.new_tensor([[-1.,0.,0.]]),panel_body_index=0)
    assert result.valid.item()
    assert result.diagnostics['selected_route'].item()==2
    assert result.diagnostics['attempted_routes'].item()==3
    assert result.diagnostics['inverse_routes'].item()==1
    assert len(queries)==2  # endpoint bank, then the sole geometry survivor
    assert result.positions[0,:,1].max()>.055


@pytest.mark.parametrize('pairs,dt,expected',[
    ([[False,True],[False,True],[True,True],[True,True]],.2,True),
    ([[False,True],[True,True],[False,True],[True,True]],.2,False),
    ([[False,True],[False,True],[False,True],[True,True]],.5,False),
    ([[False,True],[False,False],[True,True],[True,True]],.2,False),
    ([[False,True],[False,True],[False,True],[False,True]],.2,False),
])
def test_merged_grasp_preserves_pairwise_start_grace(monkeypatch,pairs,dt,expected):
    from gr00t.rl.auto_open import joint_grasp as planner
    monkeypatch.setattr(planner,"original_hand_scene",lambda model,scene:scene)
    pair=torch.tensor(pairs,dtype=torch.bool)
    def boxes(model,p,q,a):return p[...,None,None,:].expand(*p.shape[:-1],1,8,3)
    monkeypatch.setattr(planner,'world_boxes',boxes)
    def clear(rows,box,margin):return pair[box[:,0,0,0].long()].all(-1)[:,None]
    scene=SimpleNamespace(clear=clear,clear_pairs=lambda rows,box,margin:(
        pair[box[:,0,0,0].long(),None],torch.ones(len(rows),1,dtype=torch.bool)))
    def raw(model,scene,rows,p,q,a,*args,**kw):
        good=pair[p[...,0].long()].all(-1)
        return good,dict(scene_clear=good,fixed_gap=torch.zeros_like(a),moving_gap=torch.zeros_like(a),
            fixed_normal=torch.zeros_like(p),moving_normal=torch.zeros_like(p))
    monkeypatch.setattr(planner,'trajectory_geometry',raw)
    p=torch.zeros(1,4,3);p[0,:,0]=torch.arange(4);q=torch.zeros(1,4,4);q[...,0]=1;a=torch.zeros(1,4)
    okay,_=planner.grasp_route_geometry(None,scene,torch.tensor([0]),p,q,a,p[:,0],p[:,0],
        torch.ones(1),torch.ones(1),torch.tensor([4]),dt,lever=None,query_mask=torch.ones(1,4,dtype=torch.bool))
    assert okay.all().item()==expected


def test_shared_roadmap_is_used_only_as_bounded_fallback(monkeypatch):
    from gr00t.rl.auto_open.grasp_routes import plan_grasp_detour
    import gr00t.rl.auto_open.joint_grasp as planner
    monkeypatch.setattr(planner,"original_hand_scene",lambda model,scene:scene)
    import gr00t.rl.robot_control.ee_planning as ee
    seen=[]
    def roadmap(state,end,end_q,limits,collision,geometry,**kw):
        nodes,quats=kw['node_sampler'](state,end,end_q,limits)
        assert nodes.shape==(1,16,3)
        assert kw['node_refiner'] is None
        seen.append(state)
        return torch.stack((state['ee_pos'],end),1),torch.stack((state['ee_orn'],end_q),1),torch.tensor([2]),torch.tensor([True])
    monkeypatch.setattr(ee,'plan_ee_path',roadmap)
    p=torch.tensor([[0.,0.,1.]],dtype=torch.float64);q=p.new_tensor([[1.,0.,0.,0.]])
    signs=p.new_tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    model=SimpleNamespace(boxes=lambda a:signs[None,None]*.01)
    state=dict(root_states=p.new_zeros((1,13)),dof_pos=p.new_zeros((1,6)))
    pp,qq,aa,length,found=plan_grasp_detour(state,torch.tensor([0]),torch.tensor([0]),model,None,
        p,q,p+p.new_tensor([.5,0,0]),q,p.new_zeros(1),p.new_full((1,),-1.),p.new_full((1,),-.2),
        torch.arange(6),p.new_tensor([[-3.,3.]]*6),dt=.02,capacity=1024)
    assert found.item() and len(seen)==1
    assert length.item()<1024
    torch.testing.assert_close(pp[0,int(length[0])-1],p[0]+p.new_tensor([.5,0,0]))


def test_surface_fit_uses_real_gap_and_preserves_endpoints():
    from gr00t.rl.auto_open.grasp_routes import fit_capture_surface
    p=torch.zeros(1,65,3,dtype=torch.float64);p[0,:,0]=torch.linspace(0,.4,65);p[:,:,2]=1
    q=torch.zeros(1,65,4,dtype=p.dtype);q[...,0]=1;a=torch.zeros(1,65,dtype=p.dtype)
    def gaps(rows,model,points,quats,angles,**kw):
        ridge=(points[:,0]>.1)&(points[:,0]<.3)
        fg=torch.where(ridge,1.-points[:,2]-.004,points.new_full((len(points),),.02))
        normal=points.new_tensor([0.,0.,1.]).expand_as(points)
        return fg,fg,normal,-normal
    lever=SimpleNamespace(gaps=gaps)
    pp,qq,aa,length=fit_capture_surface(p,q,a,torch.tensor([65]),torch.tensor([0]),None,
        lever,a.new_full((1,),-1.),a.new_full((1,),-.2),dt=.02,capacity=1024)
    assert pp[0,:,2].min()<.996
    torch.testing.assert_close(pp[0,0],p[0,0])
    torch.testing.assert_close(pp[0,int(length[0])-1],p[0,-1])
    assert aa[0,:int(length[0])].diff().abs().max()<=.010001
