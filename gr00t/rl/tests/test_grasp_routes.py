"""Continuous approach/open/close proposals and bounded lazy route selection."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.auto_open.grasp_routes import sample_grasp_route, ROUTE_OFFSETS


@pytest.mark.parametrize('side', [0, 1])
@pytest.mark.parametrize('gap,scene_clear,expected', [
    (.000908, True, True), (-.0004, True, True),
    (-.0006, True, False), (.000908, False, False),
])
def test_approach_axial_faces_use_penetration_and_scene_limits(monkeypatch, side, gap, scene_clear, expected):
    from gr00t.rl.auto_open import joint_grasp as planner
    monkeypatch.setattr(planner, 'original_hand_scene', lambda model, scene: scene)
    p = torch.zeros(1, 1, 3); q = torch.zeros(1, 1, 4); q[..., 0] = 1
    a = torch.zeros(1, 1)
    monkeypatch.setattr(planner, 'world_boxes', lambda *args: torch.zeros(1, 1, 1, 8, 3))
    scene = SimpleNamespace(clear=lambda *args: torch.tensor([[scene_clear]]))
    calls = []
    def gaps(*args, **kwargs):
        calls.append(1)
        values = [torch.full((1,), .003), torch.full((1,), .003)]
        values[side].fill_(gap)
        normal = torch.tensor([[1., 0., 0.]])
        return *values, normal, normal
    good, _ = planner._trajectory_geometry_chunk(None, scene, torch.tensor([0]),
        p, q, a, p[:, 0], p[:, 0], torch.ones(1), torch.ones(1),
        lever=SimpleNamespace(gaps=gaps))
    assert bool(good[0, 0]) == expected
    assert len(calls) == 1


def test_later_closure_clears_capture_lip_without_changing_endpoint_or_rates():
    from gr00t.rl.auto_open.grasp_routes import retime_grasp_knots
    points=torch.zeros((1,65,3),dtype=torch.float64)
    points[0,:,0]=torch.linspace(0,.2,65,dtype=torch.float64)
    quats=points.new_tensor([1.,0.,0.,0.]).expand(1,65,4)
    options=dict(initial=points.new_zeros(1),opened=points.new_full((1,),-1.),
                 closed=points.new_zeros(1),dt=.02,capacity=1024)
    old=retime_grasp_knots(points,quats,**options)
    new=retime_grasp_knots(points,quats,**options,close_distance=.01)
    # A capture lip occupies the jaw's closing sweep before the final6mm.
    def hits_lip(plan):
        p,_,a,length=plan
        active=torch.arange(p.shape[1])[None]<length[:,None]
        return (active & (p[...,0]>.17) & (p[...,0]<.194) & (a>-.15)).any()
    assert hits_lip(old)
    assert not hits_lip(new)
    p,q,a,length=new
    end=int(length[0])-1
    from gr00t.rl.robot_control.precision import published_tensor
    assert torch.equal(p[:,0],published_tensor(points[:,0]))
    assert torch.equal(p[:,end],published_tensor(points[:,-1]))
    assert torch.equal(q[:,end],quats[:,-1]) and a[0,end]==0
    assert (p[:,1:]-p[:,:-1]).norm(dim=-1).max()<=.0015+1e-7
    assert (a[:,1:]-a[:,:-1]).abs().max()<=.01+1e-7


@pytest.mark.parametrize('obstruction',['moving','scene','fixed','backstop','early'])
def test_closure_retry_never_relabels_other_obstructions(obstruction):
    from gr00t.rl.auto_open.joint_grasp import late_moving_contact_only
    p=torch.zeros((1,4,3),dtype=torch.float64)
    p[0,:,0]=torch.tensor([0.,.07,.079,.08])
    clear=torch.tensor([[True,True,False,True]])
    mask=torch.ones_like(clear)
    a=p.new_tensor([[-1.,-1.,-.1,0.]])
    checks=dict(non_inner_gap=torch.full_like(a,.02),scene_clear=torch.ones_like(clear),fixed_gap=p.new_full((1,4),.001),
                moving_gap=p.new_full((1,4),.001),fixed_normal=p.new_zeros((1,4,3)),
                moving_normal=p.new_zeros((1,4,3)))
    checks['moving_gap'][0,2]=-.001
    if obstruction=='scene':checks['scene_clear'][0,2]=False
    if obstruction=='fixed':checks['fixed_gap'][0,2]=-.001
    if obstruction=='backstop':checks['moving_normal'][0,2,0]=1.
    if obstruction=='early':p[0,2,0]=.04
    assert bool(late_moving_contact_only(clear,checks,mask,p,a,p.new_full((1,),-1.))[0])==(obstruction in ('moving','backstop'))


@pytest.mark.parametrize('route',range(len(ROUTE_OFFSETS)))
@pytest.mark.parametrize('dt',[.01,.02])
def test_open_before_capture_while_moving_and_respect_both_rates(route,dt):
    start=torch.tensor([[0.,0.,1.],[2048.,0.,1.]],dtype=torch.float64)
    end=start+start.new_tensor([.7,0.,0.])
    q=start.new_tensor([[1.,0.,0.,0.]]).expand(2,-1)
    p,qq,a,length=sample_grasp_route(start,q,end,q,start.new_zeros(2),
        start.new_full((2,),-1.),start.new_full((2,),-.2),route,dt=dt,capacity=2048)
    for row in range(2):
        size=int(length[row]);pos=p[row,:size];angle=a[row,:size]
        first=int(torch.where(angle<-.001)[0][0])
        assert (pos[first]-end[row]).norm()<.242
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


@pytest.mark.parametrize('alternate_endpoint', [False, True])
def test_side_corridor_replaces_blocked_direct_without_pregrasp(monkeypatch,alternate_endpoint):
    import gr00t.rl.auto_open.joint_grasp as planner
    monkeypatch.setattr(planner,"original_hand_scene",lambda model,scene:scene)
    import gr00t.rl.robot_control.pose_planning as shared
    from gr00t.rl.tests.joint_grasp_test_support import install_endpoint_bank
    endpoints=([[[.4,0.,1.],[.4,.12,1.]]] if alternate_endpoint else [[[.4,0.,1.]]])
    install_endpoint_bank(monkeypatch,torch.tensor(endpoints,dtype=torch.float64))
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
    # A direct path to the second endpoint is checked before fitting a side
    # corridor to the first; the single-endpoint case retains that corridor.
    assert result.diagnostics['selected_route'].item()==(0 if alternate_endpoint else 2)
    assert result.diagnostics['attempted_routes'].item()==3
    assert result.diagnostics['inverse_routes'].item()==1
    assert len(queries)==5  # endpoint bank, three necessary probes, full surviving path
    assert result.positions[0,:,1].max()>(.11 if alternate_endpoint else .055)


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
        return good,dict(non_inner_gap=torch.full_like(a,.02),scene_clear=good,fixed_gap=torch.zeros_like(a),moving_gap=torch.zeros_like(a),
            fixed_normal=torch.ones_like(p),moving_normal=torch.ones_like(p))
    monkeypatch.setattr(planner,'trajectory_geometry',raw)
    p=torch.zeros(1,4,3);p[0,:,0]=torch.arange(4);q=torch.zeros(1,4,4);q[...,0]=1;a=torch.zeros(1,4)
    okay,_=planner.grasp_route_geometry(None,scene,torch.tensor([0]),p,q,a,p[:,0],p[:,0],
        torch.ones(1),torch.ones(1),torch.tensor([4]),dt,lever=None,query_mask=torch.ones(1,4,dtype=torch.bool))
    assert okay.all().item()==expected


def test_shared_roadmap_is_used_only_as_bounded_fallback(monkeypatch):
    from gr00t.rl.auto_open.grasp_routes import plan_grasp_detour
    import gr00t.rl.auto_open.grasp_geometry as planner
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
        contacts=points.new_zeros((len(points),2,3))
        return fg,fg,normal,-normal,contacts
    lever=SimpleNamespace(gaps=gaps)
    model=SimpleNamespace(_outer_intent_pad_centers=(p.new_tensor([0.,0.,.03]),p.new_tensor([0.,0.,.03])),
        pivot=p.new_zeros(3),moving_pose=lambda angles:p.new_tensor([1.,0.,0.,0.]).expand(len(angles),4))
    pp,qq,aa,length=fit_capture_surface(p,q,a,torch.tensor([65]),torch.tensor([0]),model,
        lever,a.new_full((1,),-1.),a.new_full((1,),-.2),dt=.02,capacity=1024)
    assert pp[0,:,2].min()<.996
    torch.testing.assert_close(pp[0,0],p[0,0])
    torch.testing.assert_close(pp[0,int(length[0])-1],p[0,-1])
    assert aa[0,:int(length[0])].diff().abs().max()<=.010001


@pytest.mark.parametrize('first_checked', [True, False])
def test_reused_start_scene_result_preserves_departure_for_mixed_rows(monkeypatch, first_checked):
    from gr00t.rl.auto_open import joint_grasp as planner
    pairs = torch.tensor([[True, True, True], [False, False, True]])
    calls = []
    def boxes(model, p, q, a):
        return p[..., None, None, :].expand(*p.shape[:-1], 1, 8, 3)
    def clear(rows, box, margin):
        calls.append(rows.tolist())
        return pairs[rows, box[:, 0, 0, 0].long(), None]
    scene = SimpleNamespace(clear=clear, clear_pairs=lambda rows, box, margin: (
        pairs[rows, box[:, 0, 0, 0].long(), None, None],
        torch.ones(len(rows), 1, dtype=torch.bool)))
    monkeypatch.setattr(planner, 'original_hand_scene', lambda model, scene: scene)
    monkeypatch.setattr(planner, 'world_boxes', boxes)
    def geometry(model, scene, rows, p, q, a, *args, query_mask, **kwargs):
        good = torch.where(query_mask, pairs[rows], True)
        return good.clone(), dict(non_inner_gap=torch.full_like(a,.02),scene_clear=good, fixed_gap=torch.zeros_like(a),
            moving_gap=torch.zeros_like(a), fixed_normal=torch.zeros_like(p),
            moving_normal=torch.zeros_like(p))
    monkeypatch.setattr(planner, 'trajectory_geometry', geometry)
    p = torch.zeros(2, 3, 3); p[:, :, 0] = torch.arange(3)
    q = torch.zeros(2, 3, 4); q[:, :, 0] = 1
    a = torch.zeros(2, 3)
    mask = torch.ones(2, 3, dtype=torch.bool); mask[1, 0] = first_checked
    okay, _ = planner.grasp_route_geometry(None, scene, torch.arange(2), p, q, a,
        p[:, 0], p[:, 0], torch.ones(2), torch.ones(2), torch.tensor([3, 3]), .2,
        lever=None, query_mask=mask)
    # Row1 inherits only its actual initial obstruction, leaves it in time,
    # and does not lose that permission when sample0 was omitted from this pass.
    assert okay.all()
    assert calls == ([] if first_checked else [[1]])


@pytest.mark.parametrize('bad_sample', [2, 3])
def test_ik_probe_rejects_only_original_failures_and_dense_check_catches_unprobed(monkeypatch, bad_sample):
    from gr00t.rl.auto_open import joint_grasp as planner, grasp_routes
    from gr00t.rl.robot_control import pose_planning as shared
    from gr00t.rl.tests.joint_grasp_test_support import install_endpoint_bank
    from gr00t.rl.tests.test_joint_grasp_timing import PoseResult
    install_endpoint_bank(monkeypatch, torch.tensor([[[.4, 0., 1.]]], dtype=torch.float64))
    monkeypatch.setattr(planner, 'world_boxes', lambda model,p,q,a:
        p[...,None,None,:].expand(*p.shape[:-1],1,8,3))
    def inverse(p,q,**kwargs):
        return PoseResult(command_position_world=p,command_orientation_world_wxyz=q,
            position_error=torch.zeros_like(p),orientation_error=torch.zeros_like(p),
            arm_joint_positions=p.new_zeros((len(p),6)))
    monkeypatch.setattr(shared, 'solve_pose_targets', inverse)
    def route(start,start_q,end,end_q,initial,opened,closed,kind,*,dt,capacity):
        n=len(start);p=start[:,None].expand(n,capacity,3).clone()
        p[:,:,0]=torch.arange(capacity,dtype=p.dtype)[None]*.01
        return p,start_q[:,None].expand(n,capacity,4).clone(),p.new_zeros((n,capacity)),torch.full((n,),8,dtype=torch.long)
    monkeypatch.setattr(grasp_routes, 'sample_grasp_route', route)
    def validate(p,q,length,*args,checked_mask,**kwargs):
        # Index3 is among the original probes; index2 is deliberately between
        # them. Both failures must reject, through different amounts of work.
        return ~checked_mask[:,bad_sample], {}
    monkeypatch.setattr(shared, 'validate_pose_path', validate)
    geometry_masks=[]
    def geometry(model,scene,rows,p,q,a,*args,query_mask,**kwargs):
        geometry_masks.append(query_mask.clone())
        return torch.ones_like(a,dtype=torch.bool), {}
    monkeypatch.setattr(planner, 'grasp_route_geometry', geometry)
    p=torch.tensor([[0.,0.,1.]],dtype=torch.float64);q=p.new_tensor([[1.,0.,0.,0.]])
    state=dict(ee_pos=p,ee_orn=q,ee_goal_cart_world=p,ee_goal_orn_quat_world=q,
        gripper_command=p.new_zeros((1,1)),root_states=p.new_tensor([[0.,0.,.5,1.,0.,0.,0.,0.,0.,0.,0.,0.,0.]]),
        dof_pos=p.new_zeros((1,6)))
    result=planner.plan_joint_grasp(state,torch.tensor([0]),None,
        SimpleNamespace(clear=lambda rows,boxes,margin:torch.ones((len(rows),1),dtype=torch.bool)),
        p+.4,p.new_tensor([[0.,1.,0.]]),p.new_full((1,),.01),p.new_full((1,),.08),
        p.new_full((1,),-1.),p.new_zeros(1),q,torch.arange(6),p.new_tensor([[-3.,3.]]*6),
        capacity=16,door_normal=p.new_tensor([[-1.,0.,0.]]),panel_body_index=0)
    assert not result.valid.item()
    if bad_sample==3:
        assert not geometry_masks
        assert result.diagnostics['route_inverse_probe_rejections'].item()>0
    else:
        assert geometry_masks
        assert result.diagnostics['route_inverse_probe_rejections'].item()==0
        assert result.diagnostics['route_inverse_queries'].item()>result.diagnostics['route_inverse_probe_queries'].item()


def test_opening_finishes_before_handle_capture_without_expanding_route_bank():
    start=torch.tensor([[0.,0.,0.]],dtype=torch.float64)
    end=torch.tensor([[.7,0.,0.]],dtype=torch.float64)
    q=start.new_tensor([[1.,0.,0.,0.]])
    p,_,a,length=sample_grasp_route(start,q,end,q,start.new_zeros(1),
        start.new_full((1,),-1.),start.new_full((1,),-.2),0,dt=.02,capacity=2048)
    n=int(length[0]);remaining=(end[:,None]-p[:,:n]).norm(dim=-1)[0]
    first_full=int(torch.where(a[0,:n]<=-.999)[0][0])
    assert .175<remaining[first_full]<.185
    # The same ten spatial templates and the same fixed closing goal remain.
    assert len(ROUTE_OFFSETS)==10
    assert abs(float(a[0,n-1])+.2)<1e-6
