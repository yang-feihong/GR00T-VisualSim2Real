"""Current sparse four-dimensional indices, aligned placement and score/route invariants."""
import math
import torch
from gr00t.rl.pick.grasp_sampling import (uniform_pose_grid,grasp_bases,surface_base_frames,
    grid_orientations,nearest_aligned_positions,SAMPLE_COUNT,sampling_base_indices,sampling_shells)
from gr00t.rl.robot_control.motion_math import _quat_multiply
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


def fixture(top,sensitive=False):
    q=torch.tensor([[2**-.5,0,2**-.5,0] if top else [1.,0,0,0]],dtype=torch.float64)
    root=q.new_zeros(1,13);root[:,3]=1
    obj=root.clone();obj[:,:3]=q.new_tensor([1.,0,.5])
    state=dict(root_states=root,object_state=obj)
    profile={k:torch.tensor([v]) for k,v in dict(top_allowed=top,direction_sensitive=sensitive,
        direction_sensitive_two_axis=False,top_long_axis_graspable_size=True,top_short_axis_graspable_size=True).items()}
    pts=torch.cartesian_prod(q.new_tensor([-.02,.02]),q.new_tensor([-.03,.03]),q.new_tensor([-.04,.04]))[None]
    mask=torch.ones(1,8,dtype=torch.bool);world=pts+obj[:,None,:3];center=obj[:,:3]
    admitted,_=grasp_bases(state,q,profile);base=admitted[:,:1]
    o,f,hit=surface_base_frames(state,pts,mask,base,center)
    grid=uniform_pose_grid(pts);turns=grid_orientations(base[:,0],f[:,0],grid)
    return state,profile,pts,mask,world,center,base,o,f,hit,grid,turns


def test_nested_sparse_bank_is_complete_symmetric_and_case_independent():
    ref=torch.zeros(1,dtype=torch.float64);grid=uniform_pose_grid(ref)
    ids=sampling_base_indices(ref);shell=sampling_shells(ref)
    assert grid.shape==(686,4)
    assert [(shell<=i).sum().item() for i in (1,2,3,4)]==[12,68,250,686]
    # A tuple is unique within a geometric sector, not across different sectors.
    for sector,count in enumerate((305,127,127,127)):
        local=grid[ids==sector]
        assert local.shape==(count,4) and local.unique(dim=0).shape==local.shape
        assert ((local==0).all(-1)).sum()==1
        for axis in range(4):
            reflected=local.clone();reflected[:,axis]*=-1
            assert set(map(tuple,reflected.tolist()))==set(map(tuple,local.tolist()))
    torch.testing.assert_close(grid,uniform_pose_grid(ref))


def test_exact_default_and_small_rotations_about_three_fixed_base_axes():
    *_,base,o,frames,hit,grid,q=fixture(True,True)
    identity=(grid==0).all(-1)
    torch.testing.assert_close(q[:,identity][:,0],base[:,0])
    for i in range(3):
        active=(grid[:,0]==0)&(grid[:,i+1]>0)
        for j in range(3):
            if j!=i:active &= grid[:,j+1]==0
        # Rotation about axis i leaves that same world axis invariant.
        axis=frames[:,0,:,i]
        inverse=base[:,0].clone();inverse[:,1:]*=-1
        local_axis=_quat_rotate(inverse,axis)
        result=_quat_rotate(q[:,active],local_axis[:,None])
        torch.testing.assert_close(result,axis[:,None].expand_as(result),atol=1e-10,rtol=0)
    torch.testing.assert_close(q.norm(dim=-1),torch.ones_like(q[...,0]))


def test_all_four_modes_have_fixed_surface_origin_preserved_y_and_solved_z():
    from gr00t.rl.pick.reference_placement import _open_fingertips
    from gr00t.rl.pick.pregrasp_search import axial_object_gap
    for top in (False,True):
        for sensitive in (False,True):
            s,profile,pts,mask,world,g,base,o,f,hit,grid,q=fixture(top,sensitive)
            p,d,ok,detail=nearest_aligned_positions(o[:,0],f[:,0],g,q,world,mask,pts.new_full((1,SAMPLE_COUNT),-torch.inf),grid)
            assert hit.all() and ok.all()
            tips=_quat_rotate(q[:,:,None],_open_fingertips().to(pts)[None,None]);C=p+tips.mean(-2)
            local=torch.einsum('nci,nij->ncj',C-o[:,0,None],f[:,0])
            torch.testing.assert_close(local[...,1],grid[None,:,0],atol=1e-10,rtol=0)
            torch.testing.assert_close(local[...,2],detail['pregrasp_alignment_z_m'],atol=1e-10,rtol=0)
            torch.testing.assert_close(local[...,0],-detail['pregrasp_axial_coordinate_m'],atol=1e-10,rtol=0)
            assert (detail['pregrasp_closing_alignment_error_m'].abs()<1e-10).all()
            gap=axial_object_gap(p,q,d,world,mask)
            torch.testing.assert_close(gap,torch.full_like(gap,.05),atol=1e-10,rtol=0)
            # Each x is the nearest legal value, not a sampled retreat.
            bx=f[:,0,:,0][:,None];bz=f[:,0,:,2][:,None]
            e=tips[:,:,1]-tips[:,:,0];e-=((e*d).sum(-1,keepdim=True))*d
            den=(bz*e).sum(-1)
            retreat=bx-bz*((bx*e).sum(-1)/den)[...,None]
            closer=p+retreat*1e-5
            assert (axial_object_gap(closer,q,d,world,mask)<.05).all()


def test_grid_mapping_is_covariant_under_body_yaw_and_translation():
    s,profile,pts,mask,world,g,base,o,f,hit,grid,q=fixture(False,True)
    p,d,ok,_=nearest_aligned_positions(o[:,0],f[:,0],g,q,world,mask,pts.new_full((1,SAMPLE_COUNT),-torch.inf),grid)
    turn=pts.new_tensor([[math.cos(.37),0,0,math.sin(.37)]]);shift=pts.new_tensor([4,-7,2])
    oo=_quat_rotate(turn[:,None],o)+shift;ff=torch.stack([_quat_rotate(turn[:,None],f[...,i]) for i in range(3)],-1)
    qq=_quat_multiply(turn[:,None],q);ww=_quat_rotate(turn[:,None],world)+shift;gg=_quat_rotate(turn,g)+shift
    pp,_,valid,_=nearest_aligned_positions(oo[:,0],ff[:,0],gg,qq,ww,mask,pts.new_full((1,SAMPLE_COUNT),-torch.inf),grid)
    assert torch.equal(ok,valid)
    torch.testing.assert_close(pp,_quat_rotate(turn[:,None],p)+shift,atol=1e-9,rtol=0)


def test_generation_has_no_device_to_host_reads_or_random_calls(monkeypatch):
    s,profile,pts,mask,world,g,base,o,f,hit,grid,q=fixture(False,True)
    def forbidden(*a,**kw):raise AssertionError('unexpected randomness or host read')
    with monkeypatch.context() as m:
        m.setattr(torch,'rand',forbidden);m.setattr(torch,'randn',forbidden)
        m.setattr(torch.quasirandom,'SobolEngine',forbidden)
        m.setattr(torch.Tensor,'cpu',forbidden);m.setattr(torch.Tensor,'item',forbidden)
        grid=uniform_pose_grid(pts);q=grid_orientations(base[:,0],f[:,0],grid)
        p,_,_,_=nearest_aligned_positions(o[:,0],f[:,0],g,q,world,mask,pts.new_full((1,SAMPLE_COUNT),-torch.inf),grid)
    assert p.shape==(1,SAMPLE_COUNT,3)


def test_low_top_bank_uses_one_height_shift_before_domain_construction(monkeypatch):
    from gr00t.rl.pick import pregrasp_search as search
    s,profile,pts,mask,world,g,base,o,f,hit,grid,q=fixture(True,True)
    s['object_state'][:,2]=.10
    report={};p,turns,ok=search.pose_candidates(s,pts,mask,pts.new_tensor([0.]),base[:,0],profile,None,None,diagnostics=report)
    assert p.shape==(1,SAMPLE_COUNT,3) and ok.shape==(1,SAMPLE_COUNT)
    live=report['pregrasp_candidate_position_domain_valid']
    assert live.any() and torch.isfinite(p[live]).all()
    assert (p[...,2][live]>=.30-1e-10).all()
    shift=report['pregrasp_bank_height_shift_m'];assert (shift>0).all()
    raw=report['pregrasp_axial_intercept_world_m']
    raised=report['pregrasp_axial_legal_intercept_world_m']
    expected=torch.zeros_like(raw);expected[...,2]=shift[:,None]
    finite=torch.isfinite(raw).all(-1)&torch.isfinite(raised).all(-1)
    assert finite.any()
    torch.testing.assert_close((raised-raw)[finite],expected[finite],atol=1e-10,rtol=0)
    assert (report['pregrasp_candidate_axial_gap_m'][live]>=.05-1e-10).all()
    # y is retained after construction; the common raise does not clip nodes.
    actual=report['pregrasp_candidate_C_base_xyz_m'][...,1]
    planned=report['pregrasp_grid_y_rx_ry_rz'][...,0]
    torch.testing.assert_close(actual[live],planned[live],atol=1e-10,rtol=0)


def test_side_height_failure_does_not_clip_a_candidate_to_the_floor():
    s,profile,pts,mask,world,g,base,o,f,hit,grid,q=fixture(False,False)
    p,_,ok,_=nearest_aligned_positions(o[:,0],f[:,0],g,q,world,mask,pts.new_full((1,SAMPLE_COUNT),2.),grid)
    zero=(grid==0).all(-1)
    assert not ok[:,zero].any() and not torch.isfinite(p[:,zero]).any()


def test_absolute_centering_penalizes_different_wrists():
    from gr00t.rl.pick.pregrasp_search import pregrasp_selection_cost
    q=torch.tensor([[[1.,0,0,0],[.7071067811865476,0,0,.7071067811865476]]],dtype=torch.float64)
    center=q.new_tensor([[.01153,.033125]])
    side=torch.zeros_like(center);ok=torch.ones_like(center,dtype=torch.bool)
    tilt=q.new_tensor([[math.radians(9.662),0.]])
    cost,_=pregrasp_selection_cost(center,side,ok,tilt)
    torch.testing.assert_close(cost,q.new_tensor([[.014274,.01325]]))
    assert cost.argmin()==1

def test_candidate_and_route_scores_include_each_configured_weight(monkeypatch):
    from gr00t.rl.pick import pregrasp_search as s
    monkeypatch.setattr(s,'NORMAL_CENTERING_WEIGHT',2.)
    monkeypatch.setattr(s,'SIDE_CLEARANCE_WEIGHT',3.)
    monkeypatch.setattr(s,'WRIST_ANGLE_WEIGHT',4.)
    center=torch.tensor([[.01,.02,.03]],dtype=torch.float64)
    side=center.new_tensor([[.004,.005,.006]])
    tilt=center.new_tensor([[.1,.2,.3]])
    ok=torch.tensor([[True,True,False]])
    total,angle=s.pregrasp_selection_cost(center+side,side,ok,tilt)
    expected=2*center+3*side+4*tilt*s.WRIST_ANGLE_PENALTY_M_PER_RAD
    torch.testing.assert_close(total[:,:2],expected[:,:2]);assert torch.isinf(total[0,2])
    order=torch.tensor([[1,0,2]])
    routed=s.pregrasp_route_cost(order,ok.gather(1,order),center+side,side,angle)
    torch.testing.assert_close(routed,total.gather(1,order))

def test_axial_priority_preserves_hard_feasibility_and_geometry():
    from gr00t.rl.pick.pregrasp_search import pregrasp_candidate_order
    cost=torch.tensor([[float('inf'),0.,0.,.01]],dtype=torch.float64)
    gap=cost.new_tensor([[.01,.15,.05,.04]])
    assert pregrasp_candidate_order(cost,gap).tolist()==[[2,1,3,0]]

def test_actual_axial_gap_accounts_for_tilt_and_target_boundary():
    from gr00t.rl.pick.pregrasp_search import axial_object_gap
    from gr00t.rl.pick.reference_placement import _open_fingertips
    q=torch.tensor([[[math.cos(.3),0.,math.sin(.3),0.]]],dtype=torch.float64)
    axis=q.new_tensor([[[0.,0.,-1.]]]);p=q.new_tensor([[[0.,0.,.5]]])
    world=q.new_tensor([[[-.02,0.,.3],[.02,0.,.34]]]);mask=torch.ones(1,2,dtype=torch.bool)
    tips=_open_fingertips().to(q)
    front=p[:,:,None]+_quat_rotate(q[:,:,None],tips[None,None])
    expected=front[...,2].amin(-1)-.34
    gap=axial_object_gap(p,q,axis,world,mask)
    torch.testing.assert_close(gap,expected)

def test_axial_priority_survives_numerical_route_cost_ties():
    from gr00t.rl.pick.pregrasp_search import pregrasp_candidate_order
    cost=torch.tensor([[.01,.01+1e-12,float('inf')]],dtype=torch.float64)
    gap=cost.new_tensor([[.15,.05,.01]])
    assert pregrasp_candidate_order(cost,gap).tolist()==[[1,0,2]]

def test_route_batches_find_later_solution_and_stop_completed_rows(monkeypatch):
    from gr00t.rl.pick import pregrasp_search as search
    from gr00t.rl.robot_control import ee_planning
    n,count=2,25
    pos=torch.zeros(n,count,3,dtype=torch.float64);pos[:,:,0]=torch.arange(count)
    q=torch.zeros(n,count,4,dtype=pos.dtype);q[:,:,0]=1
    roots=torch.zeros(n,13,dtype=pos.dtype);roots[:,0]=torch.arange(n)
    state={'ee_pos':pos[:,0],'ee_orn':q[:,0],'root_states':roots,'arm_joint_positions':torch.zeros(n,6,dtype=pos.dtype)}
    calls=[]
    def plan(local,end,turn,*args):
        owner=local['root_states'][:,0].long();ids=end[:,0].long()
        calls.append((owner.clone(),ids.clone()))
        ok=((owner==0)&(ids==0))|((owner==1)&(ids==13))
        return end[:,None].expand(-1,2,-1),turn[:,None].expand(-1,2,-1),None,ok
    monkeypatch.setattr(search,'plan_ee_path',plan)
    monkeypatch.setattr(search,'retime_grasp_approach_batch',lambda p,q,end,dt,**kw:((p,q,torch.full((len(p),),2,dtype=torch.long)),torch.ones(len(p),dtype=torch.bool)))
    monkeypatch.setattr(ee_planning,'sampled_ee_contact_clear',lambda collision,scene,p,*args:torch.ones(len(p),dtype=torch.bool))
    monkeypatch.setattr(search,'validate_pick_pose_path',lambda p,*args,**kw:(torch.ones(len(p),dtype=torch.bool),{}))
    class Geometry:
        def select(self,rows):return self
    cost=pos.new_zeros(n,count);cost[1,0]=torch.inf
    axial=pos.new_tensor(range(count))[None].expand(n,-1)*.001+.05
    order=search.pregrasp_candidate_order(cost,axial)
    zero=torch.zeros_like(cost)
    path,chosen,found,valid,evaluated,route_cost=search.route_pregrasp_bank(state,pos,q,order,cost,axial,zero,zero,zero,None,None,Geometry(),.02,2)
    assert chosen.tolist()==[0,13] and found.all()
    assert len(calls)==2 and (calls[1][0]==1).all()
    assert not any(((owner==1)&(ids==0)).any() for owner,ids in calls)
    assert evaluated[0].sum()==12 and evaluated[1].sum()==24
    torch.testing.assert_close(path[0][:,0,0],pos.new_tensor([0,13]))


def test_clearance_reward_stops_exactly_at_30mm_on_each_side():
    from gr00t.rl.pick.pregrasp_search import side_clearance_deficit
    gaps=torch.tensor([[[0.,.030],[.010,.030],[.020,.030],[.030,.030],
                        [.040,.030],[.075,.030],[float('inf'),float('inf')]]],dtype=torch.float64)
    cost=side_clearance_deficit(gaps)
    torch.testing.assert_close(cost,gaps.new_tensor([[.030,.020,.010,0.,0.,0.,0.]]))
    # Extra clearance on the other side cannot compensate for a tight side.
    torch.testing.assert_close(side_clearance_deficit(gaps.new_tensor([[[.01,1.]]])),gaps.new_tensor([[.02]]))


def test_single_side_10mm_reward_equals_10deg_or_25mm_centering():
    from gr00t.rl.pick import pregrasp_search as search
    gap=torch.tensor([[[.010,.030],[.020,.030],[.020,.030],[.020,.030]]],dtype=torch.float64)
    side=search.side_clearance_deficit(gap)
    center=side.new_tensor([[0.,0.,.025,.010]])
    angle=side.new_tensor([[0.,math.radians(10),0.,math.radians(6)]])
    ok=torch.ones_like(side,dtype=torch.bool)
    cost,penalty=search.pregrasp_selection_cost(center+side,side,ok,angle)
    torch.testing.assert_close(cost,cost.new_full(cost.shape,.020),atol=1e-12,rtol=0)
    routed=search.pregrasp_route_cost(torch.arange(4)[None],ok,center+side,side,penalty)
    torch.testing.assert_close(routed,cost)


def test_two_sides_are_added_and_threshold_is_continuous():
    from gr00t.rl.pick.pregrasp_search import side_clearance_deficit
    gap=torch.tensor([[[.01,.01],[.02,.02],[.03-1e-7,.03],[.03+1e-7,.03]]],dtype=torch.float64)
    cost=side_clearance_deficit(gap)
    torch.testing.assert_close(cost,gap.new_tensor([[.04,.02,1e-7,0.]]),atol=1e-12,rtol=0)


def test_ideal_half_gap_shift_is_not_a_hard_collision():
    from gr00t.rl.pick.pregrasp_search import physical_side_constraints
    edges=torch.tensor([[-.020,.020]],dtype=torch.float64)
    tips=edges.new_tensor([[-.035,.035]])
    gaps=edges.new_tensor([[.025,float('inf')]])
    bad,interval=physical_side_constraints(dict(start_plane_side_gaps_m=gaps,start_plane_side_object_edge_m=edges,start_plane_tip_coordinates_m=tips))
    assert not bad.any() and interval[0,0]<0
    # Actual left obstacle-to-tip clearance 10mm: keep. 5mm: reject.
    gaps[:,0]=.020
    bad,_=physical_side_constraints(dict(start_plane_side_gaps_m=gaps,start_plane_side_object_edge_m=edges,start_plane_tip_coordinates_m=tips))
    assert bad.all()


def test_reach_sphere_intersects_axial_domain_before_generation():
    from gr00t.rl.robot_control.axial_pose_planning import intersect_reach_domain,robot_reach_bound
    zero=torch.tensor([[[2.,0.,0.],[2.,0.,2.]]],dtype=torch.float64)
    retreat=zero.new_tensor([[[1.,0.,0.],[1.,0.,0.]]]);roots=zero.new_zeros(1,13)
    lo,hi,ok=intersect_reach_domain(zero,retreat,zero.new_zeros(1,2),zero.new_full((1,2),torch.inf),roots)
    assert ok.tolist()==[[True,False]]
    torch.testing.assert_close(lo[0,0],zero.new_tensor(2.-robot_reach_bound()))
    torch.testing.assert_close(hi[0,0],zero.new_tensor(2.+robot_reach_bound()))


def test_continuous_axial_gpu_solve_keeps_an_exact_nearest_pose():
    import pytest
    if not torch.cuda.is_available():pytest.skip('CUDA continuous axial optimizer')
    from gr00t.rl.robot_control.axial_pose_planning import solve_axial_coordinates
    from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
    from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz
    from gr00t.rl.robot_control.arm_model import read_arm_joint_limits
    from gr00t.rl.utils.b2z1_asset import ROBOT_URDF
    limits=torch.tensor(read_arm_joint_limits(ROBOT_URDF).copy(),device='cuda',dtype=torch.float64)
    root=torch.zeros(1,13,device='cuda',dtype=torch.float64);root[:,3]=1
    arm=limits.mean(-1)[None]
    pos,rot,_=b2z1_gripper_pose_and_jacobian(root[:,:3],root[:,[4,5,6,3]],arm)
    q=_matrix_to_quaternion_wxyz(rot)[:,None]
    retreat=pos.new_tensor([[[0.,0.,-1.]]])
    lower=pos.new_tensor([[.05]]);upper=lower+.2
    intercept=pos[:,None]+retreat*lower[...,None]
    r,detail=solve_axial_coordinates(intercept,retreat,q,lower,upper,torch.ones_like(lower,dtype=torch.bool),dict(root_states=root,arm_joint_positions=arm),limits)
    torch.testing.assert_close(r,lower,atol=1e-8,rtol=0)
    assert (detail['pregrasp_axial_pose_residuals']<1e-8).all()
