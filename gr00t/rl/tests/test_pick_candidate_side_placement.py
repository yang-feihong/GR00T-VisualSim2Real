"""Every real placement gets its own batched wall constraints before IK."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.pick import pregrasp_search as search


class Scene:
    def select(self, rows):
        return self

    def rays(self, *args):
        raise AssertionError('The mock plane query owns obstacle evaluation')


@pytest.mark.parametrize('basket_task', [False, True])
@pytest.mark.parametrize('budget,expected_calls', [(6_000_000, 1), (8*100, 14)])
def test_independent_placement_masks_adjustments_and_bounded_parallel_dispatch(monkeypatch,budget,expected_calls,basket_task):
    n,count=2,search.CANDIDATE_COUNT
    p=torch.zeros(n,count,3,dtype=torch.float64)
    p[:,:,0]=torch.arange(n*count).reshape(n,count)
    q=p.new_tensor([1.,0,0,0]).expand(n,count,4)
    axis=p.new_tensor([0.,0,-1.]).expand_as(p)
    obj=p.new_zeros(n,13);obj[:,3]=1
    state=dict(object_state=obj,root_states=obj.clone())
    points=p.new_zeros(n,8,3);mask=torch.ones(n,8,dtype=torch.bool)
    allowed=torch.ones(n,count,dtype=torch.bool)
    calls=[]
    geometry=Scene()
    basket_model=object() if basket_task else None
    def plane(local,*,start,world_points,mask,q,axis,**kwargs):
        assert kwargs["obstacle_geometry"] is geometry
        assert kwargs["basket"] is basket_model
        ids=start[:,0].long();calls.append(len(ids))
        # Some global candidate IDs conflict; other rows retain their own mask.
        conflict=ids.remainder(5)==0
        shift=torch.zeros_like(start);shift[:,1]=.007
        return start+shift,dict(start_plane_side_conflict=conflict,
            start_plane_side_gaps_m=torch.stack((torch.where(conflict,.005,.020),start.new_full((len(ids),),.020)),-1),
            start_plane_side_object_edge_m=start.new_tensor([[-.020,.020]]).expand(len(ids),-1),
            start_plane_tip_coordinates_m=start.new_tensor([[-.030,.030]]).expand(len(ids),-1),
            start_plane_shift_interval_m=start.new_zeros(len(ids),2),
            start_wall_adjustment_world_m=shift,
            start_prism_axial_interval_m=start.new_zeros(len(ids),2))
    monkeypatch.setattr(search,'plane_side_placement',plane)
    monkeypatch.setattr(search,'SIDE_QUERY_POINT_BUDGET',budget)
    diagnostics={}
    adjusted,valid=search.candidate_side_placement(state,points,mask,p,q,axis,allowed,geometry,basket_model,diagnostics)
    assert len(calls)==expected_calls and sum(calls)==2*search.CANDIDATE_COUNT
    torch.testing.assert_close(valid,p[:,:,0].long().remainder(5)!=0)
    torch.testing.assert_close(adjusted,p)
    assert diagnostics['pregrasp_candidate_side_evaluated'].all()
    assert diagnostics['pregrasp_candidate_side_conflict'].shape==(2,search.CANDIDATE_COUNT)
    applied=diagnostics['pregrasp_candidate_start_wall_adjustment_world_m']
    assert not applied.any()  # Rejected midpoints were never applied.


def test_empty_bank_does_not_dispatch_side_queries(monkeypatch):
    def forbidden(*a,**kw):raise AssertionError('Empty bank must not query')
    monkeypatch.setattr(search,'plane_side_placement',forbidden)
    p=torch.zeros(1,search.CANDIDATE_COUNT,3);allowed=torch.zeros(1,search.CANDIDATE_COUNT,dtype=torch.bool)
    diagnostics={}
    result,valid=search.candidate_side_placement({},p[:,:8],allowed[:,:8],p,None,None,allowed,Scene(),None,diagnostics)
    assert result is p and not valid.any()
    assert not diagnostics['pregrasp_candidate_side_evaluated'].any()
    assert not diagnostics['pregrasp_candidate_side_conflict'].any()
    for key,width in [('start_plane_side_gaps_m',2),('start_plane_shift_interval_m',2),
                      ('start_wall_adjustment_world_m',3),('start_prism_axial_interval_m',2)]:
        value=diagnostics['pregrasp_candidate_'+key]
        assert value.shape==(1,search.CANDIDATE_COUNT,width)
        assert value.dtype==p.dtype and torch.isnan(value).all()


def test_rule_report_merge_preserves_empty_and_evaluated_object_groups(monkeypatch):
    from gr00t.rl.pick import rule_grasp
    monkeypatch.setattr(rule_grasp,'PREGRASP_BATCH_SIZE',1)
    monkeypatch.setattr(rule_grasp,'placement_profile',lambda points,*a,**k:
                        {'top_allowed':torch.ones(len(points),dtype=torch.bool)})
    monkeypatch.setattr(rule_grasp,'grasp_orientation',lambda state,*a:
                        (state['object_state'][:,3:7],{'mode':torch.zeros(len(state['object_state']),dtype=torch.long)}))
    def plane(state,*,start,**kwargs):
        return start,dict(start_plane_side_gaps_m=start.new_full((len(start),2),.020),
            start_plane_side_object_edge_m=start.new_tensor([-.020,.020]).expand(len(start),-1),
            start_plane_tip_coordinates_m=start.new_tensor([-.030,.030]).expand(len(start),-1),
            start_wall_adjustment_world_m=torch.zeros_like(start),
            start_prism_axial_interval_m=start.new_zeros(len(start),2))
    monkeypatch.setattr(search,'plane_side_placement',plane)
    def search_group(state,points,mask,ground,q,profile,limits,collision,scene,dt,*,capacity,**kwargs):
        n=len(points);p=points.new_zeros(n,search.CANDIDATE_COUNT,3)
        allowed=(state['object_state'][:,0]>0)[:,None].expand(n,search.CANDIDATE_COUNT)
        diagnostics={}
        search.candidate_side_placement(state,points,mask,p,
            q[:,None].expand(n,search.CANDIDATE_COUNT,4),torch.zeros_like(p),
            allowed,scene,None,diagnostics)
        return (p[:,:capacity],q[:,None].expand(n,capacity,4),torch.ones(n,dtype=torch.long)),diagnostics
    monkeypatch.setattr(rule_grasp,'search_pregrasp',search_group)
    points=torch.zeros(2,8,3,dtype=torch.float64);mask=torch.ones(2,8,dtype=torch.bool)
    obj=points.new_zeros(2,13);obj[:,3]=1;obj[1,0]=1
    path,report=rule_grasp.plan_rule_grasp({'object_state':obj},points,mask,
        points.new_zeros(2),None,None,Scene(),.02,capacity=2)
    assert len(path[0])==2
    evaluated=report['pregrasp_candidate_side_evaluated']
    assert not evaluated[0].any() and evaluated[1].all()
    gaps=report['pregrasp_candidate_start_plane_side_gaps_m']
    assert torch.isnan(gaps[0]).all()
    torch.testing.assert_close(gaps[1],torch.full_like(gaps[1],.020))


def test_selection_uses_centering_even_when_current_ee_is_at_other_candidate(monkeypatch):
    from gr00t.rl.pick.reference_placement import _open_fingertips
    p=-_open_fingertips().float().mean(0).expand(1,search.CANDIDATE_COUNT,3).clone()
    p[:,0,1]+=.1
    q=torch.tensor([1.,0,0,0]).expand(1,search.CANDIDATE_COUNT,4)
    allowed=torch.zeros(1,search.CANDIDATE_COUNT,dtype=torch.bool);allowed[:,[0,4]]=True
    obj=torch.zeros(1,13);obj[:,3]=1
    state=dict(ee_pos=p[:,0].clone(),ee_orn=q[:,0],root_states=torch.zeros(1,13),arm_joint_positions=torch.zeros(1,6),object_state=obj)
    from gr00t.rl.tests.pick_search_test_support import install_pose_bank
    install_pose_bank(monkeypatch,p,q,allowed)
    def solve(*a,query_mask,**kw):
        assert torch.equal(query_mask,allowed)
        return SimpleNamespace(position_error=torch.zeros_like(p),orientation_error=torch.zeros_like(p),arm_joint_positions=torch.zeros(1,search.CANDIDATE_COUNT,6))
    monkeypatch.setattr(search,'solve_pose_grid',solve)
    monkeypatch.setattr(search,'plan_ee_path',lambda local,end,end_q,*a,**kw:(torch.stack((local['ee_pos'],end),1),torch.stack((local['ee_orn'],end_q),1),torch.full((len(end),),2),torch.ones(len(end),dtype=torch.bool)))
    monkeypatch.setattr(search,'validate_pick_pose_path',lambda p,*a,**kw:(torch.ones(len(p),dtype=torch.bool),{}))
    collision=SimpleNamespace(gripper_clearance=lambda scene,p,q,**kw:torch.ones(p.shape[:2]))
    _,report=search.search_pregrasp(state,torch.zeros(1,8,3),torch.ones(1,8,dtype=torch.bool),torch.zeros(1),q[:,0],{},torch.tensor([[-3.,3.]]*6),collision,Scene(),.02,capacity=128)
    assert report['pregrasp_selected_candidate'].tolist()==[4]


def test_cached_open_gripper_envelope_preserves_all_width_projections():
    from gr00t.rl.pick.reference_placement import _open_gripper_points
    from gr00t.rl.pick.collision import ArmCollisionSamples
    model=ArmCollisionSamples.from_robot_usd(device='cpu')
    raw=torch.cat(model._gripper_local_surfaces(torch.zeros(1,3))).double()
    support=_open_gripper_points()
    axes=torch.randn(32,3,generator=torch.Generator().manual_seed(13),dtype=torch.float64)
    torch.testing.assert_close((axes@raw.T).amax(-1),(axes@support.T).amax(-1),atol=1e-12,rtol=0)
    torch.testing.assert_close((axes@raw.T).amin(-1),(axes@support.T).amin(-1),atol=1e-12,rtol=0)
    assert len(support)<len(raw)


def test_geometry_score_trades_center_offset_against_both_side_gaps():
    from gr00t.rl.pick.reference_placement import _open_fingertips
    p=-_open_fingertips().double().mean(0).expand(1,4,3).clone()
    p[0,1,1]+=.010
    q=p.new_tensor([1.,0,0,0]).expand(1,4,4)
    gaps=p.new_tensor([[[.015,.030],[.030,.030],[.025,.020],[float('inf'),float('inf')]]])
    cost,center,deficit=search.grasp_geometry_cost(p,q,p.new_zeros(1,3),gaps)
    # A 10mm off-center grip beats a centered one losing 30mm of mean clearance.
    assert cost[0,1]<cost[0,0]
    # Both sides contribute; redistributing equal total clearance is a tie.
    torch.testing.assert_close(deficit[0,0],deficit[0,2])
    assert torch.isfinite(cost).all() and cost[0,3]==0
    torch.testing.assert_close(center[0,1],p.new_tensor(.010))


def test_geometry_score_only_penalizes_afc_plane_normal_offset():
    from gr00t.rl.pick.reference_placement import _open_fingertips
    p=-_open_fingertips().double().mean(0).expand(1,4,3).clone()
    p[0,1,0]+=.3  # identity wrist inserts along X
    tips=_open_fingertips().double()
    axis=p.new_tensor([1.,0,0])
    normal=torch.linalg.cross(axis,tips[1]-tips[0]);normal/=normal.norm()
    transverse=torch.linalg.cross(normal,axis)
    p[0,2]+=normal*.02
    p[0,3]+=transverse*.02
    q=p.new_tensor([1.,0,0,0]).expand(1,4,4)
    gaps=p.new_full((1,4,2),float('inf'))
    cost,_,_=search.grasp_geometry_cost(p,q,p.new_zeros(1,3),gaps)
    torch.testing.assert_close(cost,p.new_tensor([[0.,0.,.02,0.]]),atol=1e-12,rtol=0)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_wrist_ranking_compares_absolute_center_offsets_between_banks(device):
    local=torch.tensor([[.03,.04,.05,.06,.07, 0.,.01,.02,.03,.04]], device=device)
    side=torch.zeros_like(local);valid=torch.ones_like(local,dtype=torch.bool)
    cost,penalty=search.pregrasp_selection_cost(local,side,valid,side)
    assert cost[0,0]>cost[0,5]
    assert cost[0,0]<cost[0,1] and cost[0,5]<cost[0,6]
    assert not penalty.any()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_tilt_is_allowed_only_when_its_clearance_gain_pays_for_lean(device):
    local=torch.zeros(1,10,device=device,dtype=torch.float64)
    side=local.clone();tilt=local.clone();tilt[:,5:]=torch.pi/6
    valid=torch.ones_like(local,dtype=torch.bool)
    cost,penalty=search.pregrasp_selection_cost(local,side,valid,tilt)
    torch.testing.assert_close(penalty[0,5],local.new_tensor(.030))
    assert cost[0,0]<cost[0,5]  # same clearance: do not lean 30 degrees
    side[:,:5]=.04
    cost,_=search.pregrasp_selection_cost(side,side,valid,tilt)
    assert cost[0,5]<cost[0,0]  # sufficient clearance gain still allows leaning
    valid[:,:5]=False
    cost,_=search.pregrasp_selection_cost(local,local,valid,tilt)
    assert torch.isinf(cost[:,:5]).all() and torch.isfinite(cost[:,5:]).all()
    valid[:]=False
    cost,_=search.pregrasp_selection_cost(local,local,valid,tilt)
    assert torch.isinf(cost).all() and not torch.isnan(cost).any()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_wrist_penalty_counts_full_rotation_including_gratuitous_flips(device):
    q=torch.tensor([[[1.,0,0,0],[0.,1,0,0],
                     [3**.5/2,0,.5,0]]],device=device,dtype=torch.float64)
    tilt=search.wrist_deviation(q,q[:,0])
    torch.testing.assert_close(tilt,tilt.new_tensor([[0.,torch.pi,torch.pi/3]]))


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_route_fallback_keeps_absolute_centering_across_wrists(device):
    # Wrist 0's centered route fails. Its offset route is still preferred to
    # wrist 1: their gaps are equal and wrist 1 would add 30deg of rotation.
    choice=torch.tensor([[0,4,5]],device=device)
    valid=torch.tensor([[False,True,True]],device=device)
    local=torch.zeros(1,10,device=device);local[:,4]=.04
    side=torch.zeros_like(local);angle=torch.zeros_like(local);angle[:,5:]=.03
    cost=search.pregrasp_route_cost(choice,valid,local,side,angle)
    assert cost.argmin(-1).tolist()==[1]
    # When both routes of wrist 0 exist, choose its better centered placement.
    valid[:]=True
    cost=search.pregrasp_route_cost(choice,valid,local,side,angle)
    assert cost.argmin(-1).tolist()==[0]
    torch.testing.assert_close(cost[0,1],local.new_tensor(.016))
