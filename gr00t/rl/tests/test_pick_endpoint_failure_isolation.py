"""Unsolved endpoint rows reject only their own candidate or request."""
from types import SimpleNamespace
import math
import pytest
import torch

from gr00t.rl.robot_control.precision import planning_tensor, command_tensor
from gr00t.rl.pick import straight_insertion as line
from gr00t.rl.pick import pregrasp_search as search
from gr00t.rl.tests.test_pick_straight_insertion import state, simple_geometry

DEVICES=['cpu']+(['cuda'] if torch.cuda.is_available() else [])

@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('failed',[[False,True],[True,False],[True,True]])
def test_endpoint_nonconvergence_does_not_abort_other_rows(monkeypatch,device,failed):
    simple_geometry(monkeypatch,device)
    s,points,mask=state(device,count=2)
    target=SimpleNamespace(failed=torch.tensor(failed,device=device))
    def gap(target,p,q,maximum_distance_m,query_mask=None):
        return torch.where(target.failed,p.new_full((len(p),),.08),(.05-p[:,0]).clamp_max(maximum_distance_m))
    monkeypatch.setattr(line,'root_surface_clearance',gap)
    path,report=line.plan_straight_insertion(s,points,mask,.02,collision=object(),target_geometry=target)
    torch.testing.assert_close(report['depth_search_found'],~target.failed)
    assert torch.isfinite(path[0]).all()
    for i,bad in enumerate(failed):
        if bad:
            assert path[2][i]==1
            torch.testing.assert_close(path[0][i],planning_tensor(s['ee_pos'][i].expand_as(path[0][i])))
        else:
            assert report['insertion_distance_m'][i]>.04
            assert path[2][i]>1
            assert report['root_distance_m'][i]<=line.ROOT_DISTANCE_M+.00002


@pytest.mark.parametrize('device',DEVICES)
def test_failed_preview_is_removed_while_other_candidates_continue_centering(monkeypatch,device):
    s,points,mask=state(device,count=3)
    s['root_states']=points.new_zeros(3,13);s['root_states'][:,3]=1
    q=points.new_tensor([math.cos(.1),0,math.sin(.1),0]).expand(3,-1)
    monkeypatch.setattr(line,'gripper_pocket_geometry',lambda *a:{'front_x':.1})
    monkeypatch.setattr(line,'gripper_contact_profiles',lambda *a:None)
    monkeypatch.setattr(line,'balanced_placement',lambda local,center,*args:center)
    class Target:
        def __init__(self,ids):self.ids=ids
        def select(self,rows):return Target(self.ids[rows])
    calls=[]
    def endpoint(local,*,collision,target_geometry):
        calls.append(target_geometry.ids.clone())
        # A nonzero correction ensures surviving candidates take further iterations.
        end=local['object_state'][:,:3]-q[0].new_tensor([0,.01,0])
        return end,{'endpoint_found':target_geometry.ids!=1}
    monkeypatch.setattr(line,'insertion_endpoint',endpoint)
    start,report=line.insertion_start(s,points,mask,q,.08,object(),target_geometry=Target(torch.arange(3,device=device)))
    assert len(calls)>1
    assert calls[0].tolist()==[0,1,2]
    assert all(x.tolist()==[0,2] for x in calls[1:])
    assert report['endpoint_preview_found'].tolist()==[True,False,True]
    assert torch.isfinite(start).all()


def test_failed_preview_masks_only_its_five_position_variants(monkeypatch):
    from gr00t.rl.tests.test_pick_search_geometry import profile
    s,points,mask=state('cpu',top=True)
    s['root_states']=torch.zeros(1,13);s['root_states'][:,3]=1
    def start(local,cloud,mask,q,*args,**kwargs):
        found=torch.ones(len(q),dtype=torch.bool);found[3]=False
        return local['ee_pos']+torch.tensor([.5,0,.8]),{'endpoint_preview_found':found}
    monkeypatch.setattr(search,'insertion_start',start)
    diagnostic={}
    _,_,allowed=search.pose_candidates(s,points,mask,torch.zeros(1),s['ee_orn'],profile(1,True),None,None,.08,diagnostics=diagnostic)
    assert allowed.sum()==130
    assert not allowed[0,15:20].any()
    torch.testing.assert_close(diagnostic['pregrasp_candidate_endpoint_preview_found'],allowed)


def test_execution_endpoint_failure_fails_only_its_request_before_publication(monkeypatch):
    from gr00t.rl.pick import tensor_planning
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.pick.tensor_planning import TensorPickPlanningCoordinator
    from gr00t.rl.tests.test_pick_tensor_fsm import batch,mock_insertion_geometry
    from gr00t.rl.tests.test_pick_grasp_rules import boxes
    env,controls,s=batch(monkeypatch,count=2)
    for c in controls:c.object_support_points=boxes([[.06,.06,.04]],'cpu')[0]
    fsm=TensorPickFSM(env,controls);planner=TensorPickPlanningCoordinator(controls)
    mock_insertion_geometry(monkeypatch,planner)
    original=tensor_planning.plan_straight_insertion
    def plan(*args,**kwargs):
        path,report=original(*args,**kwargs);report['depth_search_found']=torch.tensor([False,True])
        return path,report
    monkeypatch.setattr(tensor_planning,'plan_straight_insertion',plan)
    fsm.stage.fill_(int(fsm.Stage.AXIAL_INSERT));before=fsm.arm_path.positions[0].clone()
    planner.plan_axial_insert(fsm,s,fsm.rows)
    assert fsm.failure_code.tolist()==[25,0]
    assert fsm.stage.tolist()==[int(fsm.Stage.FAILURE),int(fsm.Stage.AXIAL_INSERT)]
    torch.testing.assert_close(fsm.arm_path.positions[0],before)
    assert fsm.arm_path.length[1]>1
    planner.finish_diagnostics()
    assert controls[0].planning_diagnostics['axial_insertion']['failure']=='insertion_root_or_support_endpoint_not_found'
    assert 'failure' not in controls[1].planning_diagnostics['axial_insertion']


def test_one_failed_preview_still_finds_a_route_from_other_candidates(monkeypatch):
    from gr00t.rl.tests.test_pick_search_geometry import profile
    s,points,mask=state('cpu',top=True)
    s['root_states']=torch.zeros(1,13);s['root_states'][:,3]=1
    s['arm_joint_positions']=torch.zeros(1,6)
    def start(local,cloud,mask,q,*args,**kwargs):
        found=torch.ones(len(q),dtype=torch.bool);found[0]=False
        return local['ee_pos']+torch.tensor([.5,0,.8]),{'endpoint_preview_found':found}
    def solve(p,q,*args,**kwargs):
        assert not kwargs['query_mask'][0,:5].any()
        return SimpleNamespace(position_error=torch.zeros_like(p),orientation_error=torch.zeros_like(p),arm_joint_positions=p.new_zeros(1,135,6))
    def route(local,end,q,*args,**kwargs):
        return torch.stack([local['ee_pos'],end],1),torch.stack([local['ee_orn'],q],1),torch.full((len(end),),2),torch.ones(len(end),dtype=torch.bool)
    monkeypatch.setattr(search,'insertion_start',start)
    monkeypatch.setattr(search,'solve_pose_grid',solve)
    monkeypatch.setattr(search,'plan_ee_path',route)
    monkeypatch.setattr(search,'validate_pick_pose_path',lambda p,*args,**kwargs:(torch.ones(len(p),dtype=torch.bool),{}))
    scene=SimpleNamespace();scene.select=lambda rows:scene
    collision=SimpleNamespace(gripper_clearance=lambda g,p,q,**kwargs:p.new_full(p.shape[:2],.01))
    _,report=search.search_pregrasp(s,points,mask,torch.zeros(1),s['ee_orn'],profile(1,True),torch.tensor([[-3.,3.]]*6),collision,scene,.02)
    assert report['transit_collision_free_route_found'].all()
    assert report['pregrasp_selected_candidate'][0]>=5
    assert not report['pregrasp_candidate_reachable'][0,:5].any()


def test_side_seed_preview_is_deferred_until_positions_are_constructed(monkeypatch):
    s,points,mask=state('cpu')
    s['root_states']=torch.zeros(1,13);s['root_states'][:,3]=1
    q=torch.tensor([[math.cos(.1),0.,math.sin(.1),0.]])
    monkeypatch.setattr(line,'gripper_pocket_geometry',lambda *a:{'front_x':.1})
    monkeypatch.setattr(line,'gripper_contact_profiles',lambda *a:None)
    monkeypatch.setattr(line,'balanced_placement',lambda local,center,*args:center)
    def premature(*args,**kwargs):raise AssertionError('A side seed is not the constructed capture line')
    monkeypatch.setattr(line,'insertion_endpoint',premature)
    start,report=line.insertion_start(s,points,mask,q,.08,object(),target_geometry=object(),preview_mask=torch.tensor([False]))
    assert torch.isfinite(start).all()
    assert report['endpoint_preview_found'].all()
