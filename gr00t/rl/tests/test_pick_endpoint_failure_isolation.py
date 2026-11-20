"""Unsolved endpoint rows reject only their own candidate or request."""
from types import SimpleNamespace
import pytest
import torch

from gr00t.rl.robot_control.precision import planning_tensor
from gr00t.rl.pick import straight_insertion as line
from gr00t.rl.pick import pregrasp_search as search
from gr00t.rl.tests.test_pick_straight_insertion import state, simple_geometry

DEVICES=['cpu']+(['cuda'] if torch.cuda.is_available() else [])

@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('failed',[[False,True],[True,False],[True,True]])
def test_nonfinite_axial_geometry_does_not_abort_other_rows(monkeypatch,device,failed):
    simple_geometry(monkeypatch,device)
    s,points,mask=state(device,count=2)
    target=SimpleNamespace(failed=torch.tensor(failed,device=device))
    def gap(target,p,q,axis):
        return torch.where(target.failed,p.new_full((len(p),),torch.inf),.05-p[:,0])
    monkeypatch.setattr(line,'root_axial_clearance',gap)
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




def test_failed_endpoint_rejects_only_its_own_constructed_candidate(monkeypatch):
    from gr00t.rl.tests.test_pick_systematic_sampling import fixture
    from gr00t.rl.pick import grasp_sampling
    s,profile,points,mask,world,g,bases,*_=fixture(True,True)
    ground=points.new_zeros(1)
    _,_,initial=search.pose_candidates(s,points,mask,ground,bases[:,0],profile,None,None)
    assert initial.any()
    original=grasp_sampling.surface_base_frames
    monkeypatch.setattr(grasp_sampling,'surface_base_frames',lambda *args:original(*args[:-1],None))
    rejected=[]
    def endpoint(local,**kwargs):
        ok=torch.ones(len(local['ee_pos']),dtype=torch.bool)
        if not rejected:
            ok[0]=False;rejected.append(local['ee_pos'][0].clone())
        return local['ee_pos'],{'endpoint_found':ok}
    monkeypatch.setattr(line,'insertion_endpoint',endpoint)
    target=SimpleNamespace();target.select=lambda rows:target
    p,_,allowed=search.pose_candidates(s,points,mask,ground,bases[:,0],profile,object(),None,target_geometry=target)
    assert allowed.sum()==initial.sum()-1
    removed=initial&~allowed
    assert removed.sum()==1
    torch.testing.assert_close(p[removed][0],rejected[0])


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
