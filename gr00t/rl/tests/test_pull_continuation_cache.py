from types import SimpleNamespace
import torch
from gr00t.rl.auto_open.pull_continuation_cache import PullContinuationWitnesses
from gr00t.rl.auto_open.tensor_planning import TensorPlanningCoordinator
from gr00t.rl.robot_control.motion_targets import PaddedPathBank


def plan_values(owners, end, q, joints):
    return dict(valid=torch.ones(len(owners),dtype=torch.bool),
        positions=end[:,None].expand(-1,181,-1).clone(),
        orientations=q[:,None].expand(-1,181,-1).clone(),
        lengths=torch.full((len(owners),),181),contact=end.clone(),tip_local=end*.1,
        start_hinge_angle=end[:,0]*.1,end_hinge_angle=end[:,0]*0+.5235988)


def test_witness_is_for_selected_route_not_last_alternative_or_batch_order():
    cache=PullContinuationWitnesses(3,'cpu',plan_values)
    q=torch.tensor([[1.,0.,0.,0.]]).expand(2,-1)
    cache.begin_batch()
    cache(torch.tensor([2,0]),torch.tensor([[2.,0.,0.],[1.,0.,0.]]),q,torch.zeros(2,6))
    cache(torch.tensor([0]),torch.tensor([[9.,0.,0.]]),q[:1],torch.zeros(1,6))
    # The last endpoint passed continuation but its insertion route did not win.
    cache.on_selected(torch.tensor([0,2]),torch.tensor([[1.,0.,0.],[2.,0.,0.]]),q)
    assert cache.valid.tolist()==[True,False,True]
    assert cache.result()['positions'][[0,2],0,0].tolist()==[1.,2.]
    cache.begin_batch()
    cache(torch.tensor([1]),torch.tensor([[3.,0.,0.]]),q[:1],torch.zeros(1,6))
    cache.on_selected(torch.tensor([1]),torch.tensor([[3.,0.,0.]]),q[:1])
    assert cache.result()['positions'][:,0,0].tolist()==[1.,3.,2.]
    assert len(cache.pending)==1


def test_stage_installs_cached_pry_without_replanning_and_preserves_arc_origin():
    planner=TensorPlanningCoordinator.__new__(TensorPlanningCoordinator)
    def forbidden(*args,**kwargs):
        raise AssertionError('must not recompute pry after insertion')
    planner._plan_pull_open=forbidden
    planner._record_stats=lambda *args:None
    fsm=SimpleNamespace(pull_cycle=torch.ones(4,dtype=torch.long),
        pull_open_path=PaddedPathBank(4,256,'cpu'),
        pull_panel_contact=torch.zeros(4,3),pull_face_offset_local=torch.zeros(4,3),
        push_start_hinge_angle=torch.full((4,),.7),push_command_hinge_angle=torch.full((4,),.9),pull_open_end_hinge_angle=torch.zeros(4),failed=[])
    fsm.fail=lambda rows,code:fsm.failed.extend(rows.tolist())
    rows=torch.tensor([3,1]);end=torch.tensor([[3.,0.,0.],[1.,0.,0.]])
    q=torch.tensor([[1.,0.,0.,0.]]).expand(2,-1)
    plan=plan_values(rows,end,q,torch.zeros(2,6))
    planner._store_pull_open(fsm,rows,plan,plan['valid'])
    planner.plan_pull_open(fsm,{},torch.tensor([1,3]))
    assert not fsm.failed
    assert fsm.pull_open_path.length.tolist()==[0,181,0,181]
    assert fsm.pull_open_path.positions[[1,3],0,0].tolist()==[1.,3.]
    torch.testing.assert_close(fsm.push_start_hinge_angle[[1,3]],torch.tensor([.1,.3]))
    torch.testing.assert_close(fsm.push_command_hinge_angle[[1,3]],torch.tensor([.1,.3]))
    torch.testing.assert_close(fsm.pull_open_end_hinge_angle[[1,3]],torch.full((2,),.5235988))
    assert not planner.pull_open_cache['valid'].any()
    # The witness is consumed, never silently reused for a new cycle.
    planner.plan_pull_open(fsm,{},torch.tensor([1]))
    assert fsm.failed==[1]


def test_missing_witness_rejects_without_falling_back_to_replanning():
    planner=TensorPlanningCoordinator.__new__(TensorPlanningCoordinator)
    failed=[]
    planner._plan_pull_open=lambda *args:(_ for _ in ()).throw(AssertionError('replanned'))
    planner.plan_pull_open(SimpleNamespace(fail=lambda rows,code:failed.extend(rows.tolist())),{},torch.tensor([2]))
    assert failed==[2]
