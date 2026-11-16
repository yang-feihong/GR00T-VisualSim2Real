import pytest,torch
from gr00t.rl.robot_control.precision import planning_tensor
from types import SimpleNamespace as NS
from gr00t.rl.pick import straight_insertion as line
from gr00t.rl.tests.test_pick_straight_insertion import simple_geometry,state

@pytest.mark.parametrize('device',['cpu','cuda'])
def test_nonconverging_geometry_cannot_hang_a_gpu_batch(monkeypatch,device):
    simple_geometry(monkeypatch,device);s,p,m=state(device,count=100);calls=[]
    def no_endpoint(target,pos,q,**kwargs):
        calls.append(1);return pos.new_full((len(pos),),.08)
    monkeypatch.setattr(line,'root_surface_clearance',no_endpoint)
    with pytest.raises(RuntimeError,match='256 steps'):
        line.plan_straight_insertion(s,p,m,.02,collision=NS(),target_geometry=object())
    assert len(calls)==256


def test_execution_motion_does_not_move_reference_target_or_support(monkeypatch):
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.pick.tensor_planning import TensorPickPlanningCoordinator
    from gr00t.rl.pick import tensor_planning
    from gr00t.rl.tests.test_pick_tensor_fsm import batch,mock_insertion_geometry
    env,controllers,s=batch(monkeypatch,count=2)
    for c in controllers:c.object_support_points=torch.zeros(8,3)
    fsm=TensorPickFSM(env,controllers);planner=TensorPickPlanningCoordinator(controllers)
    mock_insertion_geometry(monkeypatch,planner)
    fsm.axial_reference_object[:]=s['object_state'];fsm.axial_reference_root[:]=s['root_states']
    fsm.axial_start[:]=s['ee_pos'];fsm.axial_orientation[:]=s['ee_orn']
    fsm.axial_reference_ready[0]=True
    original=fsm.axial_reference_object.clone()
    s['object_state'][:,:3]+=torch.tensor([.2,.3,-.6]);s['root_states'][:,:3]+=.1
    old=tensor_planning.plan_straight_insertion;seen={}
    def capture(local,*args,**kwargs):
        seen.update(object=local['object_state'].clone(),root=local['root_states'].clone(),target=kwargs['target_geometry'])
        return old(local,*args,**kwargs)
    monkeypatch.setattr(tensor_planning,'plan_straight_insertion',capture)
    planner.plan_axial_insert(fsm,s,fsm.rows)
    torch.testing.assert_close(seen['object'][0],original[0])
    torch.testing.assert_close(seen['object'][1],s['object_state'][1])
    torch.testing.assert_close(seen['root'][0],fsm.axial_reference_root[0])
    torch.testing.assert_close(seen['target'].origins,planning_tensor(seen['object'][:,:3]))
