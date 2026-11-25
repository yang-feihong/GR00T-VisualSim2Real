"""Offline contracts for the isolated approach experiment."""
from types import SimpleNamespace
import torch

from gr00t.rl.robot_control.precision import planning_tensor
from gr00t.rl.auto_open import coupled_approach as c
from gr00t.rl.robot_control.scene_collision import BoxSceneCollision


class Model:
    half = torch.tensor([[.02,.02,.02]])
    joint_motion_radii = torch.ones(6)
    joints = [(0,0,None,None,None)]
    body_indices = torch.tensor([1])
    def affected_colliders(self, changed):
        return changed[:,0:1]
    def local_boxes(self,q):
        center = q.new_zeros(len(q),1,3)
        center[:,0,0] = .7+q[:,0]; center[:,0,2] = .3
        return center,torch.eye(3).expand(len(q),1,3,3)


def fixture(monkeypatch, obstacle, *, inputs=False):
    def fk(p,q,j):
        return p+p.new_tensor([.7,0.,.3]),torch.eye(3).double().expand(len(p),3,3),None
    def ik(p,q,**kw):
        j = torch.zeros(len(p),6,dtype=p.dtype)
        j[:,0] = p[:,0]-.7
        return SimpleNamespace(arm_joint_positions=j,exact=torch.ones(len(p),dtype=torch.bool))
    monkeypatch.setattr(c,'b2z1_gripper_pose_and_jacobian',fk)
    monkeypatch.setattr(c,'solve_pose_targets',ik)
    roots = torch.zeros(2,13); roots[:,2]=.5; roots[:,3]=1.
    state = dict(root_states=roots,dof_pos=torch.zeros(2,6))
    env = SimpleNamespace(device='cpu',dof_names=list(range(6)),arm_joint_ids=list(range(6)),
        dof_pos_limits=torch.tensor([[-3.,3.]]*6),dt=.02,_shared_robot_collision_model=Model())
    goals = torch.tensor([[.25,0.,0.],[.125,0.,0.]])
    routes = goals[:,None].clone()
    boxes = BoxSceneCollision(torch.tensor([[[obstacle,0.,.8]]]*2),
        torch.eye(3).expand(2,1,3,3),torch.tensor([[[.02,.1,.1]]]*2))
    if inputs:
        return env, state, goals, routes, boxes
    return c.plan_arm(env,state,goals,routes,torch.ones(2,dtype=torch.bool),boxes)


def test_zero_retraction_preserves_initial_joints_and_different_route_durations(monkeypatch):
    timeline, commands, valid, report = fixture(monkeypatch,2.)
    assert valid.all()
    assert not report['arm_retraction_m'].any()
    assert not commands.any()
    assert timeline.length.tolist() == [51,26]


def test_minimal_required_retraction_with_clearance_and_fixed_route(monkeypatch):
    timeline, commands, valid, report = fixture(monkeypatch,.96)
    assert valid.all()
    torch.testing.assert_close(report['arm_retraction_m'],planning_tensor(torch.tensor([.04,0.])))
    torch.testing.assert_close(timeline.poses[0,timeline.length[0]-1],torch.tensor([.25,0.,0.]))
    assert report['arm_joint_speed_valid'].all()
    assert torch.all(commands[:,0] == 0)
    torch.testing.assert_close(commands[0,timeline.length[0]-1,0],planning_tensor(torch.tensor(-.04)))


def test_initial_contact_can_depart_within_one_second(monkeypatch):
    _,_,valid,report = fixture(monkeypatch,.7)
    assert valid.all()
    assert not report["arm_initial_clear"].any()  # Diagnostic is not a hard gate.


def test_retimed_approach_uses_same_original_contact_departure(monkeypatch):
    from gr00t.rl.auto_open import coupled_timing
    from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory
    env,state,goals,routes,boxes = fixture(monkeypatch,.7,inputs=True)
    monkeypatch.setattr(coupled_timing,'b2z1_gripper_pose_and_jacobian',c.b2z1_gripper_pose_and_jacobian)
    monkeypatch.setattr(coupled_timing,'solve_pose_targets',c.solve_pose_targets)
    timeline = BasePoseTrajectory(2,'cpu')
    rows = torch.arange(2)
    timeline.install(rows,torch.zeros(2,3),routes,env.dt)
    result = coupled_timing.plan_local_timing(env,state,rows,timeline.poses,timeline.length,boxes)
    assert result.valid.all()
    assert not result.extra_time_s.any()


def test_base_and_ee_publish_same_preplanned_clock_without_joint_mode():
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory
    from gr00t.rl.robot_control.motion_targets import PaddedPathBank
    fsm=TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage=SimpleNamespace(APPROACH_HANDLE=1)
    fsm.device='cpu';fsm.dt=.02
    fsm.mask=lambda stage:torch.tensor([True])
    fsm.initial_arm_joint_target=torch.zeros(1,6)
    fsm.station_xy=torch.tensor([[.02,0.]])
    fsm.station_yaw=torch.zeros(1)
    fsm.pending_station_distance=torch.zeros(1)
    fsm.pending_yaw_error=torch.zeros(1)
    fsm.q_closed=torch.zeros(1)
    fsm.approach_trajectory=BasePoseTrajectory(1,'cpu')
    fsm.approach_trajectory.install(torch.tensor([0]),torch.zeros(1,3),torch.tensor([[[.02,0.,0.]]]),.02)
    fsm.coupled_approach_ee=PaddedPathBank(1,4096,'cpu')
    length=fsm.approach_trajectory.length
    p=torch.zeros(1,4096,3);p[0,:,0]=torch.arange(4096)*.001
    q=torch.zeros(1,4096,4);q[:,:,0]=1
    fsm.coupled_approach_ee.install_tensor(torch.tensor([0]),p,q,length)
    seen={}
    def track(state,rows,xy,yaw,*args,**kwargs):
        seen['xy']=xy.clone()
        return torch.zeros(1,3),torch.zeros(1),torch.zeros(1)
    fsm._track_station=track
    fsm.arm_pose_target=lambda rows,p,q,buffers:seen.update(ee=p.clone())
    fsm.arm_joint_target=lambda *a,**kw: (_ for _ in ()).throw(AssertionError('must publish EE target'))
    fsm.gripper_target=lambda *a,**kw:None
    for _ in range(7):
        index=fsm.approach_trajectory.index.clone()
        fsm.command_approach_handle({},None)
        torch.testing.assert_close(seen['xy'],fsm.approach_trajectory.poses[torch.tensor([0]),index,:2])
        torch.testing.assert_close(seen['ee'],p[torch.tensor([0]),index])


def test_runtime_approach_motion_matches_fsm_for_both_door_directions():
    """Explicit task motion selects the same stance table and stage logic."""
    import ast
    from pathlib import Path
    source=Path(__file__).parents[1]/'auto_open/runtime.py'
    tree=ast.parse(source.read_text())
    calls={node.func.id:node for node in ast.walk(tree)
           if isinstance(node,ast.Call) and isinstance(node.func,ast.Name)
           and node.func.id in ('plan_approach','TensorDoorFSM')}
    expressions={name:next(k.value for k in call.keywords if k.arg==key)
                 for name,call,key in [('motion',calls['plan_approach'],'motion'),
                                       ('pull',calls['TensorDoorFSM'],'pull_door')]}
    for configured in ('push','pull'):
        for direction in ('in','out'):
            args=SimpleNamespace(door_motion=configured,doorman_door_open_io=direction)
            actual={key:eval(compile(ast.Expression(value),str(source),'eval'),{'args':args})
                    for key,value in expressions.items()}
            assert actual['motion']==('pull' if actual['pull'] else 'push')


def test_contact_history_uses_route_length_without_truncating_commands(monkeypatch):
    from gr00t.rl.robot_control import path_acceptance
    original=path_acceptance.SceneContactDeparture
    histories=[]
    def create(*args,**kwargs):
        result=original(*args,**kwargs)
        histories.append(result)
        return result
    monkeypatch.setattr(path_acceptance,'SceneContactDeparture',create)
    timeline,commands,valid,_=fixture(monkeypatch,2.)
    assert valid.all()
    assert commands.shape[1]==timeline.capacity==4096
    assert len(histories)==1
    assert histories[0].pairs.shape[1]==int(timeline.length.max())==51
