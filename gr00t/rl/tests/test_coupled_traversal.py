"""Doorway dog/arm coordination: fixed-start stow is not a prerequisite."""
from types import SimpleNamespace
import pytest
import torch

from gr00t.rl.auto_open.coupled_traversal import CoupledTraversalAcceptance, filtered_joint_commands
from gr00t.rl.robot_control.scene_collision import BoxSceneCollision


class Model:
    names = ['base_link', 'link06']
    half = torch.tensor([[.02, .02, .02], [.02, .02, .02]])
    joint_motion_radii = torch.ones(6)
    joints = [(0, 0, None, None, None)]
    body_indices = torch.tensor([0, 1])
    nonfoot = torch.tensor([True, True])
    def affected_colliders(self, changes):
        return torch.stack((changes[:, 0]&False, changes[:, 0]), -1)
    def local_boxes(self, q):
        center = q.new_zeros(len(q), 2, 3)
        center[:, 1, 0] = .7+q[:, 0]
        center[:, 1, 2] = .3
        return center, torch.eye(3, device=q.device).expand(len(q), 2, 3, 3)


def fixture(device='cpu', count=1):
    model = Model()
    model.half = model.half.to(device);model.joint_motion_radii = model.joint_motion_radii.to(device)
    model.body_indices = model.body_indices.to(device);model.nonfoot = model.nonfoot.to(device)
    roots = torch.zeros(count, 13, device=device);roots[:, 2]=.5;roots[:, 3]=1.
    state = dict(root_states=roots, dof_pos=torch.zeros(count, 6, device=device))
    env = SimpleNamespace(device=device, dof_names=list(range(6)), arm_joint_ids=torch.arange(6, device=device),
        dof_pos_limits=torch.tensor([[-3.,3.]]*6, device=device), dt=.02, _shared_robot_collision_model=model,
        arm_joint_safety_targets=torch.zeros(count,6,device=device),
        teleop_arm_joint_limited_targets=torch.zeros(count,6,device=device),
        teleop_arm_joint_speed_limits=torch.ones(6,device=device),arm_joint_target_speed_limit=3.,
        teleop_arm_joint_control_mask=torch.zeros(count,device=device,dtype=torch.bool),
        _arm_pos_targets_for_step=torch.zeros(count,6,device=device))
    # Retraction at the initial station crosses the rear obstacle. Holding the
    # arm rigid during travel instead hits the front obstacle. Moving together fits.
    centers = torch.tensor([[[.6,0.,.8],[1.1,0.,.8]]], device=device).expand(count,-1,-1).clone()
    scene = BoxSceneCollision(centers,torch.eye(3,device=device).expand(count,2,3,3),
                               torch.full_like(centers,.02))
    target = torch.zeros(count,6,device=device);target[:,0]=-.2
    goal = torch.tensor([[.4,0.,0.]],device=device).expand(count,-1).clone()
    return env,state,scene,target,goal


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_joint_search_moves_with_dog_when_stationary_middle_ramp_hits_obstacle(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from gr00t.rl.robot_control.pose_collision import RobotPoseCollision
    env,state,scene,target,goal=fixture(device)
    rows=torch.tensor([0],device=device)
    frozen=RobotPoseCollision.from_env(env,state,scene)
    frozen.margin=frozen.margin.new_tensor([.05,.05,.025])
    assert not frozen.clear(rows,goal).item()  # Rigid arm cannot travel to the goal.
    middle_state={**state,'dof_pos':state['dof_pos'].clone()}
    middle_state['dof_pos'][:,0]=-.1  # An intermediate fixed-base middle-ramp point.
    intermediate=RobotPoseCollision.from_env(env,middle_state,scene)
    intermediate.margin=intermediate.margin.new_tensor([.05,.05,.025])
    assert not intermediate.clear(rows,torch.zeros(1,3,device=device)).item()
    acceptance=CoupledTraversalAcceptance(env,state,target,scene)
    assert acceptance(rows,goal,goal[:,None]).item()
    length=int(acceptance.timeline.length[0])
    assert acceptance.timeline.poses[0,1,0]>0  # No initial fixed-base preparation.
    torch.testing.assert_close(acceptance.commands[0,0],env.arm_joint_safety_targets[0])
    torch.testing.assert_close(acceptance.commands[0,length-1],target[0])
    assert (acceptance.commands[0,:length,0]<0).any()
    assert acceptance.report['arm_dense_valid'].item()


def test_unreachable_arm_route_is_rejected_without_executing_a_middle_preparation():
    env,state,scene,target,goal=fixture()
    scene.half[:,:,1]=2.;scene.half[:,:,2]=2.
    # A wall across every intermediate arm realization, not a narrow obstacle.
    scene.centers[:,0,0]=.7;scene.half[:,0,0]=.5
    acceptance=CoupledTraversalAcceptance(env,state,target,scene)
    assert not acceptance(torch.tensor([0]),goal,goal[:,None]).item()
    assert not acceptance.timeline.length.any()


def test_successful_subset_does_not_overwrite_another_environment_clock():
    env,state,scene,target,goal=fixture(count=2)
    acceptance=CoupledTraversalAcceptance(env,state,target,scene)
    assert acceptance(torch.tensor([1]),goal[1:],goal[1:,None]).item()
    assert acceptance.valid.tolist()==[False,True]
    assert acceptance.timeline.length[0]==0 and acceptance.timeline.length[1]>0


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_dense_departure_rejection_searches_another_coordinated_prefix(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    env,state,_,target,goal=fixture(device)
    goal[:,0]=.15
    # The arm starts 1cm from the bar: inherited clearance deficit, not a new
    # contact. A late minimum-cost retraction separates then re-enters that
    # deficit. An earlier retraction while the dog moves satisfies the SAME
    # departure certificate and reaches the same middle target.
    scene=BoxSceneCollision(target.new_tensor([[[.75,0.,.8]]]),
        torch.eye(3,device=device).expand(1,1,3,3),target.new_full((1,1,3),.02))
    acceptance=CoupledTraversalAcceptance(env,state,target,scene)
    assert acceptance(torch.tensor([0],device=device),goal,goal[:,None]).item()
    assert 1<=acceptance.report['arm_dense_replans'].item()<=4
    assert acceptance.report['arm_dense_valid'].item()
    length=acceptance.timeline.length.item()
    assert 0<=acceptance.report['arm_first_dense_rejection_frame'].item()<length
    moving=acceptance.timeline.poses[0,:length,0]<goal[0,0]-.001
    assert acceptance.timeline.poses[0,1,0]>0
    assert (acceptance.commands[0,:length,0][moving]<-.001).any()
    torch.testing.assert_close(acceptance.commands[0,0],env.arm_joint_safety_targets[0])
    torch.testing.assert_close(acceptance.commands[0,length-1],target[0])


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_dense_replan_leaves_a_previously_certified_owner_bitwise_unchanged(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    env,state,_,target,goal=fixture(device,count=2)
    goal[:,0]=.15
    scene=BoxSceneCollision(target.new_tensor([[[.75,0.,.8]],[[5.,0.,.8]]]),
        torch.eye(3,device=device).expand(2,1,3,3),target.new_full((2,1,3),.02))
    reference=CoupledTraversalAcceptance(env,state,target,scene)
    assert reference(torch.tensor([1],device=device),goal[1:],goal[1:,None]).item()
    acceptance=CoupledTraversalAcceptance(env,state,target,scene)
    assert acceptance(torch.arange(2,device=device),goal,goal[:,None]).all()
    assert acceptance.report['arm_dense_replans'][0]>0
    assert acceptance.report['arm_dense_replans'][1]==0
    assert acceptance.report['arm_first_dense_rejection_frame'][1]==-1
    assert torch.equal(acceptance.timeline.poses[1],reference.timeline.poses[1])
    assert torch.equal(acceptance.commands[1],reference.commands[1])


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_inherited_contact_does_not_admit_an_unsafe_fixed_middle_endpoint(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    env,state,_,target,goal=fixture(device)
    goal[:,0]=.05;target[:,0]=-.1
    scene=BoxSceneCollision(target.new_tensor([[[.7,0.,.8]]]),
        torch.eye(3,device=device).expand(1,1,3,3),target.new_full((1,1,3),.02))
    acceptance=CoupledTraversalAcceptance(env,state,target,scene)
    assert not acceptance(torch.tensor([0],device=device),goal,goal[:,None]).item()
    # Every path ends at the same forbidden geometry. Do not spend four
    # retries excluding hold edges or borrow another owner's longer clock.
    assert acceptance.report['arm_dense_replans'].item()==1
    assert not acceptance.timeline.length.any()


def test_arm_can_finish_at_body_endpoint_when_obstacle_delays_its_motion():
    env,state,scene,target,goal=fixture()
    class DelayedArmModel(Model):
        def local_boxes(self,q):
            center=q.new_zeros(len(q),2,3)
            center[:,1,0]=.7
            center[:,1,1]=q[:,0]
            center[:,1,2]=.3
            return center,torch.eye(3,device=q.device).expand(len(q),2,3,3)
    env._shared_robot_collision_model=DelayedArmModel()
    # Retraction crosses this bar until the body is almost at its endpoint.
    # The endpoint itself admits the whole arm motion, which needs more time
    # than remains in the body route. No initial stationary preparation is needed.
    scene=BoxSceneCollision(torch.tensor([[[.4,-.2,.8]]]),
                           torch.eye(3).expand(1,1,3,3),
                           torch.tensor([[[.6,.02,.02]]]))
    target[:,0]=-.4
    acceptance=CoupledTraversalAcceptance(env,state,target,scene)
    assert acceptance(torch.tensor([0]),goal,goal[:,None]).item()
    length=int(acceptance.timeline.length[0])
    assert acceptance.timeline.poses[0,1,0]>0
    assert torch.equal(acceptance.timeline.poses[0,length-1],goal[0])
    torch.testing.assert_close(acceptance.commands[0,length-1],target[0])


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_fused_two_limiter_prediction_is_bitwise_equal_to_native_torch_operations():
    generator=torch.Generator().manual_seed(16)
    raw=torch.randn(3,137,6,generator=generator)
    limited=torch.randn(3,6,generator=generator);safety=torch.randn(3,6,generator=generator)
    steps=torch.tensor([.02,.01,.03,.04,.02,.05])
    expected=[];ll=limited.cuda();ss=safety.cuda();rr=raw.cuda();step=steps.cuda()
    for tick in range(raw.shape[1]):
        ll=ll+(rr[:,tick]-ll).clamp(-step,step)
        ss=ss+(ll-ss).clamp(-.06,.06)
        expected.append(ss.clone())
    expected=torch.stack(expected,1)
    actual=filtered_joint_commands(rr,limited.cuda(),safety.cuda(),step,.06)
    assert torch.equal(actual,expected)
