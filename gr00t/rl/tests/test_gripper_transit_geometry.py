from types import SimpleNamespace

import torch
import pytest

from gr00t.rl.auto_open.gripper_transit_geometry import (
    GripperTransitGeometry, stow_aperture_commands, stow_path_clear,
    select_stow_closure, stow_gripper_target,
)
from gr00t.rl.auto_open.joint_grasp import rotate
from gr00t.rl.robot_control.ee_planning import sampled_ee_contact_clear
from gr00t.rl.robot_control.scene_collision import BoxSceneCollision


def model():
    signs = torch.tensor([[x,y,z] for x in (-1,1) for y in (-1,1)
                          for z in (-1,1)], dtype=torch.float64)
    def moving_pose(angle):
        return torch.stack(((angle/2).cos(),angle*0,(angle/2).sin(),angle*0),-1)
    class Model(SimpleNamespace):
        @property
        def original_mesh_spec(self):
            from gr00t.rl.robot_control.convex_mesh_collision import ConvexParts
            return ConvexParts(list(self.fixed_box_corners)+list(self.moving_box_corners))
    return Model(
        fixed_box_corners=(signs*.005)[None],
        moving_box_corners=(signs*.003+signs.new_tensor([.1,0.,0.]))[None],
        moving_pose=moving_pose, pivot=signs.new_zeros(3),
    )


def obstacle(center):
    center = torch.as_tensor(center, dtype=torch.float64).reshape(1,1,3)
    scene = BoxSceneCollision(center,torch.eye(3,dtype=torch.float64)[None,None],
                              center.new_full((1,1,3),.001))
    scene.update = lambda state: None
    return scene


def poses(count):
    p=torch.zeros(1,count,3,dtype=torch.float64)
    q=p.new_tensor([1.,0.,0.,0.]).reshape(1,1,4).expand(1,count,4)
    return p,q


def test_closing_finger_cannot_pass_through_a_mid_sweep_obstacle_missed_by_open_bounds():
    m=model();angles=torch.tensor([[-torch.pi/3,-.55,0.]],dtype=torch.float64)
    contact=rotate(m.moving_pose(angles[:,1]),torch.tensor([[.1,0.,0.]],dtype=torch.float64))[0]
    scene=obstacle(contact);rows=torch.tensor([0]);p,q=poses(3)
    opened=GripperTransitGeometry(scene,rows,m,angles[:,:1])
    timed=GripperTransitGeometry(scene,rows,m,angles)
    assert sampled_ee_contact_clear(opened,opened,p,q,torch.tensor([3]),.02).item()
    assert not sampled_ee_contact_clear(timed,timed,p,q,torch.tensor([3]),.02).item()


def test_full_fixed_hand_parts_are_checked_alongside_the_moving_finger():
    m=model();m.fixed_box_corners=torch.cat((m.fixed_box_corners,
        m.fixed_box_corners+m.pivot.new_tensor([-.08,0.,0.])),0)
    geometry=GripperTransitGeometry(obstacle([-.08,0.,0.]),torch.tensor([0]),m,
                                    torch.zeros(1,1))
    p,q=poses(1)
    assert (geometry.clearance(p,q,.0061,None)<=0).item()


def test_bisection_reuses_exact_clear_components_without_losing_near_contact():
    m=model();m.fixed_box_corners=torch.cat((m.fixed_box_corners,
        m.fixed_box_corners+m.pivot.new_tensor([.2,0.,0.])),0)
    scene=obstacle([.0055,0.,0.]);counts=[]
    def clear_convex_pairs(rows,vertices,spec,margin):
        counts.append(len(spec.parts))
        pairs=spec.box_pairs(vertices,scene.centers[rows],scene.axes[rows],scene.half[rows],margin,affine_topology=True)
        return pairs,torch.isfinite(vertices).all((-1,-2))
    scene.clear_convex_pairs=clear_convex_pairs
    geometry=GripperTransitGeometry(scene,torch.tensor([0]),m,torch.zeros(1,1))
    p,q=poses(1);gap=geometry.clearance(p,q,.0061,None)
    assert counts[0]==3 and counts[1:]==[1]*13
    assert abs(float(gap)+.0005-1e-7)<=float((torch.maximum(
        (m.fixed_box_corners.amax(-2)-m.fixed_box_corners.amin(-2)).amax(),
        (m.moving_box_corners.amax(-2)-m.moving_box_corners.amin(-2)).amax())/2+.0061)/2**12)


def test_query_mask_and_selected_environment_identity_survive_bounded_batches():
    m=model();seen=[]
    class Scene:
        def clear_convex_pairs(self,rows,corners,spec,margin):
            seen.extend(rows.tolist())
            assert len(rows)<=2
            return torch.ones((*corners.shape[:2],0),dtype=torch.bool),torch.ones(corners.shape[:2],dtype=torch.bool)
    geometry=GripperTransitGeometry(Scene(),torch.tensor([9,3,7]),m,
                                    torch.zeros(3,1)).select(torch.tensor([2,0]))
    geometry.query_batch_size=2
    p,q=poses(3);p=p.expand(2,-1,-1);q=q.expand(2,-1,-1)
    mask=torch.tensor([[True,False,True],[False,True,False]])
    gap=geometry.clearance(p,q,.0061,mask)
    assert seen==[7,7,9]
    torch.testing.assert_close(gap,torch.full_like(gap,.0061))
    empty=geometry.select(torch.empty(0,dtype=torch.long))
    assert empty.clearance(p[:0],q[:0],.0061,None).shape==(0,3)


def test_stow_schedule_matches_actual_command_buffer_slew_and_task_ramp():
    from gr00t.rl.robot_control.execution import TensorCommandBuffers
    opened=torch.tensor([-torch.pi/3,-torch.pi/3]);closed=torch.zeros(2)
    previous=torch.tensor([-1.04,-.2]);immediate=torch.tensor([False,True])
    expected=stow_aperture_commands(previous,opened,closed,immediate,100,.02)
    buffers=TensorCommandBuffers(torch.zeros(2,3),torch.zeros(2,3),torch.zeros(2,3),
        previous[:,None].clone(),torch.zeros(2,4),torch.zeros(2,dtype=torch.bool),
        torch.zeros(2,6),torch.zeros(2,dtype=torch.bool))
    env=SimpleNamespace(dt=.02,gripper_pos_targets=previous[:,None].clone(),
        teleop_arm_joint_control_mask=torch.zeros(2,dtype=torch.bool),
        teleop_raw_commands=torch.zeros(2,3),teleop_raw_ee_goal_cart=torch.zeros(2,3),
        teleop_raw_ee_goal_orn_delta_rpy=torch.zeros(2,3),
        teleop_world_ee_goal_orn_quat=torch.zeros(2,4),
        teleop_world_ee_goal_orn_quat_enabled=torch.zeros(2,dtype=torch.bool),
        teleop_arm_joint_pos_targets=torch.zeros(2,6))
    for tick in range(100):
        fraction=torch.tensor(min((tick+1)/50.,1.))
        buffers.gripper[:,0]=torch.where(immediate,closed,(1.-fraction)*opened+fraction*closed)
        buffers.flush(env)
        torch.testing.assert_close(expected[:,tick],env.gripper_pos_targets[:,0],rtol=0,atol=0)
    torch.testing.assert_close(expected[:,-1],closed,rtol=0,atol=0)


def test_short_ee_path_still_checks_closure_after_the_last_reference():
    m=model();scene=obstacle([.1,0.,0.]);p,q=poses(2);rows=torch.tensor([0])
    state=dict(ee_pos=p[:,0],ee_orn=q[:,0],gripper_position=torch.tensor([[-torch.pi/3]]),
               gripper_command=torch.tensor([[-torch.pi/3]]))
    planner=SimpleNamespace(planning_environment=SimpleNamespace(dt=.02),
                            retract_scene=scene,joint_grasp_model=m)
    fsm=SimpleNamespace(q_open=torch.tensor([-torch.pi/3]),q_closed=torch.zeros(1),
                        stage=torch.tensor([1]),Stage=SimpleNamespace(STOW_ARM_AFTER_PULL=2,
                                                                     STOW_ARM_AFTER_PUSH=3))
    assert not stow_path_clear(planner,fsm,state,rows,p,q,torch.tensor([2])).item()
    planner.retract_scene=obstacle([1.,0.,0.])
    assert stow_path_clear(planner,fsm,state,rows,p,q,torch.tensor([2])).item()


def test_withdrawal_replans_closure_timing_instead_of_rejecting_a_clear_open_hand_route():
    m=model();angle=torch.tensor([-.55],dtype=torch.float64)
    contact=rotate(m.moving_pose(angle),torch.tensor([[.1,0.,0.]],dtype=torch.float64))[0]
    scene=obstacle(contact);p,q=poses(101);p[0,60:,1]=torch.linspace(0,.2,41)
    rows=torch.tensor([0]);lengths=torch.tensor([101])
    state=dict(ee_pos=p[:,0],ee_orn=q[:,0],gripper_position=torch.tensor([[-torch.pi/3]]),
               gripper_command=torch.tensor([[-torch.pi/3]]))
    planner=SimpleNamespace(planning_environment=SimpleNamespace(dt=.02),
                            retract_scene=scene,joint_grasp_model=m)
    fsm=SimpleNamespace(q_open=torch.tensor([-torch.pi/3]),q_closed=torch.zeros(1),
                        stage=torch.tensor([1]),Stage=SimpleNamespace(STOW_ARM_AFTER_PULL=2,STOW_ARM_AFTER_PUSH=3))
    opened=GripperTransitGeometry(scene,rows,m,state['gripper_position'])
    assert sampled_ee_contact_clear(opened,opened,p,q,lengths,.02).item()
    okay,delay,checks=select_stow_closure(planner,fsm,state,rows,p,q,lengths)
    assert not checks['simultaneous_clear'].item()
    assert okay.item() and checks['delayed_clear'].item() and delay.item()==101
    # Delaying closure cannot admit an obstacle at the final closed-hand hold.
    planner.retract_scene=obstacle([.1,.2,0.])
    okay,_,_=select_stow_closure(planner,fsm,state,rows,p,q,lengths)
    assert not okay.item()


def test_delayed_schedule_matches_buffer_slew_for_mixed_rows_and_holds_incoming_command():
    from gr00t.rl.robot_control.execution import GRIPPER_COMMAND_MAX_SPEED_RAD_S
    previous=torch.tensor([-.9,-.3]);opened=torch.tensor([-1.,-1.]);closed=torch.zeros(2)
    immediate=torch.tensor([False,True]);delay=torch.tensor([37,8]);held=previous.clone()
    trajectory=stow_aperture_commands(previous,opened,closed,immediate,120,.02,delay_steps=delay)
    for tick in range(120):
        target=stow_gripper_target(torch.full_like(delay,tick+1),opened,closed,immediate,delay,held)
        previous=previous+(target-previous).clamp(-GRIPPER_COMMAND_MAX_SPEED_RAD_S*.02,
                                                GRIPPER_COMMAND_MAX_SPEED_RAD_S*.02)
        torch.testing.assert_close(trajectory[:,tick],previous,rtol=0,atol=0)
    torch.testing.assert_close(trajectory[0,:37],held[0].expand(37),rtol=0,atol=0)


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_restore_plan_installs_int32_path_delays_and_float64_planning_commands(monkeypatch,device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from gr00t.rl.auto_open.tensor_stage_planning import GPUStagePlanningMixin
    from gr00t.rl.robot_control.motion_targets import PaddedPathBank
    from gr00t.rl.robot_control.stages import TensorStageLifecycle
    import gr00t.rl.auto_open.gripper_transit_geometry as transit
    n=5;rows=torch.tensor([4,1,3],device=device)
    stage_enum=SimpleNamespace(STOW_ARM_AND_CLOSE_GRIPPER=1,STOW_ARM_AFTER_PULL=2,STOW_ARM_AFTER_PUSH=3)
    identity=torch.tensor([1.,0.,0.,0.],device=device).expand(n,4).clone()
    zeros=torch.zeros(n,3,device=device)
    env=SimpleNamespace(get_goal_reference_quat=lambda:identity,
                        get_goal_reference_origin=lambda:zeros,
                        get_goal_center_offset_local=lambda:zeros)
    fsm=SimpleNamespace(env=env,Stage=stage_enum,stage=torch.tensor([1,2,1,3,1],device=device),
        stage_steps=torch.zeros(n,device=device,dtype=torch.int32),
        active_arm_retract_pose_local=torch.zeros(n,6,device=device),
        release_restore_path=PaddedPathBank(n,512,device),
        release_restore_closure_delay=torch.zeros(n,device=device,dtype=torch.int64),
        release_restore_gripper_hold=torch.zeros(n,device=device,dtype=torch.float32),
        release_endpoint_world=zeros.clone(),release_endpoint_quat=identity.clone(),
        release_stable_steps=torch.zeros(n,device=device,dtype=torch.int32),
        arm_stability=SimpleNamespace(clear=lambda selected:None))
    def fail(selected,code):assert len(selected)==0
    fsm.fail=fail;fsm.transition=lambda selected,stage:TensorStageLifecycle.transition(fsm,selected,stage)
    def route(state,selected,end,quat,*,handle_cost=False):
        assert handle_cost
        return end[:,None].expand(-1,2,-1),quat[:,None].expand(-1,2,-1),torch.full_like(selected,2),torch.ones_like(selected,dtype=torch.bool)
    def sample(p,q,lengths):return p,q,lengths,torch.zeros_like(lengths,dtype=torch.bool)
    def stage_path(fsm,state,selected,*args,**kwargs):
        fsm.release_restore_path.length[selected]=torch.tensor([11,22,33],device=device,dtype=torch.int32)
        return selected,torch.ones(len(selected),device=device,dtype=torch.bool)
    def closure(planner,fsm,state,selected,p,q,lengths):
        assert lengths.dtype==torch.int32
        return torch.ones_like(lengths,dtype=torch.bool),lengths.clone(),{}
    monkeypatch.setattr(transit,'select_stow_closure',closure)
    planner=SimpleNamespace(_sample_gpu_retract=lambda fsm,state,selected:selected,
        _retract_route=route,pull_geometry=SimpleNamespace(_sample=sample),path_diagnostics=[],
        _retract_route_clear=lambda state,selected,*args:torch.ones_like(selected,dtype=torch.bool),
        _stage_path=stage_path)
    state=dict(gripper_command=torch.arange(n,device=device,dtype=torch.float64)[:,None]/10)
    GPUStagePlanningMixin.plan_restore(planner,fsm,state,rows)
    assert fsm.release_restore_closure_delay.dtype==torch.int64
    assert fsm.release_restore_closure_delay[rows].tolist()==[11,22,33]
    torch.testing.assert_close(fsm.release_restore_gripper_hold[rows],state['gripper_command'][rows,0].float())
    assert fsm.stage[rows].tolist()==[1,2,3]
    assert fsm.stage_steps[rows].tolist()==[1,1,1]
    assert fsm.release_restore_closure_delay[[0,2]].tolist()==[0,0]


def test_stow_command_origin_and_shared_departure_allow_temporary_deeper_overlap():
    # A preceding command is still withdrawing from an initial overlap, while
    # measured EE has already separated by a small tracking offset. The final
    # command certificate must use the same origin as route planning.
    m=model();p,q=poses(21);p[0,:,0]=torch.linspace(.005,.04,21)
    rows=torch.tensor([0]);scene=obstacle([0.,0.,0.])
    state=dict(ee_pos=torch.tensor([[.01,0.,0.]]),ee_orn=q[:,0],
               gripper_position=torch.tensor([[-1.]]),gripper_command=torch.tensor([[-1.]]))
    planner=SimpleNamespace(planning_environment=SimpleNamespace(dt=.02),
                            retract_scene=scene,joint_grasp_model=m)
    fsm=SimpleNamespace(q_open=torch.tensor([-1.]),q_closed=torch.zeros(1),stage=torch.tensor([1]),
                        Stage=SimpleNamespace(STOW_ARM_AFTER_PULL=2,STOW_ARM_AFTER_PUSH=3))
    assert stow_path_clear(planner,fsm,state,rows,p,q,torch.tensor([21])).item()
    # A temporary deeper overlap is allowed within the original departure
    # window; the extra monotone-depth hard gate has been removed.
    inward=p.clone();inward[0,1,0]=.003
    assert stow_path_clear(planner,fsm,state,rows,inward,q,torch.tensor([21])).item()
    # Once separated, touching again still fails the original departure rule.
    recontact=p.clone();recontact[0,10,0]=.003
    assert not stow_path_clear(planner,fsm,state,rows,recontact,q,torch.tensor([21])).item()
    # The strict terminal clearance is independent of the removed depth gate.
    endpoint=p.clone();endpoint[0,-1,0]=.01
    assert not stow_path_clear(planner,fsm,state,rows,endpoint,q,torch.tensor([21])).item()
    # Initial overlap cannot last past the existing one-second deadline.
    lingering,lingering_q=poses(61)
    lingering[0,:55,0]=.005
    lingering[0,55:,0]=torch.linspace(.01,.04,6)
    assert not stow_path_clear(planner,fsm,state,rows,lingering,lingering_q,torch.tensor([61])).item()


def test_closure_selection_penalizes_handle_distance_even_when_both_schedules_are_clear():
    m=model();angle=torch.tensor([-.55],dtype=torch.float64)
    center=rotate(m.moving_pose(angle),torch.tensor([[.1,0.,0.]],dtype=torch.float64))[0]
    center[1]=.045
    scene=obstacle(center);p,q=poses(101);p[0,:,1]=torch.linspace(0,.2,101)
    rows=torch.tensor([0]);lengths=torch.tensor([101])
    state=dict(ee_pos=p[:,0],ee_orn=q[:,0],gripper_position=torch.tensor([[-1.]]),
               gripper_command=torch.tensor([[-1.]]))
    planner=SimpleNamespace(planning_environment=SimpleNamespace(dt=.02),retract_scene=scene,
        joint_grasp_model=m,_retract_handle_geometry=lambda state,rr,aa:GripperTransitGeometry(scene,rr,m,aa),
        _retract_soft_region=lambda state,rr:SimpleNamespace(
            penalty=lambda p,q,a:torch.zeros_like(a)))
    fsm=SimpleNamespace(q_open=torch.tensor([-1.]),q_closed=torch.zeros(1),stage=torch.tensor([1]),
        Stage=SimpleNamespace(STOW_ARM_AFTER_PULL=2,STOW_ARM_AFTER_PUSH=3))
    okay,delay,checks=select_stow_closure(planner,fsm,state,rows,p,q,lengths)
    assert okay.item() and checks['simultaneous_clear'].item() and checks['delayed_clear'].item()
    assert checks['simultaneous_soft_cost'].item()>checks['delayed_soft_cost'].item()
    assert delay.item()==101
