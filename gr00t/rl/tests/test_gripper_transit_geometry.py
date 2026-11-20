from types import SimpleNamespace

import torch

from gr00t.rl.auto_open.gripper_transit_geometry import (
    GripperTransitGeometry, stow_aperture_commands, stow_path_clear,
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
    planner=SimpleNamespace(pregrasp_environment=SimpleNamespace(dt=.02),
                            retract_scene=scene,joint_grasp_model=m)
    fsm=SimpleNamespace(q_open=torch.tensor([-torch.pi/3]),q_closed=torch.zeros(1),
                        stage=torch.tensor([1]),Stage=SimpleNamespace(STOW_ARM_AFTER_PULL=2,
                                                                     STOW_ARM_AFTER_PUSH=3))
    assert not stow_path_clear(planner,fsm,state,rows,p,q,torch.tensor([2])).item()
    planner.retract_scene=obstacle([1.,0.,0.])
    assert stow_path_clear(planner,fsm,state,rows,p,q,torch.tensor([2])).item()
