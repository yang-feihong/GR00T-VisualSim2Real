"""Execute the admitted EE/aperture plan and accept clamping or closed capture."""
import torch
from gr00t.rl.auto_open.joint_grasp import world_boxes,rotate,_quat_conjugate,contact_pair_geometry,original_hand_scene
from gr00t.rl.robot_control.acceptance import consecutive_steps

def initialize(fsm):
    from gr00t.rl.robot_control.motion_targets import PaddedPathBank
    fsm.grasp_path=PaddedPathBank(fsm.num_envs,1024,fsm.device)
    fsm.grasp_aperture_path=torch.zeros((fsm.num_envs,1024),device=fsm.device)
    fsm.grasp_scene_clear=torch.ones(fsm.num_envs,device=fsm.device,dtype=torch.bool)
    from gr00t.rl.auto_open.grasp_feedback import CoupledGraspFeedback
    fsm.grasp_feedback=CoupledGraspFeedback(fsm.num_envs,fsm.device)
    fsm.grasp_closure_start=torch.zeros(fsm.num_envs,device=fsm.device,dtype=torch.long)


def command(fsm,state,buffers):
    mask=fsm.mask(fsm.Stage.GRASP_HANDLE)
    rows=torch.where(mask)[0]
    if not len(rows):return
    fsm._base_hold_command(state,rows,buffers)
    bank=fsm.grasp_path;index=torch.minimum(bank.index[rows],bank.length[rows]-1).long()
    target,orientation=bank.current(rows,advance=False)
    aperture=fsm.grasp_aperture_path[rows,index]
    feedback=fsm.grasp_feedback
    feedback.observe(fsm,state,rows)
    present,forces,points=fsm._handle_contacts(state,rows)
    dt=float(state['dt'])
    nominal=target.double()
    nominal_orientation=orientation.double()
    local=dict(state,_grasp_route_complete=bank.complete(rows))
    target,orientation,aperture,changed,accepted=feedback.propose(rows,local,target,orientation,aperture,
        index>=fsm.grasp_closure_start[rows],fsm.q_closed[rows],fsm.q_open[rows],
        present,forces,points,fsm.joint_grasp_model,dt)
    target,orientation,aperture=(value.float().double() for value in (target,orientation,aperture))
    check=torch.where(changed&accepted)[0]
    if len(check):
        # Advanced-indexed tensors are copies: publish the certified shortened
        # references as well as their admission bits.
        checked_target,checked_orientation,checked_aperture=target[check],orientation[check],aperture[check]
        accepted[check] &= feedback.certify(fsm,state,rows[check],checked_target,
            checked_orientation,checked_aperture,dt,nominal=nominal[check])
        target[check]=checked_target;orientation[check]=checked_orientation;aperture[check]=checked_aperture
    feedback.commit(rows,target,orientation,aperture,nominal,accepted,dt)
    target,orientation,aperture=feedback.position[rows],feedback.orientation[rows],feedback.angle[rows]
    fsm.arm_pose_target(rows,target.float(),orientation.float(),buffers)
    fsm.gripper_target(rows,aperture.float(),buffers)
    tracking=(state['ee_pos'][rows]-target).norm(dim=-1)<.010
    tracking &= (state['ee_orn'][rows]*orientation).sum(-1).abs()>0.9992
    tracking &= (state['gripper_position'][rows,0]-aperture).abs()<.04
    rotation_dot=(orientation*nominal_orientation).sum(-1).abs()/(orientation.norm(dim=-1)*nominal_orientation.norm(dim=-1)).clamp_min(1e-12)
    rotation_complete=rotation_dot>1.-1e-8
    bank.index[rows]=torch.minimum(index+(tracking&accepted&rotation_complete&~feedback.pause_route[rows]).long(),bank.length[rows]-1).to(bank.index.dtype)


def advance(fsm,state):
    rows=torch.where(fsm.mask(fsm.Stage.GRASP_HANDLE))[0]
    if not len(rows):return rows
    present,norms,points=fsm._handle_contacts(state,rows)
    bilateral=present.all(-1)
    model=fsm.joint_grasp_model
    contacts=rotate(_quat_conjugate(state['ee_orn'][rows].double())[:,None],points.double()-state['ee_pos'][rows,None].double())
    _,fixed_normal=model.fixed.query(torch.nan_to_num(contacts[:,0]))
    mq=model.moving_pose(state['gripper_position'][rows,0].double())
    _,moving_normal=model.moving.query(rotate(_quat_conjugate(mq),torch.nan_to_num(contacts[:,1])-model.pivot))
    moving_normal=rotate(mq,moving_normal)
    opposed,clamping=contact_pair_geometry(contacts,fixed_normal,moving_normal)
    joint_id=int(fsm.env.gripper_joint_ids[0].item());speed=fsm.control_joint_speed(state,rows,joint_id)
    stable,_,_=fsm.arm_stability.update(state,rows)
    path_complete=fsm.grasp_path.complete(rows)
    fsm.joint_grasp_scene.update(state)
    actual_boxes=world_boxes(fsm.joint_grasp_model,state['ee_pos'][rows].double(),state['ee_orn'][rows].double(),state['gripper_position'][rows,0].double())
    fsm.grasp_scene_clear[rows]=original_hand_scene(model,fsm.joint_grasp_scene).clear(
        rows,actual_boxes,actual_boxes.new_zeros(3)).all(-1)
    scene_clear=fsm.grasp_scene_clear[rows]
    from gr00t.rl.auto_open.grasp_capture import closed_handle_capture
    fsm.joint_grasp_lever.update(state)
    enclosed=closed_handle_capture(fsm.joint_grasp_model,fsm.joint_grasp_lever,rows,
        state['ee_pos'][rows].double(),state['ee_orn'][rows].double(),
        state['gripper_position'][rows,0].double(),fsm.q_closed[rows].double())
    held=(bilateral&opposed&clamping)|enclosed
    ready=path_complete&held&(speed<.08)&(norms.amax(-1)<=50.)&scene_clear&stable
    conditions=dict(path_complete=(path_complete,path_complete.float(),'==',1.),grasp_endpoint_held=(held,held.float(),'==',1.),gripper_speed_rad_s=(speed<.08,speed,'<',.08),peak_handle_contact_force_n=(norms.amax(-1)<=50.,norms.amax(-1),'<=',50.),environment_clear=(scene_clear,scene_clear.float(),'==',1.),arm_stable=(stable,stable.float(),'==',1.))
    fsm.record_acceptance(fsm.Stage.GRASP_HANDLE,rows,conditions,required_streak=10)
    count=consecutive_steps(ready,fsm.grasp_settle_steps[rows]);fsm.grasp_settle_steps[rows]=count
    complete=rows[count>=10]
    fsm.grasp_bilateral_contact_seen[complete] |= bilateral[count>=10]
    fsm.grasp_capture_seen[complete]=True
    fsm.stage_steps[rows]+=1
    return complete
