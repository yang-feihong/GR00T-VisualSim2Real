"""Execute the admitted EE/aperture plan and accept clamping or closed capture."""
import torch
from gr00t.rl.auto_open.joint_grasp import world_boxes,original_hand_scene
from gr00t.rl.auto_open.grasp_geometry import measured_handle_clamp
from gr00t.rl.robot_control.acceptance import consecutive_steps


def initialize(fsm):
    from gr00t.rl.robot_control.motion_targets import PaddedPathBank
    fsm.grasp_path=PaddedPathBank(fsm.num_envs,1024,fsm.device)
    fsm.grasp_aperture_path=torch.zeros((fsm.num_envs,1024),device=fsm.device)
    fsm.grasp_scene_clear=torch.ones(fsm.num_envs,device=fsm.device,dtype=torch.bool)
    from gr00t.rl.auto_open.grasp_feedback import GraspHeightFeedback
    fsm.grasp_feedback=GraspHeightFeedback(fsm.num_envs,fsm.device)


def command(fsm,state,buffers):
    mask=fsm.mask(fsm.Stage.GRASP_HANDLE)
    rows=torch.where(mask)[0]
    if not len(rows):return
    fsm._base_hold_command(state,rows,buffers)
    bank=fsm.grasp_path;index=torch.minimum(bank.index[rows],bank.length[rows]-1).long()
    target,orientation=bank.current(rows,advance=True)
    aperture=fsm.grasp_aperture_path[rows,index]
    present,_,points=fsm._handle_contacts(state,rows)
    target=fsm.grasp_feedback.apply(rows,state,target,orientation,
        present,points,fsm.joint_grasp_model)
    fsm.arm_pose_target(rows,target.float(),orientation.float(),buffers)
    fsm.gripper_target(rows,aperture.float(),buffers)


def handle_grasp_state(fsm, state, rows):
    """Current opposed clamp or closed capture, shared by execution and takeover."""
    _,norms,points=fsm._handle_contacts(state,rows)
    forces=state.get('handle_finger_contact_forces_w')
    if forces is None:
        clamped=torch.zeros(len(rows),device=rows.device,dtype=torch.bool)
        bilateral=torch.zeros_like(clamped)
    else:
        # These sensors are filtered to the actual handle body. A fitted
        # lever's axial span must not reject a real edge/bend contact.
        clamped,bilateral,norms=measured_handle_clamp(points,forces[rows])
    from gr00t.rl.auto_open.grasp_capture import closed_handle_capture
    fsm.joint_grasp_lever.update(state)
    enclosed=closed_handle_capture(fsm.joint_grasp_model,fsm.joint_grasp_lever,rows,
        state['ee_pos'][rows].double(),state['ee_orn'][rows].double(),
        state['gripper_position'][rows,0].double(),fsm.q_closed[rows].double())
    from gr00t.rl.auto_open.handle_constraints import fingertip_axis_coverage
    covers_axis, _ = fingertip_axis_coverage(fsm, state, rows)
    held=(clamped|enclosed)&~covers_axis
    return held, bilateral, norms


def handle_cleanup_state(fsm, state, rows):
    """Residual bearing or an occupied jaw pocket cannot count as released.

    Pocket occupancy deliberately ignores the closed-grasp angle tolerance:
    opening a little is not proof that the handle has left the jaws.
    """
    from gr00t.rl.auto_open.grasp_geometry import handle_contact_bearing
    from gr00t.rl.auto_open.grasp_capture import handle_pocket_occupied
    bearing=torch.zeros(len(rows),device=rows.device,dtype=torch.bool)
    forces=state.get('handle_finger_contact_forces_w')
    if forces is not None:
        bearing=handle_contact_bearing(forces[rows]).any(-1)
    fsm.joint_grasp_lever.update(state)
    occupied=handle_pocket_occupied(fsm.joint_grasp_model,fsm.joint_grasp_lever,rows,
        state['ee_pos'][rows].double(),state['ee_orn'][rows].double(),
        state['gripper_position'][rows,0].double())
    return bearing,occupied


def advance(fsm,state):
    rows=torch.where(fsm.mask(fsm.Stage.GRASP_HANDLE))[0]
    if not len(rows):return rows
    held,bilateral,norms=handle_grasp_state(fsm,state,rows)
    model=fsm.joint_grasp_model
    joint_id=int(fsm.env.gripper_joint_ids[0].item());speed=fsm.control_joint_speed(state,rows,joint_id)
    stable,_,_=fsm.arm_stability.update(state,rows)
    path_complete=fsm.grasp_path.complete(rows)
    fsm.joint_grasp_scene.update(state)
    actual_boxes=world_boxes(fsm.joint_grasp_model,state['ee_pos'][rows].double(),state['ee_orn'][rows].double(),state['gripper_position'][rows,0].double())
    fsm.grasp_scene_clear[rows]=original_hand_scene(model,fsm.joint_grasp_scene).clear(
        rows,actual_boxes,actual_boxes.new_zeros(3)).all(-1)
    scene_clear=fsm.grasp_scene_clear[rows]
    ready=path_complete&held&(speed<.08)&(norms.amax(-1)<=50.)&scene_clear&stable
    conditions=dict(path_complete=(path_complete,path_complete.float(),'==',1.),grasp_endpoint_held=(held,held.float(),'==',1.),gripper_speed_rad_s=(speed<.08,speed,'<',.08),peak_handle_contact_force_n=(norms.amax(-1)<=50.,norms.amax(-1),'<=',50.),environment_clear=(scene_clear,scene_clear.float(),'==',1.),arm_stable=(stable,stable.float(),'==',1.))
    fsm.record_acceptance(fsm.Stage.GRASP_HANDLE,rows,conditions,required_streak=10)
    count=consecutive_steps(ready,fsm.grasp_settle_steps[rows]);fsm.grasp_settle_steps[rows]=count
    complete=rows[count>=10]
    fsm.grasp_bilateral_contact_seen[complete] |= bilateral[count>=10]
    fsm.grasp_capture_seen[complete]=True
    fsm.stage_steps[rows]+=1
    return complete
