"""Synchronized EE/aperture publication and force-qualified grasp acceptance."""
import torch
from gr00t.rl.auto_open.joint_grasp import world_boxes,rotate,_quat_conjugate,contact_pair_geometry
from gr00t.rl.robot_control.acceptance import consecutive_steps

GRASP_FORCE_BIAS_SPEED_RAD_S = 0.05
GRASP_FORCE_BIAS_LIMIT_RAD = 0.08


def initialize(fsm):
    from gr00t.rl.robot_control.motion_targets import PaddedPathBank
    fsm.grasp_path=PaddedPathBank(fsm.num_envs,512,fsm.device)
    fsm.grasp_aperture_path=torch.zeros((fsm.num_envs,512),device=fsm.device)
    fsm.grasp_force_offset=torch.zeros((fsm.num_envs,3),device=fsm.device)
    fsm.grasp_force_angle_offset=torch.zeros(fsm.num_envs,device=fsm.device)
    fsm.grasp_scene_clear=torch.ones(fsm.num_envs,device=fsm.device,dtype=torch.bool)


def command(fsm,state,buffers):
    mask=fsm.mask(fsm.Stage.GRASP_HANDLE)
    rows=torch.where(mask)[0]
    if not len(rows):return
    fsm._base_hold_command(state,rows,buffers)
    bank=fsm.grasp_path;index=torch.minimum(bank.index[rows],bank.length[rows]-1).long()
    target,orientation=bank.current(rows,advance=False)
    aperture=fsm.grasp_aperture_path[rows,index]
    present,norms,points=fsm._handle_contacts(state,rows)
    forces=state.get('handle_finger_contact_forces_w')
    if forces is not None:
        active=present.any(-1)
        resultant=(forces[rows]*present[...,None]).sum(1)
        step=(resultant*.00001).clamp(-.00015,.00015)
        proposed=(fsm.grasp_force_offset[rows]+torch.where(active[:,None],step,0)).clamp(-.008,.008)
        end=bank.complete(rows)
        # The planned endpoint is first opposed contact. A bounded force bias
        # builds clamping preload around that aperture.
        increase=(norms.amin(-1)<3.)&end
        decrease=(norms.amax(-1)>15.)&active
        bias_step=GRASP_FORCE_BIAS_SPEED_RAD_S*float(state['dt'])
        bias=(fsm.grasp_force_angle_offset[rows]+bias_step*increase-bias_step*decrease).clamp(-GRASP_FORCE_BIAS_LIMIT_RAD,GRASP_FORCE_BIAS_LIMIT_RAD)
        candidate_angle=(aperture+bias).clamp(fsm.q_open[rows],fsm.q_closed[rows])
        fsm.joint_grasp_scene.update(state)
        boxes=world_boxes(fsm.joint_grasp_model,(target+proposed).double(),orientation.double(),candidate_angle.double())
        allowed=fsm.joint_grasp_scene.clear(rows,boxes,boxes.new_full((3,),.001)).all(-1)
        # Admit EE and aperture feedback as one geometric adjustment.
        # Rejected adjustments publish the checked nominal path reference.
        fsm.grasp_force_offset[rows]=torch.where(allowed[:,None],proposed,0.)
        fsm.grasp_force_angle_offset[rows]=torch.where(allowed,bias,0.)
    target=target+fsm.grasp_force_offset[rows]
    aperture=(aperture+fsm.grasp_force_angle_offset[rows]).clamp(fsm.q_open[rows],fsm.q_closed[rows])
    fsm.arm_pose_target(rows,target,orientation,buffers)
    fsm.gripper_target(rows,aperture,buffers)
    tracking=(state['ee_pos'][rows]-target).norm(dim=-1)<.010
    bank.index[rows]=torch.minimum(index+tracking.long(),bank.length[rows]-1).to(bank.index.dtype)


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
    fsm.grasp_scene_clear[rows]=fsm.joint_grasp_scene.clear(rows,actual_boxes,actual_boxes.new_zeros(3)).all(-1)
    scene_clear=fsm.grasp_scene_clear[rows]
    ready=path_complete&bilateral&opposed&clamping&(speed<.08)&(norms.amax(-1)<=50.)&scene_clear&stable
    conditions=dict(path_complete=(path_complete,path_complete.float(),'==',1.),bilateral_contact_current=(bilateral,bilateral.float(),'==',1.),opposed_contact_geometry=(opposed,opposed.float(),'==',1.),clamping_surface_contact=(clamping,clamping.float(),'==',1.),gripper_speed_rad_s=(speed<.08,speed,'<',.08),peak_handle_contact_force_n=(norms.amax(-1)<=50.,norms.amax(-1),'<=',50.),environment_clear=(scene_clear,scene_clear.float(),'==',1.),arm_stable=(stable,stable.float(),'==',1.))
    fsm.record_acceptance(fsm.Stage.GRASP_HANDLE,rows,conditions,required_streak=10)
    count=consecutive_steps(ready,fsm.grasp_settle_steps[rows]);fsm.grasp_settle_steps[rows]=count
    complete=rows[count>=10]
    fsm.grasp_bilateral_contact_seen[complete]=True
    fsm.grasp_preclose_height_world[complete]=state['ee_pos'][complete,2]
    fsm.stage_steps[rows]+=1
    return complete
