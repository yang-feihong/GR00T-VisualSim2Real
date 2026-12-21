"""Tensor action banks and the reference SE2 controller over selected rows.

JSON decoding lives at the network boundary. Execution never dispatches one
robot at a time: one gather and the formal batched arm/base interfaces own a tick.
"""
import numpy as np
import torch

from .vla_reference import trajectory_control as reference
from gr00t.rl.robot_control.motion_math import _yaw_from_wxyz, _yaw_quat, _quat_rotate, _quat_multiply


# Decoding is intentionally confined to the protocol boundary.
def decode_chunk(chunk, *, default_reset, capacity=1024):
    targets = chunk['targets']
    if not 1 <= len(targets) <= capacity or chunk['epoch'] != 1 or abs(chunk['dt']-.02) > 1e-8:
        raise ValueError('Invalid wholebody chunk horizon, epoch or dt')
    n = len(targets)
    fields = {key:np.zeros((n,width),np.float64) for key,width in
              (('velocity',3),('pose',9),('joints',6),('reference',3),('feedforward',3))}
    fields.update(gripper=np.zeros(n),kind=np.zeros(n,np.int64),
                  enabled=np.zeros(n,bool),se2=np.zeros(n,bool),complete=np.zeros(n,bool),blocked=np.zeros(n,bool))
    catalog = chunk.get('reset_preset_catalog')
    for i,target in enumerate(targets):
        fields['velocity'][i] = target['base_velocity']
        fields['gripper'][i] = target['gripper_position']
        fields['enabled'][i] = target['base_enabled']
        fields['complete'][i]=target.get('complete',False)
        fields['blocked'][i]=target.get('blocked',False)
        mode = target['arm_mode']
        if mode == 'reset':
            selector = target.get('reset_preset_id',0)
            if catalog and (type(selector) is not int or not 0 <= selector < len(catalog)):
                raise ValueError('Invalid model reset preset selector')
            fields['kind'][i] = 3
            fields['joints'][i] = catalog[selector]['joint_target'] if catalog else default_reset
        elif mode == 'target' and 'arm_position' in target:
            fields['kind'][i] = 2
            fields['joints'][i] = target['arm_position']
            if not np.isfinite(np.asarray(target.get('arm_velocity',np.zeros(6)))).all():
                raise ValueError('Nonfinite model arm velocity')
        elif mode == 'target':
            fields['kind'][i] = 1
            fields['pose'][i] = target['ee_pose']
            a,b = fields['pose'][i,:3],fields['pose'][i,3:6]
            if abs(np.linalg.norm(a)-1) > .01 or abs(np.linalg.norm(b)-1) > .01 or abs(a@b) > .01:
                raise ValueError('Invalid physical EE rotation columns')
        elif mode != 'hold':
            raise ValueError('Unknown wholebody arm mode')
    poses = np.asarray([target.get('base_pose',[0.,0.,0.]) for target in targets])
    present = np.asarray(['base_pose' in target for target in targets])
    if present.any():
        if not present.all():
            raise ValueError('Incomplete base pose trajectory')
        # Use the unchanged reference's local fit, once on receipt, not per tick.
        for i in range(n):
            fields['reference'][i],fields['feedforward'][i] = reference.trajectory_reference(poses,i,.02)
        fields['se2'][:] = True
    if any(not np.isfinite(value).all() for value in fields.values()):
        raise ValueError('Nonfinite wholebody target')
    return fields


class TensorSE2Controller:
    """Row-wise tensor port of vendored SE2TrajectoryController.command."""
    def __init__(self,n,device,dt=.02):
        self.dt = dt
        self.previous = torch.zeros(n,3,device=device,dtype=torch.float64)
        self.step = torch.full((n,),-1,device=device,dtype=torch.int64)

    def reset(self,rows,step):
        self.previous[rows] = 0.
        self.step[rows] = step-1

    def command(self,rows,step,actual,target,velocity):
        actual,target,velocity = actual.double(),target.double(),velocity.double()
        yaw=actual[:,2];c,s=yaw.cos(),yaw.sin()
        error=target[:,:2]-actual[:,:2]
        angle=target[:,2]-yaw
        requested=torch.stack((reference.B2_FEEDBACK_POSITION_GAIN*(c*error[:,0]+s*error[:,1])
                               +c*velocity[:,0]+s*velocity[:,1],
            reference.B2_FEEDBACK_POSITION_GAIN*(-s*error[:,0]+c*error[:,1])
                               -s*velocity[:,0]+c*velocity[:,1],
            reference.B2_FEEDBACK_YAW_GAIN*torch.atan2(angle.sin(),angle.cos())+velocity[:,2]),-1)
        limit=requested.new_tensor([reference.B2_FEEDBACK_MAX_LINEAR_SPEED]*2+[reference.B2_FEEDBACK_MAX_YAW_RATE])
        requested=torch.maximum(torch.minimum(requested,limit),-limit)
        reset=step <= self.step[rows]
        before=torch.where(reset[:,None],0.,self.previous[rows])
        elapsed=torch.where(reset,1,step-self.step[rows]).double()*self.dt
        change=elapsed[:,None]*requested.new_tensor([reference.B2_FEEDBACK_MAX_LINEAR_ACCELERATION]*2+
                                                   [reference.B2_FEEDBACK_MAX_YAW_ACCELERATION])
        command=before+torch.maximum(torch.minimum(requested-before,change),-change)
        self.previous[rows],self.step[rows]=command,step
        return command


def bypass_model_feedback(fsm, rows):
    """Model targets and chunk waits retain raw low-level command semantics."""
    execution = getattr(fsm, 'cartesian_execution', None)
    if execution is not None:
        execution.bypass(rows)


class TensorActionBank:
    def __init__(self,n,device,capacity=1024):
        self.rows=torch.arange(n,device=device)
        self.capacity=capacity
        self.fields={key:torch.zeros(n,capacity,width,device=device,dtype=torch.float64)
            for key,width in (('velocity',3),('pose',9),('joints',6),('reference',3),('feedforward',3))}
        self.fields.update(gripper=torch.zeros(n,capacity,device=device,dtype=torch.float64),
            kind=torch.zeros(n,capacity,device=device,dtype=torch.int64),
            enabled=torch.zeros(n,capacity,device=device,dtype=torch.bool),
            se2=torch.zeros(n,capacity,device=device,dtype=torch.bool),
            complete=torch.zeros(n,capacity,device=device,dtype=torch.bool),
            blocked=torch.zeros(n,capacity,device=device,dtype=torch.bool))
        self.length=torch.zeros(n,device=device,dtype=torch.int64)
        self.index=torch.zeros_like(self.length)
        self.sequence=torch.full_like(self.length,-1)
        self.source_step=torch.zeros_like(self.length)
        self.received_sequence=self.sequence.clone()
        self.ever=torch.zeros(n,device=device,dtype=torch.bool)
        self.completed=self.ever.clone()
        self.executed=self.ever.clone()
        self.last_kind=torch.full_like(self.length,-1)
        self.last_complete=self.ever.clone();self.last_blocked=self.ever.clone()
        self.last_joints=torch.zeros(n,6,device=device)
        self.se2=TensorSE2Controller(n,device)

    def reset(self,rows,step):
        self.length[rows]=0;self.index[rows]=0;self.sequence[rows]=-1
        self.received_sequence[rows]=-1;self.ever[rows]=False
        self.completed[rows]=False;self.last_kind[rows]=-1
        self.last_complete[rows]=False;self.last_blocked[rows]=False
        self.se2.reset(rows,step)

    def install(self,rows,packet,step,mode):
        n=packet['length'].to(self.length)
        sequence=packet['sequence'].to(self.length)
        source=packet['source_step'].to(self.length)
        valid=(n>0)&(n<=self.capacity)&(sequence>self.received_sequence[rows])&(source<=step)&(source>=0)
        torch._assert_async(valid.all(),'Invalid or out-of-order wholebody action bank')
        skip=torch.where(self.ever[rows],step-source,0).clamp_min(0) if mode=='RTC' else torch.zeros_like(n)
        self.received_sequence[rows]=sequence
        retained=skip<n
        selected=rows[retained]
        for key,value in self.fields.items():
            value[selected]=packet[key].to(value)[retained]
        self.length[selected]=n[retained];self.index[selected]=skip[retained]
        self.sequence[selected]=sequence[retained];self.source_step[selected]=source[retained]
        self.ever[selected]=True
        return retained,skip

    def apply(self,step,state,fsm,buffers,model_mask):
        self.completed.zero_()
        self.executed.zero_()
        bypass_model_feedback(fsm, self.rows[model_mask])
        rows=self.rows[model_mask & (self.index<self.length)]
        buffers.base[model_mask]=0.
        current={key:value[rows,self.index[rows]] for key,value in self.fields.items()}
        buffers.base[rows]=torch.where(current['enabled'][:,None],current['velocity'],0.).to(buffers.base)
        buffers.gripper[rows,0]=current['gripper'].to(buffers.gripper)
        pose_rows=rows[current['se2'] & current['enabled']]
        if len(pose_rows):
            use=current['se2'] & current['enabled']
            root=state['root_states'][pose_rows]
            actual=torch.cat((root[:,:2],_yaw_from_wxyz(root[:,3:7])[:,None]),-1)
            buffers.base[pose_rows]=self.se2.command(pose_rows,step,actual,
                current['reference'][use],current['feedforward'][use]).to(buffers.base)
        kind=current['kind'];ee=rows[kind==1]
        if len(ee):
            from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz
            pose=current['pose'][kind==1]
            yaw=_yaw_quat(_yaw_from_wxyz(state['root_states'][ee,3:7])).double()
            p=_quat_rotate(yaw,pose[:,6:]+pose.new_tensor([.22,0.,.7]))
            origin=state['root_states'][ee,:3].double().clone();origin[:,2]=0.
            a,b=pose[:,:3],pose[:,3:6]
            q=_matrix_to_quaternion_wxyz(torch.stack((a,b,torch.cross(a,b,dim=-1)),-1))
            fsm.arm_raw_pose_target(ee,(p+origin).to(buffers.ee_cart),
                                _quat_multiply(yaw,q).to(buffers.ee_quat),buffers)
        joints=rows[kind>=2]
        if len(joints):
            fsm.arm_joint_target(joints,current['joints'][kind>=2].to(buffers.arm_joint),buffers)
        self.executed[rows]=True
        self.last_complete[rows]=current["complete"];self.last_blocked[rows]=current["blocked"]
        self.last_kind[rows]=kind
        self.last_joints[rows]=current['joints'].to(self.last_joints)
        self.index[rows]+=1
        self.completed[rows]=self.index[rows]>=self.length[rows]
        return rows
