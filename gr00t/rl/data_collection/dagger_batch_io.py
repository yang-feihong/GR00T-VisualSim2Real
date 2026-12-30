"""Session/JSON boundary for tensor DAgger; no task or physics decisions.

Uses native wholebody-batch-v1 with shared upload/poll/clock channels.
Only serialization and session resources are row-oriented; control is tensorized.
"""
import base64
from collections import deque
from functools import partial
import queue
import threading
import time

import numpy as np
import torch

from .dagger_actions import decode_chunk
from .dagger_native_batch import NativeBatch
from .scene_retirement import SceneRetirementRequired
from .vla_reference.execution_clock import PublishedClock


class TensorTelemetry:
    def __init__(self,env,capacity=512):
        from .schema import B2_JOINT_NAMES
        self.env,self.capacity=env,capacity
        self.rows=torch.arange(env.num_envs,device=env.device)
        self.count=torch.zeros_like(self.rows)
        self.arm_ids=torch.tensor([env.dof_names.index(name) for name in env.arm_joint_names],device=env.device)
        self.leg_ids=torch.tensor([env.dof_names.index(name) for name in B2_JOINT_NAMES],device=env.device)
        self.grip_id=int(env.gripper_joint_ids.flatten()[0])
        self.fields={}

    def reset(self,rows):
        self.count[rows]=0

    def append(self,step,state,rows,bank):
        from gr00t.rl.robot_control.kinematics import quaternion_xyzw_to_matrix
        from .ee_commands import command_height_invariant_poses
        root=state['root_states'];rotation=quaternion_xyzw_to_matrix(root[:,[4,5,6,3]].double())
        roll=torch.atan2(rotation[:,2,1],rotation[:,2,2])
        pitch=torch.asin((-rotation[:,2,0]).clamp(-1,1))
        yaw=torch.atan2(rotation[:,1,0],rotation[:,0,0])
        pose=lambda p,q:command_height_invariant_poses(root,p,q,ee_recording_mode='physical')
        values=dict(arm_position=state['dof_pos'][:,self.arm_ids],arm_velocity=state['dof_vel'][:,self.arm_ids],
            leg_position=state['dof_pos'][:,self.leg_ids],leg_velocity=state['dof_vel'][:,self.leg_ids],
            gripper_position=state['dof_pos'][:,self.grip_id:self.grip_id+1],
            base_roll_pitch_height=torch.stack((roll,pitch,root[:,2]),-1),
            base_twist=torch.cat(((rotation.transpose(1,2)@root[:,7:10].double().unsqueeze(-1)).squeeze(-1),
                                 (rotation.transpose(1,2)@root[:,10:13].double().unsqueeze(-1)).squeeze(-1)),-1),
            base_pose=torch.cat((root[:,:2],yaw[:,None]),-1),ee_pose=pose(state['ee_pos'],state['ee_orn']),
            executed_ee_pose=pose(state['ee_goal_cart_world'],state['ee_goal_orn_quat_world']),
            executed_base_velocity=state['base_command'],gripper_target=state['gripper_command'][:,0],
            sequence=bank.sequence,index=bank.index,kind=bank.last_kind,reset_joints=bank.last_joints,
            step=torch.full_like(self.rows,step))
        index=self.count[rows]%self.capacity
        for key,value in values.items():
            if key not in self.fields:
                self.fields[key]=torch.zeros((len(self.rows),self.capacity,*value.shape[1:]),
                                             device=value.device,dtype=value.dtype)
            self.fields[key][rows,index]=value[rows]
        self.count[rows]+=1

    def export(self,rows):
        length=self.count[rows].clamp_max(self.capacity)
        ticks=torch.arange(self.capacity,device=self.rows.device)[None]
        index=(self.count[rows,None]-length[:,None]+ticks)%self.capacity
        result={}
        for key,value in self.fields.items():
            result[key]=value[rows[:,None],index].detach().cpu().numpy()
        return result,length.cpu().numpy()


class BatchModelIO:
    def __init__(self,owner,capacity):
        self.owner,self.capacity=owner,capacity
        raw=owner.client_factory(owner.endpoint,owner.timeout,mode=owner.mode.value)
        raw.required_sessions=capacity
        self.batch=NativeBatch(raw,partial(decode_chunk,
            default_reset=owner.env.cfg.doorman_arm_joint_init_center,capacity=owner.actions.capacity))
        self.clients=[None]*len(owner.seeds)
        self.previous=[None]*len(owner.seeds)
        self.clocks=[None]*len(owner.seeds)
        self.generations=np.zeros(len(owner.seeds),dtype=np.int64)
        self.errors=np.zeros(len(owner.seeds),dtype=bool)
        self.frames=[deque(maxlen=512) for _ in owner.seeds]
        self.lock=threading.RLock()
        self.uploads=queue.Queue(maxsize=64)
        self.stopped=threading.Event()
        self.thread=threading.Thread(target=self._dispatch,name='dagger-batch-publication',daemon=True)
        self.thread.start()

    def start(self,rows,step):
        # Resource setup at the protocol boundary, never a per-row task runner.
        for row in rows.detach().cpu().tolist():
            clock=PublishedClock();clock.publish(1,step,self.owner.image_clock.timestamp(step))
            worker=self.batch.start(clock)
            with self.lock:
                self.generations[row]+=1;self.errors[row]=False;self.frames[row].clear()
                self.clocks[row]=clock;self.clients[row]=worker

    def stop(self,rows):
        with self.lock:
            for row in rows.detach().cpu().tolist():
                worker=self.clients[row]
                self.clients[row]=None
                if worker is not None:
                    worker.close();self.previous[row]=worker

    def releasing(self):
        with self.lock:
            # The lease belongs to this resource, not to tensor control state.
            pending=[old is not None and not old.client.release_complete.is_set()
                     for old in self.previous]
        return torch.tensor(pending,device=self.owner.env.device)

    def failure_mask(self):
        with self.lock:
            return torch.as_tensor(self.errors.copy(),device=self.owner.env.device)

    def fail(self,row,error):
        with self.lock:
            self.errors[row]=True
        self.owner.write(dict(event='model_error',row=int(row),error=f'{type(error).__name__}: {error}'))

    def poll(self,eligible):
        chunks=[];owners=[]
        with self.lock:
            workers=list(self.clients)
        for row in torch.where(eligible)[0].detach().cpu().tolist():
            worker=workers[row]
            if worker is None:
                continue
            try:
                chunk=worker.pop_latest()
                if chunk is not None:
                    if '_columns' not in chunk:
                        chunk=dict(chunk,_columns=decode_chunk(chunk,
                            default_reset=self.owner.env.cfg.doorman_arm_joint_init_center,
                            capacity=self.owner.actions.capacity))
                    chunks.append(chunk);owners.append(row)
            except Exception as exc:
                self.fail(row,exc)
        device=self.owner.env.device
        rows=torch.tensor(owners,device=device,dtype=torch.long)
        if not chunks:
            return rows,None,[]
        packet={}
        for key in chunks[0]['_columns']:
            packet[key]=torch.from_numpy(np.stack([np.pad(chunk['_columns'][key],
                ((0,self.owner.actions.capacity-len(chunk['targets'])),)+((0,0),)*(chunk['_columns'][key].ndim-1))
                for chunk in chunks]))
        packet.update(length=torch.tensor([len(chunk['targets']) for chunk in chunks]),
            sequence=torch.tensor([chunk['sequence'] for chunk in chunks]),
            source_step=torch.tensor([chunk['source_step'] for chunk in chunks]))
        return rows,packet,chunks

    def executed(self,rows,step,sequence,index):
        rows=rows.detach().cpu().tolist();sequence=sequence.detach().cpu().tolist();index=index.detach().cpu().tolist()
        with self.lock:
            for row,seq,cursor in zip(rows,sequence,index):
                if self.clients[row] is not None:
                    self.clients[row].executed(seq,cursor)

    def advance_clock(self,rows,step):
        timestamp=self.owner.image_clock.timestamp(step)
        with self.lock:
            for row in rows.detach().cpu().tolist():
                if self.clocks[row] is not None:
                    self.clocks[row].publish(1,step,timestamp)

    def submit(self,step,rows,infer,telemetry,lengths,rendered,instructions):
        ids=rows.detach().cpu().numpy()
        with self.lock:
            generation=self.generations[ids].copy()
        request=(step,ids,generation,infer.detach().cpu().numpy(),telemetry,lengths,rendered,instructions)
        try:
            self.uploads.put_nowait(request)
        except queue.Full:
            with self.lock:
                self.errors[ids]=True
            self.owner.write(dict(event='publication_overflow',step=step,rows=ids.tolist()))

    def _dispatch(self):
        while not self.stopped.is_set():
            try:
                request=self.uploads.get(timeout=.05)
            except queue.Empty:
                continue
            step,rows,generation,infer,telemetry,lengths,rendered,instructions=request
            observations={}
            for i,row in enumerate(rows):
                if self.stopped.is_set():return
                with self.lock:
                    worker=self.clients[row]
                    if worker is None or self.generations[row]!=generation[i]:
                        continue
                try:
                    if row in rendered:
                        from .schema import transform_dataset_images
                        import cv2
                        images=transform_dataset_images({k:v[0] for k,v in rendered[row].items()})
                        encoded={}
                        for source,name in (('base_0_rgb','base_jpeg'),('left_wrist_0_rgb','wrist_jpeg')):
                            ok,data=cv2.imencode('.jpg',cv2.cvtColor(images['observation.images.'+source],cv2.COLOR_RGB2BGR))
                            if not ok:raise ValueError('DAgger JPEG encoding failed')
                            encoded[name]=base64.b64encode(data).decode('ascii')
                        stamp=self.owner.image_clock.timestamp(step)
                        with self.lock:
                            if self.generations[row]!=generation[i] or self.clients[row] is not worker:
                                continue
                            self.frames[row].append(dict(encoded,base_time_ns=stamp,wrist_time_ns=stamp))
                    samples=[]
                    state_keys=('arm_position','arm_velocity','gripper_position','leg_position','leg_velocity',
                                'base_roll_pitch_height','base_twist','base_pose','ee_pose')
                    for j in range(int(lengths[i])):
                        sample_step=int(telemetry['step'][i,j]);kind=int(telemetry['kind'][i,j])
                        samples.append(dict(step=sample_step,state={k:telemetry[k][i,j].tolist() for k in state_keys},
                            sequence=int(telemetry['sequence'][i,j]),index=int(telemetry['index'][i,j]),
                            executed_base_velocity=telemetry['executed_base_velocity'][i,j].tolist(),
                            executed_ee_pose=telemetry['executed_ee_pose'][i,j].tolist(),
                            executed_command=None if kind<0 else dict(arm_teleop_inactive=float(kind==0),arm_reset=float(kind==3),
                                gripper_target=float(telemetry['gripper_target'][i,j]),
                                reset_joint_target=telemetry['reset_joints'][i,j].tolist() if kind==3 else None),
                            sampled_ns=self.owner.image_clock.timestamp(sample_step),
                            command_sampled_ns=self.owner.image_clock.timestamp(sample_step-1),state_valid=True))
                    instruction=instructions[i] if isinstance(instructions,(list,tuple)) else instructions
                    observations[int(row)]=dict(epoch=1,source_step=step,instruction=instruction,
                        samples=samples,frames=list(self.frames[row]),observed_wall_time_ns=time.monotonic_ns(),
                        infer=bool(infer[i]),execution_enabled=True)
                except Exception as exc:
                    self.fail(row,exc)
            with self.lock:
                # A restart during JPEG encoding fences the old publication too.
                observations={row:value for row,value in observations.items()
                    if self.clients[row] is not None and self.generations[row]==generation[np.flatnonzero(rows==row)[0]]}
                clients=list(self.clients)
            self.batch.publish({clients[row]:value for row,value in observations.items()
                                if clients[row] is not None})
            self.owner.write(dict(event='publication',step=step,rows=list(observations),
                                  instruction=[value['instruction'] for value in observations.values()],
                                  infer=[row for row,value in observations.items() if value['infer']]))

    def log_chunks(self,step,rows,chunks,retained,skip):
        if chunks:
            from gr00t.rl.startup_timing import get_startup_timing
            get_startup_timing().first_model_chunk(step)
        for row,chunk,keep,offset in zip(rows.cpu().tolist(),chunks,retained.cpu().tolist(),skip.cpu().tolist()):
            self.owner.write(dict(event='chunk',row=row,step=step,sequence=chunk['sequence'],
                source_step=chunk['source_step'],targets=len(chunk['targets']),skipped_steps=offset,retained=keep))

    def close(self, *, require_clean=False):
        self.stopped.set();self.thread.join(timeout=2.)
        try:
            self.batch.close(require_clean=require_clean)
        finally:
            self.thread.join(timeout=1.)
            # Queued rendered frames belong to the old batch, never the scene.
            while True:
                try:self.uploads.get_nowait()
                except queue.Empty:break
        if require_clean and self.thread.is_alive():
            raise SceneRetirementRequired('DAgger publication thread is still active; resident scene cannot be reused')
        self.owner.write(dict(event='native_batch_summary', scope='rank', client_session=self.batch.transport.session,
                              wire_row_histograms=self.batch.wire_statistics()))
        if require_clean:
            with self.lock:
                for frames in self.frames:frames.clear()
                self.clients.clear();self.previous.clear();self.clocks.clear()
            # Break the session -> I/O -> session cycle before the next batch
            # allocates action/telemetry tensors on the retained GPU scene.
            self.owner = None


def environment_records(records,row):
    """Export one episode's metadata at the dataset serialization boundary."""
    reasons={0:None,1:'expert_stage_start',2:'model_start',3:'model_crossed_stage',
             4:'timer',5:'collision',6:'complete',7:'model_complete'}
    output=[]
    for entry in records:
        value=dict(entry)
        if value['event']=='control':
            if not value.get('active',[True])[row]:continue
            for key in ('source','sequence','action_index','waiting','redispatch_wait','objective_stage','model_used','model_complete','model_blocked'):
                item=value.get(key)
                if isinstance(item,list):value[key]=item[row]
            if isinstance(value.get('source'),int):value['source']='model' if value['source'] else 'expert'
            value.pop('source_encoding',None)
        elif 'rows' in value:
            if row not in value['rows']:continue
            index=value['rows'].index(row)
            for key in ('objective','next_objective','reason','model','model_used','deadline_step',
                        'choice','progress_rad','stage','held','service_error','instruction',
                        'covers_axis','fingertip_lateral_bounds_m','handle_bearing',
                        'handle_pocket_occupied','cleanup','ready','fits','yaw_error_rad',
                        'left_clearance_m','right_clearance_m','inherited_fingers',
                        'entry_force_n','ceiling_n','force_n','settling'):
                if isinstance(value.get(key),list):value[key]=value[key][index]
            value.pop('rows')
            if isinstance(value.get('reason'),int):value['reason']=reasons[value['reason']]
        elif 'row' in value and value['row']!=row:
            continue
        value['row']=row
        output.append(value)
    return output
