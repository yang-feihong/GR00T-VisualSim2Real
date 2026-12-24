"""Mixed 50-env DAgger control, with one formal command/physics tick per batch."""
import json
import threading
from enum import IntEnum
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
from gr00t.rl.auto_open.dagger_session import PushDaggerSession
from gr00t.rl.data_collection.dagger_schedule import TensorStageSchedule
from gr00t.rl.data_collection.dagger_batch_io import BatchModelIO, environment_records
from gr00t.rl.data_collection.dagger_actions import TensorActionBank, TensorSE2Controller, decode_chunk
from gr00t.rl.tests.test_dagger_collection import chunk


class Stage(IntEnum):
    APPROACH_HANDLE=1; GRASP_HANDLE=5; PRESS_HANDLE=6; OPEN_DOOR_WITH_HANDLE=7
    RESET_HANDLE=8; STOW_ARM_AND_CLOSE_GRIPPER=11
    MOVE_TO_PANEL_STATION=12; MOVE_TO_PANEL_STANDOFF=13; PUSH_PANEL_OPEN=14
    PASS_THROUGH_DOORWAY=17; SUCCESS=18; FAILURE=19


class FakeWorker:
    def __init__(self,seq):
        self.closed=False;self.latest=chunk(sequence=seq,length=50)
        self.client=NS(session=object(),release_complete=threading.Event())
    def pop_latest(self):
        result,self.latest=self.latest,None
        return result
    def close(self):
        self.closed=True;self.client.release_complete.set()


class FakeIO(BatchModelIO):
    def __init__(self,owner,capacity):
        self.owner,self.capacity=owner,capacity
        self.clients=[None]*len(owner.seeds);self.previous=[None]*len(owner.seeds)
        self.errors=np.zeros(len(owner.seeds),bool)
        self.lock=threading.RLock();self.starts=[];self.stops=[];self.publications=[];self.instructions=[]
        self.number=0;self.closed=False
    def start(self,rows,step):
        self.starts.append((step,rows.clone()))
        for row in rows.tolist():
            self.number+=1;self.clients[row]=FakeWorker(self.number)
            self.clients[row].latest['source_step']=step
            self.errors[row]=False
    def stop(self,rows):
        self.stops.append(rows.clone())
        for row in rows.tolist():
            if self.clients[row] is not None:
                self.clients[row].close();self.previous[row]=self.clients[row];self.clients[row]=None
    def submit(self,step,rows,infer,telemetry,lengths,rendered,instructions):
        self.publications.append((step,rows.clone(),infer.clone(),telemetry,lengths))
        self.instructions.append(instructions)
    def executed(self,*args):pass
    def advance_clock(self,*args):pass
    def close(self, *, require_clean=False):
        self.closed=True;self.require_clean=require_clean


class FakeFSM(TensorDoorFSM):
    def __init__(self,n):
        self.Stage=Stage;self.num_envs=n;self.device=torch.device('cpu')
        self.stage=torch.full((n,),int(Stage.APPROACH_HANDLE))
        self.stage_steps=torch.zeros(n,dtype=torch.long)
        self.path_index=torch.zeros(n,dtype=torch.long)
        self.command_calls=[];self.advance_calls=[];self.prepared=0;self.completed=0
    def command(self,state,buffers,*,manage_cartesian=True,**kw):
        selected=self.mask(Stage.APPROACH_HANDLE)
        self.command_calls.append(selected.clone())
        buffers.base[selected]=-.1
        self.path_index[selected]+=1
    def advance(self,state,**kw):
        selected=self.mask(Stage.APPROACH_HANDLE)
        self.advance_calls.append(selected.clone())
        self.stage_steps[selected]+=1
        return {'planned':torch.where(selected)[0]}
    def prepare_cartesian_feedback(self,state):self.prepared+=1
    def complete_cartesian_feedback(self,buffers):self.completed+=1
    def arm_raw_pose_target(self,rows,p,q,buffers):
        buffers.ee_cart[rows]=p;buffers.ee_quat[rows]=q;buffers.arm_joint_mode[rows]=False
    def arm_joint_target(self,rows,q,buffers):
        buffers.arm_joint[rows]=q;buffers.arm_joint_mode[rows]=True


def setup_tensor_session(monkeypatch,tmp_path,mode='SYNC',n=50,**options):
    from gr00t.rl.data_collection.schema import B2_JOINT_NAMES
    monkeypatch.setattr('gr00t.rl.auto_open.dagger_session.BatchModelIO',FakeIO)
    names=[f'joint{i}' for i in range(1,7)]+list(B2_JOINT_NAMES)+['gripper']
    env=NS(num_envs=n,device='cpu',dt=.02,num_actions=18,dof_names=names,arm_joint_names=names[:6],
        gripper_joint_ids=torch.tensor([18]),cfg=NS(doorman_arm_joint_init_center=[0.]*6))
    root=torch.zeros(n,13);root[:,0]=torch.arange(n)*3;root[:,2]=.6;root[:,3]=1.
    q=torch.zeros(n,4);q[:,0]=1.
    ee=root[:,:3]+torch.tensor([.4,0.,.2])
    state=dict(root_states=root,dof_pos=torch.zeros(n,19),dof_vel=torch.zeros(n,19),ee_pos=ee.clone(),
        ee_orn=q.clone(),ee_goal_cart_world=ee.clone(),ee_goal_orn_quat_world=q.clone(),
        base_command=torch.zeros(n,3),gripper_command=torch.zeros(n,1))
    frames={row:{key:(np.zeros((8,8,3),np.uint8),None) for key in ('base_0_rgb','left_wrist_0_rgb')} for row in range(n)}
    runner=NS(env=env,rgb_camera_manager=NS(render_images_batch=lambda rows,**kw:{row:frames[row] for row in rows}))
    options=dict(dict(model_seconds=.08,model_min_seconds=.08,start_mode='model',admission_seconds=.04),**options)
    session=PushDaggerSession(runner,list(range(n)),output=tmp_path,endpoint='tcp://localhost:1',mode=mode,**options)
    session.clock.advance=lambda dt:None
    fsm=FakeFSM(n);phase=torch.zeros(n,dtype=torch.long);resumes=[]
    session.task=NS(objective=lambda fsm,state,rows=None:phase.clone() if rows is None else phase[rows],expert_boundary=lambda *args:None,
        resume=lambda step,fsm,planner,state,rows=None:resumes.append((step,rows.clone())),
        instructions=lambda fsm,state,rows:['Open the door']*len(rows))
    buffers=NS(base=torch.zeros(n,3),gripper=torch.zeros(n,1),arm_joint=torch.zeros(n,6),
        arm_joint_mode=torch.zeros(n,dtype=torch.bool),ee_cart=ee.clone(),ee_quat=q.clone(),
        ee_quat_enabled=torch.ones(n,dtype=torch.bool),ee_rpy=torch.zeros(n,3))
    env.get_goal_reference_quat=lambda:q
    env.get_goal_reference_origin=lambda:torch.zeros(n,3)
    env.get_goal_center_offset_local=lambda:torch.zeros(n,3)
    return session,runner,state,buffers,fsm,phase,resumes


@pytest.mark.parametrize('mode',['SYNC','RTC'])
def test_camera_warmup_and_slow_response_do_not_return_to_expert(monkeypatch,tmp_path,mode):
    now=[100.]
    monkeypatch.setattr('time.monotonic',lambda:now[0])
    session,runner,state,buffers,fsm,phase,resumes=setup_tensor_session(
        monkeypatch,tmp_path,mode,n=2,timeout=30.)
    render=runner.rgb_camera_manager.render_images_batch
    def slow_first_image(rows,**kwargs):
        now[0]+=153.
        return render(rows,**kwargs)
    runner.rgb_camera_manager.render_images_batch=slow_first_image
    try:
        session.use_model(0,state,fsm,None,buffers)
        for worker in session.io.clients:worker.latest=None
        session.command(0,state,fsm,buffers)
        assert session.io.publications and not session.io.failure_mask().any()
        now[0]+=3600.
        session.command(1,state,fsm,buffers)
        assert not session.io.failure_mask().any()
        now[0]+=.2
        session.command(2,state,fsm,buffers)
        assert not session.io.failure_mask().any()
        assert session.use_model(3,state,fsm,None,buffers).all()
        assert not resumes
        for row,worker in enumerate(session.io.clients):worker.latest=chunk(sequence=row+1,source_step=3)
        session.command(3,state,fsm,buffers)
        assert session.actions.executed.all()
    finally:session.close()


def test_later_observations_keep_waiting_model_ownership(monkeypatch,tmp_path):
    now=[100.]
    monkeypatch.setattr('time.monotonic',lambda:now[0])
    session,runner,state,buffers,fsm,phase,resumes=setup_tensor_session(
        monkeypatch,tmp_path,n=2,timeout=30.)
    try:
        session.use_model(0,state,fsm,None,buffers)
        for worker in session.io.clients:worker.latest=None
        session.command(0,state,fsm,buffers)
        now[0]+=31.
        session._publish(1,session.rows,torch.zeros(2,dtype=torch.bool),state)
        session.command(1,state,fsm,buffers)
        assert not session.io.failure_mask().any()
        assert session.use_model(2,state,fsm,None,buffers).all()
        assert not resumes
    finally:session.close()


def test_retained_runner_creates_fresh_dagger_state_and_requires_clean_session_close(monkeypatch,tmp_path):
    first,runner,state,buffers,fsm,phase,resumes=setup_tensor_session(monkeypatch,tmp_path/'first',n=2)
    runner.args=NS(_persistent_scene=True)
    assert first.use_model(0,state,fsm,None,buffers).all()
    assert first.schedule.used[:,0].all()
    first.close()
    assert first.io.closed and first.io.require_clean and first.log.closed
    second=PushDaggerSession(runner,[100,101],output=tmp_path/'second',endpoint='tcp://localhost:1')
    try:
        assert second.env is first.env and second.runner is first.runner
        assert second.io is not first.io and second.actions is not first.actions
        assert second.seeds == (100,101)
        assert not second.schedule.used.any() and not second.model_active.any()
        assert (second.actions.sequence == -1).all() and not second.actions.length.any()
    finally:
        second.close()
    assert second.io.require_clean and second.log.closed


def test_push_language_is_fixed_per_continuous_visit_and_refreshed_on_reentry(monkeypatch,tmp_path):
    from gr00t.rl.auto_open.dagger_takeover import PushTakeover
    session,runner,state,buffers,fsm,phase,resumes=setup_tensor_session(
        monkeypatch,tmp_path,n=3,instruction='Open the door.')
    task=PushTakeover(range(3),.1,.2,lambda event:None)
    station=torch.tensor([False,True,False])
    task.handle_station=lambda fsm,state,rows:station[rows]
    session.task.instructions=task.instructions
    state['door_latch_locked']=torch.tensor([True,True,False])
    try:
        session.use_model(0,state,fsm,None,buffers)
        session.command(0,state,fsm,buffers)
        assert session.io.instructions[-1]==[
            'Approach the door handle','Open the door','Enter the room']
        station[0]=True
        state['door_latch_locked'][1]=False
        # The expert FSM and schedule phase remain frozen during model control.
        selected=torch.tensor([2,0,1])
        session._publish(1,selected,torch.ones(3,dtype=torch.bool),state)
        assert session.io.instructions[-1]==['Enter the room','Approach the door handle','Open the door']
        assert fsm.stage.tolist()==[int(Stage.APPROACH_HANDLE)]*3
        assert phase.tolist()==[0,0,0]
        # Live progress neither changes the visit's stage nor extends its timer.
        phase.fill_(1)
        session.use_model(2,state,fsm,None,buffers)
        assert session.schedule.stage.tolist()==[0,0,0]
        assert session.schedule.deadline.tolist()==[4,4,4]
        session._publish(2,selected,torch.ones(3,dtype=torch.bool),state)
        assert session.io.instructions[-1]==['Enter the room','Approach the door handle','Open the door']
        session.use_model(4,state,fsm,None,buffers)  # Timer ends old visits and samples stage 1.
        session.command(4,state,fsm,buffers)
        assert session.io.instructions[-1]==['Open the door','Enter the room','Enter the room']
    finally:session.close()


@pytest.mark.parametrize('mode',['SYNC','RTC'])
@pytest.mark.parametrize('crossing',[False,True])
@pytest.mark.parametrize('cause',['model_complete','timer','collision'])
def test_model_visit_end_redispatches_by_live_stage_before_next_action(
        monkeypatch,tmp_path,mode,crossing,cause):
    session,runner,state,buffers,fsm,phase,resumes=setup_tensor_session(
        monkeypatch,tmp_path,n=3,mode=mode,model_seconds=10.,model_min_seconds=10.)
    assessed=[]
    def objective(fsm,state,rows=None):
        assessed.append(rows.tolist())
        return phase[rows]
    session.task.objective=objective
    try:
        assert session.use_model(0,state,fsm,None,buffers).all()
        # A complete flag later in the received chunk must not terminate early.
        session.io.clients[1].latest['targets'][1]['complete']=cause=='model_complete'
        session.io.clients[0].latest['targets'][7]['complete']=True
        for target in session.io.clients[2].latest['targets']:target.pop('complete')
        session.command(0,state,fsm,buffers)
        assert session.use_model(1,state,fsm,None,buffers).all()
        assert assessed==[[0,1,2]]
        session.command(1,state,fsm,buffers)
        assert session.actions.last_complete.tolist()==[False,cause=='model_complete',False]
        monkeypatch.setattr('gr00t.rl.data_collection.vla_reference.chunk_scheduling.observation_due',
                            lambda *args:True)
        session.after_step(2,state)
        assert session.io.publications[-1][1].tolist()==([0,2] if cause=='model_complete' else [0,1,2])
        if cause=='timer':session.schedule.deadline[1]=2
        if cause=='collision':state['dagger_unexpected_contact_mask']=torch.tensor([False,True,False])
        if crossing:phase[1]=1
        assert session.actions.index[1]==2
        assert session.use_model(2,state,fsm,None,buffers).tolist()==[True,crossing,True]
        assert assessed[-1]==[1]
        if crossing:
            assert not resumes
            assert session.actions.index[1]==0
            assert session.io.clients[1] is not session.io.previous[1]
            assert session.io.starts[-1][1].tolist()==[1]
        else:
            assert resumes[-1][1].tolist()==[1]
            assert session.actions.index[1]==2
        assert session.io.previous[1].closed
        if cause=='collision':state['dagger_unexpected_contact_mask'].zero_()
        assert bool(session.use_model(3,state,fsm,None,buffers)[1])==crossing
        if crossing:assert session.schedule.used[1].tolist()==[True,True,False]
        events=[json.loads(line) for line in (tmp_path/'dagger_control.jsonl').read_text().splitlines()]
        ended=next(event for event in events if event['event']=='model_interval_end')
        expected_reason=getattr(session.schedule,cause.upper())
        assert ended['rows']==[1] and ended['reason']==[expected_reason]
        assert ended['model']==[crossing]
        assert environment_records([ended],1)[0]['reason']==cause
        assert any(event['event']=='takeover' for event in events)==(not crossing)
    finally:session.close()


def test_publication_language_is_exported_for_only_its_environment():
    records=[dict(event='publication',step=12,rows=[2,0],
                  instruction=['Enter the room','Approach the door handle'])]
    assert environment_records(records,1)==[]
    assert environment_records(records,2)[0]['instruction']=='Enter the room'
    assert environment_records(records,0)[0]['instruction']=='Approach the door handle'


@pytest.mark.parametrize('cause',['model_complete','timer','collision'])
def test_visit_end_resamples_random_new_stage_without_consuming_expert_first_opportunities(cause):
    schedule=TensorStageSchedule(range(32),.02,device='cpu',capacity=32,
        start_mode='model',expert_seconds=(.1,.1),model_seconds=(1.,1.),admission_seconds=.02)
    phase=torch.zeros(32,dtype=torch.long)
    assert schedule.update(phase,0)[0].all()
    schedule.start_mode='random'
    flags={} if cause=='timer' else {cause:torch.ones(32,dtype=torch.bool)}
    if cause=='timer':schedule.deadline.fill_(1)
    active,reason=schedule.update(phase+1,1,**flags)
    assert active.any() and (~active).any()
    assert torch.equal(schedule.used[:,1],active)
    assert (reason[active]==schedule.MODEL_START).all()
    assert (schedule.deadline[~active]==6).all()
    assert schedule.update(phase+1,6)[0].all()


@pytest.mark.parametrize('cause',['model_complete','timer','collision'])
def test_visit_end_preserves_new_stage_model_opportunity_while_old_lease_releases(cause):
    schedule=TensorStageSchedule([0],.02,device='cpu',capacity=1,start_mode='model',
        model_seconds=(1.,1.),admission_seconds=.02)
    assert schedule.update(torch.tensor([0]),0)[0].item()
    flags={} if cause=='timer' else {cause:torch.tensor([True])}
    if cause=='timer':schedule.deadline.fill_(1)
    assert not schedule.update(torch.tensor([1]),1,**flags,releasing=torch.tensor([True]))[0].item()
    assert schedule.used.tolist()==[[True,False,False]]
    active,reason=schedule.update(torch.tensor([1]),2,releasing=torch.tensor([False]))
    assert active.item() and reason.item()==schedule.MODEL_START


@pytest.mark.parametrize('cause',['model_complete','timer','collision'])
def test_model_first_redispatch_waits_for_release_without_expert_replanning(monkeypatch,tmp_path,cause):
    session,runner,state,buffers,fsm,phase,resumes=setup_tensor_session(
        monkeypatch,tmp_path,n=1,model_seconds=10.,model_min_seconds=10.)
    stop=session.io.stop
    def delayed_stop(rows):
        stop(rows)
        for row in rows.tolist():session.io.previous[row].client.release_complete.clear()
    session.io.stop=delayed_stop
    try:
        session.use_model(0,state,fsm,None,buffers)
        if cause=='model_complete':session.io.clients[0].latest['targets'][0]['complete']=True
        session.command(0,state,fsm,buffers)
        if cause=='timer':session.schedule.deadline[0]=1
        if cause=='collision':state['dagger_unexpected_contact_mask']=torch.tensor([True])
        phase[0]=1
        assert not session.use_model(1,state,fsm,None,buffers).item()
        assert session.redispatch_wait.item() and session.handoff_hold.item()
        assert not resumes and not session.schedule.used[0,1]
        session.command_expert(1,state,fsm,buffers)
        session.io.previous[0].client.release_complete.set()
        if cause=='collision':state['dagger_unexpected_contact_mask'].zero_()
        assert session.use_model(2,state,fsm,None,buffers).item()
        assert not session.redispatch_wait.item() and not session.handoff_hold.item()
        assert not resumes
        assert session.io.starts[-1][0]==2
    finally:session.close()


@pytest.mark.parametrize('mode',['SYNC','RTC'])
def test_fifty_envs_share_one_command_and_physics_tick_with_independent_sources(monkeypatch,tmp_path,mode):
    from gr00t.rl.task_runtime import BatchedTaskLoop
    session,runner,state,buffers,fsm,phase,resumes=setup_tensor_session(monkeypatch,tmp_path,mode,max_model_envs=32)
    session.dataset_root=tmp_path/'shards'
    snapshots=[]
    def flush(env):
        state['base_command']=buffers.base.clone()
        state['ee_goal_cart_world']=buffers.ee_cart.clone()
        state['ee_goal_orn_quat_world']=buffers.ee_quat.clone()
        state['gripper_command']=buffers.gripper.clone()
        snapshots.append(buffers.base.clone())
    buffers.flush=flush
    runner.env._clip_teleop_targets=lambda:None
    runner.env._update_effective_teleop_inputs=lambda **kw:None
    runner.step_once=lambda:dict(state=state,low_level_action=torch.zeros(50,18))
    loop=BatchedTaskLoop(runner,range(50),max_steps=10,success_stage=Stage.SUCCESS,failure_stage=Stage.FAILURE)
    timing=dict.fromkeys(('command_s','teleop_prepare_s','policy_physics_s','advance_s','planning_s'),0.)
    events=[]
    results=list(loop.run_stages(fsm,NS(plan_events=lambda fsm,state,event:events.append(event)),state,buffers,
        timing=timing,dagger=session,geometry=lambda state:{},prepare=lambda state,active:None))
    assert len(results)==loop.physics_steps==10
    assert fsm.prepared==fsm.completed==10
    assert len(fsm.command_calls)==len(fsm.advance_calls)==10
    assert session.schedule.used[:,0].all() and not session.schedule.used[:,1:].any()
    assert session.schedule.used.sum().item()==50
    assert len(session.io.starts)==2
    assert session.io.starts[0][1].numel()==32 and session.io.starts[1][1].numel()==18
    assert (snapshots[0][:32,0]==.1).all() and (snapshots[0][32:,0]==-.1).all()
    assert fsm.path_index.tolist()==fsm.stage_steps.tolist()
    records=[json.loads(row) for row in (tmp_path/'dagger_control.jsonl').read_text().splitlines()]
    for row in (0,31,32,49):
        local=environment_records(records,row)
        sources=[record['source'] for record in local if record['event']=='control']
        assert len(sources)==10 and sources.count('model')==4
        exported=[json.loads(line) for line in (tmp_path/f'shards/episode-seed{row}/meta/dagger_control.jsonl').read_text().splitlines()]
        assert [record['source'] for record in exported if record['event']=='control']==sources


def test_one_collision_does_not_stop_other_model_rows(monkeypatch,tmp_path):
    session,runner,state,buffers,fsm,phase,resumes=setup_tensor_session(monkeypatch,tmp_path,n=50,model_seconds=1.,model_min_seconds=1.,max_model_envs=50)
    try:
        assert session.use_model(0,state,fsm,None,buffers).sum()==50
        others=session.actions.index.clone()
        collision=torch.zeros(50,dtype=torch.bool);collision[7]=True
        state['dagger_unexpected_contact_mask']=collision
        result=session.use_model(1,state,fsm,None,buffers)
        assert result.sum()==49 and not result[7] and result[:7].all()
        assert resumes[-1][1].tolist()==[7]
        assert not session.io.clients[8].closed
        phase[7]=1
        state['dagger_unexpected_contact_mask'].zero_()
        assert session.use_model(2,state,fsm,None,buffers)[7]
        assert session.schedule.used[7].tolist()==[True,True,False]
        torch.testing.assert_close(session.actions.index[8:],others[8:])
    finally:session.close()


def test_tensor_schedule_only_admits_on_grid_but_collision_is_immediate():
    s=TensorStageSchedule(range(50),.02,device='cpu',capacity=8,admission_seconds=.5,
        start_mode='expert',expert_seconds=(.1,.1),model_seconds=(.2,.2))
    phase=torch.zeros(50,dtype=torch.long)
    assert not s.update(phase,0)[0].any()
    assert not s.update(phase,5)[0].any()
    assert s.update(phase,25)[0].sum()==8
    collision=torch.zeros(50,dtype=torch.bool);selected=torch.where(s.model)[0][0];collision[selected]=True
    before=s.model.clone();after,reason=s.update(phase,26,collision=collision)
    before[selected]=False
    assert torch.equal(after,before) and reason[selected]==s.COLLISION


def test_tensor_se2_matches_original_scalar_controller():
    from gr00t.rl.data_collection.vla_reference.trajectory_control import SE2TrajectoryController
    count=50;batch=TensorSE2Controller(count,'cpu');rows=torch.arange(count)
    actual=torch.randn(count,3,dtype=torch.float64)
    target=torch.randn(count,3,dtype=torch.float64)
    velocity=torch.randn(count,3,dtype=torch.float64)
    originals=[SE2TrajectoryController(50.) for _ in rows]
    for step in (0,1,7,8):
        result=batch.command(rows,step,actual,target,velocity)
        expected=np.stack([controller.command(control_epoch=1,sim_step=step,
            actual_pose=actual[i].numpy(),target_pose=target[i].numpy(),reference_velocity_world=velocity[i].numpy())
            for i,controller in enumerate(originals)])
        np.testing.assert_allclose(result.numpy(),expected,atol=1e-12)


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_fifty_model_actions_use_one_tensor_gather_and_formal_arm_interfaces(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from gr00t.rl.data_collection.dagger import apply_target
    from gr00t.rl.tests.test_dagger_collection import POSE
    n=50;capacity=4
    decoded=[];raw=[]
    for row in range(n):
        target=dict(base_velocity=[.1,-.1,.05],base_enabled=True,arm_mode='hold',gripper_position=-.3)
        if row%4==0:target.update(arm_mode='target',ee_pose=POSE)
        if row%4==1:target.update(arm_mode='target',arm_position=[.1,.2,.3,.4,.5,.6])
        if row%4==2:target.update(arm_mode='reset')
        target.update(complete=row%2==0,blocked=row%3==0)
        packet=chunk(length=2);packet['targets']=[target,target]
        raw.append(target);decoded.append(decode_chunk(packet,default_reset=[.5]*6,capacity=capacity))
    packet={key:torch.from_numpy(np.stack([np.pad(d[key],((0,2),)+((0,0),)*(d[key].ndim-1)) for d in decoded])) for key in decoded[0]}
    packet.update(length=torch.full((n,),2),sequence=torch.ones(n,dtype=torch.long),source_step=torch.zeros(n,dtype=torch.long))
    bank=TensorActionBank(n,device,capacity=capacity);rows=torch.arange(n,device=device)
    bank.install(rows,packet,0,'SYNC')
    root=torch.zeros(n,13,device=device);root[:,0]=rows;root[:,2]=.6;root[:,3]=1.
    state=dict(root_states=root)
    def make_buffers():
        return NS(base=torch.full((n,3),-.7,device=device),gripper=torch.zeros(n,1,device=device),
            arm_joint=torch.zeros(n,6,device=device),arm_joint_mode=torch.zeros(n,device=device,dtype=torch.bool),
            ee_cart=torch.zeros(n,3,device=device),ee_quat=torch.tensor([[1.,0.,0.,0.]],device=device).repeat(n,1))
    actual,expected=make_buffers(),make_buffers()
    fsm=FakeFSM(n)
    mask=rows<25
    bank.apply(0,state,fsm,actual,mask)
    env=NS(device=device,cfg=NS(doorman_arm_joint_init_center=[.5]*6))
    for row in range(25):apply_target(env,fsm,state,expected,row,raw[row])
    for key in ('base','gripper','arm_joint','ee_cart','ee_quat','arm_joint_mode'):
        torch.testing.assert_close(getattr(actual,key),getattr(expected,key),atol=2e-6,rtol=2e-6)
    assert (bank.index[:25]==1).all() and (bank.index[25:]==0).all()
    assert bank.last_complete[:25].tolist()==[(row%2==0) for row in range(25)]
    bank.reset(rows[:25],3)
    assert not bank.last_complete.any() and not bank.last_blocked.any()


def test_panel_retention_and_adjustment_are_independent_in_one_batch(monkeypatch):
    import gr00t.rl.auto_open.dagger_panel as panel
    calls=[];installed=[]
    monkeypatch.setattr(panel,'current_candidate',lambda planner,fsm,state,rows,context:dict(current=True))
    monkeypatch.setattr(panel,'search_candidates',lambda planner,fsm,state,rows,context:dict(current=False))
    def forecast(fsm,state,rows,*args,**kw):
        current=kw['candidate_bank']['current'];calls.append((current,rows.tolist()))
        angles=torch.tensor([10.,2.,2.]) if current else torch.tensor([30.,20.,10.])
        return dict(rows=rows,selected=torch.zeros(len(rows),dtype=torch.long),
            accepted=torch.ones(len(rows),dtype=torch.bool),start=torch.zeros(len(rows)),
            stop=torch.deg2rad(angles[rows]),bank=kw['candidate_bank'])
    monkeypatch.setattr(panel,'install_result',lambda planner,fsm,state,result:installed.append(result['rows'].tolist()))
    fsm=NS(panel_contact_plan_valid=torch.zeros(3,dtype=torch.bool),panel_arrival_path=NS(clear=lambda rows:None),
        doorway_projection=NS(gap=lambda angle,rows:torch.full_like(angle,-1.)))
    planner=NS(_panel_contact_context=lambda *args,**kw:(),_forecast_panel_push=forecast)
    accepted,choice,progress=panel.plan_takeover_panel(planner,fsm,{},torch.arange(3),
        keep_progress=np.deg2rad(5),adjust_progress=np.deg2rad(15))
    assert accepted.tolist()==[True,True,False] and choice.tolist()==[1,2,0]
    assert calls==[(True,[0,1,2]),(False,[1,2])] and installed==[[0],[1]]


def test_takeover_routes_fifty_different_states_in_batches(monkeypatch):
    monkeypatch.setattr('gr00t.rl.auto_open.handle_constraints.fingertip_axis_coverage',
        lambda f,s,rr:(s.get('test_axis_coverage',torch.zeros(f.num_envs,dtype=torch.bool))[rr],
                        torch.zeros(len(rr),2,2)))
    from gr00t.rl.auto_open.dagger_takeover import PushTakeover
    n=50;rows=torch.arange(n);kind=rows%10;phase=torch.zeros(n,dtype=torch.long)
    phase[(kind==4)|(kind==5)|(kind==9)]=1;phase[(kind==6)|(kind==7)]=2;phase[kind==8]=3
    held=(kind==2)|(kind==3)|(kind==4)|(kind==5)|(kind==7)
    calls=[];transitions=[]
    fsm=NS(num_envs=n,device='cpu',Stage=Stage,stage=torch.full((n,),int(Stage.APPROACH_HANDLE)),
        panel_contact_plan_valid=torch.ones(n,dtype=torch.bool),base_hold_nominal_xy=torch.zeros(n,2),
        base_hold_nominal_yaw=torch.zeros(n),handle_joint_idx=1,hinge_idx=0,latch_joint_idx=2,
        press_handle_latch_threshold_m=torch.full((n,),.005),
        turn_target_hinge_angle=torch.zeros(n),turn_gap_acceptance_angle=torch.zeros(n),
        panel_arrival_path=NS(clear=lambda rows:None),stage_steps=torch.zeros(n,dtype=torch.long))
    state=dict(root_states=torch.tensor([[0.,0.,.5,1.,0.,0.,0.]]).repeat(n,1),door_joint_position=torch.zeros(n,3))
    state['door_joint_position'][kind==3,2]=.01;state['door_joint_position'][kind==4,1]=.3
    def transition(rows,stage):
        fsm.stage[rows]=int(stage);transitions.append((stage,rows.tolist()))
    fsm.transition=transition
    def press(state,rows):
        fsm.turn_target_hinge_angle[rows]=.1;transition(rows,Stage.PRESS_HANDLE)
    fsm.begin_press_handle=press
    from types import MethodType
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    fsm.handle_unlocked=MethodType(TensorDoorFSM.handle_unlocked,fsm)
    fsm.begin_handle_operation=MethodType(TensorDoorFSM.begin_handle_operation,fsm)
    fsm._initialize_handle_turn=lambda state,rows:None
    fsm.hinge_axis_sign=torch.ones(n)
    fsm._begin_handle_recovery=lambda state,rows,stage:transition(rows,stage)
    fsm.begin_open_door_with_handle=lambda state,rows:transition(rows,Stage.OPEN_DOOR_WITH_HANDLE)
    fsm.begin_reset_handle=lambda state,rows,**kwargs:transition(rows,Stage.RESET_HANDLE)
    fsm.begin_pass_through_doorway=lambda rows:transition(rows,Stage.PASS_THROUGH_DOORWAY)
    middle_calls=[]
    def middle(rows):
        middle_calls.append(rows.tolist())
        transition(rows,Stage.PASS_THROUGH_DOORWAY)
    fsm.begin_middle_after_crossing=middle
    fsm.begin_move_to_panel_station=lambda state,rows:transition(rows,Stage.MOVE_TO_PANEL_STATION)
    planner=NS(execute_plan=lambda method,fsm,state,rows:calls.append((method,rows.tolist())))
    task=PushTakeover(list(range(n)),.1,.2,lambda event:None)
    task.panel_base=lambda f,s,r:dict(ready=torch.ones(len(r),dtype=torch.bool),fits=torch.ones(len(r),dtype=torch.bool))
    task.objective=lambda *args:phase
    task.handle_station=lambda fsm,state,selected:kind[selected]!=0
    task._approach=lambda fsm,planner,state,selected:calls.append(('approach',selected.tolist()))
    task._stowed=lambda fsm,state,selected:(selected//10)%2==0
    monkeypatch.setattr('gr00t.rl.auto_open.joint_grasp_execution.handle_grasp_state',
        lambda fsm,state,selected:(held[selected],None,None))
    monkeypatch.setattr('gr00t.rl.auto_open.joint_grasp_execution.handle_cleanup_state',
        lambda fsm,state,selected:(torch.zeros(len(selected),dtype=torch.bool),
                                  torch.zeros(len(selected),dtype=torch.bool)))
    monkeypatch.setattr('gr00t.rl.auto_open.dagger_panel.plan_takeover_panel',lambda planner,fsm,state,selected,**kw:
        (torch.zeros(len(selected),dtype=torch.bool),torch.zeros(len(selected),dtype=torch.long),torch.zeros(len(selected))))
    task.resume(10,fsm,planner,state)
    mapped={}
    for name,selected in calls:
        if name!='plan_pose_path':mapped.setdefault(name,[]).extend(selected)
    assert mapped['approach']==[0,10,20,30,40]
    assert mapped['plan_grasp']==[1,11,21,31,41]
    assert mapped['plan_restore']==[5,7,15,17,25,27,35,37,45,47,19,39]
    assert mapped['plan_doorway_traversal']==[6,16,26,36,46]
    assert (fsm.stage[kind==2]==int(Stage.PRESS_HANDLE)).all()
    assert (fsm.stage[kind==3]==int(Stage.OPEN_DOOR_WITH_HANDLE)).all()
    assert (fsm.stage[kind==8]==int(Stage.PASS_THROUGH_DOORWAY)).all()
    assert middle_calls==[[8,18,28,38,48]]


def test_live_progress_does_not_consume_stages_and_collision_reassesses_only_ended_row():
    s=TensorStageSchedule(range(50),.02,device='cpu',capacity=50,admission_seconds=.5,
        start_mode='model',model_seconds=(1.,1.))
    phase=torch.zeros(50,dtype=torch.long)
    assert s.update(phase,0)[0].all()
    phase[::2]=1
    active,reason=s.update(phase,1)
    assert active.all() and (reason==s.NONE).all()
    assert (s.stage==0).all() and (s.deadline==50).all()
    collision=torch.zeros(50,dtype=torch.bool);collision[0]=True
    phase[0]=2
    active,reason=s.update(phase,2,collision=collision)
    assert not active[0] and active[1:].all() and s.used[0].tolist()==[True,False,False]
    assert s.update(phase,25)[0][0] and s.used[0].tolist()==[True,False,True]
    phase[:]=3
    assert s.update(phase,26)[0].all()
    assert not s.update(phase,75)[0].any()
    assert (s.update(phase,76)[1]==s.NONE).all()


@pytest.mark.parametrize('mode,skip',[('SYNC',0),('RTC',9)])
def test_tensor_chunk_first_exception_and_expired_replacement_preserve_other_rows(mode,skip):
    bank=TensorActionBank(3,'cpu',capacity=16)
    def packet(sequence,source,length):
        decoded=decode_chunk(chunk(sequence=sequence,source_step=source,length=length),default_reset=[0.]*6,capacity=16)
        value={key:torch.from_numpy(np.pad(array,((0,16-length),)+((0,0),)*(array.ndim-1)))[None] for key,array in decoded.items()}
        value.update(length=torch.tensor([length]),sequence=torch.tensor([sequence]),source_step=torch.tensor([source]))
        return value
    row=torch.tensor([1])
    keep,start=bank.install(row,packet(1,0,15),8,mode)
    assert keep.item() and start.item()==0 and bank.index[1]==0
    keep,start=bank.install(row,packet(2,1,15),10,mode)
    assert keep.item() and start.item()==skip and bank.index[1]==skip
    if mode=='RTC':
        keep,start=bank.install(row,packet(3,0,2),20,mode)
        assert not keep.item() and bank.sequence[1]==2
    assert bank.sequence.tolist()[::2]==[-1,-1] and not bank.length[::2].any()


def test_schedule_draws_are_independent_of_batch_order():
    seeds=torch.tensor([101,202,303,404])
    a=TensorStageSchedule(seeds,.02,device='cpu',capacity=4,admission_seconds=.02)
    permutation=torch.tensor([3,1,0,2])
    b=TensorStageSchedule(seeds[permutation],.02,device='cpu',capacity=4,admission_seconds=.02)
    phase=torch.zeros(4,dtype=torch.long)
    for step in range(20):
        if step==8:phase[:]=1
        left=a.update(phase,step)[0];right=b.update(phase,step)[0]
        torch.testing.assert_close(left[permutation],right)
        torch.testing.assert_close(a.deadline[permutation],b.deadline)


def test_subset_approach_replan_preserves_other_base_and_ee_clocks(monkeypatch):
    from gr00t.rl.auto_open.dagger_takeover import PushTakeover
    from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory
    from gr00t.rl.robot_control.motion_targets import PaddedPathBank
    n=4;rows=torch.tensor([1,3]);timeline=BasePoseTrajectory(n,'cpu',capacity=8)
    timeline.poses[:]=7.;timeline.index[:]=3;timeline.length[:]=6
    ee=PaddedPathBank(n,8,'cpu');ee.positions[:]=9.;ee.orientations[:,:,0]=1.;ee.length[:]=6;ee.index[:]=3
    replacement=BasePoseTrajectory(n,'cpu',capacity=8);replacement.poses[:]=2.;replacement.length[:]=4
    env=NS(coupled_approach_ee_positions=torch.ones(n,8,3),
           coupled_approach_ee_orientations=torch.tensor([1.,0.,0.,0.]).expand(n,8,4))
    fsm=NS(num_envs=n,device='cpu',Stage=Stage,stage=torch.ones(n,dtype=torch.long),env=env,
        handle_body_idx=0,handle_center_local=torch.zeros(n,3),station_xy=torch.zeros(n,2),
        hinge_axis_sign=torch.ones(n),hinge_idx=0,door_normal=torch.tensor([[1.,0.,0.]]).repeat(n,1),
        hinge_world=torch.zeros(n,3),approach_trajectory=timeline,coupled_approach_ee=ee,
        transition=lambda rows,stage:None,fail=lambda rows,code:None,reset_base_arrival=lambda *args:None,
        install_approach_station=lambda xy,yaw,rows:None)
    state=dict(door_body_state_w=torch.tensor([[[0.,0.,0.,1.,0.,0.,0.]]]).repeat(n,1,1),door_joint_position=torch.zeros(n,1))
    def plan(*args,**kw):
        assert kw['eligible'].tolist()==[False,True,False,True]
        good=kw['eligible']
        return torch.zeros(n,3),None,good,{},(replacement,None,good,{'body_route_available':good})
    monkeypatch.setattr('gr00t.rl.auto_open.approach_planning.plan_approach',plan)
    task=PushTakeover(range(n),.1,.2,lambda x:None)
    task._approach(fsm,None,state,rows)
    torch.testing.assert_close(timeline.poses[[0,2]],torch.full((2,8,3),7.))
    assert timeline.index.tolist()==[3,0,3,0]
    assert ee.index.tolist()==[3,0,3,0]
    torch.testing.assert_close(ee.positions[[0,2]],torch.full((2,8,3),9.))


def test_releasing_row_waits_for_its_release_even_with_spare_capacity():
    schedule=TensorStageSchedule([0,1],.02,device='cpu',start_mode='model',
        model_seconds=(1.,1.),admission_seconds=.02,capacity=2)
    active,_=schedule.update(torch.zeros(2,dtype=torch.long),0,
        enabled=torch.ones(2,dtype=torch.bool),collision=torch.zeros(2,dtype=torch.bool),
        releasing=torch.tensor([True,False]))
    assert active.tolist()==[False,True]
    active,_=schedule.update(torch.zeros(2,dtype=torch.long),1,
        enabled=torch.ones(2,dtype=torch.bool),collision=torch.zeros(2,dtype=torch.bool),
        releasing=torch.zeros(2,dtype=torch.bool))
    assert active.all()


@pytest.mark.parametrize('mode',['SYNC','RTC'])
def test_model_start_can_supersede_failed_initial_expert_plan(monkeypatch,tmp_path,mode):
    session,runner,state,buffers,fsm,phase,resumes=setup_tensor_session(monkeypatch,tmp_path,mode,n=2)
    fsm.dagger_initial_planning_failure=torch.tensor([56,57])
    failed=[]
    fsm.fail=lambda rows,code:failed.extend((int(row),code) for row in rows)
    assert session.use_model(0,state,fsm,None,buffers).all()
    assert not failed and not fsm.dagger_initial_planning_failure.any()
    session.use_model(4,state,fsm,None,buffers)
    assert len(resumes)==1 and resumes[0][1].tolist()==[0,1]
    session.close()


def test_expert_start_preserves_initial_planning_failure(monkeypatch,tmp_path):
    session,runner,state,buffers,fsm,phase,resumes=setup_tensor_session(monkeypatch,tmp_path,n=2,
        start_mode='expert',expert_seconds=(1.,1.))
    fsm.dagger_initial_planning_failure=torch.tensor([56,57])
    failed=[]
    def fail(rows,code):
        failed.extend((int(row),code) for row in rows)
        fsm.stage[rows]=int(Stage.FAILURE)
    fsm.fail=fail
    assert not session.use_model(0,state,fsm,None,buffers).any()
    assert failed==[(0,56),(1,57)]
    assert (fsm.stage==int(Stage.FAILURE)).all() and not session.io.starts
    session.close()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_fifty_rows_keep_reached_milestones_and_independent_opportunities(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    schedule = TensorStageSchedule(range(50), .02, device=device, capacity=50,
        start_mode='model', model_seconds=(10., 10.), admission_seconds=.02)
    phase = torch.zeros(50, dtype=torch.long, device=device)
    assert schedule.update(phase, 0)[0].all()
    phase[:25] = 1
    assert schedule.update(phase, 1)[0].all()
    deadlines = schedule.deadline.clone()
    phase.zero_()
    assert schedule.update(phase, 2)[0].all()
    assert not phase.any(), 'Scheduling must leave live geometry classification unchanged'
    assert (schedule.stage == 0).all()
    torch.testing.assert_close(schedule.deadline, deadlines)
    assert schedule.used[:,0].all() and not schedule.used[:,1:].any()
    assert not schedule.update(phase,500)[0].any()
    assert not schedule.update(phase, 501)[0].any()
    phase.fill_(1)
    assert schedule.update(phase,502)[0].all()


@pytest.mark.parametrize('mode', ['SYNC', 'RTC'])
def test_stage_regression_keeps_client_and_timer_but_recovery_sees_live_phase(
        monkeypatch, tmp_path, mode):
    session, runner, state, buffers, fsm, phase, resumes = setup_tensor_session(
        monkeypatch, tmp_path, mode, n=50, model_seconds=1.,
        model_min_seconds=1., max_model_envs=50)
    try:
        assert session.use_model(0, state, fsm, None, buffers).all()
        phase[7] = 1
        assert session.use_model(1, state, fsm, None, buffers).all()
        worker = session.io.clients[7]
        deadline = int(session.schedule.deadline[7])
        phase[7] = 0
        assert session.use_model(2, state, fsm, None, buffers).all()
        assert session.io.clients[7] is worker and not resumes
        assert int(session.schedule.stage[7]) == 0
        assert int(session.schedule.deadline[7]) == deadline
        assert not session.use_model(deadline, state, fsm, None, buffers).any()
        assert phase[7] == 0 and resumes[-1][1].tolist() == list(range(50))
        assert session.schedule.used[7].tolist() == [True, False, False]
    finally:
        session.close()


def test_takeover_geometry_and_force_records_export_only_the_selected_row():
    records=[
        dict(event='handle_grasp_geometry',rows=[2,0],covers_axis=[True,False],
             fingertip_lateral_bounds_m=[[[-.02,.03],[.01,.04]],[[.02,.04],[.03,.05]]]),
        dict(event='expert_reentry',rows=[2,0],held=[False,True],
             handle_bearing=[True,False],handle_pocket_occupied=[False,True],cleanup=[True,False]),
        dict(event='panel_base_admission',rows=[2,0],ready=[False,True],fits=[True,True],
             yaw_error_rad=[.3,.01],left_clearance_m=[.03,.1],right_clearance_m=[.2,.15]),
        dict(event='inherited_force_recovery',rows=[2,0],force_n=[[650.,10.],[20.,30.]],
             ceiling_n=[[700.,600.],[600.,600.]],settling=[[True,False],[False,False]])]
    assert environment_records(records,1)==[]
    a=environment_records(records,2);b=environment_records(records,0)
    assert a[0]['covers_axis'] is True and b[0]['covers_axis'] is False
    assert a[0]['fingertip_lateral_bounds_m']==[[-.02,.03],[.01,.04]]
    assert a[1]['cleanup'] is True and b[1]['held'] is True
    assert a[2]['ready'] is False and b[2]['yaw_error_rad']==.01
    assert a[3]['force_n']==[650.,10.] and b[3]['settling']==[False,False]
    assert records[0]['covers_axis']==[True,False]
