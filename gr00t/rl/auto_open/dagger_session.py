"""Tensor-parallel push DAgger over the formal batched FSM and network sidecar."""
from gr00t.rl.startup_timing import startup_phase
import math
import time
import torch

from gr00t.rl.data_collection.dagger import DaggerSession
from gr00t.rl.data_collection.dagger_schedule import TensorStageSchedule
from gr00t.rl.data_collection.dagger_actions import TensorActionBank
from gr00t.rl.data_collection.dagger_batch_io import BatchModelIO, TensorTelemetry
from gr00t.rl.auto_open.dagger_takeover import PushTakeover
from gr00t.rl.auto_open.dagger_force_guard import TakeoverForceGuard


class PushDaggerSession(DaggerSession):
    @startup_phase('dagger.initialize')
    def __init__(self,runner,seeds,*,start_mode='random',expert_seconds=(0.,3.),model_min_seconds=None,
                 keep_progress=math.radians(5.),adjust_progress=math.radians(15.),
                 admission_seconds=.5,max_model_envs=0,**kwargs):
        maximum=kwargs.get('model_seconds',10.)
        minimum=maximum/2 if model_min_seconds is None else model_min_seconds
        if not 0<keep_progress<adjust_progress or not math.isfinite(adjust_progress):
            raise ValueError('Push DAgger requires 0 < keep_progress < adjust_progress')
        super().__init__(runner,seeds,start_clients=False,**kwargs)
        self.rows=torch.arange(len(seeds),device=runner.env.device)
        self.max_model_envs=len(seeds) if max_model_envs==0 else min(len(seeds),max_model_envs)
        self.schedule=TensorStageSchedule(seeds,self.dt,device=runner.env.device,start_mode=start_mode,
            expert_seconds=expert_seconds,model_seconds=(minimum,maximum),
            admission_seconds=admission_seconds,capacity=self.max_model_envs)
        self.task=PushTakeover(seeds,keep_progress,adjust_progress,self.write)
        self.force_guard=TakeoverForceGuard(len(seeds),runner.env.device,self.dt,self.write)
        self.actions=TensorActionBank(len(seeds),runner.env.device)
        self.telemetry=TensorTelemetry(runner.env)
        self.io=BatchModelIO(self,self.max_model_envs)
        self.model_active=torch.zeros_like(self.rows,dtype=torch.bool)
        self.handoff_hold=self.model_active.clone()
        self.redispatch_wait=self.model_active.clone()
        self.initial=self.model_active.clone()
        self.last_dispatch=None
        self.fsm=None
        self.visit_instructions=[None]*len(seeds)
        self.last_progress=torch.full((len(seeds),),time.monotonic(),device=runner.env.device,dtype=torch.float64)
        self.last_submitted=torch.zeros_like(self.rows)
        self.sync_wait=torch.full_like(self.rows,-1)
        self.write(dict(event='stage_schedule',stages=3,start_mode=start_mode,
            expert_seconds=expert_seconds,model_seconds=(minimum,maximum),
            keep_progress_rad=keep_progress,adjust_progress_rad=adjust_progress,
            tensor_parallel=True,max_model_envs=self.max_model_envs,
            admission_steps=self.schedule.quantum))

    def use_model(self,step,state,fsm,planner,buffers):
        self.fsm=fsm
        fsm.dagger_force_guard=self.force_guard
        if not hasattr(fsm,'dagger_recovery_rows'):
            fsm.dagger_recovery_rows=torch.zeros_like(self.model_active)
        self.force_guard.step=step
        enabled=(fsm.stage!=int(fsm.Stage.SUCCESS)) & (fsm.stage!=int(fsm.Stage.FAILURE))
        collision=state.get('dagger_unexpected_contact_mask',torch.zeros_like(enabled))
        forced=torch.zeros_like(enabled)
        if self.hooks.should_takeover:
            forced=torch.as_tensor(self.hooks.should_takeover(step,state),device=self.env.device).bool().expand_as(enabled)
        failed=self.io.failure_mask()
        previous=self.model_active.clone()
        complete=self.actions.executed & self.actions.last_complete
        collision=collision|forced|failed
        end_reason=self.schedule.ending(step,collision=collision,model_complete=complete)
        ended=previous & (end_reason!=self.schedule.NONE)
        visit_stage=self.schedule.stage.clone()
        phase=visit_stage.clamp_min(0)
        assess=self.rows[~previous | ended]
        if len(assess):phase[assess]=self.task.objective(fsm,state,rows=assess)
        # Close the old visit before admission, so an available new-stage
        # model slot can start directly without first planning expert motion.
        if ended.any():self.io.stop(self.rows[ended])
        active,reason=self.schedule.update(phase,step,enabled=enabled,
            collision=collision,releasing=self.io.releasing(),model_complete=complete)
        previous_wait=self.redispatch_wait.clone()
        self.redispatch_wait=(ended | previous_wait) & self.schedule.pending_model
        self.handoff_hold |= self.redispatch_wait
        self.handoff_hold[active]=False
        stopped=self.rows[((previous & ~active) | previous_wait) & ~active & ~self.redispatch_wait]
        started=self.rows[(~previous | ended) & active]
        if ended.any():
            ended_rows=self.rows[ended]
            self.write(dict(event='model_interval_end',step=step,rows=ended_rows.tolist(),
                objective=visit_stage[ended_rows].tolist(),next_objective=phase[ended_rows].tolist(),
                reason=end_reason[ended_rows].tolist(),
                model=active[ended_rows].tolist()))
        deferred=getattr(fsm,'dagger_initial_planning_failure',None)
        if deferred is not None:
            rejected=enabled & ~active & (deferred>0)
            from gr00t.rl.robot_control.stages import planning_failure_scope
            with planning_failure_scope(fsm,fsm.stage.clone()):
                fsm.fail(self.rows[rejected & (deferred==56)],56)
                fsm.fail(self.rows[rejected & (deferred==57)],57)
            enabled &= fsm.stage!=int(fsm.Stage.FAILURE)
            # An initial failed expert path is superseded once model control
            # starts; returning to expert always plans again from current state.
            deferred[started]=0
            deferred[rejected]=0
        if len(stopped):
            other_stopped=stopped[~ended[stopped]]
            if len(other_stopped):self.io.stop(other_stopped)
            fsm.dagger_recovery_rows[stopped]=True
            self.force_guard.begin(stopped[enabled[stopped]],state,step)
            self.task.resume(step,fsm,planner,state,stopped[enabled[stopped]])
            self.handoff_hold[stopped]=phase[stopped]<3
            self.write(dict(event='takeover',step=step,rows=stopped.tolist(),
                objective=phase[stopped].tolist(),reason=reason[stopped].tolist(),
                service_error=failed[stopped].tolist()))
            if self.hooks.on_takeover:
                state['dagger_takeover_rows']=stopped
                self.hooks.on_takeover(fsm,planner,state,buffers)
        expert=self.rows[~active & ~previous & ~previous_wait & ~self.redispatch_wait & enabled]
        if len(expert):
            self.task.expert_boundary(step,fsm,planner,state,expert)
        if len(started):
            for row in started.tolist():self.visit_instructions[row]=None
            fsm.dagger_recovery_rows[started]=False
            self.force_guard.start_model(started,state)
            self.actions.reset(started,step);self.telemetry.reset(started)
            self.initial[started]=True;self.sync_wait[started]=-1
            self.last_submitted[started]=self.generation
            self.last_progress[started]=time.monotonic()
            self.io.start(started,step)
        self.model_active=active
        changed=self.rows[reason!=self.schedule.NONE]
        if len(changed):
            self.write(dict(event='stage_control',step=step,rows=changed.tolist(),
                objective=phase[changed].tolist(),model=active[changed].tolist(),
                reason=reason[changed].tolist(),model_used=self.schedule.used[changed].tolist(),
                deadline_step=self.schedule.deadline[changed].tolist()))
        return active

    def _instructions(self,rows,state):
        ids=rows.detach().cpu().tolist()
        first=rows.new_tensor([row for row in ids if self.visit_instructions[row] is None])
        if len(first):
            batch_hook=getattr(self.hooks,'instruction_batch',None)
            if batch_hook:
                language=batch_hook(first,state)
            elif self.hooks.instruction:
                raise ValueError('Tensor DAgger language overrides require instruction_batch(rows,state)')
            else:
                language=self.task.instructions(self.fsm,state,first)
            if isinstance(language,str):language=[language]*len(first)
            if (not isinstance(language,(list,tuple)) or len(language)!=len(first)
                    or not all(isinstance(item,str) for item in language)):
                raise ValueError('instruction_batch must return one string per selected row, or one shared string')
            for row,text in zip(first.tolist(),language):self.visit_instructions[row]=text
        return [self.visit_instructions[row] for row in ids]

    def _publish(self,step,rows,infer,state):
        if not len(rows):
            return
        instructions=self._instructions(rows,state)
        # Render as one batch; JPEG encoding and session framing run in the sidecar.
        rendered=self.runner.rgb_camera_manager.render_images_batch(rows.detach().cpu().tolist(),
            rig_names=['base_0_rgb','left_wrist_0_rgb'])
        telemetry,lengths=self.telemetry.export(rows)
        self.io.submit(step,rows,infer,telemetry,lengths,rendered,instructions)

    def command(self,step,state,fsm,buffers,*,manage_cartesian=True):
        if manage_cartesian:
            fsm.prepare_cartesian_feedback(state)
        initial=self.rows[self.initial & self.model_active]
        if len(initial):
            self.telemetry.append(step,state,initial,self.actions)
            self._publish(step,initial,torch.ones_like(initial,dtype=torch.bool),state)
            self.initial[initial]=False
        eligible=self.model_active & ((self.actions.index>=self.actions.length) | (self.mode.value=='RTC'))
        rows,packet,chunks=self.io.poll(eligible)
        if len(rows):
            retained,skip=self.actions.install(rows,packet,step,self.mode.value)
            self.last_progress[rows]=time.monotonic()
            self.io.log_chunks(step,rows,chunks,retained,skip)
        applied=self.actions.apply(step,state,fsm,buffers,self.model_active)
        self.last_progress[applied]=time.monotonic()
        stale=self.model_active & (self.actions.index>=self.actions.length) & (time.monotonic()-self.last_progress>self.timeout)
        self.io.mark_timeouts(stale,step)
        if manage_cartesian:
            fsm.complete_cartesian_feedback(buffers)

    def command_expert(self,step,state,fsm,buffers):
        rows=self.rows[self.handoff_hold]
        if len(rows):
            buffers.base[rows]=0.
            cartesian=rows[~buffers.arm_joint_mode[rows]]
            if self.last_dispatch is not None and len(cartesian):
                from gr00t.rl.robot_control.motion_math import _quat_rotate_inverse
                p,q=self.last_dispatch
                buffers.ee_cart[cartesian]=_quat_rotate_inverse(self.env.get_goal_reference_quat()[cartesian],
                    p[cartesian]-self.env.get_goal_reference_origin()[cartesian])-self.env.get_goal_center_offset_local()[cartesian]
                buffers.ee_quat[cartesian]=q[cartesian]
                buffers.ee_quat_enabled[cartesian]=True;buffers.ee_rpy[cartesian]=0.
            self.write(dict(event='ee_handoff',step=step,rows=rows.tolist()))
        held=self.handoff_hold.clone()
        self.handoff_hold.zero_()
        return held

    def after_publish(self,step):
        rows=self.rows[self.model_active]
        self.io.executed(rows,step,self.actions.sequence[rows],self.actions.index[rows])

    def after_step(self,step,state):
        from gr00t.rl.data_collection.vla_reference.chunk_scheduling import observation_due
        self.last_dispatch=(state['ee_goal_cart_world'].clone(),state['ee_goal_orn_quat_world'].clone())
        self.force_guard.observe_model(state,self.model_active)
        self.force_guard.observe_expert(state,~self.model_active)
        rows=self.rows[self.model_active & ~(self.actions.executed & self.actions.last_complete)]
        if not len(rows):
            return
        self.clock.advance(self.dt)
        self.io.advance_clock(rows,step)
        self.telemetry.append(step,state,rows,self.actions)
        due=observation_due(step,self.image_hz,1/self.dt)
        if due:self.generation+=1
        if self.mode.value=='RTC':
            infer=self.generation>self.last_submitted
        else:
            waiting=self.sync_wait>=0
            infer=waiting & (self.generation>self.sync_wait)
            self.sync_wait=torch.where(~waiting & self.actions.completed,self.generation,self.sync_wait)
            self.sync_wait=torch.where(infer,-1,self.sync_wait)
        self.last_submitted=torch.where(self.model_active & infer,self.generation,self.last_submitted)
        if due:self._publish(step,rows,infer[rows],state)

    def record(self,step,active,source=None):
        self.write(dict(event='control',step=step,source=self.model_active.long().tolist(),
            source_encoding={'0':'expert','1':'model'},active=active.tolist(),
            sequence=self.actions.sequence.tolist(),action_index=(self.actions.index-1).clamp_min(0).tolist(),
            waiting=(self.model_active & ~self.actions.executed).tolist(),
            redispatch_wait=self.redispatch_wait.tolist(),
            objective_stage=(self.schedule.stage+1).tolist(),model_used=self.schedule.used.tolist(),
            model_complete=(self.model_active & self.actions.last_complete).tolist(),
            model_blocked=(self.model_active & self.actions.last_blocked).tolist()))

    def close(self):
        if getattr(self,'closed',False):return
        if hasattr(self,'io'):self.io.close()
        super().close()
