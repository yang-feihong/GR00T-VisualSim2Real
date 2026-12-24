"""One model interval per objective stage, timed in control steps."""

import math

import numpy as np


class StageSchedule:
    def __init__(self, seed, dt, *, start_mode='random', expert_seconds=(0., 10.),
                 model_seconds=(5., 10.)):
        if start_mode not in ('model', 'expert', 'random'):
            raise ValueError('Unknown DAgger stage start mode')
        for bounds in (expert_seconds, model_seconds):
            if len(bounds) != 2 or not all(math.isfinite(x) for x in bounds) or not 0 <= bounds[0] <= bounds[1]:
                raise ValueError('DAgger duration ranges must be finite, ordered and nonnegative')
        self.rng = np.random.default_rng(int(seed) ^ 0x44414747)
        self.dt, self.start_mode = dt, start_mode
        self.expert_seconds, self.model_seconds = expert_seconds, model_seconds
        self.used = [False]*3
        self.stage = None
        self.model = False
        self.entry_step = 0
        self.deadline = None

    def _steps(self, bounds):
        return math.ceil(self.rng.uniform(*bounds)/self.dt)

    def update(self, stage, step, *, collision=False, model_complete=False):
        """Keep a visit's stage fixed, then redispatch when that visit ends."""
        if stage not in (0, 1, 2, 3):
            raise ValueError('Unknown DAgger objective stage')
        was_model = self.model
        timeout = was_model and step >= self.deadline
        ended = was_model and (collision or model_complete or timeout)
        end_reason = 'collision' if collision else 'model_complete' if model_complete else 'timer'
        if was_model and not ended:
            return True, None
        if self.stage is not None:
            stage = max(stage, self.stage)
        if stage == 3:
            self.model = False
            return False, 'complete'
        changed = stage != self.stage
        if changed:
            self.stage, self.entry_step = stage, step
            self.model = False
            immediate = self.start_mode == 'model' or (
                self.start_mode == 'random' and self.rng.random() < .5)
            self.deadline = step + (0 if immediate else self._steps(self.expert_seconds))
        if ended and was_model and not changed:
            self.model = False
            return False, end_reason
        if not self.used[stage] and step >= self.deadline:
            self.used[stage] = True
            duration = self._steps(self.model_seconds)
            if duration:
                self.deadline, self.model = step+duration, True
                return True, 'model_start'
        return False, 'expert_stage_start' if changed else None


class TensorStageSchedule:
    """Per-row opportunities and bounded, quantized admission on the device."""
    # Value 3 belonged to the removed in-visit stage-transfer event.
    NONE, EXPERT_START, MODEL_START, TIMER, COLLISION, COMPLETE, MODEL_COMPLETE = (0,1,2,4,5,6,7)

    def __init__(self, seeds, dt, *, device, start_mode='random', expert_seconds=(0.,10.),
                 model_seconds=(5.,10.), admission_seconds=.5, capacity=32):
        import torch
        # Share the public duration validation with the scalar reference policy.
        StageSchedule(0, dt, start_mode=start_mode, expert_seconds=expert_seconds,
                      model_seconds=model_seconds)
        if not math.isfinite(admission_seconds) or admission_seconds <= 0 or capacity < 1:
            raise ValueError('DAgger admission interval must be positive and positive capacity')
        self.seeds = torch.as_tensor(seeds, device=device, dtype=torch.int64)
        self.rows = torch.arange(len(seeds), device=device)
        self.dt, self.start_mode = dt, start_mode
        self.expert_seconds, self.model_seconds = expert_seconds, model_seconds
        self.quantum, self.capacity = max(1, math.ceil(admission_seconds/dt)), capacity
        self.stage = torch.full_like(self.rows, -1)
        self.used = torch.zeros(len(seeds),3,device=device,dtype=torch.bool)
        self.model = torch.zeros_like(self.rows,dtype=torch.bool)
        self.deadline = torch.zeros_like(self.rows)
        self.duration = torch.zeros_like(self.rows)
        self.visits = torch.zeros_like(self.rows)
        self.pending_model = torch.zeros_like(self.model)
        self.cursor = 0

    def ending(self, step, *, collision=None, model_complete=None):
        """End reasons for the old visit, before a new stage changes its timer."""
        import torch
        reason=torch.where(self.model & (step>=self.deadline),self.TIMER,self.NONE)
        if model_complete is not None:
            reason=torch.where(self.model & model_complete,self.MODEL_COMPLETE,reason)
        if collision is not None:
            reason=torch.where(self.model & collision,self.COLLISION,reason)
        return reason

    def update(self, phase, step, *, collision=None, enabled=None, releasing=None, model_complete=None):
        import torch
        from gr00t.rl.robot_control.tensor_random import episode_uniform
        phase = phase.to(device=self.rows.device, dtype=torch.int64)
        enabled = torch.ones_like(self.model) if enabled is None else enabled
        collision = torch.zeros_like(self.model) if collision is None else collision
        releasing = torch.zeros_like(self.model) if releasing is None else releasing
        previous = self.model.clone()
        model_complete = torch.zeros_like(self.model) if model_complete is None else model_complete
        end_reason = self.ending(step,collision=collision,model_complete=model_complete)
        ended = end_reason!=self.NONE
        # A model visit owns its admission stage until an end event. Only then
        # can current geometry select a new stage and its fresh start policy.
        phase = torch.where(previous & ~ended & enabled,self.stage,phase)
        phase = torch.maximum(phase,self.stage.clamp_min(0))
        changed = (phase != self.stage) & enabled
        draws = episode_uniform(self.seeds, self.visits+0x44414747, 1, lanes=3)[:,0]
        self.visits += changed.long()
        lead = torch.ceil((self.expert_seconds[0]+draws[:,0]*(self.expert_seconds[1]-self.expert_seconds[0]))/self.dt).long()
        duration = torch.ceil((self.model_seconds[0]+draws[:,1]*(self.model_seconds[1]-self.model_seconds[0]))/self.dt).long()
        immediate = torch.full_like(self.model,self.start_mode=='model')
        if self.start_mode == 'random':
            immediate = draws[:,2] < .5
        self.duration = torch.where(changed,duration,self.duration)
        self.deadline = torch.where(changed,step+torch.where(immediate,0,lead),self.deadline)
        self.stage = torch.where(changed,phase,self.stage)
        safe = phase.clamp(0,2)
        self.model = previous & ~ended & enabled & (phase < 3)
        reason = torch.where(changed,self.EXPERT_START,self.NONE)*torch.ones_like(self.rows)
        reason = torch.where(ended,end_reason,reason)
        finished=(phase>=3)|~enabled
        complete_reason=torch.where(previous | (self.stage!=3) | changed,self.COMPLETE,self.NONE)
        reason=torch.where(finished,complete_reason,reason)
        self.stage=torch.where(finished,3,self.stage)
        # Ended sessions retain their slot until asynchronous release completes.
        busy = self.model | releasing | (previous & ~self.model & ~ended)
        slots = (self.capacity-busy.long().sum()).clamp_min(0)
        eligible = enabled & (phase < 3) & ~self.used[self.rows,safe] & ~self.model & ~releasing & (step >= self.deadline)
        if step % self.quantum == 0:
            order = torch.argsort((self.rows-self.cursor) % len(self.rows))
            rank = eligible[order].long().cumsum(0)
            chosen = torch.zeros_like(eligible)
            chosen[order] = eligible[order] & (rank <= slots)
            self.used[self.rows,safe] |= chosen
            started = chosen & (self.duration > 0)
            self.model |= started
            self.deadline = torch.where(started,step+self.duration,self.deadline)
            reason = torch.where(started,self.MODEL_START,reason)
            self.cursor = (self.cursor+self.capacity) % len(self.rows)
        self.pending_model = (enabled & (phase<3) & ~self.used[self.rows,safe]
            & ~self.model & (step>=self.deadline) & (self.duration>0))
        return self.model.clone(), reason
