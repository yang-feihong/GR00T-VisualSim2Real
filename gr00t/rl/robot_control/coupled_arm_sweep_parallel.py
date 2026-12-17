"""Batch intervals whose contact departure history is already strict."""
import torch
from gr00t.rl.robot_control.coupled_arm_sweep import CoupledArmSweep
from gr00t.rl.robot_control.path_acceptance import INITIAL_CONTACT_GRACE_S


class ParallelDepartureSweep(CoupledArmSweep):
    def check(self, owners, joint0, joint1, pose0, pose1, first, last, times_s,
              *, samples=None, block_start=None):
        if samples is None:
            return super().check(owners,joint0,joint1,pose0,pose1,first,last,times_s)
        inputs=(owners,joint0,joint1,pose0,pose1,first,last,times_s)
        accepted=torch.zeros(len(owners),device=owners.device,dtype=torch.bool)
        departure_window=block_start*self.dt<INITIAL_CONTACT_GRACE_S
        if departure_window:
            # Once every inherited pair has separated, all pairs are strict.
            # Their interval results are independent of evaluation order.
            timed=(~self.separated).any(-1)[owners]
            groups=[torch.where(~timed)[0]]
            if timed.any():
                groups.extend(torch.where(timed & (samples==block_start+offset))[0]
                              for offset in range(16))
        else:
            groups=[torch.arange(len(owners),device=owners.device)]
        for selected in groups:
            if not len(selected):continue
            rr=owners[selected]
            inherited=~self.departure.initial_pairs[rr]&~self.separated[rr]
            result,pairs,strict,any_clear,_=self._certify(
                *(value[selected] for value in inputs),inherited)
            accepted[selected]=result
            self.departure.record(rr,samples[selected],pairs,strict,separations=any_clear & pairs)
            if departure_window:self.separated[rr]|=any_clear
        return accepted
