"""Inherited contact loads at DAgger takeover, separate from expert quality.

Force samples and substep pair peaks are different measurements. Only sampled
finger resultant norms establish the inherited force ceiling; pair identities
control where recovery is allowed. New pair peaks have their own strict guard;
they are never added to or substituted for sampled resultant ceilings.
"""
import torch

from gr00t.rl.robot_control.path_acceptance import INITIAL_CONTACT_GRACE_S
from gr00t.rl.auto_open.handle_recovery import HandleCommandRecovery
from gr00t.rl.third_party.visual_wholebody_lowlevel.legged_gym.utils.batch_invariant_math import fixed_norm


def finger_force_failures(fsm,state,active):
    """Runtime's formal guard, optionally carrying a DAgger start allowance."""
    force=state.get('finger_contact_forces_w')
    if force is None:
        return torch.zeros_like(active)
    guard=getattr(fsm,'dagger_force_guard',None)
    failed=(active & (fixed_norm(force).amax(-1)>600.)
            if guard is None else guard.violations(state,active))
    return failed & ~fsm.mask(fsm.Stage.RELEASE_HANDLE)


class TakeoverForceGuard:
    nominal_n = 600.

    def __init__(self, count, device, dt, log):
        self.dt, self.log, self.step = float(dt), log, 0
        self.peak = torch.zeros(count, 2, device=device)
        self.ceiling = torch.full_like(self.peak, self.nominal_n)
        self.recovering = torch.zeros_like(self.peak, dtype=torch.bool)
        self.normal = torch.zeros_like(self.peak, dtype=torch.long)
        self.entry_step = torch.zeros(count, device=device, dtype=torch.long)
        self.pairs = torch.empty(0, device=device, dtype=torch.long)
        self.count = count

    def _contacts(self, state):
        # Packed metadata is encoded once at the existing contact-audit I/O
        # boundary. Control uses tensor sets, not a loop over environments.
        empty = self.pairs[:0]
        return state.get('dagger_finger_contact_keys', empty)

    @staticmethod
    def norms(state):
        force = state.get('finger_contact_forces_w')
        return None if force is None else fixed_norm(force)

    def start_model(self, rows, state):
        self.peak[rows] = 0.
        self.recovering[rows] = False
        self.normal[rows] = 0
        self.pairs = self.pairs[~torch.isin(self.pairs >> 32, rows)]

    def observe_model(self, state, model_mask):
        norms = self.norms(state)
        if norms is not None:
            self.peak[model_mask] = torch.maximum(self.peak[model_mask], norms[model_mask])

    def begin(self, rows, state, step):
        norms = self.norms(state)
        if norms is None:
            return
        keys = self._contacts(state)
        keys = keys[torch.isin(keys >> 32, rows)]
        self.pairs = torch.cat((self.pairs[~torch.isin(self.pairs >> 32, rows)], keys)).unique()
        contacted = torch.zeros_like(self.recovering)
        # low 32 bits: pair_id * 2 + finger; high bits: environment row.
        contacted[(keys >> 32).long(), (keys & 1).long()] = True
        self.recovering[rows] = contacted[rows]
        self.normal[rows] = 0
        self.entry_step[rows] = step
        self.ceiling[rows] = torch.maximum(self.peak[rows], norms[rows]).clamp_min(self.nominal_n)
        self.log(dict(event='force_recovery_begin', step=step, rows=rows.tolist(),
            inherited_fingers=self.recovering[rows].tolist(),
            entry_force_n=norms[rows].tolist(), ceiling_n=self.ceiling[rows].tolist(),
            settling_seconds=INITIAL_CONTACT_GRACE_S,
            required_normal_frames=HandleCommandRecovery.required_frames))

    def _inherited_contacts(self, state):
        keys = self._contacts(state)
        old = keys[torch.isin(keys, self.pairs)]
        result = torch.zeros_like(self.recovering)
        result[(old >> 32).long(), (old & 1).long()] = True
        return result

    def _new_pair_failures(self, state):
        keys = self._contacts(state)
        new = ~torch.isin(keys, self.pairs)
        force = state.get('dagger_finger_contact_force_n')
        result = torch.zeros_like(self.recovering)
        if force is None:
            # Without per-pair evidence, retain strict resultant protection on
            # fingers carrying an unknown new load, without revoking old pairs.
            norms = self.norms(state)
            bad = new if norms is None else new & (
                ~torch.isfinite(norms[(keys >> 32).long(), (keys & 1).long()])
                | (norms[(keys >> 32).long(), (keys & 1).long()] > self.nominal_n))
        else:
            if force.shape != keys.shape:
                raise ValueError('Contact pair keys and forces must have matching shapes')
            bad = new & (~torch.isfinite(force) | (force > self.nominal_n))
        rejected = keys[bad]
        result[(rejected >> 32).long(), (rejected & 1).long()] = True
        return result

    def observe_expert(self, state, expert_mask):
        # Once a pair separates it cannot borrow the previous contact again.
        keys = self._contacts(state)
        expert_pairs = expert_mask[(self.pairs >> 32).long()]
        self.pairs = self.pairs[~expert_pairs | torch.isin(self.pairs, keys)]
        self.recovering[expert_mask] &= self._inherited_contacts(state)[expert_mask]
        norms = self.norms(state)
        if norms is None:
            return
        normal = torch.isfinite(norms) & (norms <= self.nominal_n)
        self.normal[expert_mask] = torch.where(normal[expert_mask], self.normal[expert_mask]+1, 0)
        self.recovering[expert_mask] &= self.normal[expert_mask] < HandleCommandRecovery.required_frames

    def violations(self, state, active):
        norms = self.norms(state)
        if norms is None:
            return torch.zeros(self.count, device=self.peak.device, dtype=torch.bool)
        inherited = self.recovering & self._inherited_contacts(state)
        settling = ((self.step-self.entry_step)*self.dt < INITIAL_CONTACT_GRACE_S-1e-9)[:, None]
        limit = torch.where(inherited, self.ceiling, self.nominal_n)
        # A brief settling interval uses the same real-start contact departure
        # clock as formal planning. Unknown inherited impulse/inertia cannot be
        # attributed to a new expert action from a single sampled force spike.
        bad = (~torch.isfinite(norms)) | ((norms > limit) & ~(inherited & settling))
        bad |= self._new_pair_failures(state)
        waived = active[:, None] & (norms > self.nominal_n) & ~bad
        rows = torch.where(waived.any(-1))[0]
        if len(rows):
            self.log(dict(event='inherited_force_recovery', step=self.step, rows=rows.tolist(),
                force_n=norms[rows].tolist(), ceiling_n=limit[rows].tolist(),
                settling=(inherited & settling)[rows].tolist()))
        return active & bad.any(-1)
