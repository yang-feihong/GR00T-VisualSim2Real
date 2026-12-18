"""Per-row terminal observations at the last recorded control boundary."""
import torch


class DaggerTerminalSnapshot:
    def __init__(self, fsm, state):
        rows = torch.arange(fsm.num_envs, device=fsm.device)
        self.clearance = fsm._tail_clearance(state, rows).clone()
        self.opened = fsm._doorway_open(state, rows).clone()
        self.middle_error = self._middle_error(fsm, state, rows).clone()
        self.state_frame = torch.zeros_like(rows)

    @staticmethod
    def _middle_error(fsm, state, rows):
        ids = fsm.env.arm_joint_ids.to(device=fsm.device, dtype=torch.long)
        return (state['dof_pos'][rows[:, None], ids[None]]
                - fsm.middle_arm_joint_target[rows]).abs().amax(-1)

    def observe(self, fsm, state, active, state_frame):
        rows = torch.where(active)[0]
        if len(rows):
            self.clearance[rows] = fsm._tail_clearance(state, rows)
            self.opened[rows] = fsm._doorway_open(state, rows)
            self.middle_error[rows] = self._middle_error(fsm, state, rows)
            self.state_frame[rows] = state_frame
