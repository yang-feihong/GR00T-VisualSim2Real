"""Per-row terminal observations at the last recorded control boundary."""
import torch


class DaggerTerminalSnapshot:
    def __init__(self, fsm, state):
        rows = torch.arange(fsm.num_envs, device=fsm.device)
        self.clearance = fsm._tail_clearance(state, rows).clone()
        self.opened = fsm._doorway_open(state, rows).clone()
        self.state_frame = torch.zeros_like(rows)

    def observe(self, fsm, state, active, state_frame):
        rows = torch.where(active)[0]
        if len(rows):
            self.clearance[rows] = fsm._tail_clearance(state, rows)
            self.opened[rows] = fsm._doorway_open(state, rows)
            self.state_frame[rows] = state_frame
