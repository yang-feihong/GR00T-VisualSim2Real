"""Filter VWB inverse position calibration without changing timed references."""
import math

import torch

from gr00t.rl.robot_control.planning_geometry import _quat_rotate


class VWBFilteredInverseInputMap:
    """Limit the bandwidth of input calibration, leaving desired samples intact.

    The EE input also drives the body policy. Inverting its instantaneous goal
    transform can therefore amplify the coupled plant's motion. Filter only
    the inverse offset; retain its DC calibration and the caller's timed pose.
    State survives EE handoffs and resets only at an explicit fresh EE entry.
    """

    def __init__(self, count, device, *, filter_s):
        if not math.isfinite(filter_s) or filter_s < 0:
            raise ValueError('Inverse filter time must be finite and nonnegative')
        self.filter_s = float(filter_s)
        self.offset = torch.zeros(count, 3, device=device, dtype=torch.float64)
        self.target = torch.zeros_like(self.offset)
        self.ready = torch.zeros(count, device=device, dtype=torch.bool)

    def reset(self, rows):
        self.offset[rows] = 0
        self.target[rows] = 0
        self.ready[rows] = False

    def map_reference(self, model, rows, reference, desired, follow, full_inverse):
        nominal, intended = full_inverse, desired
        dt = float(model.env.dt)
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('Positive control period required')
        target = nominal.double() - desired.double()
        previous = self.offset[rows]
        value = (target if self.filter_s == 0 else
                 previous + dt / (self.filter_s + dt) * (target - previous))
        value = torch.where(self.ready[rows, None], value, target)
        self.target[rows] = target
        self.offset[rows] = value
        self.ready[rows] = True
        if self.filter_s == 0:
            return nominal, intended
        raw = desired.double() + value
        goal = model.root[rows].double() + _quat_rotate(
            model.correction[rows].double(),
            raw - model.filtered_position[rows].double())
        return raw, torch.where(follow[:, None], raw, goal)
