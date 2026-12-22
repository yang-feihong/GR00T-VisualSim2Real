"""Translate native sensor columns to the robot articulation's body order."""
import torch


class RobotContactOrder:
    def __init__(self, robot_names, sensor_names, device):
        robot_names = tuple(robot_names)
        sensor_names = tuple(name.rsplit('/', 1)[-1] for name in sensor_names)
        if len(set(robot_names)) != len(robot_names) or len(set(sensor_names)) != len(sensor_names):
            raise ValueError('Contact body names must be unique')
        if not sensor_names or not set(sensor_names).issubset(robot_names):
            raise ValueError('Contact sensor names must identify robot bodies')
        self.robot_count = len(robot_names)
        self.sensor_count = len(sensor_names)
        self.full = self.robot_count == self.sensor_count
        indices = ([sensor_names.index(name) for name in robot_names] if self.full else
                   [robot_names.index(name) for name in sensor_names])
        self.indices = torch.tensor(indices, device=device, dtype=torch.long)

    def apply(self, forces):
        if forces.ndim != 3 or forces.shape[1:] != (self.sensor_count, 3):
            raise ValueError('Contact force shape disagrees with sensor body names')
        if self.full:
            return forces.index_select(1, self.indices)
        result = forces.new_zeros((len(forces), self.robot_count, 3))
        result.index_copy_(1, self.indices, forces)
        return result
