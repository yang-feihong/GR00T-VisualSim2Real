import pytest
import torch

from gr00t.rl.robot_control.contact_order import RobotContactOrder


def test_native_depth_first_sensor_order_maps_to_articulation_breadth_first():
    robot = ['base', 'FL_hip', 'FR_hip', 'FL_foot', 'FR_foot', 'link06', 'gripperMover']
    sensor = ['base', 'FL_hip', 'FL_foot', 'FR_hip', 'FR_foot', 'gripperMover', 'link06']
    raw = torch.zeros(2, len(sensor), 3)
    for name, z in [('FL_foot', 100.), ('FR_foot', 200.), ('link06', 7.), ('gripperMover', 11.)]:
        raw[:, sensor.index(name), 2] = z
    ordered = RobotContactOrder(robot, sensor, 'cpu').apply(raw)
    assert ordered[:, [robot.index('FL_foot'), robot.index('FR_foot')], 2].tolist() == [[100., 200.]] * 2
    assert ordered[:, [robot.index('link06'), robot.index('gripperMover')], 2].tolist() == [[7., 11.]] * 2
    assert ordered[:, [0, 1, 2]].count_nonzero() == 0
    assert raw[:, sensor.index('FL_foot'), 2].tolist() == [100., 100.]


def test_foot_only_sensor_keeps_other_body_forces_zero():
    order = RobotContactOrder(['base', 'left', 'right', 'jaw'], ['/Robot/right', '/Robot/left'], 'cpu')
    actual = order.apply(torch.tensor([[[1., 2., 3.], [4., 5., 6.]]]))
    assert actual.tolist() == [[[0., 0., 0.], [4., 5., 6.], [1., 2., 3.], [0., 0., 0.]]]


def test_initialization_uses_the_force_arrays_explicit_order_not_raw_sensor_order():
    from gr00t.rl.robot_control.initialization_safety import robot_contact_clear
    robot = ['base', 'FL_hip', 'FR_hip', 'FL_foot', 'FR_foot']
    sensor = ['base', 'FL_hip', 'FL_foot', 'FR_hip', 'FR_foot']
    raw = torch.zeros(1, 5, 3)
    raw[:, [2, 4], 2] = 200.
    ordered = RobotContactOrder(robot, sensor, 'cpu').apply(raw)
    state = {'contact_forces_w': ordered, 'contact_body_names': robot}
    assert robot_contact_clear(state, sensor).item()
    ordered[:, 1, 2] = 200.
    assert not robot_contact_clear(state, sensor).item()


@pytest.mark.parametrize('names', [['unknown'], ['base', 'base'], []])
def test_ambiguous_or_unidentified_sensor_order_is_rejected(names):
    with pytest.raises(ValueError):
        RobotContactOrder(['base', 'foot'], names, 'cpu')
