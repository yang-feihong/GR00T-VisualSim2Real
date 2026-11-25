import numpy as np
from gr00t.rl.auto_open.gripper_channel_envelope import (
    cavity_envelope_planes, points_in_cavity)


def surface():
    # Floor and connected rear wall, with real width and a sloped lateral edge.
    p = np.array([[0., -.02, 0.], [.1, -.03, 0.], [.1, .03, 0.],
                  [0., .02, 0.], [0., -.02, .03], [0., .02, .03]])
    return p[np.array([[0, 1, 2], [0, 2, 3], [0, 3, 5], [0, 5, 4]])]


def test_whole_cavity_including_rear_is_protected():
    planes = cavity_envelope_planes(surface(), moving=False)
    assert points_in_cavity(np.array([[.001, 0., .015], [.05, 0., .02],
                                     [.12, 0., .001]]), planes).all()


def test_exterior_and_back_are_not_exempted():
    planes = cavity_envelope_planes(surface(), moving=False)
    assert not points_in_cavity(np.array([[.05, 0., -.005], [-.005, 0., .015],
                                         [.05, .05, .015]]), planes).any()


def test_full_width_is_used_instead_of_central_extrusion():
    planes = cavity_envelope_planes(surface(), moving=False)
    assert points_in_cavity(np.array([[.1, .029, .01]]), planes)[0]
    assert not points_in_cavity(np.array([[.001, .029, .01]]), planes)[0]


def test_moving_cavity_faces_opposite_direction():
    tri=surface().copy(); tri[..., 2] *= -1
    planes = cavity_envelope_planes(tri, moving=True)
    assert points_in_cavity(np.array([[.05, 0., -.02]]), planes)[0]
    assert not points_in_cavity(np.array([[.05, 0., .005]]), planes)[0]
