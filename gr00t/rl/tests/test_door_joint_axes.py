"""Expert kinematics must use the physical joint's authored axis."""
import numpy as np
import pytest

pytest.importorskip('pxr')
from pxr import Gf, Usd, UsdPhysics

from gr00t.rl.auto_open.geometry import _joint_axis_in_parent


@pytest.mark.parametrize('axis,expected', [
    ('X', (0., 1., 0.)), ('Y', (-1., 0., 0.)), ('Z', (0., 0., 1.)),
])
def test_authored_revolute_axis_and_joint_frame_are_both_applied(axis, expected):
    stage = Usd.Stage.CreateInMemory()
    joint = UsdPhysics.RevoluteJoint.Define(stage, '/Joint')
    joint.CreateAxisAttr(axis)
    joint.CreateLocalRot0Attr(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0., 0., 1.), 90.).GetQuat()))
    np.testing.assert_allclose(_joint_axis_in_parent(joint.GetPrim()), expected, atol=1.e-6)
