"""Virtual strikes use the same enabled collision sections as the live gap."""
import math

import numpy as np
import pytest
import torch
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from gr00t.rl.scene.latch_clearance import mechanism_gap_section


def scene(axis_sign, yaw):
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, '/Door')
    root.AddTranslateOp().Set(Gf.Vec3d(3., 4., 0.))
    root.AddRotateZOp().Set(yaw)
    root.GetPrim().SetCustomDataByKey('native_cad_mode', 'complete_source_cad_v1')
    frame = UsdGeom.Xform.Define(stage, '/Door/source_frame')
    frame.GetPrim().SetCustomDataByKey('native_cad_role', 'frame')
    panel = UsdGeom.Xform.Define(stage, '/Door/door_panel')
    panel.AddTranslateOp().Set(Gf.Vec3d(0.,0.,1.))
    panel.GetPrim().SetCustomDataByKey('native_cad_role', 'panel_body')
    UsdGeom.Xform.Define(stage, '/Door/door_handle')
    joint = UsdPhysics.RevoluteJoint.Define(stage, '/Door/source_frame/hinge_joint')
    joint.CreateAxisAttr('Z')
    joint.CreateBody0Rel().SetTargets([frame.GetPath()])
    joint.CreateBody1Rel().SetTargets([panel.GetPath()])
    joint.CreateLocalPos0Attr(Gf.Vec3f(0.,0.,1.))
    joint.CreateLocalRot0Attr(Gf.Quatf(1.) if axis_sign>0 else Gf.Quatf(0.,1.,0.,0.))
    UsdPhysics.RevoluteJoint.Define(stage, '/Door/door_panel/handle_joint')
    for path, center, half in [('/Door/door_panel/panel',(0.,.45,0.),(.02,.45,1.)),
                               ('/Door/source_frame/jamb',(0.,1.9,1.),(.05,1.,1.))]:
        shape = UsdGeom.Cube.Define(stage, path)
        shape.AddTranslateOp().Set(Gf.Vec3d(*center))
        shape.AddScaleOp().Set(Gf.Vec3f(*half))
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    return stage


@pytest.mark.parametrize('axis_sign', [-1, 1])
@pytest.mark.parametrize('yaw', [0., 37., -90.])
def test_closed_geometry_reader_preserves_axis_and_panel_dimensions(axis_sign,yaw):
    section, sign = mechanism_gap_section(scene(axis_sign,yaw), '/Door/source_frame')
    assert sign == axis_sign
    np.testing.assert_allclose(section.hinge_xy, [3.,4.], atol=1e-6)
    assert section.width_m == pytest.approx(.9, abs=1e-6)
    assert section.thickness_m == pytest.approx(.04, abs=1e-6)
    assert section.panel and section.frame


@pytest.mark.parametrize('opening_sign', [-1, 1])
def test_zero_gap_boundary_is_not_angle_zero_and_uses_actual_backend(opening_sign):
    if not torch.cuda.is_available():
        pytest.skip('Existing gap backend requires CUDA')
    from gr00t.rl.auto_open.gap_clearance_gpu import GapClearanceGPU
    section, sign = mechanism_gap_section(scene(1,37.), '/Door/source_frame')
    backend = GapClearanceGPU([section])
    rows = torch.zeros(1, device=backend.device, dtype=torch.long)
    boundary = backend.closing_stop_angles(rows, torch.full((1,), opening_sign, device=backend.device))
    assert 0 < boundary.item() < math.radians(15.)
    assert backend.measure(opening_sign*(boundary-1.e-5), rows).item() == 0.
    assert backend.measure(opening_sign*(boundary+1.e-5), rows).item() > 0.
