"""Native-floor evidence follows the original door elevation, not world zero."""
from pxr import Usd,UsdPhysics
from gr00t.rl.tests.test_vlnverse_dimensions import box
from gr00t.rl.vlnverse_doors.ground_support import native_ground_surfaces,inspect_floor_patch
import numpy as np


def test_upper_level_native_floor_is_detected_without_runtime_fallback():
    stage=Usd.Stage.CreateInMemory()
    prim=box(stage,'/Floor',[0,0,2.4],[1,1,.01])
    if prim is None:prim=stage.GetPrimAtPath('/Floor')
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    assert native_ground_surfaces(stage)==[]
    surfaces=native_ground_surfaces(stage,levels_m=[2.4])
    patch=inspect_floor_patch(surfaces,[0,0])
    assert patch['all_samples_have_native_physics']
    assert patch['all_samples_have_native_render_geometry']


def test_fast_support_preserves_separate_visible_and_physical_requirements():
    from gr00t.rl.vlnverse_doors.ground_support import all_points_have_native_support
    triangle=np.array([[[0,0,0],[1,0,0],[0,1,0]]],dtype=float)
    physical=dict(triangles=triangle,physical=True,visible=False)
    visual=dict(triangles=triangle,physical=False,visible=True)
    assert all_points_have_native_support([physical,visual],[[.2,.2],[.1,.8]])
    assert not all_points_have_native_support([physical],[[.2,.2]])
    assert not all_points_have_native_support([physical,visual],[[.8,.8]])
