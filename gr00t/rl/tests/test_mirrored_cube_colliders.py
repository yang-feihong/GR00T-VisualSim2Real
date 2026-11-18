"""Mirrored Cube repair must preserve exact geometry and be idempotent."""
from itertools import product

import numpy as np
import pytest

pytest.importorskip("pxr")
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from gr00t.rl.simulator.isaacsim.scene_physics import normalize_mirrored_cube_colliders


@pytest.mark.parametrize("mirrored_parent", [False, True])
@pytest.mark.parametrize("op_stack", [False, True])
def test_cube_normalization_preserves_world_corners(mirrored_parent, op_stack):
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/Room")
    root.AddScaleOp().Set((-1., 1., 1.) if mirrored_parent else (1., 1., 1.))
    cube = UsdGeom.Cube.Define(stage, "/Room/cube")
    cube.GetSizeAttr().Set(2.)
    matrix = Gf.Matrix4d(1.)
    matrix.SetScale((.2 if mirrored_parent else -.2, .3, .4))
    matrix.SetTranslateOnly((1., 2., 3.))
    xform = UsdGeom.Xformable(cube)
    if op_stack:
        xform.AddTranslateOp().Set((1., 2., 3.))
        xform.AddScaleOp().Set((.2 if mirrored_parent else -.2, .3, .4))
    else:
        xform.AddTransformOp().Set(matrix)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

    def corners():
        world = UsdGeom.XformCache().GetLocalToWorldTransform(cube.GetPrim())
        points = [tuple(world.Transform(Gf.Vec3d(*p))) for p in product((-1., 1.), repeat=3)]
        return np.array(sorted(points)), world.GetDeterminant()

    before, determinant = corners()
    assert determinant < 0.
    assert normalize_mirrored_cube_colliders(stage, [("/Room", "source")]) == ["/Room/cube"]
    after, determinant = corners()
    np.testing.assert_allclose(after, before, atol=1e-12, rtol=0.)
    assert determinant > 0.
    assert normalize_mirrored_cube_colliders(stage, [("/Room", "source")]) == []
