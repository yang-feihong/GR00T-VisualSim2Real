"""Physics-copy probes must not be confused by a coplanar global floor."""
import numpy as np
import pytest

pytest.importorskip('pxr')
from pxr import Usd, UsdGeom, UsdPhysics

from gr00t.rl.scripts.validate_compiled_scene_environment import wall_query_probes


def test_wall_landmark_is_vertical_and_uses_only_enabled_collision(tmp_path):
    path = tmp_path / 'room.usda'
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/Root').GetPrim())
    for name, points in [('floor', [(0, 0, 0), (1, 0, 0), (0, 1, 0)]),
                         ('wall/disabled', [(5, 0, 0), (5, 1, 0), (5, 0, 1)]),
                         ('wall/enabled', [(2, 0, 0), (2, 1, 0), (2, 0, 1)])]:
        mesh = UsdGeom.Mesh.Define(stage, '/Root/' + name)
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr('disabled' not in name)
    stage.GetRootLayer().Save()
    probes = wall_query_probes(path)
    assert len(probes) == 1
    center, normal = probes[0]
    np.testing.assert_allclose(center, [2., 1/3, 1/3])
    np.testing.assert_allclose(normal, [1., 0., 0.])
