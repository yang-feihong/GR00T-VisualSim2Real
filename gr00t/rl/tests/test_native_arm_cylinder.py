"""Native USD cylinders must retain flat caps and their authored axis/transform."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from pxr import Usd, UsdGeom, UsdPhysics, Gf
from gr00t.rl.auto_open.native_arm_wall import NativeArmWall, read_arm_shapes


@pytest.mark.parametrize('axis', ['X', 'Y', 'Z'])
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_native_cylinder_flat_caps_and_radial_clearance(tmp_path, axis, device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    path = tmp_path / 'cylinder.usda'
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.Xform.Define(stage, '/link00')
    shape = UsdGeom.Cylinder.Define(stage, '/link00/collision')
    shape.CreateAxisAttr(axis)
    shape.CreateRadiusAttr(.1)
    shape.CreateHeightAttr(.4)
    rotation = Gf.Rotation(Gf.Vec3d(1, 2, 3), 37)
    matrix = Gf.Matrix4d(1)
    matrix.SetRotate(rotation)
    matrix.SetTranslateOnly(Gf.Vec3d(.3, -.2, .1))
    shape.AddTransformOp().Set(matrix)
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    stage.GetRootLayer().Save()
    checker = NativeArmWall(path, device)
    assert len(checker.paths) == 1
    radial = next(i for i in range(3) if i != 'XYZ'.index(axis))
    offsets = np.zeros((6, 3))
    offsets[:2, 'XYZ'.index(axis)] = [.23, .205]
    offsets[2:4, radial] = [.13, .105]
    other_radial = next(i for i in range(3) if i not in (radial, 'XYZ'.index(axis)))
    offsets[4:, radial] = [.09, .06]
    offsets[4:, other_radial] = [.09, .06]
    count = len(offsets)
    centers = np.array([matrix.Transform(Gf.Vec3d(*p)) for p in offsets])
    def tensor(x): return torch.tensor(np.asarray(x), device=device, dtype=torch.float64)
    axes = tensor(np.asarray(matrix)[:3, :3].T)
    scene = SimpleNamespace(
        body=tensor([[[0, 0, 0, 1, 0, 0, 0]]] * count), mesh_groups=[],
        moving_with_panel=torch.zeros(count, 1, dtype=torch.bool, device=device),
        box_groups=[(0, tensor(centers[:, None]), axes.expand(count, 1, 3, 3),
                     tensor(np.full((count, 1, 3), .005)))])
    poses = [(tensor(np.zeros((count, 3))), tensor(np.tile(np.eye(3), (count, 1, 1))))]
    gap = checker.clearance(poses, scene, torch.arange(count, device=device), margin=.01)
    assert (gap >= .01).tolist() == [True, False, True, False, True, False]


def test_unsupported_enabled_geometry_is_not_silently_dropped(tmp_path):
    path = tmp_path / 'cone.usda'
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.Xform.Define(stage, '/link00')
    shape = UsdGeom.Cone.Define(stage, '/link00/collision')
    # Visual-only geometry is ignored, but enabled collision geometry must be handled.
    stage.GetRootLayer().Save()
    with pytest.raises(RuntimeError, match='No authored arm collision shapes'):
        read_arm_shapes(str(path))
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    stage.GetRootLayer().Save()
    with pytest.raises(RuntimeError, match='Unsupported enabled arm collider.*Cone'):
        read_arm_shapes(str(path))
