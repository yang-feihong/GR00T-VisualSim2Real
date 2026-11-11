"""Physical fixture fidelity: retain source proxies, materials and coordinates."""
from pathlib import Path
import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade
from gr00t.rl.vlnverse_doors.probe_scene import install_source_scene


def fixture_scene(tmp_path):
    path = tmp_path/'scene.usda'
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/Root').GetPrim())
    UsdGeom.Xform.Define(stage, '/Root/own_door')
    mesh = UsdGeom.Mesh.Define(stage, '/Root/object')
    mesh.CreatePointsAttr([(0,0,0),(1,0,0),(0,1,0),(0,0,1)])
    mesh.CreateFaceVertexCountsAttr([3,3,3,3])
    mesh.CreateFaceVertexIndicesAttr([0,2,1,0,1,3,0,3,2,1,2,3])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
    UsdPhysics.RigidBodyAPI.Apply(mesh.GetPrim()).CreateRigidBodyEnabledAttr(True)
    material = UsdShade.Material.Define(stage, '/Root/material')
    UsdPhysics.MaterialAPI.Apply(material.GetPrim()).CreateStaticFrictionAttr(.73)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material, materialPurpose='physics')
    UsdPhysics.Scene.Define(stage, '/Root/physics')
    stage.GetRootLayer().Save()
    return path, dict(source_prim='/Root/own_door', source_structure=dict(source_usd=str(path)))


def install(stage, record):
    hinge = [2.,-3.,.278]
    environment = [-1160.,-240.,0.]
    root = UsdGeom.Xform.Define(stage, '/Probe')
    root.AddTranslateOp().Set(Gf.Vec3d(*(np.asarray(hinge)+environment)))
    result = install_source_scene(stage, '/Probe', record, hinge, environment)
    return result


def test_source_proxy_and_physics_material_preserved(tmp_path):
    path, record = fixture_scene(tmp_path)
    before = path.read_bytes()
    stage = Usd.Stage.CreateInMemory()
    meta = install(stage, record)
    prim = stage.GetPrimAtPath('/Probe/scene_context/source/object')
    assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == 'convexHull'
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(materialPurpose='physics')
    assert UsdPhysics.MaterialAPI(material).GetStaticFrictionAttr().Get() == pytest.approx(.73)
    assert meta['collision_approximations'] == {'convexHull': 1}
    assert path.read_bytes() == before


def test_scene_placement_and_source_geometry_preserved(tmp_path):
    _, record = fixture_scene(tmp_path)
    stage = Usd.Stage.CreateInMemory()
    meta = install(stage, record)
    prim = stage.GetPrimAtPath('/Probe/scene_context/source/object')
    assert np.array_equal(np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get()),
                          [[0,0,0],[1,0,0],[0,1,0],[0,0,1]])
    world = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    assert np.allclose(world.Transform(Gf.Vec3d(1,0,0)), [-1159.,-240.,0.], atol=1e-10)
    assert meta['door_world_origin_m'] == [-1158.,-243.,.278]


def test_only_own_door_and_source_dynamics_disabled(tmp_path):
    _, record = fixture_scene(tmp_path)
    stage = Usd.Stage.CreateInMemory()
    install(stage, record)
    prefix = '/Probe/scene_context/source'
    assert not stage.GetPrimAtPath(prefix+'/own_door').IsActive()
    assert not stage.GetPrimAtPath(prefix+'/physics').IsActive()
    prim = stage.GetPrimAtPath(prefix+'/object')
    assert not UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get()
    assert UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()


def test_missing_door_is_an_error(tmp_path):
    _, record = fixture_scene(tmp_path)
    record['source_prim'] = '/Root/missing'
    with pytest.raises(ValueError, match='original_door_missing'):
        install(Usd.Stage.CreateInMemory(), record)
