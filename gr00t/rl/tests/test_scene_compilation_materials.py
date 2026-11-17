"""Offline compiled CAD retains inactive-source materials and face partitions."""
import hashlib
import json

import pytest

pytest.importorskip('pxr')
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from gr00t.rl.vlnverse_doors.scene_compilation import preserve_source_materials, reference_measured_geometry
from gr00t.rl.vlnverse_doors.source_geometry import copy_mesh_geometry, mesh_digest


def test_material_shader_assets_and_subset_indices_survive_compilation(tmp_path):
    room_path = tmp_path / 'room.usda'
    (tmp_path / 'texture.png').write_bytes(b'test-texture-path-only')
    room = Usd.Stage.CreateNew(str(room_path))
    UsdGeom.Xform.Define(room, '/Root/Door')
    mesh = UsdGeom.Mesh.Define(room, '/Root/Door/Shape')
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
    for index in range(2):
        material = UsdShade.Material.Define(room, '/Root/Looks/Material%d' % index)
        shader = UsdShade.Shader.Define(room, str(material.GetPath()) + '/Shader')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.2, .3, .4))
        shader.CreateInput('textureFile', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('./texture.png'))
        shader.CreateOutput('surface', Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        if not index:
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        else:
            subset = UsdGeom.Subset.Define(room, '/Root/Door/Shape/Part')
            subset.CreateIndicesAttr([1])
            subset.CreateElementTypeAttr('face')
            subset.CreateFamilyNameAttr('materialBind')
            UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material)
    room.GetPrimAtPath('/Root/Door').SetActive(False)
    room.GetRootLayer().Save()
    before = hashlib.sha256(room_path.read_bytes()).hexdigest()

    geometry_path = tmp_path / 'geometry.usda'
    geometry = Usd.Stage.CreateNew(str(geometry_path))
    part = UsdGeom.Mesh.Define(geometry, '/CAD/Part')
    part.CreatePointsAttr([(0, 0, 0), (1, 1, 0), (0, 1, 0)])
    part.CreateFaceVertexCountsAttr([3])
    part.CreateFaceVertexIndicesAttr([0, 1, 2])
    UsdPhysics.CollisionAPI.Apply(part.GetPrim()).CreateCollisionEnabledAttr(True)
    geometry.GetRootLayer().Save()
    candidate = tmp_path / 'candidate.json'
    candidate.write_text(json.dumps(dict(generated_usd=str(geometry_path),
        assembly=dict(copied_geometry=[dict(destination_prim='/CAD/Part', source_face_indices=[1])]))))
    stage = Usd.Stage.CreateInMemory()
    path = '/World/CompileDoor'
    root = UsdGeom.Xform.Define(stage, path).GetPrim()
    target = stage.DefinePrim(path + '/panel/shape', 'Mesh')
    copy_mesh_geometry(part.GetPrim(), target)
    UsdPhysics.CollisionAPI.Apply(target).CreateCollisionEnabledAttr(True)
    root.SetCustomDataByKey('native_cad_geometry_mapping', json.dumps([
        dict(source_prim='/Root/Door/Shape', destination_prim=str(target.GetPath()))]))
    record = dict(source_usd=str(room_path), source_prim='/Root/Door', native_candidate_result=str(candidate))
    stats = preserve_source_materials(stage, path, record)
    assert stats == dict(materials=2, bound_meshes=1, bound_subsets=1)
    material, _ = UsdShade.MaterialBindingAPI(target).ComputeBoundMaterial()
    output = material.GetSurfaceOutput().GetAttr().GetConnections()
    assert output
    shader = UsdShade.Shader(stage.GetPrimAtPath(output[0].GetPrimPath()))
    assert shader.GetInput('textureFile').Get().path == str(tmp_path / 'texture.png')
    subset = UsdGeom.Subset(stage.GetPrimAtPath(str(target.GetPath()) + '/Part'))
    assert list(subset.GetIndicesAttr().Get()) == [0]
    assert hashlib.sha256(room_path.read_bytes()).hexdigest() == before
    reopened = Usd.Stage.Open(str(room_path))
    assert not reopened.GetPrimAtPath('/Root/Door').IsActive()

    digest = mesh_digest(target)
    reference_measured_geometry(stage, path, record)
    assert mesh_digest(target) == digest
    assert UsdShade.MaterialBindingAPI(target).ComputeBoundMaterial()[0].GetPath() == material.GetPath()
    assert list(subset.GetIndicesAttr().Get()) == [0]
    assert not stage.GetRootLayer().GetAttributeAtPath(str(target.GetPath()) + '.points')
