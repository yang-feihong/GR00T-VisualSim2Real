"""Compiled state choices preserve CAD and correctly relocate joint targets."""
import pytest

pytest.importorskip('pxr')
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from gr00t.rl.scene.mechanism_assets import (
    PHYSICS_VARIANT, author_mechanism_reference,
    export_mechanism_definition, set_mechanism_physics,
)


def definition(tmp_path):
    stage = Usd.Stage.CreateInMemory()
    root = '/World/Construction/Door'
    UsdGeom.Xform.Define(stage, root).AddTranslateOp().Set((3., 4., .1))
    for name in ('base', 'panel'):
        body = UsdGeom.Xform.Define(stage, root + '/' + name).GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
        UsdPhysics.MassAPI.Apply(body).CreateMassAttr(15.)
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath(root + '/base'))
    mesh = UsdGeom.Cube.Define(stage, root + '/panel/shape')
    mesh.CreateSizeAttr(.25)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
    hinge = UsdPhysics.RevoluteJoint.Define(stage, root + '/base/hinge_joint')
    hinge.CreateBody0Rel().SetTargets([root + '/base'])
    hinge.CreateBody1Rel().SetTargets([root + '/panel'])
    hinge.CreateAxisAttr('Z')
    hinge.CreateLowerLimitAttr(0.)
    hinge.CreateUpperLimitAttr(90.)
    UsdPhysics.DriveAPI.Apply(hinge.GetPrim(), 'angular').CreateDampingAttr(.3)
    output = tmp_path / 'definition.usdc'
    export_mechanism_definition(stage, root, output)
    return output


def test_compiled_definition_retargets_internal_joint_relationships(tmp_path):
    output = definition(tmp_path)
    stage = Usd.Stage.Open(str(output))
    assert stage.GetDefaultPrim().GetPath() == '/Mechanism'
    hinge = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath('/Mechanism/base/hinge_joint'))
    assert hinge.GetBody0Rel().GetTargets() == ['/Mechanism/base']
    assert hinge.GetBody1Rel().GetTargets() == ['/Mechanism/panel']
    assert hinge.GetUpperLimitAttr().Get() == 90.
    assert UsdPhysics.DriveAPI(hinge.GetPrim(), 'angular').GetDampingAttr().Get() == pytest.approx(.3)


def test_static_dynamic_variant_geometry_and_instancing_are_identical(tmp_path):
    source = definition(tmp_path)
    scene_path = tmp_path / 'room.usda'
    scene = Usd.Stage.CreateNew(str(scene_path))
    scene.SetDefaultPrim(UsdGeom.Xform.Define(scene, '/Root').GetPrim())
    root = author_mechanism_reference(scene, '/Root/InteractiveDoors/test', source,
        asset_id='toy:test', source_prim='/Root/OldDoor')
    cube_path = str(root.GetPath()) + '/panel/shape'
    before = UsdGeom.XformCache().GetLocalToWorldTransform(scene.GetPrimAtPath(cube_path))
    assert not scene.GetPrimAtPath(str(root.GetPath()) + '/panel').HasAPI(UsdPhysics.RigidBodyAPI)
    assert not scene.GetPrimAtPath(str(root.GetPath()) + '/base/hinge_joint').IsActive()
    assert UsdPhysics.CollisionAPI(scene.GetPrimAtPath(cube_path)).GetCollisionEnabledAttr().Get()
    scene.GetRootLayer().Save()
    reopened = Usd.Stage.Open(str(scene_path))
    root = reopened.GetPrimAtPath(root.GetPath())
    for _ in range(2):
        set_mechanism_physics(root, 'dynamic')
        assert reopened.GetPrimAtPath(str(root.GetPath()) + '/panel').HasAPI(UsdPhysics.RigidBodyAPI)
        hinge = UsdPhysics.RevoluteJoint(reopened.GetPrimAtPath(str(root.GetPath()) + '/base/hinge_joint'))
        assert hinge.GetPrim().IsActive()
        assert hinge.GetBody1Rel().GetTargets() == [str(root.GetPath()) + '/panel']
        assert UsdGeom.XformCache().GetLocalToWorldTransform(reopened.GetPrimAtPath(cube_path)) == before
        set_mechanism_physics(root, 'static')
        assert not reopened.GetPrimAtPath(str(root.GetPath()) + '/panel').HasAPI(UsdPhysics.RigidBodyAPI)
        assert UsdGeom.XformCache().GetLocalToWorldTransform(reopened.GetPrimAtPath(cube_path)) == before
    copied = Usd.Stage.CreateInMemory()
    env = UsdGeom.Xform.Define(copied, '/Env').GetPrim()
    env.GetReferences().AddReference(str(scene_path), '/Root')
    UsdGeom.Xformable(env).AddTranslateOp().Set((64., 32., 0.))
    moved = copied.GetPrimAtPath('/Env/InteractiveDoors/test')
    set_mechanism_physics(moved, 'dynamic')
    hinge = UsdPhysics.RevoluteJoint(copied.GetPrimAtPath('/Env/InteractiveDoors/test/base/hinge_joint'))
    assert hinge.GetBody0Rel().GetTargets() == ['/Env/InteractiveDoors/test/base']
    point = UsdGeom.XformCache().GetLocalToWorldTransform(copied.GetPrimAtPath('/Env/InteractiveDoors/test/panel/shape')).ExtractTranslation()
    assert point == Gf.Vec3d(67., 36., .1)
    assert reopened.GetPrimAtPath('/Root/InteractiveDoors/test').GetVariantSet(PHYSICS_VARIANT).GetVariantSelection() == 'static'


def test_invalid_modes_and_accidental_overwrite_are_rejected(tmp_path):
    source = definition(tmp_path)
    stage = Usd.Stage.CreateInMemory()
    with pytest.raises(ValueError, match='Unsupported'):
        author_mechanism_reference(stage, '/Door', source, asset_id='toy', source_prim='/Old', mode='bogus')
    with pytest.raises(ValueError, match='Not a compiled'):
        set_mechanism_physics(stage.GetPseudoRoot(), 'dynamic')
    with pytest.raises(FileExistsError):
        existing = Usd.Stage.Open(str(source))
        export_mechanism_definition(existing, '/Mechanism', source)


def test_resume_requires_exact_inputs_and_reaudits_geometry(tmp_path):
    import hashlib
    import json
    from gr00t.rl.vlnverse_doors.scene_compilation import _compile_definition
    from gr00t.rl.vlnverse_doors.source_geometry import mesh_digest

    record = dict(asset_id='toy:test', source_prim='/Root/OldDoor', hinge_side='left',
        source_root_sha256='source', native_candidate_sha256='candidate',
        runtime_geometry_sha256='geometry', runtime_binding_sha256='binding')
    identity = dict(schema='compiled_native_source_materials_v1', asset_id='toy:test',
        source_sha256='source', candidate_sha256='candidate', geometry_sha256='geometry',
        binding_sha256='binding', default_physics_seed=1700)
    destination = tmp_path / 'test.usdc'
    compiled = Usd.Stage.CreateNew(str(destination))
    root = UsdGeom.Xform.Define(compiled, '/Mechanism').GetPrim()
    compiled.SetDefaultPrim(root)
    shape = UsdGeom.Cube.Define(compiled, '/Mechanism/shape')
    shape.CreateSizeAttr(.25)
    root.SetCustomDataByKey('compilation_input', identity)
    root.SetCustomDataByKey('compilation_materials', dict(materials=0, bound_meshes=0, bound_subsets=0))
    root.SetCustomDataByKey('native_cad_geometry_mapping', json.dumps([
        dict(source_prim='/Root/OldDoor/shape', destination_prim='/Mechanism/shape',
            geometry_sha256=mesh_digest(shape.GetPrim()),
            source_world_transform=[[float(i == j) for j in range(4)] for i in range(4)])]))
    compiled.GetRootLayer().Save()
    before = hashlib.sha256(destination.read_bytes()).hexdigest()
    runtime = Usd.Stage.CreateInMemory()
    result = _compile_definition(runtime, record, None, 0, tmp_path, None)
    assert result['geometry_audit']['status'] == 'passed'
    assert hashlib.sha256(destination.read_bytes()).hexdigest() == before
    with pytest.raises(ValueError, match='different inputs'):
        _compile_definition(runtime, dict(record, native_candidate_sha256='changed'), None, 0, tmp_path, None)
    shape.GetSizeAttr().Set(.5)
    compiled.GetRootLayer().Save()
    with pytest.raises(ValueError, match='native_geometry_hash_mismatch'):
        _compile_definition(runtime, record, None, 0, tmp_path, None)


def test_motion_capabilities_live_in_definition_and_inherit_to_scene(tmp_path):
    from gr00t.rl.vlnverse_doors.scene_compilation import store_motion_metadata
    source = definition(tmp_path)
    compiled = Usd.Stage.Open(str(source))
    compiled.GetDefaultPrim().SetCustomDataByKey('compilation_input', dict(asset_id='toy:test'))
    UsdPhysics.RevoluteJoint(compiled.GetPrimAtPath('/Mechanism/base/hinge_joint')).GetUpperLimitAttr().Set(110.)
    compiled.GetRootLayer().Save()
    record = dict(asset_id='toy:test', enabled_motions=['pull'], hinge_side='right',
                  door_open_io='out', opening_world_z_sign=-1, max_open_angle_deg=110.)
    result = store_motion_metadata(source, record)
    assert result['supported_motions'] == ['pull']
    before = source.read_bytes()
    assert store_motion_metadata(source, record) == result
    assert source.read_bytes() == before
    scene = Usd.Stage.CreateInMemory()
    root = author_mechanism_reference(scene, '/Door', source, asset_id='toy:test', source_prim='/Old')
    motion = root.GetCustomDataByKey('scene_mechanism_motion')
    assert list(motion['supported_motions']) == ['pull']
    assert motion['opening_world_z_sign'] == -1
    assert motion['hinge_upper_limit_deg'] == 110.
    with pytest.raises(ValueError, match='does not belong'):
        store_motion_metadata(source, dict(record, asset_id='other'))
    with pytest.raises(ValueError, match='hinge limit'):
        store_motion_metadata(source, dict(record, max_open_angle_deg=90.))


def test_minimal_scene_selection_supports_zero_one_and_multiple_existing_doors(tmp_path):
    from pxr import Vt
    from gr00t.rl.scene.mechanism_assets import activate_scene_mechanisms
    source = definition(tmp_path)
    stage = Usd.Stage.CreateInMemory()
    room = UsdGeom.Xform.Define(stage, '/Room').GetPrim()
    room.SetCustomDataByKey('compiled_scene_mechanisms', 'v1')
    room.SetCustomDataByKey('scene_mechanism_paths', Vt.StringArray(['/A', '/B']))
    for name in ('A', 'B'):
        author_mechanism_reference(stage, '/Room/' + name, source, asset_id=name, source_prim='/Old/' + name)
    entities = {str(prim.GetPath()) for prim in stage.TraverseAll()}
    for paths in (['/A', '/B'], '/B', []):
        selected = activate_scene_mechanisms(stage, '/Room', paths)
        paths = [paths] if isinstance(paths, str) else paths
        assert [str(prim.GetPath()) for prim in selected] == ['/Room' + path for path in paths]
        for name in ('A', 'B'):
            assert stage.GetPrimAtPath('/Room/' + name + '/panel').HasAPI(UsdPhysics.RigidBodyAPI) == ('/' + name in paths)
        assert {str(prim.GetPath()) for prim in stage.TraverseAll()} == entities
    for bad in (['/Missing'], ['/A', '/A']):
        with pytest.raises(ValueError, match='unique mechanisms'):
            activate_scene_mechanisms(stage, '/Room', bad)
    assert not stage.GetPrimAtPath('/Room/A/panel').HasAPI(UsdPhysics.RigidBodyAPI)
