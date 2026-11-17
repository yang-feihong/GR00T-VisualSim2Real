"""Dynamic scene entities must not disable reuse of independent room geometry."""
import pytest

pytest.importorskip('pxr')
from pxr import Usd, UsdGeom, UsdPhysics, Vt

from gr00t.rl.simulator.isaacsim.scene_replication import partition_around_dynamic_owners


def room(stage, path, *, dynamic=True):
    UsdGeom.Xform.Define(stage, path)
    floor = UsdGeom.Cube.Define(stage, path + '/Meshes/floor').GetPrim()
    UsdPhysics.CollisionAPI.Apply(floor).CreateCollisionEnabledAttr(True)
    frozen = UsdGeom.Cube.Define(stage, path + '/Doors/Static/panel').GetPrim()
    UsdPhysics.CollisionAPI.Apply(frozen).CreateCollisionEnabledAttr(True)
    if dynamic:
        root = UsdGeom.Xform.Define(stage, path + '/Doors/Moving').GetPrim()
        UsdPhysics.ArticulationRootAPI.Apply(root)
        body = UsdGeom.Cube.Define(stage, path + '/Doors/Moving/body').GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
        UsdPhysics.CollisionAPI.Apply(body).CreateCollisionEnabledAttr(True)
        UsdPhysics.RevoluteJoint.Define(stage, path + '/Doors/Moving/joint')


def test_dynamic_owners_stay_whole_and_static_room_siblings_can_share():
    stage = Usd.Stage.CreateInMemory()
    room(stage, '/Room0')
    room(stage, '/Room1')
    units = partition_around_dynamic_owners(stage, [('/Room0', 'same-asset'), ('/Room1', 'same-asset')])
    by_path = dict(units)
    for name in ('Meshes', 'Doors/Static', 'Doors/Moving'):
        assert by_path['/Room0/' + name] == by_path['/Room1/' + name]
    assert by_path['/Room0/Meshes'][0] == 'static-sibling'
    assert by_path['/Room0/Doors/Moving'][0] == 'dynamic-owner'
    assert len(units) == 6
    paths = [path for path, _ in units]
    assert not any(a != b and b.startswith(a + '/') for a in paths for b in paths)


def test_static_room_retains_existing_whole_room_replication():
    stage = Usd.Stage.CreateInMemory()
    room(stage, '/Room', dynamic=False)
    identity = ('asset', ('removed',))
    assert partition_around_dynamic_owners(stage, [('/Room', identity)]) == [('/Room', identity)]


@pytest.mark.parametrize('owner', ['rigid', 'collider', 'merge'])
def test_compound_or_dynamic_parent_cannot_be_split(owner):
    stage = Usd.Stage.CreateInMemory()
    room(stage, '/Room')
    root = stage.GetPrimAtPath('/Room')
    if owner == 'rigid':
        UsdPhysics.RigidBodyAPI.Apply(root)
    elif owner == 'collider':
        UsdPhysics.CollisionAPI.Apply(root)
    else:
        root.AddAppliedSchema('PhysxMeshMergeCollisionAPI')
    units = partition_around_dynamic_owners(stage, [('/Room', 'asset')])
    assert len(units) == 1
    assert units[0][0] == '/Room'
    assert units[0][1][0] == 'dynamic-owner'


def test_repeated_rooms_scan_one_prototype_not_each_environment(monkeypatch):
    stage = Usd.Stage.CreateInMemory()
    units = []
    for index in range(100):
        path = '/Room%d' % index
        room(stage, path)
        stage.GetPrimAtPath(path).SetCustomDataByKey('scene_mechanism_paths', Vt.StringArray(['/Doors/Moving']))
        variants = stage.GetPrimAtPath(path + '/Doors/Moving').GetVariantSets().AddVariantSet('mechanismPhysics')
        variants.AddVariant('dynamic')
        variants.SetVariantSelection('dynamic')
        units.append((path, 'same-asset'))
    original = Usd.PrimRange
    calls = []
    def counted(*args, **kwargs):
        calls.append(args[0].GetPath())
        return original(*args, **kwargs)
    monkeypatch.setattr(Usd, 'PrimRange', counted)
    result = partition_around_dynamic_owners(stage, units)
    assert len(result) == 300
    assert len(calls) == 1


def test_cache_distinguishes_compiled_physics_selections():
    from gr00t.rl.scene.mechanism_assets import freeze_physics_subtree
    stage = Usd.Stage.CreateInMemory()
    for index, mode in enumerate(('dynamic', 'static')):
        path = '/Room%d' % index
        room(stage, path)
        stage.GetPrimAtPath(path).SetCustomDataByKey('scene_mechanism_paths', Vt.StringArray(['/Doors/Moving']))
        variants = stage.GetPrimAtPath(path + '/Doors/Moving').GetVariantSets().AddVariantSet('mechanismPhysics')
        variants.AddVariant(mode)
        variants.SetVariantSelection(mode)
        if mode == 'static':
            freeze_physics_subtree(stage, path + '/Doors/Moving')
    result = partition_around_dynamic_owners(stage, [('/Room0', 'asset'), ('/Room1', 'asset')])
    assert len(result) == 4
    assert ('/Room1', 'asset') in result


def test_different_selections_reuse_only_unchanged_static_siblings():
    stage = Usd.Stage.CreateInMemory()
    for index in range(2):
        room(stage, '/Room%d' % index)
    identities = [('same.usda', (('dynamic_mechanisms', ('/Doors/A',)),)),
                  ('same.usda', (('dynamic_mechanisms', ('/Doors/B',)),))]
    result = dict(partition_around_dynamic_owners(stage, [('/Room0', identities[0]), ('/Room1', identities[1])]))
    assert result['/Room0/Meshes'] == result['/Room1/Meshes']
    assert result['/Room0/Doors/Static'] == result['/Room1/Doors/Static']
    assert result['/Room0/Doors/Moving'] != result['/Room1/Doors/Moving']


def test_static_key_keeps_overlapping_replacement_opinions():
    from gr00t.rl.simulator.isaacsim.scene_replication import _static_sibling_identity
    base = ('same.usda', ('/Meshes/A', ('dynamic_mechanisms', ('/Doors/B',))))
    assert _static_sibling_identity(base, '/Meshes') == ('same.usda', ('/Meshes/A',))
    assert _static_sibling_identity(base, '/Meshes/A/part') == ('same.usda', ('/Meshes/A',))
    assert _static_sibling_identity(base, '/Other') == ('same.usda', ())
    unknown = ('same.usda', (('unknown_edits', ('/Meshes',)),))
    assert _static_sibling_identity(unknown, '/Meshes') == unknown
