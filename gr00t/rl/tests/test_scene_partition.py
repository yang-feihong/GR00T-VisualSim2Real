"""Only unchanged authored subtrees may share physics across room variants."""
from pxr import Usd, UsdGeom, UsdPhysics
from gr00t.rl.simulator.isaacsim.scene_partition import partition_static_scene_roots


def _cube(stage,path,size=1.):
    cube=UsdGeom.Cube.Define(stage,path);cube.CreateSizeAttr(size)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)


def _rooms(tmp_path):
    source=tmp_path/'start_result_navigation.usd';scene=Usd.Stage.CreateNew(str(source))
    root=UsdGeom.Xform.Define(scene,'/Root');scene.SetDefaultPrim(root.GetPrim())
    for name in ('stable','changed','D1','D2'):_cube(scene,'/Root/Meshes/'+name)
    scene.GetRootLayer().Save()
    overlay=tmp_path/'variant.usda';variant=Usd.Stage.CreateNew(str(overlay))
    variant.GetRootLayer().subLayerPaths=[str(source)]
    variant.GetRootLayer().defaultPrim='Root'
    UsdGeom.Cube(variant.GetPrimAtPath('/Root/Meshes/changed')).CreateSizeAttr(2.)
    _cube(variant,'/Root/Meshes/added')
    variant.GetRootLayer().Save()
    stage=Usd.Stage.CreateInMemory();roots=[]
    for index in range(4):
        path=f'/Room{index}';asset=source if index%2==0 else overlay
        prim=UsdGeom.Xform.Define(stage,path).GetPrim();prim.GetReferences().AddReference(str(asset))
        omitted='/Meshes/D1' if index%2==0 else '/Meshes/D2'
        stage.GetPrimAtPath(path+omitted).SetActive(False)
        roots.append((path,(str(asset),(omitted,))))
    return stage,roots


def test_partition_shares_stable_geometry_keeps_changes_and_new_colliders(tmp_path):
    stage,roots=_rooms(tmp_path);units=partition_static_scene_roots(stage,roots)
    stable=[(path,key) for path,key in units if path.endswith('/stable')]
    assert len(stable)==4 and len({key for _,key in stable})==1
    changed=[(path,key) for path,key in units if path.endswith('/changed')]
    assert len(changed)==4 and len({key for _,key in changed})==2
    assert {path for path,_ in units if path.endswith('/added')}=={'/Room1/Meshes/added','/Room3/Meshes/added'}
    assert {path for path,_ in units if path.endswith('/D1')}=={'/Room1/Meshes/D1','/Room3/Meshes/D1'}
    assert {path for path,_ in units if path.endswith('/D2')}=={'/Room0/Meshes/D2','/Room2/Meshes/D2'}
    paths=[path for path,_ in units]
    assert not any(a!=b and a.startswith(b+'/') for a in paths for b in paths)
    for index in range(4):
        root=f'/Room{index}'
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
            if prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                assert sum(str(prim.GetPath())==p or str(prim.GetPath()).startswith(p+'/') for p in paths)==1


def test_compound_collider_changes_do_not_split_inherited_physics(tmp_path):
    stage,roots=_rooms(tmp_path)
    for root,_ in roots:UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(root+'/Meshes'))
    units=partition_static_scene_roots(stage,roots)
    assert all(path.endswith('/Meshes') for path,_ in units)
    assert len(units)==4 and len({key for _,key in units})==2


def test_single_variant_keeps_whole_room_strategy(tmp_path):
    stage,roots=_rooms(tmp_path)
    rows=[roots[0],roots[2]]
    assert partition_static_scene_roots(stage,rows)==rows


def test_nonlocal_physics_material_edits_keep_whole_variant(tmp_path):
    stage,roots=_rooms(tmp_path)
    layer_path=roots[1][1][0]
    variant=Usd.Stage.Open(layer_path)
    material=variant.DefinePrim('/Root/Looks/physical','Material')
    UsdPhysics.MaterialAPI.Apply(material).CreateDynamicFrictionAttr(.8)
    variant.GetRootLayer().Save()
    units=partition_static_scene_roots(stage,roots)
    assert [path for path,_ in units]==[path for path,_ in roots]
    assert len({key for _,key in units})==2
