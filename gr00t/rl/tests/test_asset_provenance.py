"""Typed asset cloning and JSON export preserve per-episode authored geometry."""
import hashlib
import json

import numpy as np
import pytest
pytest.importorskip('pxr')
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

from gr00t.rl.simulator.isaacsim.asset_provenance import asset_stage_snapshot, usd_json_value
from gr00t.rl.simulator.isaacsim.scene_physics import clone_preserving_asset_specs


def legacy_value(value):
    if value is None or isinstance(value,(bool,int,float,str)): return value
    if isinstance(value,dict): return {str(k):legacy_value(v) for k,v in value.items()}
    if hasattr(value,'path'):return str(value.path)
    if hasattr(value,'GetReal') and hasattr(value,'GetImaginary'):
        return {'real':float(value.GetReal()),'imaginary':[float(x) for x in value.GetImaginary()]}
    try:return [legacy_value(v) for v in value]
    except TypeError:return str(value)


@pytest.mark.parametrize('value',[
    Vt.Vec3fArray.FromNumpy(np.arange(300,dtype=np.float32).reshape(-1,3)/7),
    Vt.IntArray([1,2,-3]), Vt.FloatArray([]), Vt.TokenArray(['a','b']),
    Gf.Matrix4d(2), Vt.QuatfArray([Gf.Quatf(1,Gf.Vec3f(0,1,0))]),
    {'asset':Sdf.AssetPath('meshes/object.usd'),'rotation':Gf.Quatd(1,Gf.Vec3d(0,0,0))},
])
def test_fast_values_keep_legacy_json_and_hash(value):
    encode=lambda v:json.dumps(v,sort_keys=True,separators=(',',':'))
    old,new=encode(legacy_value(value)),encode(usd_json_value(value))
    assert old==new and hashlib.sha256(old.encode()).digest()==hashlib.sha256(new.encode()).digest()


def test_typed_clone_keeps_seed_geometry_schemas_and_masks_inherited_children():
    stage=Usd.Stage.CreateInMemory();roots=[]
    for row in range(2):
        root=f'/World/envs/env_{row}/SelectedAsset';roots.append(root)
        prim=UsdGeom.Xform.Define(stage,root).GetPrim()
        prim.SetCustomData({'seed':row,'owner':root+'/body'})
        mesh=UsdGeom.Mesh.Define(stage,root+'/body')
        mesh.CreatePointsAttr([(0,0,0),(row+1,0,0),(0,1,0)])
        mesh.CreateFaceVertexCountsAttr([3]);mesh.CreateFaceVertexIndicesAttr([0,1,2])
        UsdPhysics.RigidBodyAPI.Apply(mesh.GetPrim())
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        joint=UsdPhysics.RevoluteJoint.Define(stage,root+'/joint')
        joint.CreateBody1Rel().SetTargets([root+'/body'])
        if row==0:UsdGeom.Cube.Define(stage,root+'/optional_attachment')
    before=[asset_stage_snapshot(stage,stage.GetPrimAtPath(root)) for root in roots]
    def clone():
        # Env0 inheritance can introduce optional bodies even when a row has its
        # own authored subtree; masking must preserve its original active set.
        stage.GetPrimAtPath('/World/envs/env_1').GetInherits().AddInherit('/World/envs/env_0')
        Sdf.CopySpec(stage.GetRootLayer(),roots[0],stage.GetRootLayer(),roots[1])
    clone_preserving_asset_specs(stage,roots,clone,isolate_paths=roots)
    after=[asset_stage_snapshot(stage,stage.GetPrimAtPath(root)) for root in roots]
    assert after==before
    assert not stage.GetPrimAtPath(roots[1]+'/optional_attachment').IsActive()


def test_vlnverse_room_import_after_robot_clone_preserves_scene_identity(tmp_path, monkeypatch):
    import ast
    from pathlib import Path
    from types import SimpleNamespace
    from gr00t.rl.simulator.isaacsim.scene_assembly import SceneAssembly
    from gr00t.rl.vlnverse_doors import scene_queries

    stage=Usd.Stage.CreateInMemory();events=[];assets=[]
    for row in range(2):
        asset=tmp_path/f'room_{row}.usda';room=Usd.Stage.CreateNew(str(asset))
        prim=UsdGeom.Xform.Define(room,'/Root').GetPrim();room.SetDefaultPrim(prim)
        UsdGeom.Cube.Define(room,'/Root/Wall').CreateSizeAttr(row+1.)
        room.GetRootLayer().Save();assets.append(asset)
    class Base:
        def _setup_scene(self):
            for row in range(2):
                UsdGeom.Xform.Define(stage,f'/World/envs/env_{row}')
            assert not stage.GetPrimAtPath('/World/envs/env_0/VlnverseScene')
            events.append('clone')
            Sdf.CopySpec(stage.GetRootLayer(),'/World/envs/env_0',stage.GetRootLayer(),'/World/envs/env_1')
    source=Path(__file__).resolve().parents[1]/'vlnverse_doors/environment.py'
    tree=ast.parse(source.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef))
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_setup_scene')
    fixture=ast.ClassDef(name='Environment',bases=[ast.Name(id='Base',ctx=ast.Load())],keywords=[],body=[method],decorator_list=[])
    namespace={'Base':Base,'sim_utils':SimpleNamespace(get_current_stage=lambda:stage)}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fixture],type_ignores=[])),str(source),'exec'),namespace)
    env=namespace['Environment']();env.cfg=SimpleNamespace(terrain=SimpleNamespace(prim_path='/World/ground'))
    env.scene=SimpleNamespace(env_origins=None,filter_collisions=lambda **kw:events.append('filter'))
    env.device='cpu';env.vlnverse_doorways=[];env._rgb_camera_rigs=[]
    def install():
        events.append('import')
        assembly=SceneAssembly([(f'/World/envs/env_{i}/VlnverseScene',p) for i,p in enumerate(assets)],provider='vlnverse')
        def config(**kw):
            def spawn(path,cfg):stage.DefinePrim(path,'Xform').GetReferences().AddReference(cfg.usd_path)
            return SimpleNamespace(**kw,func=spawn)
        assembly._spawn(SimpleNamespace(UsdFileCfg=config,get_current_stage=lambda:stage))
        # This stub replaces the complete room lifecycle. The concrete shared
        # filtering/reuse/render ordering is covered in test_scene_assembly.
        env.scene_assembly=assembly
    env._install_room_scene=install
    monkeypatch.setattr(scene_queries,'RoomClearance',lambda *args:events.append('query'))
    env._setup_scene()
    assert events==['clone','import','query']
    for row in range(2):
        assert UsdGeom.Cube(stage.GetPrimAtPath(f'/World/envs/env_{row}/VlnverseScene/Wall')).GetSizeAttr().Get()==row+1.


def test_snapshot_array_cache_preserves_exact_payload_and_local_overrides():
    from pxr import Usd,UsdGeom
    from gr00t.rl.simulator.isaacsim.asset_provenance import asset_stage_snapshot
    stage=Usd.Stage.CreateInMemory()
    source=UsdGeom.Xform.Define(stage,'/source')
    mesh=UsdGeom.Mesh.Define(stage,'/source/mesh')
    mesh.CreatePointsAttr([(0.,0.,0.),(1.,0.,0.),(0.,1.,0.)])
    mesh.CreateFaceVertexCountsAttr([3]);mesh.CreateFaceVertexIndicesAttr([0,1,2])
    a=UsdGeom.Xform.Define(stage,'/a').GetPrim();a.GetReferences().AddInternalReference('/source')
    b=UsdGeom.Xform.Define(stage,'/b').GetPrim();b.GetReferences().AddInternalReference('/source')
    cache={}
    first=asset_stage_snapshot(stage,a,attribute_cache=cache)
    assert first==asset_stage_snapshot(stage,a)
    second=asset_stage_snapshot(stage,b,attribute_cache=cache)
    assert second==asset_stage_snapshot(stage,b)
    assert first['prims'][1]['attributes']['points'] is second['prims'][1]['attributes']['points']
    UsdGeom.Mesh(stage.GetPrimAtPath('/b/mesh')).GetPointsAttr().Set([(0.,0.,0.),(2.,0.,0.),(0.,1.,0.)])
    overridden=asset_stage_snapshot(stage,b,attribute_cache=cache)
    assert overridden==asset_stage_snapshot(stage,b)
    assert overridden['prims'][1]['attributes']['points'][1][0]==2.


def test_snapshot_copied_array_values_share_without_changing_payload():
    stage=Usd.Stage.CreateInMemory();cache={};snapshots=[]
    for row in range(3):
        root=UsdGeom.Xform.Define(stage,f'/row{row}').GetPrim()
        mesh=UsdGeom.Mesh.Define(stage,f'/row{row}/mesh')
        mesh.CreatePointsAttr([(0.,0.,0.),(1.,0.,0.),(0.,1.,0.)])
        mesh.CreateFaceVertexCountsAttr([3]);mesh.CreateFaceVertexIndicesAttr([0,1,2])
        snapshot=asset_stage_snapshot(stage,root,attribute_cache=cache)
        assert snapshot==asset_stage_snapshot(stage,root)
        snapshots.append(snapshot)
    points=[s['prims'][1]['attributes']['points'] for s in snapshots]
    assert points[0] is points[1] is points[2]
    UsdGeom.Mesh(stage.GetPrimAtPath('/row2/mesh')).GetPointsAttr().Set([(0.,0.,0.),(3.,0.,0.),(0.,1.,0.)])
    changed=asset_stage_snapshot(stage,stage.GetPrimAtPath('/row2'),attribute_cache=cache)
    assert changed==asset_stage_snapshot(stage,stage.GetPrimAtPath('/row2'))
    assert changed['prims'][1]['attributes']['points'][1][0]==3.
    assert points[0][1][0]==1.


def test_snapshot_cache_handles_empty_and_quaternion_arrays():
    stage=Usd.Stage.CreateInMemory();root=UsdGeom.Xform.Define(stage,'/root').GetPrim()
    root.CreateAttribute('empty',Sdf.ValueTypeNames.Float3Array).Set(Vt.Vec3fArray())
    root.CreateAttribute('quats',Sdf.ValueTypeNames.QuatfArray).Set(Vt.QuatfArray([Gf.Quatf(1,Gf.Vec3f(0,1,0))]))
    assert asset_stage_snapshot(stage,root,attribute_cache={})==asset_stage_snapshot(stage,root)


def test_recorded_snapshot_restores_authored_geometry_without_large_json(tmp_path, monkeypatch):
    from gr00t.rl.data_collection.provenance import ProvenanceStore, resolve_provenance
    stage=Usd.Stage.CreateInMemory();root=UsdGeom.Xform.Define(stage,'/root').GetPrim()
    mesh=UsdGeom.Mesh.Define(stage,'/root/mesh')
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.arange(3000,dtype=np.float32).reshape(-1,3)))
    legacy=asset_stage_snapshot(stage,root)
    store=ProvenanceStore(tmp_path);cache={};converted=[];pack=store.pack
    def counted(value):
        if isinstance(value,list) and len(value)==1000:converted.append(1)
        return pack(value)
    monkeypatch.setattr(store,'pack',counted)
    packed=asset_stage_snapshot(stage,root,store=store,attribute_cache=cache)
    assert asset_stage_snapshot(stage,root,store=store,attribute_cache=cache)==packed
    assert len(converted)==1
    restored=resolve_provenance(tmp_path,packed)
    # Hashes identify their respective inline/compact encodings; authored inputs are exact.
    legacy.pop('sha256');restored.pop('sha256')
    assert restored==legacy
    assert len(json.dumps(packed))<1000
