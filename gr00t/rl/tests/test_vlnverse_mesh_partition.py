"""Lossless face partitions preserve corner data and auditable body ownership."""
import numpy as np
import pytest
from pxr import Usd,UsdGeom,Sdf
from gr00t.rl.vlnverse_doors.mesh_partition import copy_mesh_face_partition,audit_face_partition,face_components
from gr00t.rl.vlnverse_doors.native_articulation import build_native_articulation,audit_native_initial_geometry
from gr00t.rl.tests.test_vlnverse_native_articulation import native_fixture


def test_partition_preserves_indexed_uv_normals_and_polygon_winding():
    stage=Usd.Stage.CreateInMemory();a=UsdGeom.Mesh.Define(stage,'/A');b=UsdGeom.Mesh.Define(stage,'/B')
    a.CreatePointsAttr([(0,0,0),(1,0,0),(1,1,0),(0,1,0),(2,0,0),(2,1,0)])
    a.CreateFaceVertexCountsAttr([4,4]);a.CreateFaceVertexIndicesAttr([0,1,2,3,1,4,5,2]);a.CreateNormalsAttr([(0,0,1)]*8);a.SetNormalsInterpolation('faceVarying')
    uv=UsdGeom.PrimvarsAPI(a).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'faceVarying');uv.Set([(0,0),(1,0),(1,1),(0,1)]);uv.SetIndices([0,1,2,3,3,2,1,0])
    UsdGeom.PrimvarsAPI(a).CreatePrimvar('displayColor',Sdf.ValueTypeNames.Color3fArray,'faceVarying').Set([(1,0,0)])
    copy_mesh_face_partition(a.GetPrim(),b.GetPrim(),[1]);assert audit_face_partition(a.GetPrim(),b.GetPrim(),[1])['status']=='passed'
    assert len(b.GetPointsAttr().Get())==4
    uvout=UsdGeom.PrimvarsAPI(b).GetPrimvar('st');assert list(uvout.GetIndices())==[3,2,1,0]
    b.GetFaceVertexIndicesAttr().Set([3,2,1,0])
    with pytest.raises(ValueError,match='surface_changed'):audit_face_partition(a.GetPrim(),b.GetPrim(),[1])


def test_connectivity_welds_uv_seams_without_welding_output_geometry():
    p=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,0],[1,0,0],[0,-1,0],[5,0,0],[6,0,0],[5,1,0]])
    assert sorted(map(len,face_components(p,[[0,1,2],[3,4,5],[6,7,8]])))==[1,2]


def test_native_export_preserves_partition_union_and_rejects_duplicate_faces(tmp_path):
    record,binding=native_fixture(tmp_path,.7);key='/Door/group_0001/lever';binding['mesh_face_partitions']={key:[dict(face_indices=[0],body='door_handle',side=-1),dict(face_indices=[1,2,3,4,5],body='door_panel',side=1)]}
    # Fixture CAD is triangles, so construct complete coverage from the actual mesh.
    source=Usd.Stage.Open(record['geometry_usd']);row=next(r for r in record['meshes'] if r['source_prim']==key);count=len(UsdGeom.Mesh(source.GetPrimAtPath(row['destination_prim'])).GetFaceVertexCountsAttr().Get());binding['mesh_face_partitions'][key][1]['face_indices']=list(range(1,count))
    stage=Usd.Stage.CreateInMemory();assembly=build_native_articulation(stage,record,binding)
    assert assembly['initial_geometry_audit']['partitioned_source_meshes_verified']==1
    rows=[r for r in assembly['copied_geometry'] if r['source_prim']==key];assert {r['body'] for r in rows}=={'door_panel','door_handle'}
    with pytest.raises(ValueError,match='missing_or_duplicated'):audit_native_initial_geometry(stage,assembly['copied_geometry']+[rows[0]])
