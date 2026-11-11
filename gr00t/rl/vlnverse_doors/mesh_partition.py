"""Lossless face ownership partitions, without cutting or moving source surfaces."""
import numpy as np


def face_components(points, faces, weld_m=1e-6):
    """Connected face groups; weld is measurement only, never changes vertices."""
    _, inverse=np.unique(np.round(np.asarray(points)/weld_m).astype(np.int64),axis=0,return_inverse=True)
    parent=np.arange(inverse.max()+1)
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    for face in faces:
        root=find(inverse[face[0]])
        for v in face[1:]:parent[find(inverse[v])]=root
    groups={}
    for i,face in enumerate(faces):groups.setdefault(int(find(inverse[face[0]])),[]).append(i)
    return list(groups.values())


def copy_mesh_face_partition(source,target,selected_faces):
    """Copy exact polygons and corner attributes with compacted vertex indices."""
    from pxr import UsdGeom
    from .source_geometry import copy_mesh_geometry
    copy_mesh_geometry(source,target)
    mesh=UsdGeom.Mesh(source);out=UsdGeom.Mesh(target)
    counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get(),dtype=int);ids=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),dtype=int)
    selected=np.asarray(selected_faces,dtype=int);offsets=np.r_[0,np.cumsum(counts)]
    corners=np.concatenate([np.arange(offsets[i],offsets[i+1]) for i in selected]);vertices,remap=np.unique(ids[corners],return_inverse=True)
    out.GetFaceVertexCountsAttr().Set(counts[selected].tolist());out.GetFaceVertexIndicesAttr().Set(remap.tolist())
    points=np.asarray(mesh.GetPointsAttr().Get());out.GetPointsAttr().Set(points[vertices].tolist());out.GetExtentAttr().Set([points[vertices].min(0).tolist(),points[vertices].max(0).tolist()])
    for attr in source.GetAttributes():
        name=attr.GetName()
        if name!='normals' and not name.startswith('primvars:'):continue
        if name.endswith(':indices'):continue
        value=attr.Get()
        if value is None:continue
        interpolation=attr.GetMetadata('interpolation') or ('faceVarying' if name=='normals' else 'constant')
        indices={'uniform':selected,'vertex':vertices,'varying':vertices,'faceVarying':corners}.get(interpolation)
        if indices is None:continue
        if len(np.asarray(value))==1 and not (source.GetAttribute(name+':indices') and source.GetAttribute(name+':indices').Get() is not None):continue
        indexed=source.GetAttribute(name+':indices')
        if indexed and indexed.Get() is not None:
            target.GetAttribute(name+':indices').Set(np.asarray(indexed.Get())[indices].tolist())
        else:
            element=int(attr.GetMetadata('elementSize') or 1);arr=np.asarray(value)
            if element>1:arr=arr.reshape((-1,element)+arr.shape[1:]);arr=arr[indices].reshape((-1,)+np.asarray(value).shape[1:])
            else:arr=arr[indices]
            target.GetAttribute(name).Set(arr.tolist())
    holes=mesh.GetHoleIndicesAttr().Get()
    if holes:out.GetHoleIndicesAttr().Set([j for j,i in enumerate(selected) if i in set(holes)])
    for name in ('cornerIndices','creaseIndices'):
        attr=source.GetAttribute(name)
        if attr and attr.Get() is not None and len(attr.Get()):raise ValueError('partition_requires_subdivision_crease_adapter')
    return dict(source_face_indices=selected.tolist(),source_vertex_indices=vertices.tolist())


def audit_face_partition(source,target,selected_faces):
    """Compare polygon corners, normals and UV values against immutable source."""
    from pxr import UsdGeom
    a=UsdGeom.Mesh(source);b=UsdGeom.Mesh(target);counts=np.asarray(a.GetFaceVertexCountsAttr().Get());ids=np.asarray(a.GetFaceVertexIndicesAttr().Get());off=np.r_[0,np.cumsum(counts)];selected=np.asarray(selected_faces,dtype=int)
    corners=np.concatenate([np.arange(off[i],off[i+1]) for i in selected]);bi=np.asarray(b.GetFaceVertexIndicesAttr().Get());vertices=np.asarray(b.GetPointsAttr().Get());original=np.asarray(a.GetPointsAttr().Get())
    if not np.array_equal(counts[selected],np.asarray(b.GetFaceVertexCountsAttr().Get())) or not np.array_equal(original[ids[corners]],vertices[bi]):raise ValueError('partition_polygon_surface_changed')
    for attr in source.GetAttributes():
        name=attr.GetName()
        if name!='normals' and not name.startswith('primvars:'):continue
        if name.endswith(':indices') or attr.Get() is None:continue
        interp=attr.GetMetadata('interpolation') or ('faceVarying' if name=='normals' else 'constant')
        other=target.GetAttribute(name);av=np.asarray(attr.Get());bv=np.asarray(other.Get())
        ai=source.GetAttribute(name+':indices');ti=target.GetAttribute(name+':indices')
        if ai and ai.Get() is not None:av=av[np.asarray(ai.Get())];bv=bv[np.asarray(ti.Get())]
        if len(av)==1:expected=av;actual=bv
        elif interp=='faceVarying':expected=av[corners];actual=bv
        elif interp=='uniform':expected=av[selected];actual=bv
        elif interp in ('vertex','varying'):expected=av[ids[corners]];actual=bv[bi]
        else:expected=av;actual=bv
        if not np.array_equal(expected,actual):raise ValueError('partition_surface_attribute_changed:'+name)
    return dict(status='passed',faces=len(selected),source_surface_and_attributes_unchanged=True)
