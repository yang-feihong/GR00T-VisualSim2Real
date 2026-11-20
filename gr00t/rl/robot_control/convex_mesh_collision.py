"""Direct authored-convex/mesh collision queries; boxes are never hand colliders.

The eight-corner interface below is only a rigid pose carrier for existing EE
path APIs. Original authored convex vertices are restored before every query.
Mesh BVHs index original obstacle triangles; no hand OBB gate is evaluated.
"""
import torch
import warp as wp
from gr00t.rl.auto_open.pull_entry_gpu import quat_rotate,quat_conjugate,_yaw_rotate


@wp.func
def axis_separates(axis:wp.vec3,points:wp.array3d(dtype=wp.vec3),i:int,j:int,count:int,
                   a:wp.vec3,b:wp.vec3,c:wp.vec3,margin:float):
    length=wp.length(axis)
    separated=False
    if length>1.e-9:
        unit=axis/length
        low=float(1.e30);high=float(-1.e30)
        for k in range(count):
            value=wp.dot(unit,points[i,j,k]);low=wp.min(low,value);high=wp.max(high,value)
        x=wp.dot(unit,a);y=wp.dot(unit,b);z=wp.dot(unit,c)
        separated=high+margin<=wp.min(x,wp.min(y,z))+1.e-7 or low-margin>=wp.max(x,wp.max(y,z))-1.e-7
    return separated


@wp.func
def convex_triangle(points:wp.array3d(dtype=wp.vec3),i:int,j:int,
                    counts:wp.array(dtype=wp.int32),faces:wp.array2d(dtype=wp.vec3i),
                    face_counts:wp.array(dtype=wp.int32),edges:wp.array2d(dtype=wp.vec2i),
                    edge_counts:wp.array(dtype=wp.int32),a:wp.vec3,b:wp.vec3,c:wp.vec3,margin:float):
    hit=True
    if axis_separates(wp.cross(b-a,c-a),points,i,j,counts[j],a,b,c,margin):hit=False
    for f in range(face_counts[j]):
        if hit:
            ids=faces[j,f];v0=points[i,j,ids[0]];v1=points[i,j,ids[1]];v2=points[i,j,ids[2]]
            if axis_separates(wp.cross(v1-v0,v2-v0),points,i,j,counts[j],a,b,c,margin):hit=False
    for e in range(edge_counts[j]):
        if hit:
            edge_ids=edges[j,e];edge=points[i,j,edge_ids[1]]-points[i,j,edge_ids[0]]
            for k in range(3):
                other=b-a
                if k==1:other=c-b
                elif k==2:other=a-c
                if axis_separates(wp.cross(edge,other),points,i,j,counts[j],a,b,c,margin):hit=False
    return hit


@wp.kernel
def meshes_clear(mesh:wp.uint64,points:wp.array3d(dtype=wp.vec3),counts:wp.array(dtype=wp.int32),
                 faces:wp.array2d(dtype=wp.vec3i),face_counts:wp.array(dtype=wp.int32),
                 edges:wp.array2d(dtype=wp.vec2i),edge_counts:wp.array(dtype=wp.int32),
                 margins:wp.array(dtype=wp.float32),ground:wp.array(dtype=wp.float32),
                 labels:wp.array(dtype=wp.int32),result:wp.array3d(dtype=wp.int32)):
    i,j=wp.tid();low=wp.vec3(1.e30);high=wp.vec3(-1.e30);center=wp.vec3(0.)
    for k in range(counts[j]):
        point=points[i,j,k];low=wp.min(low,point);high=wp.max(high,point);center+=point
    center/=float(counts[j]);padding=wp.max(margins[i],0.)
    # This is a BVH traversal over actual mesh surfaces, not an OBB collision test.
    query=wp.mesh_query_aabb(mesh,low-wp.vec3(padding),high+wp.vec3(padding));face=int(0)
    while wp.mesh_query_aabb_next(query,face):
        a=wp.mesh_eval_position(mesh,face,1.,0.);b=wp.mesh_eval_position(mesh,face,0.,1.);c=wp.mesh_eval_position(mesh,face,0.,0.)
        normal=wp.cross(b-a,c-a)
        floor=wp.max(a[2],wp.max(b[2],c[2]))<=ground[i]+.005 and wp.abs(normal[2])>=.99*wp.length(normal)
        if not floor:
            if convex_triangle(points,i,j,counts,faces,face_counts,edges,edge_counts,a,b,c,margins[i]):
                group=int(0)
                if labels.shape[0]>0:group=labels[face]
                result[i,j,group]=0
    # Containment has no intersecting surface inside the BVH window.
    inside=wp.mesh_query_point_sign_winding_number(mesh,center,1.e6)
    if inside.result and inside.sign<0.:
        nearest=wp.mesh_eval_position(mesh,inside.face,inside.u,inside.v)
        if wp.length(center-nearest)>wp.max(-margins[i],0.)+1.e-7:
            group=int(0)
            if labels.shape[0]>0:group=labels[inside.face]
            result[i,j,group]=0


@wp.func
def box_axis_separates(axis:wp.vec3d,points:wp.array3d(dtype=wp.vec3d),
                       i:int,j:int,count:int,center:wp.vec3d,
                       bx:wp.vec3d,by:wp.vec3d,bz:wp.vec3d,
                       half:wp.vec3d,margin:wp.float64):
    length=wp.length(axis)
    separated=False
    if length>wp.float64(1.e-9):
        unit=axis/length
        low=wp.float64(1.e30);high=wp.float64(-1.e30)
        for v in range(count):
            value=wp.dot(unit,points[i,j,v]-center)
            low=wp.min(low,value);high=wp.max(high,value)
        radius=wp.abs(wp.dot(unit,bx))*half[0]+wp.abs(wp.dot(unit,by))*half[1]+wp.abs(wp.dot(unit,bz))*half[2]
        separated=low-margin>=radius-wp.float64(1.e-7) or high+margin<=-radius+wp.float64(1.e-7)
    return separated


@wp.kernel
def convex_box_face_axes(points:wp.array3d(dtype=wp.vec3d),counts:wp.array(dtype=wp.int32),
                         faces:wp.array2d(dtype=wp.vec3i),face_counts:wp.array(dtype=wp.int32),
                         supports:wp.array2d(dtype=wp.vec2i),centers:wp.array2d(dtype=wp.vec3d),
                         axes:wp.array3d(dtype=wp.vec3d),halves:wp.array2d(dtype=wp.vec3d),
                         margins:wp.array(dtype=wp.float64),result:wp.array3d(dtype=wp.int32)):
    i,j,k=wp.tid();center=centers[i,k];half=halves[i,k]
    bx=axes[i,k,0];by=axes[i,k,1];bz=axes[i,k,2];padding=margins[i]
    clear=wp.min(half[0],wp.min(half[1],half[2]))<=wp.float64(0.)
    if not clear:clear=box_axis_separates(bx,points,i,j,counts[j],center,bx,by,bz,half,padding)
    if not clear:clear=box_axis_separates(by,points,i,j,counts[j],center,bx,by,bz,half,padding)
    if not clear:clear=box_axis_separates(bz,points,i,j,counts[j],center,bx,by,bz,half,padding)
    f=int(0)
    while f<face_counts[j] and not clear:
        ids=faces[j,f];a=points[i,j,ids[0]]
        axis=wp.cross(points[i,j,ids[1]]-a,points[i,j,ids[2]]-a);length=wp.length(axis)
        if length>wp.float64(1.e-9):
            unit=axis/length;pair=supports[j,f]
            lo=wp.dot(unit,points[i,j,pair[0]]-center);hi=wp.dot(unit,points[i,j,pair[1]]-center)
            low=wp.min(lo,hi);high=wp.max(lo,hi)
            radius=wp.abs(wp.dot(unit,bx))*half[0]+wp.abs(wp.dot(unit,by))*half[1]+wp.abs(wp.dot(unit,bz))*half[2]
            clear=low-padding>=radius-wp.float64(1.e-7) or high+padding<=-radius+wp.float64(1.e-7)
        f+=1
    result[i,j,k]=int(clear)


@wp.kernel
def convex_box_cross_axes(points:wp.array3d(dtype=wp.vec3d),counts:wp.array(dtype=wp.int32),
                          edges:wp.array2d(dtype=wp.vec2i),edge_counts:wp.array(dtype=wp.int32),
                          centers:wp.array2d(dtype=wp.vec3d),axes:wp.array3d(dtype=wp.vec3d),
                          halves:wp.array2d(dtype=wp.vec3d),margins:wp.array(dtype=wp.float64),
                          active:wp.array2d(dtype=wp.int64),result:wp.array3d(dtype=wp.int32)):
    q,a=wp.tid();i=int(active[q,0]);j=int(active[q,1]);k=int(active[q,2]);e=a//3;direction=a%3
    if e<edge_counts[j] and result[i,j,k]==0:
        ids=edges[j,e];edge=points[i,j,ids[1]]-points[i,j,ids[0]]
        bx=axes[i,k,0];by=axes[i,k,1];bz=axes[i,k,2];other=axes[i,k,direction]
        if box_axis_separates(wp.cross(edge,other),points,i,j,counts[j],centers[i,k],bx,by,bz,halves[i,k],margins[i]):
            wp.atomic_max(result,i,j,k,1)


class ConvexParts:
    """Topology of original authored convex parts, cached outside query loops."""
    def __init__(self,parts):
        import numpy as np
        from scipy.spatial import ConvexHull
        wp.init()
        self.device=parts[0].device;self.parts=[];self.source_indices=[];face_list=[];edge_list=[];support_list=[];coeff=[]
        for source in parts:
            # Callers supply an authored convex component, never a whole nonconvex body.
            value=source[0] if source.ndim==3 else source
            points,source_indices=np.unique(value.detach().double().cpu().numpy(),axis=0,return_index=True)
            self.source_indices.append(torch.as_tensor(source_indices,device=self.device,dtype=torch.long))
            if len(points)==3:
                faces=np.array([[0,1,2]],dtype=np.int32)
            else:
                hull=ConvexHull(points);faces=hull.simplices.copy()
            edges=set()
            for face in faces:
                for a,b in ((0,1),(1,2),(2,0)):edges.add(tuple(sorted((int(face[a]),int(face[b])))))
            low=points.min(0);span=points.max(0)-low
            coeff.append((points-low)/np.maximum(span,1.e-12))
            self.parts.append(torch.as_tensor(points,device=self.device,dtype=torch.float64))
            face_list.append(faces);edge_list.append(np.asarray(sorted(edges)))
            # Face-normal support indices remain exact under rigid/affine
            # transforms of an authored component. All original vertices stay
            # available for the box and edge-cross-axis support queries.
            normal=np.cross(points[faces[:,1]]-points[faces[:,0]],points[faces[:,2]]-points[faces[:,0]])
            projection=normal@points.T
            support_list.append(np.stack((projection.argmin(1),projection.argmax(1)),-1))
        self.counts=torch.tensor([len(x) for x in self.parts],device=self.device,dtype=torch.int32)
        self.face_counts=torch.tensor([len(x) for x in face_list],device=self.device,dtype=torch.int32)
        self.edge_counts=torch.tensor([len(x) for x in edge_list],device=self.device,dtype=torch.int32)
        v=max(map(len,coeff));f=max(map(len,face_list));e=max(map(len,edge_list));p=len(parts)
        self.coefficients=torch.zeros((p,v,3),device=self.device,dtype=torch.float64)
        self.faces=torch.zeros((p,f,3),device=self.device,dtype=torch.int32)
        self.edges=torch.zeros((p,e,2),device=self.device,dtype=torch.int32)
        self.face_supports=torch.zeros((p,f,2),device=self.device,dtype=torch.int32)
        for j in range(p):
            self.coefficients[j,:len(coeff[j])]=torch.as_tensor(coeff[j],device=self.device)
            self.coefficients[j,len(coeff[j]):]=self.coefficients[j,0]
            self.faces[j,:len(face_list[j])]=torch.as_tensor(face_list[j],device=self.device)
            self.edges[j,:len(edge_list[j])]=torch.as_tensor(edge_list[j],device=self.device)
            self.face_supports[j,:len(support_list[j])]=torch.as_tensor(support_list[j],device=self.device)
        self.vertex_sizes=[len(x) for x in self.parts]
        self.face_sizes=[len(x) for x in face_list]
        self.edge_sizes=[len(x) for x in edge_list]
        self._wp=(wp.from_torch(self.counts),wp.from_torch(self.faces,dtype=wp.vec3i),wp.from_torch(self.face_counts),wp.from_torch(self.edges,dtype=wp.vec2i),wp.from_torch(self.edge_counts))

    def coefficients_for_parts(self,parts):
        """Per-owner original vertices, preserving aperture-dependent EE coordinates."""
        n=parts[0].shape[0];result=self.coefficients[None].expand(n,-1,-1,-1).clone()
        for j,part in enumerate(parts):
            low=part.amin(1);span=part.amax(1)-low
            values=(part[:,self.source_indices[j]]-low[:,None])/span[:,None].clamp_min(1.e-12)
            result[:,j,:len(self.parts[j])]=values
            result[:,j,len(self.parts[j]):]=values[:,:1]
        return result

    def from_carriers(self,corners,coefficients=None):
        """Restore raw mesh; carrier corners supply only per-part pose axes."""
        origin=corners[:,:,0]
        basis=torch.stack((corners[:,:,4]-origin,corners[:,:,2]-origin,corners[:,:,1]-origin),-2)
        coeff=self.coefficients if coefficients is None else coefficients
        return origin[:,:,None]+torch.einsum('...pva,...pai->...pvi',coeff.to(corners),basis)

    def mesh_pairs(self,vertices,mesh,margin,ground=None):
        n,p=vertices.shape[:2];size=max(1,mesh.group_count)
        if not hasattr(mesh,'_original_solid_mesh'):
            mesh._original_solid_mesh=wp.Mesh(points=wp.from_torch(mesh.points,dtype=wp.vec3),
                indices=wp.from_torch(mesh.indices,dtype=wp.int32),support_winding_number=True)
        result=torch.ones((n,p,size),device=vertices.device,dtype=torch.int32)
        margins=torch.as_tensor(margin,device=vertices.device,dtype=torch.float32)
        if margins.ndim and margins.shape==(3,):
            # A scalar Euclidean margin is used by EE checks (normally uniform xyz).
            if not torch.allclose(margins,margins[:1].expand_as(margins)):
                raise ValueError('Original hand mesh queries require a uniform EE margin')
            margins=margins[0]
        margins=margins.expand(n).contiguous() if margins.ndim==0 else margins.reshape(n).contiguous()
        ground=torch.full((n,),-1.e10,device=vertices.device,dtype=torch.float32) if ground is None else ground.float().contiguous()
        wp.launch(meshes_clear,dim=(n,p),inputs=[mesh._original_solid_mesh.id,wp.from_torch(vertices.float().contiguous(),dtype=wp.vec3),*self._wp,wp.from_torch(margins),wp.from_torch(ground),wp.from_torch(mesh.face_groups),wp.from_torch(result)],device=str(vertices.device),stream=wp.stream_from_torch(torch.cuda.current_stream(vertices.device)) if vertices.is_cuda else None)
        return result.bool()

    def box_pairs(self,vertices,centers,axes,half,margin=0.,*,affine_topology=False):
        """Direct full convex/box SAT; analytic scene boxes keep their actual shape.

        Axis rows in the supplied boxes are columns, matching BoxSceneCollision.
        There is no bounding-box test on the hand side.
        Cached face supports are used only for indexed affine images of the
        registered component; unrestricted direct inputs retain the full scan.
        """
        n,p=vertices.shape[:2];result=torch.ones((n,p,centers.shape[1]),device=vertices.device,dtype=torch.bool)
        padding=torch.as_tensor(margin,device=vertices.device,dtype=vertices.dtype)
        if padding.ndim and padding.shape==(3,):
            if not torch.allclose(padding,padding[:1].expand_as(padding)):raise ValueError('Uniform EE margin required')
            padding=padding[0]
        padding=padding.expand(n) if padding.ndim==0 else padding.reshape(n)
        if vertices.is_cuda and affine_topology:
            raw=torch.empty(result.shape,device=vertices.device,dtype=torch.int32)
            stream=wp.stream_from_torch(torch.cuda.current_stream(vertices.device))
            points_wp=wp.from_torch(vertices.double().contiguous(),dtype=wp.vec3d)
            center_wp=wp.from_torch(centers.to(vertices).contiguous(),dtype=wp.vec3d)
            axes_wp=wp.from_torch(axes.to(vertices).transpose(-1,-2).contiguous(),dtype=wp.vec3d)
            half_wp=wp.from_torch(half.to(vertices).contiguous(),dtype=wp.vec3d)
            margin_wp=wp.from_torch(padding.double().contiguous());raw_wp=wp.from_torch(raw)
            wp.launch(convex_box_face_axes,dim=tuple(result.shape),inputs=[points_wp,
                self._wp[0],self._wp[1],self._wp[2],wp.from_torch(self.face_supports,dtype=wp.vec2i),
                center_wp,axes_wp,half_wp,margin_wp,raw_wp],device=str(vertices.device),stream=stream)
            active=torch.stack(torch.where(raw==0),-1).contiguous()
            if len(active):
                wp.launch(convex_box_cross_axes,dim=(len(active),3*max(self.edge_sizes)),inputs=[points_wp,
                    self._wp[0],self._wp[3],self._wp[4],center_wp,axes_wp,half_wp,margin_wp,
                    wp.from_torch(active),raw_wp],device=str(vertices.device),stream=stream)
            return raw.bool()
        for j,source in enumerate(self.parts):
            v=vertices[:,j,:len(source)];faces=self.faces[j,:self.face_sizes[j]].long();edges=self.edges[j,:self.edge_sizes[j]].long()
            normals=torch.cross(v[:,faces[:,1]]-v[:,faces[:,0]],v[:,faces[:,2]]-v[:,faces[:,0]],dim=-1)
            directions=v[:,edges[:,1]]-v[:,edges[:,0]]
            for k in range(centers.shape[1]):
                box_axes=axes[:,k].transpose(-1,-2)
                cross=torch.cross(directions[:,:,None].expand(-1,-1,3,-1),box_axes[:,None].expand(-1,len(edges),-1,-1),dim=-1).flatten(1,2)
                candidates=torch.cat((box_axes,normals,cross),1)
                # Detailed authored parts can have thousands of axes/vertices.
                # Bound projection storage instead of allocating [N,all axes,V].
                # SAT may stop after a separating axis; every remaining pair
                # still checks the complete original face/edge axis set.
                separated=(half[:,k].amin(-1)<=0)
                axis_chunk=max(1,min(128,4194304//max(1,n*v.shape[1])))
                for start in range(0,candidates.shape[1],axis_chunk):
                    owners=torch.where(~separated)[0]
                    if not len(owners):break
                    block=candidates[owners,start:start+axis_chunk]
                    length=block.norm(dim=-1);unit=block/length.clamp_min(1.e-12)[...,None]
                    projection=torch.einsum('nai,nvi->nav',unit,v[owners]-centers[owners,k,None])
                    radius=(torch.einsum('nai,nki->nak',unit,box_axes[owners]).abs()*half[owners,k,None]).sum(-1)
                    clear=(projection.amin(-1)-padding[owners,None]>=radius-1.e-7)|(projection.amax(-1)+padding[owners,None]<=-radius+1.e-7)
                    separated[owners]=(clear&(length>1.e-9)).any(-1)
                result[:,j,k]=separated
        return result


def scene_mesh_pairs(scene,rows,vertices,spec,margin,*,panel_index=None,hinge=None,delta=None,panel_only=False):
    """Original convex hand against existing scene CAD/analytic primitives."""
    shape=vertices.shape[:2];strict=torch.isfinite(vertices).all((-1,-2));parts=[]
    if hasattr(scene,'clear_convex_pairs'):
        return scene.clear_convex_pairs(rows,vertices,spec,margin)
    if hasattr(scene,'mesh_groups'):
        if scene.room is not None and not panel_only:
            pairs,required=scene_mesh_pairs(scene.room,rows,vertices,spec,margin);parts.append(pairs);strict &= required
        for index,group in scene.mesh_groups:
            if not group.geometries or (panel_only and index!=panel_index) or (not panel_only and delta is not None and index==panel_index):continue
            query=vertices
            if delta is not None:
                rotated=hinge[:,None,None]+_yaw_rotate(-delta[:,None,None].expand(vertices.shape[:-1]),vertices-hinge[:,None,None])
                query=torch.where(scene.moving_with_panel[rows,index,None,None,None],rotated,vertices)
            pairs,required=scene_mesh_pairs(group,rows,query,spec,margin);parts.append(pairs);strict &= required
        for index,center,axes,half in scene.box_groups:
            if (panel_only and index!=panel_index) or (not panel_only and delta is not None and index==panel_index):continue
            pose=scene.body[rows,index,:7];query=vertices
            if delta is not None:
                rotated=hinge[:,None,None]+_yaw_rotate(-delta[:,None,None].expand(vertices.shape[:-1]),vertices-hinge[:,None,None])
                query=torch.where(scene.moving_with_panel[rows,index,None,None,None],rotated,vertices)
            local=quat_rotate(quat_conjugate(pose[:,None,None,3:7]),query-pose[:,None,None,:3])
            parts.append(spec.box_pairs(local,center[rows],axes[rows],half[rows],margin))
    elif hasattr(scene,'components'):
        for component in scene.components:
            pairs,required=scene_mesh_pairs(component,rows,vertices,spec,margin);parts.append(pairs);strict &= required
    elif hasattr(scene,'geometries'):
        count=max((g.group_count for g in scene.geometries),default=0)
        pairs=torch.ones((*shape,count),device=vertices.device,dtype=torch.bool)
        for index,mesh in enumerate(scene.geometries):
            selected=torch.where(scene.scene_indices[rows]==index)[0]
            if not len(selected):continue
            owner=rows[selected];local=vertices[selected]-scene.origins[owner,None,None]
            if scene.orientations is not None:local=quat_rotate(quat_conjugate(scene.orientations[owner,None,None]),local)
            floor=None if scene.ground_z is None else scene.ground_z[owner]-scene.origins[owner,2]
            value=spec.mesh_pairs(local,mesh,margin if torch.as_tensor(margin).numel() in (1,3) else margin[selected],floor)
            if mesh.group_count:pairs[selected,:,:value.shape[-1]]=value
            else:strict[selected] &= value.all(-1)
        parts.append(pairs)
    elif hasattr(scene,'centers') and hasattr(scene,'half'):
        parts.append(spec.box_pairs(vertices,scene.centers[rows],scene.axes[rows],scene.half[rows],margin))
    else:
        raise TypeError('Scene lacks original mesh query support: '+type(scene).__name__)
    return (torch.cat(parts,-1) if parts else strict.new_ones((*shape,0))),strict


class OriginalMeshScene:
    """Compatibility adapter: carrier corners -> original hand convex vertices."""
    def __init__(self,scene,spec,coefficients=None,rows=None):
        self.scene,self.spec=(scene.scene if isinstance(scene,OriginalMeshScene) else scene),spec
        self.coefficients=coefficients;self.owner_lookup=None
        if coefficients is not None:
            if rows is None:raise ValueError('Per-owner original mesh coefficients require scene rows')
            size=int(rows.max())+1 if len(rows) else 0
            self.owner_lookup=torch.full((size,),-1,device=rows.device,dtype=torch.long)
            self.owner_lookup[rows]=torch.arange(len(rows),device=rows.device)
        elif isinstance(scene,OriginalMeshScene) and scene.spec is spec:
            self.coefficients,self.owner_lookup=scene.coefficients,scene.owner_lookup
    def _vertices(self,rows,corners):
        coeff=None if self.coefficients is None else self.coefficients[self.owner_lookup[rows]]
        return self.spec.from_carriers(corners,coeff)
    def clear_pairs(self,rows,corners,margin):return scene_mesh_pairs(self.scene,rows,self._vertices(rows,corners),self.spec,margin)
    def clear(self,rows,corners,margin):
        pairs,strict=self.clear_pairs(rows,corners,margin);return strict & pairs.all(-1)
    def clear_pairs_at_panel_angle(self,rows,corners,margin,hinge,delta,panel_body_index):
        return scene_mesh_pairs(self.scene,rows,self._vertices(rows,corners),self.spec,margin,panel_index=panel_body_index,hinge=hinge,delta=delta)
    def clear_at_panel_angle(self,rows,corners,margin,hinge,delta,panel_body_index):
        pairs,strict=self.clear_pairs_at_panel_angle(rows,corners,margin,hinge,delta,panel_body_index);return strict & pairs.all(-1)
    def panel_clear(self,rows,corners,margin,panel_body_index):
        pairs,strict=scene_mesh_pairs(self.scene,rows,self._vertices(rows,corners),self.spec,margin,panel_index=panel_body_index,panel_only=True)
        return strict & pairs.all(-1)
    def update(self,state):return self.scene.update(state)
