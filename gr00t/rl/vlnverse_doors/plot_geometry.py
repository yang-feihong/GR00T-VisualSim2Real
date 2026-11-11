"""Offline drawing measurements; never alter source CAD or runtime bindings."""
import numpy as np


def _outline_thin_axis(points):
    """Minimum-area XY rectangle avoids bias from dense ornament vertices."""
    xy=np.unique(np.asarray(points)[:,:2],axis=0)
    if len(xy)<3:return None
    ordered=sorted(map(tuple,xy))
    def cross(o,a,b):return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    lower=[];upper=[]
    for p in ordered:
        while len(lower)>=2 and cross(lower[-2],lower[-1],p)<=0:lower.pop()
        lower.append(p)
    for p in reversed(ordered):
        while len(upper)>=2 and cross(upper[-2],upper[-1],p)<=0:upper.pop()
        upper.append(p)
    hull=np.asarray(lower[:-1]+upper[:-1]);best=None
    for a,b in zip(hull,np.roll(hull,-1,axis=0)):
        tangent=b-a;length=np.linalg.norm(tangent)
        if length<1e-10:continue
        tangent/=length;normal=np.array([-tangent[1],tangent[0]])
        spans=np.ptp(hull@np.array([normal,tangent]).T,axis=0)
        candidate=(float(np.prod(spans)),spans,normal,tangent)
        if best is None or candidate[0]<best[0]:best=candidate
    if best is None:return None
    _,spans,normal,tangent=best
    if spans.min()>.5*spans.max():return None
    return np.r_[normal if spans[0]<=spans[1] else tangent,0.]


def measure_plot_frame(clouds, faces_by_mesh, approximate_normal_xy):
    """Area-weight large vertical leaf faces instead of whole-group vertex PCA.

    Return uncertainty explicitly when no supported vertical face is available.
    This function defines a drawing frame, not a hinge or handle joint axis.
    """
    normal=np.r_[np.asarray(approximate_normal_xy,dtype=float),0.]
    normal/=np.linalg.norm(normal)
    old_basis=np.array([normal,np.cross([0.,0.,1.],normal),[0.,0.,1.]])
    sizes=np.array([np.ptp(p@old_basis.T,axis=0) for p in clouds])
    if not len(sizes):return dict(status='unresolved',reason='no_leaf_meshes')
    height=float(sizes[:,2].max())
    broad=np.flatnonzero(sizes[:,2]>=.5*height)
    directions=[];weights=[]
    for i in broad:
        points=np.asarray(clouds[i])
        triangles=np.array([(face[0],face[j],face[j+1]) for face in faces_by_mesh[i] for j in range(1,len(face)-1)],dtype=int)
        if not len(triangles):continue
        vertices=points[triangles]
        vectors=np.cross(vertices[:,1]-vertices[:,0],vertices[:,2]-vertices[:,0])
        lengths=np.linalg.norm(vectors,axis=1)
        valid=lengths>1e-12
        vectors=vectors[valid]/lengths[valid,None];lengths=lengths[valid]
        vertical=np.abs(vectors[:,2])<.05
        directions.append(vectors[vertical]);weights.append(lengths[vertical])
    if not weights or not sum(len(w) for w in weights):
        return dict(status='unresolved',reason='no_supported_broad_vertical_leaf_faces')
    directions=np.concatenate(directions);weights=np.concatenate(weights)
    # Select the large leaf's thin horizontal direction first. Counting all
    # ornament side faces can outvote the actual slab faces; the complete
    # source group (including handles) is also an unreliable prior.
    body=max(broad,key=lambda i: sizes[i,2]*np.ptp(np.asarray(clouds[i])[:,:2],axis=0).max())
    xy=np.asarray(clouds[body])[:,:2]
    eigenvalues,eigenvectors=np.linalg.eigh(np.cov((xy-xy.mean(0)).T))
    if eigenvalues[-1]<=0:return dict(status='unresolved',reason='degenerate_leaf_outline')
    if eigenvalues[0]>.10*eigenvalues[-1]:
        dominant=_outline_thin_axis(np.concatenate([np.asarray(clouds[i]) for i in broad]))
        if dominant is None:return dict(status='unresolved',reason='leaf_has_no_clear_thin_horizontal_direction')
    else:dominant=np.r_[eigenvectors[:,0],0.]
    supported=np.abs(directions@dominant)>.97
    area=float(weights[supported].sum()*.5)
    if area<=1e-8:return dict(status='unresolved',reason='no_supported_broad_vertical_leaf_faces')
    accum=np.einsum('n,ni,nj->ij',weights[supported],directions[supported],directions[supported])
    _,vectors=np.linalg.eigh(accum)
    refined=vectors[:,-1]
    alignment=refined@normal
    if abs(alignment)>1e-10:refined*=np.sign(alignment)
    elif refined[np.argmax(np.abs(refined))]<0:refined=-refined
    refined[2]=0.;refined/=np.linalg.norm(refined)
    basis=np.array([refined,np.cross([0.,0.,1.],refined),[0.,0.,1.]])
    angle=float(np.degrees(np.arccos(np.clip(refined@normal,-1.,1.))))
    return dict(status='measured',basis_world=basis.tolist(),original_basis_world=old_basis.tolist(),
                direction_difference_deg=angle,supported_face_area_m2=area,
                method='area_weighted_broad_vertical_source_faces',offline_drawing_only=True)


def horizontal_sections(points, faces, height):
    """Exact triangle/plane intersections; output lines, never a filled AABB."""
    segments=[]
    points=np.asarray(points)
    for face in faces:
        for j in range(1,len(face)-1):
            tri=points[[face[0],face[j],face[j+1]]]
            signed=tri[:,2]-height
            if np.all(np.abs(signed)<1e-10):continue
            crossings=[]
            for a,b in ((0,1),(1,2),(2,0)):
                da,db=signed[a],signed[b]
                if abs(da)<1e-10:crossings.append(tri[a])
                if da*db<0:crossings.append(tri[a]+(tri[b]-tri[a])*da/(da-db))
            unique=[]
            for point in crossings:
                if not any(np.linalg.norm(point-other)<1e-9 for other in unique):unique.append(point)
            if len(unique)==2 and np.linalg.norm(unique[0]-unique[1])>1e-9:
                segments.append(np.array(unique))
    return segments
