"""Geometric intersection witnesses, independent of FCL contact point heuristics."""
import numpy as np


def triangle_intersection_points(a, b, tolerance=1e-8):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float);eps=float(tolerance)
    if a.shape!=(3,3) or b.shape!=(3,3) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('expected_two_finite_3d_triangles')
    na=np.cross(a[1]-a[0],a[2]-a[0]);nb=np.cross(b[1]-b[0],b[2]-b[0])
    la=np.linalg.norm(na);lb=np.linalg.norm(nb)
    if min(la,lb)<=eps*eps:return np.empty((0,3))
    na/=la;nb/=lb;da=(a-b[0])@nb;db=(b-a[0])@na
    if da.min()>eps or da.max()<-eps or db.min()>eps or db.max()<-eps:return np.empty((0,3))
    points=[]
    if max(np.abs(da).max(),np.abs(db).max())<=eps:
        dims=[i for i in range(3) if i!=int(np.argmax(np.abs(nb)))];polygon=[p.copy() for p in a]
        cross=lambda x,y:x[0]*y[1]-x[1]*y[0]
        orientation=1. if cross(b[1,dims]-b[0,dims],b[2,dims]-b[0,dims])>=0 else -1.
        for i in range(3):
            if not polygon:break
            start=b[i,dims];edge=b[(i+1)%3,dims]-start;bound=eps*np.linalg.norm(edge);result=[]
            for j,p in enumerate(polygon):
                q=polygon[(j+1)%len(polygon)];dp=orientation*cross(edge,p[dims]-start);dq=orientation*cross(edge,q[dims]-start)
                pin=dp>=-bound;qin=dq>=-bound
                if pin:result.append(p)
                if pin!=qin and abs(dp-dq)>1e-30:result.append(p+(q-p)*(dp/(dp-dq)))
            polygon=result
        points=polygon
    else:
        def inside(p,triangle,normal):
            for i in range(3):
                edge=triangle[(i+1)%3]-triangle[i]
                if np.dot(np.cross(edge,p-triangle[i]),normal)<-eps*np.linalg.norm(edge):return False
            return True
        for triangle,other,normal,distances in ((a,b,nb,da),(b,a,na,db)):
            for i,p in enumerate(triangle):
                q=triangle[(i+1)%3];dp=distances[i];dq=distances[(i+1)%3]
                if abs(dp)<=eps and inside(p,other,normal):points.append(p)
                if dp*dq<0 and abs(dp-dq)>1e-30:
                    point=p+(q-p)*(dp/(dp-dq))
                    if inside(point,other,normal):points.append(point)
    unique=[]
    for p in points:
        if not any(np.linalg.norm(p-q)<=eps for q in unique):unique.append(np.asarray(p))
    return np.asarray(unique,dtype=float).reshape(-1,3)


def fcl_triangle_witnesses(contacts, moving_points, moving_faces, fixed_points, fixed_faces):
    """Use FCL triangle IDs, but compute points on both actual surfaces."""
    points=[];verified=0;unverified=0
    for contact in contacts:
        i,j=int(contact.b1),int(contact.b2)
        if not (0<=i<len(moving_faces) and 0<=j<len(fixed_faces)):
            unverified+=1;continue
        witness=triangle_intersection_points(moving_points[moving_faces[i]],fixed_points[fixed_faces[j]])
        if not len(witness):unverified+=1;continue
        verified+=1
        for p in witness:
            if not any(np.linalg.norm(p-q)<1e-8 for q in points):points.append(p)
    return np.asarray(points,dtype=float).reshape(-1,3),verified,unverified
