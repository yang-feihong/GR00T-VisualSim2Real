"""Offline own-jaw clamping-side air, paired at runtime by the fixed-size cache.

Nearest-inner Voronoi ownership alone fails well below a rotated upper jaw:
the closest physical point can belong to its drive underside. Use actual
physical visibility toward the inward opening instead. The actual lateral
opening and width-dependent foretip bound that space on the exterior sides.
This is cache preprocessing only, never an online ray or triangle loop.
"""
import numpy as np
import warp as wp


def contact_height_limits(triangles, ys, *, moving):
    """Exact Y-section extrema of the full-width inward-facing pad triangles.

    Fixed jaw uses the lowest floor; moving jaw the highest ceiling. This
    bounds the clamping side without extrapolating a single central section.
    Actual body visibility still resolves sloped pads and the connected rear.
    """
    t = np.asarray(triangles, dtype=np.float64)
    n = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])
    nz = n[:, 2]/np.maximum(np.linalg.norm(n, axis=1), 1.e-30)
    selected = t[nz < -.9] if moving else t[nz > .9]
    if not len(selected):
        raise ValueError('No correctly oriented full-width inward pad faces')
    low, high = selected[..., 1].min(), selected[..., 1].max()
    if high-low <= 2.e-7:
        raise ValueError('Contact pad has no lateral extent')
    a = selected[:, [0, 1, 2]].reshape(-1, 3)
    b = selected[:, [1, 2, 0]].reshape(-1, 3)
    dy = b[:, 1]-a[:, 1]
    values = []
    for y in np.clip(ys, low+1.e-7, high-1.e-7):
        active = (abs(dy) > 1.e-14) & ((a[:, 1]-y)*(b[:, 1]-y) <= 1.e-20)
        u = (y-a[active, 1])/dy[active]
        z = a[active, 2]+u*(b[active, 2]-a[active, 2])
        if not len(z):
            raise ValueError('Pad section is disconnected or missing at requested Y')
        values.append(z.max() if moving else z.min())
    return np.asarray(values), (float(low+1.e-7), float(high-1.e-7))


def contact_forward_limits(triangles, ys, lateral_bounds):
    """Actual foretip X at each Y, including the rounded full-width tip.

    A global maximum X would exempt exterior side-tip margin where the real
    finger ends earlier. This profile is baked into the SAME spatial cache.
    """
    t=np.asarray(triangles,dtype=np.float64)
    a=t[:,[0,1,2]].reshape(-1,3);b=t[:,[1,2,0]].reshape(-1,3)
    dy=b[:,1]-a[:,1];values=[]
    for y in np.clip(ys,*lateral_bounds):
        active=(abs(dy)>1.e-14)&((a[:,1]-y)*(b[:,1]-y)<=1.e-20)
        u=(y-a[active,1])/dy[active]
        x=a[active,0]+u*(b[active,0]-a[active,0])
        if not len(x):raise ValueError('Missing physical pad foretip section')
        values.append(x.max())
    return np.asarray(values)


@wp.kernel
def _own_air(mesh:wp.uint64,points:wp.array(dtype=wp.vec3),heights:wp.array(dtype=float),foretips:wp.array(dtype=float),
             ylow:float,yhigh:float,source_x:float,source_z:float,moving:int,
             check_height:int,
             result:wp.array(dtype=wp.int32)):
    i=wp.tid();p=points[i]
    good=bool(p[0]>=0. and p[0]<=foretips[i]+1.e-8)
    if check_height != 0:
        if moving != 0:
            good=good and p[2]<=heights[i]+1.e-8
        else:
            good=good and p[2]>=heights[i]-1.e-8
    if good:
        # The transverse opening has no side wall. Continue its actual edge
        # SECTION, not a flat floor or the central tip. The original opaque
        # body at that section still blocks roof/bottom/exterior-side rays.
        origin=wp.vec3(p[0],wp.clamp(p[1],ylow,yhigh),p[2])
        visible=bool(False)
        # A wrapped rear wall can be hidden by its drive toe from one source.
        # Multiple inward sources complete that air without extending through
        # the outer side: all sources remain on the same bounded opening line.
        for j in range(3):
            # The source must respect THIS Y section too. A source beyond a
            # rounded side tip can see an outside roof/bottom point by going
            # around the tip, falsely labeling its 10mm margin as inner air.
            target=wp.vec3((foretips[i]-1.e-6)*(1.-.25*float(j)),origin[1],source_z)
            delta=target-origin;length=wp.length(delta)
            if length<=2.e-6:
                visible=True
            else:
                direction=delta/length
                hit=wp.mesh_query_ray(mesh,origin+direction*1.e-6,direction,length-2.e-6)
                if not hit.result:
                    visible=True
        good=visible
    result[i]=wp.int32(good)


class OwnClampAir:
    def __init__(self, full_triangles, lateral_bounds, *, moving, source_x, device='cpu'):
        t=np.asarray(full_triangles,np.float32).reshape(-1,3,3)
        self.points=wp.array(t.reshape(-1,3),dtype=wp.vec3,device=device)
        self.indices=wp.array(np.arange(t.size//3,dtype=np.int32),dtype=wp.int32,device=device)
        self.mesh=wp.Mesh(self.points,self.indices);self.device=device
        self.bounds=lateral_bounds;self.moving=int(moving);self.source_x=float(source_x)
        self.source_z=float(t[...,2].min()-.032 if moving else t[...,2].max()+.032)

    def contains(self, points, height_limits=None, forward_limits=None):
        p=np.asarray(points,np.float32).reshape(-1,3)
        check_height=int(height_limits is not None)
        height=np.zeros(len(p),np.float32) if height_limits is None else np.asarray(height_limits,np.float32)
        if len(height)!=len(p):raise ValueError('Each offline probe requires its full-width height bound')
        fore=np.full(len(p),self.source_x,dtype=np.float32) if forward_limits is None else np.asarray(forward_limits,np.float32)
        if len(fore)!=len(p):raise ValueError('Each offline probe requires its actual foretip limit')
        result=wp.empty(len(p),dtype=wp.int32,device=self.device)
        wp.launch(_own_air,dim=len(p),inputs=[self.mesh.id,wp.array(p,dtype=wp.vec3,device=self.device),
            wp.array(height,device=self.device),wp.array(fore,device=self.device),*self.bounds,self.source_x,self.source_z,self.moving,check_height,result],device=self.device)
        return result.numpy().astype(bool)


def clamp_air_node_values(protected, step, *, moving, cap=.03, classification_reserve_m=0.):
    """Signed lower bounds for a mask extruded ONLY beyond its inward Z edge.

    The inward grid boundary must lie beyond the complete body's Z support.
    There the cavity has only its cached XY outline: continuing that exact
    outline cannot bypass rounded tips or lateral limits. All other grid
    boundaries remain closed. Padding by cap makes clipping independent of
    the temporary array boundary; no additional runtime lookup is needed.
    """
    from scipy.ndimage import distance_transform_edt
    protected=np.asarray(protected,dtype=bool)
    if protected.ndim!=3 or step<=0 or cap<=0 or classification_reserve_m<0:
        raise ValueError('A 3D mask and positive step/cap are required')
    reach=int(np.ceil(cap/step))+2
    widths=((1,1),(1,1),(reach,1) if moving else (1,reach))
    extended=np.pad(protected,widths,mode='edge')
    extended[0]=False;extended[-1]=False
    extended[:,0]=False;extended[:,-1]=False
    if moving:extended[:,:,-1]=False
    else:extended[:,:,0]=False
    region=(slice(1,-1),slice(1,-1),slice(reach,-1) if moving else slice(1,-reach))
    positive=distance_transform_edt(extended)[region]*step-np.sqrt(3.)*step*.5
    negative=-distance_transform_edt(~extended)[region]*step
    return np.clip(np.where(protected,positive,negative)-classification_reserve_m,-cap,cap).astype(np.float32)
