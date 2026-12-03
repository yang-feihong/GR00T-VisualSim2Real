"""Authored arm meshes and analytic primitives against finite frame boxes."""
from functools import lru_cache
import itertools
import numpy as np
import torch
from gr00t.rl.robot_control.convex_margin import convex_margin_certificate


@lru_cache(maxsize=4)
def read_arm_shapes(path):
    from pxr import Usd,UsdGeom,UsdPhysics
    from scipy.spatial import ConvexHull
    stage = Usd.Stage.Open(path)
    transforms = UsdGeom.XformCache()
    names = [f'link{i:02d}' for i in range(7)]+['gripperMover']
    shapes = []
    for body in stage.Traverse():
        if body.GetName() not in names:continue
        inv = transforms.GetLocalToWorldTransform(body).GetInverse()
        for prim in Usd.PrimRange(body,Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Gprim):continue
            parent, enabled = prim, False
            while parent and parent != body:
                if parent.HasAPI(UsdPhysics.CollisionAPI):
                    enabled = parent.GetAttribute('physics:collisionEnabled').Get() is not False
                    break
                parent = parent.GetParent()
            if not enabled:continue
            mat = np.asarray(transforms.GetLocalToWorldTransform(prim)*inv).T
            matrix,center = mat[:3,:3],mat[:3,3]
            shape = dict(body=names.index(body.GetName()),path=str(prim.GetPath()),
                         matrix=matrix.copy(),center=center.copy(),radius=0.,segment=np.zeros(3),radial=np.eye(3))
            if any(prim.IsA(c) for c in (UsdGeom.Capsule,UsdGeom.Cylinder,UsdGeom.Sphere)):
                cls = next(c for c in (UsdGeom.Capsule,UsdGeom.Cylinder,UsdGeom.Sphere) if prim.IsA(c))
                primitive = cls(prim)
                radius = float(primitive.GetRadiusAttr().Get())
                segment = np.zeros(3)
                # A capsule/sphere uses a ball; a cylinder uses a radial disk.
                radial = np.eye(3)
                if cls is not UsdGeom.Sphere:
                    axis = 'XYZ'.index(str(primitive.GetAxisAttr().Get()))
                    segment = matrix[:,axis]*float(primitive.GetHeightAttr().Get())/2
                    if cls is UsdGeom.Cylinder:
                        radial[axis,axis] = 0.
                extent = abs(segment)+radius*np.linalg.norm(matrix@radial,axis=1)
                shape.update(radius=radius,segment=segment,radial=radial,vertices=np.zeros((1,3)),
                             lower=center-extent,upper=center+extent)
            else:
                if prim.IsA(UsdGeom.Mesh):
                    vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float)
                elif prim.IsA(UsdGeom.Cube):
                    h = float(UsdGeom.Cube(prim).GetSizeAttr().Get())/2
                    vertices = np.array(list(itertools.product((-h,h),repeat=3)))
                else:
                    raise RuntimeError(f'Unsupported enabled arm collider: {prim.GetPath()} ({prim.GetTypeName()})')
                vertices = vertices@matrix.T+center
                vertices = vertices[ConvexHull(vertices).vertices]
                shape.update(vertices=vertices,lower=vertices.min(0),upper=vertices.max(0))
            shapes.append(shape)
    if not shapes:raise RuntimeError('No authored arm collision shapes')
    return shapes


class NativeArmWall:
    def __init__(self,path,device):
        shapes = read_arm_shapes(str(path));self.paths = [s['path'] for s in shapes]
        def field(key):return torch.tensor(np.stack([s[key] for s in shapes]),device=device,dtype=torch.float64)
        self.body = torch.tensor([s['body'] for s in shapes],device=device)
        self.center,self.matrix,self.radius,self.segment,self.radial = (field(k) for k in ('center','matrix','radius','segment','radial'))
        self.lower,self.upper = field('lower'),field('upper')
        width = max(len(s['vertices']) for s in shapes)
        self.vertices = field_vertices = self.center.new_zeros(len(shapes),width,3)
        self.vertex_mask = torch.zeros(len(shapes),width,device=device,dtype=torch.bool)
        for i,s in enumerate(shapes):
            field_vertices[i,:len(s['vertices'])] = self.center.new_tensor(s['vertices'])
            self.vertex_mask[i,:len(s['vertices'])] = True

    def clearance(self,poses,scene,rows,*,margin=.01):
        """Return threshold certificates, with no surrogate infinite walls.

        Far pairs use AABB lower bounds; only pairs within the requested margin
        need bounded support-map work. Unknown GJK queries fail closed.
        """
        from gr00t.rl.robot_control.planning_geometry import _quat_rotate
        from gr00t.rl.robot_control.convex_mesh_collision import OriginalMeshScene
        # The hand adapter reconstructs hand vertices for carrier queries. This
        # check already uses the authored full-arm shapes, so read the same
        # underlying scene without requiring the hand adapter's query API.
        while isinstance(scene,OriginalMeshScene) or hasattr(scene,'source'):
            scene = scene.scene if isinstance(scene,OriginalMeshScene) else scene.source
        frames = []
        unsupported = torch.zeros(len(rows),device=rows.device,dtype=torch.bool)
        # The extra static slot owns immutable task meshes that this clearance
        # query has never narrow-phased; it is not an imported rigid frame mesh.
        static_index = getattr(scene, 'static_body_index', None)
        # Imported frame meshes need a separate mesh narrow phase. Do not
        # silently treat them as empty just because this adapter handles boxes.
        for index,group in getattr(scene,'mesh_groups',()):
            if index == static_index or not group.geometries:
                continue
            unsupported |= (~scene.moving_with_panel[rows,index]) & (group.scene_indices[rows]>=0)
        for index,center,axes,half in scene.box_groups:
            if index == static_index:
                continue
            static = ~scene.moving_with_panel[rows,index]
            body = scene.body[rows,index,:7]
            world = body[:,None,:3]+_quat_rotate(body[:,None,3:7],center[rows])
            rotation = _quat_rotate(body[:,None,None,3:7],axes[rows].transpose(-1,-2)).transpose(-1,-2)
            frames.append((world,rotation,half[rows],static[:,None]&(half[rows].amin(-1)>0)))
        result = self.center.new_full((len(rows),),margin+.0001)
        result[unsupported] = -torch.inf
        if not frames:return result
        oc,oa,oh,enabled = (torch.cat([f[k] for f in frames],1) for k in range(4))
        for begin in range(0,len(rows),128):
            stop = begin+128
            pp = torch.stack([p[begin:stop] for p,r in poses],1)[:,self.body]
            rr = torch.stack([r[begin:stop] for p,r in poses],1)[:,self.body]
            c = (self.lower+self.upper)/2;h = (self.upper-self.lower)/2
            wc = pp+(rr@c[None,...,None]).squeeze(-1)
            wh = (rr.abs()@h[None,...,None]).squeeze(-1)
            oe = (oa[begin:stop].abs()@oh[begin:stop,...,None]).squeeze(-1)
            lower = ((wc[:,:,None]-oc[begin:stop,None]).abs()-wh[:,:,None]-oe[:,None]).clamp_min(0).norm(dim=-1)
            owner,shape,obstacle = torch.where((lower < margin+.000001)&enabled[begin:stop,None])
            for offset in range(0,len(owner),2048):
                oi,si,bi = (v[offset:offset+2048] for v in (owner,shape,obstacle))
                rotation,position = rr[oi,si],pp[oi,si]
                center,axes,half = oc[begin+oi,bi],oa[begin+oi,bi],oh[begin+oi,bi]
                def support(ids,direction):
                    s = si[ids];r = rotation[ids]
                    local = (r.transpose(-1,-2)@direction[...,None]).squeeze(-1)
                    score = (self.vertices[s]*local[:,None]).sum(-1).masked_fill(~self.vertex_mask[s],-torch.inf)
                    vertex = self.vertices[s,score.argmax(-1)]
                    radial_direction = (self.matrix[s].transpose(-1,-2)@local[...,None]).squeeze(-1)
                    radial_direction = (self.radial[s]@radial_direction[...,None]).squeeze(-1)
                    radial_direction = radial_direction/radial_direction.norm(dim=-1,keepdim=True).clamp_min(1e-30)
                    analytic = self.center[s]+self.segment[s]*torch.where((self.segment[s]*local).sum(-1,keepdim=True)>=0,1.,-1.)
                    analytic += (self.matrix[s]@(self.radius[s,None]*radial_direction)[...,None]).squeeze(-1)
                    vertex = torch.where(self.radius[s,None]>0,analytic,vertex)
                    a = position[ids]+(r@vertex[...,None]).squeeze(-1)
                    box_direction = (axes[ids].transpose(-1,-2)@(-direction)[...,None]).squeeze(-1)
                    b = center[ids]+(axes[ids]@(half[ids]*box_direction.sign())[...,None]).squeeze(-1)
                    return a-b
                safe,resolved = convex_margin_certificate(support,wc[oi,si]-center,margin)
                value = torch.where(safe,result.new_tensor(margin+.0001),result.new_tensor(0.))
                value = torch.where(resolved,value,-torch.inf)
                result.scatter_reduce_(0,begin+oi,value,reduce='amin')
        return result
