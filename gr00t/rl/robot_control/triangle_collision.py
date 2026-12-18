"""Passive triangle/OBB SAT queries, independent of task and simulator."""
from gr00t.rl.startup_timing import startup_phase

import torch
import warp as wp
import numpy as np

from gr00t.rl.robot_control.precision import planning_tensor, collision_tensor


@wp.func
def separated(axis: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, half: wp.vec3):
    radius = wp.dot(wp.abs(axis), half)
    pa, pb, pc = wp.dot(axis, a), wp.dot(axis, b), wp.dot(axis, c)
    return wp.min(pa, wp.min(pb, pc)) > radius or wp.max(pa, wp.max(pb, pc)) < -radius


@wp.func
def triangle_box(a: wp.vec3, b: wp.vec3, c: wp.vec3, half: wp.vec3):
    ex, ey, ez = wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 1.0, 0.0), wp.vec3(0.0, 0.0, 1.0)
    if separated(ex, a, b, c, half) or separated(ey, a, b, c, half) or separated(ez, a, b, c, half):
        return False
    if separated(wp.cross(b - a, c - a), a, b, c, half):
        return False
    for edge_id in range(3):
        edge = b - a
        if edge_id == 1:
            edge = c - b
        elif edge_id == 2:
            edge = a - c
        if (
            separated(wp.cross(edge, ex), a, b, c, half)
            or separated(wp.cross(edge, ey), a, b, c, half)
            or separated(wp.cross(edge, ez), a, b, c, half)
        ):
            return False
    return True


@wp.kernel
def boxes_clear(
    mesh: wp.uint64,
    centers: wp.array(dtype=wp.vec3),
    axes: wp.array2d(dtype=wp.vec3),
    halves: wp.array(dtype=wp.vec3),
    result: wp.array(dtype=wp.int32),
    ground: wp.array(dtype=wp.float32),
    floor_faces: wp.array(dtype=wp.int32),
    face_groups: wp.array(dtype=wp.int32),
    pair_result: wp.array2d(dtype=wp.int32),
):
    i = wp.tid()
    center, half = centers[i], halves[i]
    x, y, z = axes[i, 0], axes[i, 1], axes[i, 2]
    radius = wp.abs(x) * half[0] + wp.abs(y) * half[1] + wp.abs(z) * half[2]
    query = wp.mesh_query_aabb(mesh, center - radius, center + radius)
    face = int(0)
    while wp.mesh_query_aabb_next(query, face):
        p0 = wp.mesh_eval_position(mesh, face, 1.0, 0.0)
        p1 = wp.mesh_eval_position(mesh, face, 0.0, 1.0)
        p2 = wp.mesh_eval_position(mesh, face, 0.0, 0.0)
        normal = wp.cross(p1 - p0, p2 - p0)
        horizontal = wp.abs(normal[2]) >= 0.99 * wp.length(normal)
        if wp.max(p0[2], wp.max(p1[2], p2[2])) <= ground[i] + 0.005:
            if horizontal:
                continue
            # Authored floors include thin vertical skirts below the support
            # plane. They belong to ground support, rather than an obstacle.
            # Unlabelled faces, walls and raised steps retain their SAT checks.
            if floor_faces.shape[0] > 0:
                if floor_faces[face] != 0:
                    continue
        av = p0 - center
        bv = wp.mesh_eval_position(mesh, face, 0.0, 1.0) - center
        cv = wp.mesh_eval_position(mesh, face, 0.0, 0.0) - center
        a = wp.vec3(wp.dot(av, x), wp.dot(av, y), wp.dot(av, z))
        b = wp.vec3(wp.dot(bv, x), wp.dot(bv, y), wp.dot(bv, z))
        c = wp.vec3(wp.dot(cv, x), wp.dot(cv, y), wp.dot(cv, z))
        if triangle_box(a, b, c, half):
            result[i] = 0
            if pair_result.shape[1] > 0:
                pair_result[i, face_groups[face]] = 0
            else:
                break


class TriangleCollision:
    def __init__(self, triangles, device, *, indices=None, floor_faces=None,
                 face_groups=None, group_count=None, acceleration_cache=None):
        wp.init()
        self.device = torch.device(device)
        if indices is None and not torch.is_tensor(triangles):
            # Index equal float32 vertices without changing triangle order or
            # any coordinate. BVH surface and winding queries retain all faces.
            vertices = np.asarray(triangles, dtype=np.float32).reshape(-1, 3)
            triangles, indices = np.unique(vertices, axis=0, return_inverse=True)
            indices = indices.astype(np.int32)
        self.points = torch.as_tensor(
            triangles.reshape(-1, 3), device=device, dtype=torch.float32
        ).contiguous()
        if self.points.is_cuda:
            from gr00t.rl.robot_control.convex_margin_gpu import prepare
            prepare(self.points.device)
        self.indices = (torch.arange(len(self.points), device=device, dtype=torch.int32)
                        if indices is None else torch.as_tensor(indices, device=device, dtype=torch.int32).reshape(-1).contiguous())
        from gr00t.rl.scene.resources import release_idle_torch_cache
        release_idle_torch_cache(self.device)
        # Surface and solid queries share the same original triangle BVH.
        self._acceleration_cache = acceleration_cache
        self._mesh = self._create_mesh() if acceleration_cache is None else None
        self.floor_faces = torch.as_tensor(
            [] if floor_faces is None else floor_faces, device=device, dtype=torch.int32
        ).reshape(-1).contiguous()
        if self.floor_faces.numel() not in (0, self.indices.numel() // 3):
            raise ValueError("Floor mask must identify every mesh triangle")
        self.face_groups=torch.as_tensor([] if face_groups is None else face_groups,
            device=device,dtype=torch.int32).reshape(-1).contiguous()
        self.group_count=(0 if not self.face_groups.numel() else
            int(self.face_groups.max().item())+1) if group_count is None else int(group_count)
        if self.group_count and (self.face_groups.numel()!=self.indices.numel()//3
                or (self.face_groups<0).any() or (self.face_groups>=self.group_count).any()):
            raise ValueError('Every triangle must identify an authored collider')

    @startup_phase('geometry.warp_bvh_build')
    def _create_mesh(self):
        return wp.Mesh(points=wp.from_torch(self.points, dtype=wp.vec3),
                       indices=wp.from_torch(self.indices, dtype=wp.int32),
                       support_winding_number=True)

    @property
    def mesh(self):
        if self._acceleration_cache is not None:
            return self._acceleration_cache.get(self)
        return self._mesh

    def clear(self, corners, margin=0.02, ground_z=None, *, _pairs=False):
        """Exact triangle/OBB SAT for eight corners ordered x, y, z."""
        shape = corners.shape[:-2]
        corners = planning_tensor(corners.reshape(-1, 8, 3))
        center = corners.mean(-2).contiguous()
        vectors = torch.stack(
            [
                corners[:, 4] - corners[:, 0],
                corners[:, 2] - corners[:, 0],
                corners[:, 1] - corners[:, 0],
            ],
            1,
        )
        lengths = vectors.norm(dim=-1).clamp_min(1e-8)
        axes = (vectors / lengths[..., None]).contiguous()
        padding = torch.as_tensor(margin, device=self.device, dtype=lengths.dtype)
        if tuple(padding.shape) == tuple(shape) + (3,):
            # World-axis padding keeps horizontal gait sway independent from
            # vertical floor clearance, even for a pitched limb collider.
            padding = (axes.abs() * padding.reshape(-1, 1, 3)).sum(-1)
        elif tuple(padding.shape) == (3,):
            padding = (axes.abs() * padding[None, None]).sum(-1)
        elif padding.ndim:
            padding = padding.reshape(-1, 1)
        half = (lengths * 0.5 + padding).contiguous()
        ground = (
            torch.full((len(center),), -1e10, device=self.device)
            if ground_z is None
            else ground_z.reshape(-1).float().contiguous()
        )
        result = torch.ones(len(center), device=self.device, dtype=torch.int32)
        pairs=torch.ones((len(center),self.group_count if _pairs else 0),
                         device=self.device,dtype=torch.int32)
        kwargs = {}
        if self.device.type == "cuda":
            kwargs["stream"] = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        wp.launch(
            boxes_clear,
            dim=len(center),
            inputs=[
                self.mesh.id,
                wp.from_torch(collision_tensor(center), dtype=wp.vec3),
                wp.from_torch(collision_tensor(axes), dtype=wp.vec3),
                wp.from_torch(collision_tensor(half), dtype=wp.vec3),
                wp.from_torch(result),
                wp.from_torch(ground),
                wp.from_torch(self.floor_faces),
                wp.from_torch(self.face_groups),
                wp.from_torch(pairs),
            ],
            device=str(self.device),
            **kwargs,
        )
        return pairs.bool().reshape(*shape,self.group_count) if _pairs else result.bool().reshape(shape)

    def clear_distance_margin(self, corners, margin, ground_z=None, up=None, *, return_pairs=False):
        """Triangle/OBB separation with a horizontal disk and vertical margin.

        Work in mesh coordinates; ``up`` is world vertical in that frame.
        Triangle AABBs only select candidates. Rejection uses the original
        triangles and unexpanded robot boxes with a support-map certificate.
        """
        from gr00t.rl.robot_control.convex_margin import convex_margin_certificate
        shape = corners.shape[:-2]
        corners = planning_tensor(corners.reshape(-1, 8, 3))
        padding = torch.as_tensor(margin, device=corners.device, dtype=corners.dtype)
        if padding.shape != (3,) or not torch.equal(padding[:1], padding[1:2]):
            raise ValueError('Distance margin requires equal horizontal radii')
        if not torch.isfinite(padding).all() or (padding < 0).any():
            raise ValueError('Distance margins must be finite and nonnegative')
        vertical = (corners.new_tensor([0., 0., 1.]).expand(len(corners), 3)
                    if up is None else up.reshape(-1, 3).to(corners))
        vertical = vertical/vertical.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        extent = padding[0]*(1-vertical.square()).clamp_min(0).sqrt()+padding[2]*vertical.abs()
        lo, hi = corners.amin(1)-extent, corners.amax(1)+extent
        center = corners.mean(1)
        edges = torch.stack((corners[:,4]-corners[:,0],corners[:,2]-corners[:,0],
                             corners[:,1]-corners[:,0]), -1)
        length = edges.norm(dim=-2).clamp_min(1e-12)
        axes = edges/length[:,None]
        result = torch.ones(len(corners), device=corners.device, dtype=torch.bool)
        if return_pairs and not self.group_count:
            raise ValueError("Anonymous mesh has no authored collider identities")
        pairs = (torch.ones((len(corners), self.group_count),
                            device=corners.device, dtype=torch.bool) if return_pairs else None)
        ground = None if ground_z is None else ground_z.reshape(-1).to(corners)
        from gr00t.rl.robot_control.triangle_candidates import triangle_candidates
        for owner,face in triangle_candidates(self.mesh,lo,hi):
            tri = self.points[self.indices.reshape(-1,3)[face].long()].to(corners)
            keep = ((hi[owner]>=tri.amin(1)) & (lo[owner]<=tri.amax(1))).all(-1)
            if not return_pairs:keep &= result[owner]
            if ground is not None:
                up_batch = vertical[owner]
                normals = torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1)
                floor = (up_batch*normals).sum(-1).abs() >= .99*normals.norm(dim=-1)
                if self.floor_faces.numel():floor |= self.floor_faces[face].bool()
                top = torch.einsum('bvc,bc->bv',tri,up_batch).amax(-1)
                keep &= ~((top<=ground[owner]+.005)&floor)
            selected = torch.where(keep)[0]
            for first in range(0,len(selected),4096):
                take = selected[first:first+4096]
                rr,ff = owner[take],face[take]
                points = tri[take];origin = center[rr]
                aa,half,zz = axes[rr],length[rr]/2,vertical[rr]
                def support(ids,direction):
                    local = (aa[ids].transpose(-1,-2)@direction[...,None]).squeeze(-1)
                    robot = origin[ids]+(aa[ids]@(half[ids]*local.sign())[...,None]).squeeze(-1)
                    chosen = (points[ids]*direction[:,None]).sum(-1).argmin(-1)
                    obstacle = points[ids][torch.arange(len(ids),device=ids.device),chosen]
                    dv = (direction*zz[ids]).sum(-1,keepdim=True)
                    dh = direction-dv*zz[ids]
                    envelope = padding[0]*dh/dh.norm(dim=-1,keepdim=True).clamp_min(1e-30)+padding[2]*dv.sign()*zz[ids]
                    return robot-obstacle+envelope
                if corners.is_cuda:
                    from gr00t.rl.robot_control.convex_margin_gpu import triangle_certificates
                    safe,_ = triangle_certificates(origin,aa,half,points,zz,padding,max_iterations=64)
                else:
                    safe,_ = convex_margin_certificate(support,origin-points.mean(1),0.,max_iterations=64)
                result[rr[~safe]] = False
                if return_pairs:pairs[rr[~safe],self.face_groups[ff[~safe]].long()] = False
        return pairs.reshape(*shape, self.group_count) if return_pairs else result.reshape(shape)

    def clear_pairs(self,corners,margin=.02,ground_z=None):
        if not self.group_count:
            raise ValueError('Anonymous mesh has no authored collider identities')
        return self.clear(corners,margin,ground_z,_pairs=True)
