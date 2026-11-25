"""Geometry-only preparation of the bounded two-jaw outward guard fields.

This loader is not selected by the planner until geometry audits pass. Current
side-portal masks are NOT accepted: actual-asset exterior/target audits fail.
It has
no dependency on experiments, seed IDs, old inner-wall labels, or report files.
Mesh/ray work happens on an immutable asset cache miss, never per trajectory.
"""
import hashlib
from pathlib import Path

import numpy as np
import warp as wp
from scipy.spatial import ConvexHull

from gr00t.rl.auto_open import gripper_clamp_space, gripper_outward_guard_field
from gr00t.rl.auto_open.gripper_clearance_field import (
    FIELD_STEP_M, FIELD_CAP_M, _atomic_npz)
from gr00t.rl.auto_open.gripper_clamp_space import (
    OwnClampAir, contact_height_limits, contact_forward_limits, clamp_air_node_values)
from gr00t.rl.auto_open.gripper_outward_guard_field import (
    cubes_inside_convex_parts, added_guard_mask, guard_node_values, guard_domain_padding)
from gr00t.rl.auto_open.gripper_paired_field_codec import PairedField, PackedGradient, pack_pair
from gr00t.rl.auto_open.gripper_channel_voronoi import _robust_closest


@wp.kernel
def _surface_distance(mesh:wp.uint64, points:wp.array(dtype=wp.vec3),
                      cap:float, result:wp.array(dtype=float)):
    i=wp.tid()
    distance,nearest,face=_robust_closest(mesh,points[i],cap)
    result[i]=distance


def convex_part_triangles(parts):
    """Original convex collision surfaces with outward winding, including seams."""
    triangles=[]
    for part in parts:
        hull=ConvexHull(part)
        t=part[hull.simplices].copy()
        n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
        reverse=(n*hull.equations[:,:3]).sum(1)<0
        t[reverse]=t[reverse][:,[0,2,1]]
        triangles.append(t)
    return np.concatenate(triangles)


def build_paired_field(parts, pad_triangles, *, moving, device='cpu'):
    """Build one rigid field; runtime MUST retain both bodies' guarded exteriors.

    First channel: signed distance to the complete padded original body guard.
    Second: the bounded clamping-side space UNION original solids. Extending
    that auxiliary cavity distance through the body prevents a fictitious
    boundary on the contact wall. This never removes the independent original
    signed collision checks. Guard removal inside the physical body remains
    separate from accepting a physical penetration.
    """
    parts=[np.asarray(p,np.float64)for p in parts]
    pad=np.asarray(pad_triangles,np.float64)
    vertices=np.concatenate(parts);triangles=convex_part_triangles(parts)
    step=FIELD_STEP_M;cap=FIELD_CAP_M
    lower=vertices.min(0)-(cap+2*step)
    high=vertices.max(0)+(cap+2*step)
    shape=tuple((np.ceil((high-lower)/step).astype(int)+1).tolist())
    count=int(np.prod(shape))
    ys=lower[1]+np.arange(shape[1])*step
    heights,lateral=contact_height_limits(pad,ys,moving=moving)
    fore=contact_forward_limits(pad,ys,lateral)
    air=OwnClampAir(triangles,lateral,moving=moving,
                    source_x=float(vertices[:,0].max()+step),device=device)
    points=wp.array(triangles.astype(np.float32).reshape(-1,3),dtype=wp.vec3,device=device)
    indices=wp.array(np.arange(triangles.size//3,dtype=np.int32),dtype=int,device=device)
    mesh=wp.Mesh(points,indices)
    unsigned=np.empty(count,np.float32)
    protected=np.empty(count,bool)
    solid=np.empty(count,bool)
    physical=np.empty(count,bool)
    for begin in range(0,count,262144):
        end=min(count,begin+262144)
        idx=np.column_stack(np.unravel_index(np.arange(begin,end),shape))
        probes=lower+idx*step
        array=wp.array(probes.astype(np.float32),dtype=wp.vec3,device=device)
        distance=wp.empty(len(probes),dtype=float,device=device)
        wp.launch(_surface_distance,dim=len(probes),inputs=[mesh.id,array,cap,distance],device=device)
        unsigned[begin:end]=distance.numpy()
        solid[begin:end]=cubes_inside_convex_parts(probes,parts,step*.5)
        physical[begin:end]=cubes_inside_convex_parts(probes,parts,0.)
        protected[begin:end]=air.contains(probes,forward_limits=fore[idx[:,1]])
    solid=solid.reshape(shape)
    protected=protected.reshape(shape)|physical.reshape(shape)
    guard=added_guard_mask(unsigned.reshape(shape),np.zeros(shape,bool),solid,step)
    padding=guard_domain_padding(guard,step)
    first=guard_node_values(guard,step)-.01
    # A separate half diagonal reserves the centre-label boundary uncertainty;
    # nearest-node subtraction and complete-handle cover still run unchanged.
    # Continuous CAD ownership at mixed boundary cells requires its own audit.
    second=clamp_air_node_values(protected,step,moving=moving,cap=cap,
                                 classification_reserve_m=np.sqrt(3.)*step*.5)
    first_gradient=np.stack(np.gradient(first,step),-1)
    second_gradient=np.stack(np.gradient(second,step),-1)
    gradient_max=max(float(abs(first_gradient).max()),float(abs(second_gradient).max()))
    if gradient_max>2.:
        raise ValueError(f'Gradient packing range exceeded: {gradient_max}')
    # The continued edge is beyond every original body point and every ray
    # source, where the own-space mask depends only on its cached XY outline.
    edge=lower[2] if moving else lower[2]+(shape[2]-1)*step
    support=vertices[:,2].min()if moving else vertices[:,2].max()
    if (edge-support)*(-1. if moving else 1.)<cap:
        raise ValueError('Inward continuation edge must lie beyond complete body support')
    fingerprint=hashlib.sha256(Path(__file__).read_bytes()+
        Path(gripper_clamp_space.__file__).read_bytes()+
        Path(gripper_outward_guard_field.__file__).read_bytes()).hexdigest()
    return dict(source_fingerprint=np.array(fingerprint),values=pack_pair(first,second),
                gradients=pack_pair(first_gradient,second_gradient,low=-2.,high=2.),
                lower=lower,guard=guard,protected=protected,
                guard_distance=first,cavity_distance=second,fully_inside_solid=solid,
                inward_sign=np.array(-1. if moving else 1.),
                inward_limit=np.array(support),forward_high=np.array(vertices[:,0].max()+step),
                minimum_guard_domain_padding_m=np.array(padding),
                height_limits_y=heights,forward_limits_y=fore)


def paired_clearance_fields(model):
    """Cache and load fields solely from the original model collision geometry."""
    if hasattr(model,'_paired_clearance_fields'):
        return model._paired_clearance_fields
    from gr00t.rl.apps.runtime_cache import derived_cache_directory
    result=[]
    code=b''.join(Path(m.__file__).read_bytes()for m in
                  (gripper_clamp_space,gripper_outward_guard_field))
    code+=Path(__file__).read_bytes()
    for side,name in enumerate(('fixed','moving')):
        parts=[p.detach().cpu().numpy()for p in getattr(model,name+'_parts')]
        pad=getattr(model,name+'_triangles').detach().cpu().numpy()
        identity=hashlib.sha256(b'paired-original-guard-v1'+code)
        identity.update(repr((FIELD_STEP_M,FIELD_CAP_M,side)).encode())
        for array in [*parts,pad]:
            identity.update(str(array.shape).encode())
            identity.update(np.ascontiguousarray(array,dtype=np.float64).tobytes())
        path=derived_cache_directory('gripper_paired_guard')/(identity.hexdigest()+'.npz')
        if not path.exists():
            payload=build_paired_field(parts,pad,moving=bool(side),device=str(model.device))
            _atomic_npz(path,**payload)
        with np.load(path,allow_pickle=False)as data:
            field=PairedField()
            field.values=wp.array(data['values'],dtype=wp.uint32,device=str(model.device))
            field.gradients=wp.array(data['gradients'],dtype=PackedGradient,device=str(model.device))
            field.lower=wp.vec3(*data['lower'].tolist())
            field.step=FIELD_STEP_M;field.cap=FIELD_CAP_M
            field.inward_sign=float(data['inward_sign'])
            field.inward_limit=float(data['inward_limit'])
            field.forward_high=float(data['forward_high'])
        result.append(field)
    model._paired_clearance_fields=tuple(result)
    return model._paired_clearance_fields
