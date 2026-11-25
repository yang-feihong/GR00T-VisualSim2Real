"""Two bounded scalar channels in one existing 32-bit spatial lookup.

Offline experimental representation for (outward-guard clearance, own-cavity
clearance). Pairing both jaws must happen BEFORE reduction over handle points;
separately reducing cavity channels would be an invalid geometry shortcut.
No production caller selects this representation until geometry/budget audits.
"""
import numpy as np
import warp as wp

PAIR_LOW = -.04
PAIR_HIGH = .04
PAIR_QUANTUM = (PAIR_HIGH-PAIR_LOW)/65535.
BRANCH_QUANTUM = 1.e-6
GRADIENT_LIMIT = 2.
PackedGradient = wp.types.vector(length=3, dtype=wp.uint32)


@wp.struct
class PairedField:
    values: wp.array3d(dtype=wp.uint32)
    gradients: wp.array3d(dtype=PackedGradient)
    lower: wp.vec3
    step: float
    cap: float
    inward_sign: float
    inward_limit: float
    forward_high: float


def pack_pair(first, second, *, low=PAIR_LOW, high=PAIR_HIGH):
    """Floor quantization, <=1.221um per scalar with the default distance band."""
    first, second = np.broadcast_arrays(first, second)
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError('Packed fields require finite values')
    if np.any(first < low) or np.any(second < low) or np.any(first > high) or np.any(second > high):
        raise ValueError('Explicitly bound fields before packing; silent clipping is unsafe')
    scale = 65535./(high-low)
    a = np.floor((np.asarray(first, dtype=np.float64)-low)*scale).astype(np.uint32)
    b = np.floor((np.asarray(second, dtype=np.float64)-low)*scale).astype(np.uint32)
    return np.minimum(a, 65535) | (np.minimum(b, 65535) << np.uint32(16))


def unpack_pair(values, *, low=PAIR_LOW, high=PAIR_HIGH):
    values = np.asarray(values, dtype=np.uint32)
    quantum = (high-low)/65535.
    return (low+(values & np.uint32(65535)).astype(np.float64)*quantum,
            low+(values >> np.uint32(16)).astype(np.float64)*quantum)


@wp.func
def decode_pair(value: wp.uint32):
    a = float(value & wp.uint32(65535))
    b = float(value >> wp.uint32(16))
    return wp.vec2(-.04+a*(.08/65535.), -.04+b*(.08/65535.))


@wp.func
def encode_pair(first: float, second: float):
    a = wp.uint32(wp.clamp(wp.floor((first+.04)*(65535./.08)), 0., 65535.))
    b = wp.uint32(wp.clamp(wp.floor((second+.04)*(65535./.08)), 0., 65535.))
    return a | (b << wp.uint32(16))


@wp.func
def prism_bound(field:PairedField,point:wp.vec3):
    # A point beyond the COMPLETE jaw's inward Z support is connected to the
    # inward source by a segment wholly beyond every physical triangle. This
    # is an exact known subset of own-jaw air, not an arbitrary extrapolation.
    value = -field.cap
    if field.inward_sign != 0.:
        value = wp.min(wp.min(point[0],field.forward_high-point[0]),
                       field.inward_sign*(point[2]-field.inward_limit))
    return value


@wp.func
def encode_scratch_pair(values:wp.vec3):
    packed=encode_pair(values[0],values[1])
    # The low bit of the cavity code records its analytic continuation. Mask
    # it off when decoding the number: numeric rounding remains downward.
    packed=packed & wp.uint32(4294901759)
    if values[2]>0.:
        packed=packed | wp.uint32(65536)
    return packed


@wp.func
def decode_scratch_pair(value:wp.uint32):
    flag=float((value >> wp.uint32(16)) & wp.uint32(1))
    number=decode_pair(value & wp.uint32(4294901759))
    return wp.vec3(number[0],number[1],flag)


@wp.func
def paired_node_bound(field: PairedField, point: wp.vec3):
    local = (point-field.lower)/field.step
    x = int(wp.round(local[0])); y = int(wp.round(local[1])); z = int(wp.round(local[2]))
    # cap is the old compatibility VALUE (margin+guard clearance). Outside
    # the grid, the guard channel must subtract that margin as well: the
    # expanded guard is 10mm closer than the original surface/domain padding.
    values = wp.vec2(field.cap-.01, -field.cap)
    full_domain=bool(z>=0 and z<field.values.shape[2])
    probe=point
    # Continue the SAME cached XY outline, never a global-tip halfspace.
    # Offline construction certifies this edge is beyond the complete body
    # and removes its artificial inward EDT cap. Only this Z edge is open.
    if field.inward_sign>0. and z>=field.values.shape[2]:
        z=field.values.shape[2]-1
        probe=wp.vec3(point[0],point[1],field.lower[2]+field.step*float(z))
    elif field.inward_sign<0. and z<0:
        z=0
        probe=wp.vec3(point[0],point[1],field.lower[2])
    if x >= 0 and y >= 0 and z >= 0 and x < field.values.shape[0] and y < field.values.shape[1] and z < field.values.shape[2]:
        node = field.lower+field.step*wp.vec3(float(x), float(y), float(z))
        reserve = wp.length(probe-node)+2.e-6
        cached = decode_pair(field.values[x, y, z])-wp.vec2(reserve)
        values[1]=cached[1]
        if full_domain:values[0]=cached[0]
    return wp.vec3(values[0],values[1],0.)


@wp.func
def encode_branch_value(value: float, branch: int):
    # Store the selected CSG branch in the low three integer lattice bits.
    # The extra complete cell subtraction keeps the value conservative even
    # after the positive branch code (0..4) and float32 rounding are added.
    cell = int(wp.floor(value/(8.e-6)))
    return float(cell*8-8+branch)*1.e-6


@wp.func
def decode_branch(value: float):
    return int(wp.round(value*1.e6)) & 7


@wp.func
def combine_paired_bound(fixed: wp.vec2, moving: wp.vec2, mouth: float):
    guard = fixed[0]; guard_branch = int(0)
    if moving[0] < guard:
        guard = moving[0]; guard_branch = 1
    cavity = fixed[1]; cavity_branch = int(2)
    if moving[1] < cavity:
        cavity = moving[1]; cavity_branch = 3
    if mouth < cavity:
        cavity = mouth; cavity_branch = 4
    value = guard; branch = guard_branch
    if cavity > guard:
        value = cavity; branch = cavity_branch
    return encode_branch_value(.01+value, branch)


@wp.func
def combine_paired_channels(fixed:wp.vec3,moving:wp.vec3,mouth:float):
    guard=fixed[0];gb=int(0)
    if moving[0]<guard:
        guard=moving[0];gb=1
    cavity=fixed[1];cb=int(2)
    if fixed[2]>0.:
        cb=5
    if moving[1]<cavity:
        cavity=moving[1];cb=3
        if moving[2]>0.:
            cb=6
    if mouth<cavity:
        cavity=mouth;cb=4
    branch=gb;value=guard
    if cavity>guard:
        value=cavity;branch=cb
    return encode_branch_value(.01+value,branch)


@wp.func
def combine_guard_local_channels(fixed:wp.vec3,moving:wp.vec3):
    # Carve each original added guard only with its OWN physical clamping-side
    # channel, then retain the union of both guarded bodies. An unrelated jaw
    # far from this point must not seal a transverse opening. Conversely, an
    # upper-jaw exemption can NEVER erase any lower-jaw exterior guard.
    f=fixed[0];fb=int(0)
    if fixed[1]>f:
        f=fixed[1];fb=2
    m=moving[0];mb=int(1)
    if moving[1]>m:
        m=moving[1];mb=3
    value=f;branch=fb
    if m<f:
        value=m;branch=mb
    return encode_branch_value(.01+value,branch)
