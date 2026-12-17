"""Continuous arm/body interval certificates on the existing collider boxes."""
import torch

from gr00t.rl.robot_control.motion_math import _quat_rotate, _yaw_from_wxyz
from gr00t.rl.robot_control.pose_collision import rotate_z
from gr00t.rl.robot_control.path_acceptance import INITIAL_CONTACT_GRACE_S


def curvature_padding(joint_delta, yaw_delta, radii, radius):
    """Bound a material point's deviation from its endpoint chord.

    For normalized interval time, J=sum(r_j*|dq_j|) bounds local arm travel.
    Including body yaw gives V=J+|dyaw|*(R+J), S=sum|dq|+|dyaw|.
    Differentiating each revolute Jacobian column gives ||p''|| <= 2*S*V;
    deviation from the endpoint chord is therefore <= ||p''||/8=S*V/4.
    Body XY is linear and contributes no second derivative. R bounds the
    interval's initial material radius; R+J bounds it during the interval.
    """
    yaw_delta = torch.atan2(yaw_delta.sin(), yaw_delta.cos())
    travel = (joint_delta.abs()*radii).sum(-1)
    angular = joint_delta.abs().sum(-1)+yaw_delta.abs()
    return angular*(travel+yaw_delta.abs()*(radius+travel))/4


def interval_boxes(first, last, padding):
    """Enclose endpoint material chords and their curvature tube in one OBB."""
    center = first.mean(-2)
    vectors = torch.stack((first[:, :, 4]-first[:, :, 0],
                           first[:, :, 2]-first[:, :, 0],
                           first[:, :, 1]-first[:, :, 0]), -1)
    axes = vectors/vectors.norm(dim=-2).clamp_min(1e-12)[..., None, :]
    local = torch.einsum('nbvi,nbij->nbvj', torch.cat((first, last), -2)-center[:, :, None], axes)
    low, high = local.amin(-2), local.amax(-2)
    center = center+(axes@((low+high)/2)[..., None]).squeeze(-1)
    half = (high-low)/2+padding[:, None, None]
    signs = first.new_tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)])
    return center[:, :, None]+torch.einsum('nbij,nbkj->nbki', axes, signs[None, None]*half[:, :, None])


_PAIR_ELEMENT_BUDGET = 4 * 1024 * 1024


def interval_recontact(pairs, separation=None):
    """Same boolean prefix predicate as cummax, without its int64 indices."""
    separation=pairs if separation is None else separation
    separated = separation[:, 0].clone()
    recontact = torch.zeros_like(separated)
    for index in range(1, pairs.shape[1]):
        recontact |= separated & ~pairs[:, index]
        separated |= separation[:, index]
    return recontact


class CoupledArmSweep:
    """Refine only uncertified intervals; keep margins and contact identities.

    First test one enclosure, then progressively finer subintervals only when needed.
    This tightens the swept-volume bound, never the requested safety distance.
    Selected trajectories additionally retain separation history within and
    between refined intervals. No simulation state or command is modified.
    """
    def __init__(self, model, roots, joints, ids, mask, departure, margin, dt):
        self.model, self.roots, self.joints = model, roots, joints
        self.ids, self.mask = ids, mask
        self.departure, self.margin, self.dt = departure, margin, float(dt)
        self.radii = model.joint_motion_radii[ids].to(roots)
        self.yaw = _yaw_from_wxyz(roots[:, 3:7])
        self.separated = departure.initial_pairs.clone()
        self.stats = dict(intervals=0, refined4=0, refined8=0)
        self.refinement_queries = torch.zeros(len(roots),device=roots.device,dtype=torch.int64)

    def world(self, owners, joints, poses):
        pieces = []
        signs = poses.new_tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)])
        for begin in range(0, len(owners), 1024):
            end = begin+1024
            rr = owners[begin:end]
            full = self.joints[rr].clone(); full[:, self.ids] = joints[begin:end]
            center, axes = self.model.local_boxes(full)
            center, axes = center.to(poses), axes.to(poses)
            corners = center[:, self.mask, None]+torch.einsum('nbij,bkj->nbki',
                axes[:, self.mask], signs[None]*self.model.half.to(poses)[self.mask, None])
            quat = self.roots[rr, None, None, 3:7].expand(*corners.shape[:-1], 4)
            corners = _quat_rotate(quat.reshape(-1,4), corners.reshape(-1,3)).reshape_as(corners)
            corners = rotate_z(corners, (poses[begin:end,2]-self.yaw[rr])[:, None, None])
            corners += torch.cat((poses[begin:end,:2], self.roots[rr,2:3]), -1)[:, None, None]
            pieces.append(corners)
        return torch.cat(pieces)

    def _certify(self, owners, joint0, joint1, pose0, pose1, first, last, times_s, inherited_pairs, *, retain_history=True):
        count = len(owners)
        accepted = torch.zeros(count, device=owners.device, dtype=torch.bool)
        rejected_at_pose = torch.zeros_like(accepted)
        pairs_out = strict_out = any_clear = local_recontact = None
        if retain_history:
            pairs_out = self.departure.initial_pairs.new_ones((count, self.departure.initial_pairs.shape[-1]))
            strict_out = accepted.clone()
            any_clear = pairs_out.clone(); local_recontact = ~pairs_out
        base = torch.cat((pose0[:,:2],self.roots[owners,2:3]),-1)
        radius = (first-base[:,None,None]).norm(dim=-1).amax((1,2))
        yaw_delta = torch.atan2((pose1[:,2]-pose0[:,2]).sin(), (pose1[:,2]-pose0[:,2]).cos())
        end = pose1.clone(); end[:,2] = pose0[:,2]+yaw_delta
        self.stats['intervals'] += count
        for factor in (1, 4, 8, 16, 32, 64):
            pending = torch.where(~accepted & ~rejected_at_pose)[0]
            if not len(pending):
                break
            if factor == 4:
                # A failing exact pose cannot be repaired by tightening an
                # interval enclosure. Reject it before expensive refinements.
                # This changes no margin or inherited-contact permission.
                point_chunk = max(1, min(64, _PAIR_ELEMENT_BUDGET//(3*max(1,self.departure.initial_pairs.shape[-1]))))
                for begin in range(0, len(pending), point_chunk):
                    take = pending[begin:begin+point_chunk]
                    rr = owners[take]
                    fractions = pose0.new_tensor([0., .5, 1.])
                    pp = torch.lerp(pose0[take,None], end[take,None], fractions[None,:,None])
                    qq = torch.lerp(joint0[take,None], joint1[take,None], fractions[None,:,None])
                    oo = rr[:,None].expand(-1,3).flatten()
                    world = self.world(oo, qq.flatten(0,1), pp.flatten(0,1))
                    exact_pairs, exact_strict, exact_separation = self.departure._query_with_separation(oo, world, self.margin)
                    exact_separation=exact_separation.reshape(len(take),3,-1)
                    exact_pairs = exact_pairs.reshape(len(take),3,-1)
                    exact_strict = exact_strict.reshape(len(take),3)
                    sample_times = times_s[take,None]+fractions[None]*self.dt
                    inherited = inherited_pairs[take,None] & (sample_times[:,:,None] < INITIAL_CONTACT_GRACE_S-1e-9)
                    unsafe = ~(exact_strict & (exact_pairs|inherited).all(-1)).all(-1)
                    rejected_at_pose[take] = unsafe
                    if retain_history:
                        bad = take[unsafe]
                        pairs_out[bad] = exact_pairs[unsafe].all(1)
                        strict_out[bad] = exact_strict[unsafe].all(1)
                        any_clear[bad] = exact_separation[unsafe].any(1)
                        local_recontact[bad] = interval_recontact(exact_pairs[unsafe],exact_separation[unsafe])
                pending = torch.where(~accepted & ~rejected_at_pose)[0]
                if not len(pending):
                    break
            if factor > 1:
                key='refined'+str(factor)
                self.stats[key] = self.stats.get(key,0)+len(pending)
                self.refinement_queries.index_add_(0,owners[pending],torch.ones_like(pending))
            pair_count = max(1, self.departure.initial_pairs.shape[-1])
            chunk = max(1, min(1024//factor, _PAIR_ELEMENT_BUDGET//(factor*pair_count)))
            for begin in range(0, len(pending), chunk):
                take = pending[begin:begin+chunk]
                rr = owners[take]
                fraction = torch.linspace(0, 1, factor+1, device=pose0.device, dtype=pose0.dtype)
                pp = torch.lerp(pose0[take,None], end[take,None], fraction[None,:,None])
                qq = torch.lerp(joint0[take,None], joint1[take,None], fraction[None,:,None])
                if factor == 1:
                    world = torch.stack((first[take], last[take]), 1)
                else:
                    oo = rr[:,None].expand(-1,factor+1).flatten()
                    world = self.world(oo, qq.flatten(0,1), pp.flatten(0,1)).reshape(
                        len(take), factor+1, *first.shape[1:])
                pad = curvature_padding(qq[:,1:]-qq[:,:-1], pp[:,1:,2]-pp[:,:-1,2],
                                         self.radii, radius[take,None])
                boxes = interval_boxes(world[:,:-1].flatten(0,1), world[:,1:].flatten(0,1), pad.flatten())
                oo = rr[:,None].expand(-1,factor).flatten()
                pairs, strict, separation = self.departure._query_with_separation(oo, boxes, self.margin)
                separation=separation.reshape(len(take),factor,-1)
                pairs = pairs.reshape(len(take), factor, -1)
                strict = strict.reshape(len(take), factor)
                times = times_s[take,None]+fraction[None,:-1]*self.dt
                inherited = (inherited_pairs[take,None]
                             & (times[:,:,None] < INITIAL_CONTACT_GRACE_S-1e-9))
                recontact = interval_recontact(pairs,separation)
                clear = (strict & (pairs|inherited).all(-1)).all(-1) & ~recontact.any(-1)
                accepted[take] = clear
                if retain_history:
                    pairs_out[take] = pairs.all(1); strict_out[take] = strict.all(1)
                    any_clear[take] = separation.any(1)
                    local_recontact[take] = recontact
        return accepted, pairs_out, strict_out, any_clear, local_recontact

    def check(self, owners, joint0, joint1, pose0, pose1, first, last, times_s,
              *, samples=None, block_start=None):
        inputs = (owners,joint0,joint1,pose0,pose1,first,last,times_s)
        if samples is None:
            # Bound the expanded candidate bank before indexing contact pairs.
            # Search consumes only acceptance, never selected-path history.
            accepted = torch.zeros(len(owners),device=owners.device,dtype=torch.bool)
            pair_count = max(1, self.departure.initial_pairs.shape[-1])
            chunk = max(1, min(1024, _PAIR_ELEMENT_BUDGET//pair_count))
            for begin in range(0, len(owners), chunk):
                selected = slice(begin,begin+chunk)
                accepted[selected] = self._certify(
                    *(value[selected] for value in inputs),
                    ~self.departure.initial_pairs[owners[selected]], retain_history=False)[0]
            return accepted
        accepted = torch.zeros(len(owners),device=owners.device,dtype=torch.bool)
        # Only the existing one-second departure window needs sequential
        # history. Later intervals are strict and remain one batched query.
        groups = ([torch.where(samples == block_start+offset)[0] for offset in range(16)]
                  if block_start*self.dt < INITIAL_CONTACT_GRACE_S
                  else [torch.arange(len(owners),device=owners.device)])
        for selected in groups:
            if not len(selected):
                continue
            rr = owners[selected]
            inherited = ~self.departure.initial_pairs[rr] & ~self.separated[rr]
            result,pairs,strict,any_clear,_ = self._certify(
                *(value[selected] for value in inputs),inherited)
            accepted[selected] = result
            tt = samples[selected]
            self.departure.record(rr,tt,pairs,strict,separations=any_clear & pairs)
            # Rows repeat only after the departure window, where all accepted
            # pairs are strictly clear and no further exemption can be granted.
            if block_start*self.dt < INITIAL_CONTACT_GRACE_S:
                self.separated[rr] |= any_clear
        return accepted
