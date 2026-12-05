"""Shared device-batched proposal, rejection and selection for robot resets."""
import torch


def reset_uniform(seeds, width, stream, round_index=0):
    """Stateless integer-hash RNG; no CPU generator or per-environment dispatch."""
    columns = torch.arange(width, device=seeds.device, dtype=torch.int64)
    values = (seeds[:, None] + columns * 104729 + stream + round_index * 15485863) & 0xFFFFFFFF
    for _ in range(3):
        values = ((values ^ (values >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    return (values ^ (values >> 16)).to(torch.float64).div_(4294967296.0).float()


def reset_candidate_is_new(roots, yaw, owners, rejected, rejected_valid):
    """Exclude only recorded failed draws, retaining the original RNG order.

    A few ulps cover batching differences in the camera-to-root transform;
    this is draw identity, not a physical clearance or spawn exclusion radius.
    """
    candidate = torch.cat((roots, yaw[:, None]), -1)
    previous = rejected[owners].to(candidate)
    scale = torch.maximum(candidate[:, None].abs(), previous.abs()).clamp_min(1.)
    same = ((candidate[:, None] - previous).abs()
            <= 4 * torch.finfo(candidate.dtype).eps * scale).all(-1)
    return ~(same & rejected_valid[owners]).any(-1)



def sample_radial_positions(center, direction, uniform, minimum, maximum):
    """Uniform radius in the supplied range; task adapters supply directions."""
    distance = minimum + uniform * (maximum-minimum)
    return center + distance[...,None]*direction


def sample_grid_positions(positions,uniform):
    """Uniform discrete map/range sampling on device, independent of task."""
    return positions[(uniform*len(positions)).long()]


def sample_yaws(uniform,minimum=-torch.pi,maximum=torch.pi):
    return minimum+uniform*(maximum-minimum)


def filter_pose_candidates(valid, poses, check, *, batch_size=128):
    """Every surviving proposal must pass the same mandatory safety callback."""
    owners, columns = torch.where(valid)
    accepted = torch.zeros_like(valid)
    for batch in torch.arange(len(owners),device=valid.device).split(batch_size):
        if not len(batch):
            continue
        row,col=owners[batch],columns[batch]
        accepted[row,col]=check(row,col,poses[row,col])
    return accepted


def select_pose_candidates(valid, priority=None):
    """Select only admitted poses; report exhaustion explicitly per owner."""
    if priority is None:
        priority=torch.arange(valid.shape[-1],device=valid.device,dtype=torch.float32).expand_as(valid)
    return priority.masked_fill(~valid,torch.inf).argmin(-1), valid.any(-1)


def rejection_sample_poses(seeds, propose, check, *, max_candidates, batch_size=64):
    """One batched rejection loop, reused by all task range adapters.

    propose(pending owners, round, count) returns poses and range constraints.
    check(owners, columns, poses) must perform geometric safety certification.
    """
    result=torch.zeros((len(seeds),4),device=seeds.device)
    pending=torch.arange(len(seeds),device=seeds.device)
    for round_index in range((max_candidates+batch_size-1)//batch_size):
        count=min(batch_size,max_candidates-round_index*batch_size)
        poses,valid=propose(pending,round_index,count)
        valid=filter_pose_candidates(valid,poses,
            lambda owners,cols,pose:check(pending[owners],cols,pose))
        selected,found=select_pose_candidates(valid)
        rows=torch.arange(len(pending),device=seeds.device)
        result[pending[found]]=poses[rows[found],selected[found]]
        pending=pending[~found]
        if not len(pending):
            break
    return result,pending
