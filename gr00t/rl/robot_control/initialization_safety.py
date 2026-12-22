"""Task-independent rigid-robot initialization and uninflated segment checks."""
import torch

from .kinematics import _axis_rotation
from .precision import planning_tensor
from .grid_segment_query import GridSegmentQuery
from .pose_collision import pose_collision_margin, ROUTE_SAMPLING_RESOLUTION_M


INITIALIZATION_CONTACT_LIMIT_N = 20.0


def initialization_margin(reference):
    return pose_collision_margin(reference, sampling_margin=ROUTE_SAMPLING_RESOLUTION_M/2)


def scene_segment_query(grid, device):
    queries = getattr(grid, '_segment_queries', None)
    if queries is None:
        queries = grid._segment_queries = {}
    key = str(device)
    if key not in queries:
        queries[key] = GridSegmentQuery(grid.occupied, grid.lower, grid.resolution, device)
    return queries[key]


class RobotInitializationSafety:
    """Cache one articulated snapshot per owner; test candidate poses in batches.

    room_clear follows (owners, world_corners, margin) -> per-part booleans.
    The caller supplies task scene adapters, never different safety thresholds.
    """
    def __init__(self, corners, room_clear, *, ground_z=None, nonfoot=None):
        self.local_corners = planning_tensor(corners)
        self._room_clear = room_clear
        self.ground_z, self.nonfoot = ground_z, nonfoot

    @classmethod
    def from_model(cls, model, joints, room_clear, **kwargs):
        center, axes = planning_tensor(model.local_boxes(joints))
        signs = center.new_tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
        corners = center[:,:,None] + torch.einsum(
            'rbij,bkj->rbki', axes, signs[None]*model.half.to(center)[:,None])
        return cls(corners, room_clear, **kwargs)

    def corners(self, roots, yaw, owners):
        roots, yaw = planning_tensor((roots, yaw))
        rotation = _axis_rotation(yaw, 2, roots.dtype)
        return torch.einsum('rij,rbkj->rbki', rotation, self.local_corners[owners]) + roots[:,None,None]

    def room_clear(self, roots, yaw, owners):
        world = self.corners(roots, yaw, owners)
        clear = self._room_clear(owners, world, initialization_margin(world)).all(-1)
        if self.ground_z is not None:
            lower = world[...,2].amin(-1)
            clear &= ~((lower < self.ground_z[owners,None]-.005) & self.nonfoot).any(-1)
        return clear & torch.isfinite(roots).all(-1) & torch.isfinite(yaw)


def supported_robot_clearance(model, state, room_clear, *, ground_z):
    """Certify measured 6-D root pose and measured joints, including roll/pitch."""
    from .motion_math import _quat_rotate
    center,axes=planning_tensor(model.local_boxes(state['dof_pos']))
    signs=center.new_tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    local=center[:,:,None]+torch.einsum('rbij,bkj->rbki',axes,signs[None]*model.half.to(center)[:,None])
    roots=planning_tensor(state['root_states'])
    world=_quat_rotate(roots[:,None,None,3:7].expand(*local.shape[:-1],4).reshape(-1,4),
        local.reshape(-1,3)).reshape_as(local)+roots[:,None,None,:3]
    rows=torch.arange(len(roots),device=roots.device)
    clear=room_clear(rows,world,initialization_margin(world)).all(-1)
    lower=world[...,2].amin(-1)
    clear &= ~((lower < ground_z[:,None]-.005)&model.nonfoot).any(-1)
    return clear & torch.isfinite(roots).all(-1)


def robot_contact_clear(state, body_names):
    """One initialization contact threshold shared by every task."""
    if 'contact_forces_w' not in state:
        raise ValueError('Robot initialization requires contact force evidence')
    body_names = state.get('contact_body_names', body_names)
    if len(body_names) != state['contact_forces_w'].shape[1]:
        raise ValueError('Initialization contact body names do not match force columns')
    nonfoot=[i for i,name in enumerate(body_names) if not name.lower().endswith('foot')]
    force=state['contact_forces_w'][:,nonfoot].norm(dim=-1).amax(-1)
    return force < INITIALIZATION_CONTACT_LIMIT_N
