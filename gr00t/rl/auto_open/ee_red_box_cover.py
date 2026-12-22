"""Load the verified conservative 2cm exterior red-volume cuboid atlas.

The atlas covers the moving-jaw angle bins, excludes the physical root/back
and protected aperture, and uses the reviewed 90-degree tip boundary. It is
registered against the actual immutable collision CAD before any query.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

ASSETS = Path(__file__).with_name('assets')
# CAD shape is immutable, but the model's TCP and jaw pivot are recovered from
# separately quantized simulator body poses. Keep shape validation strict;
# allow 0.1 mm or the source pose quantization bound, and cover the actual error.
CAD_SHAPE_TOLERANCE_M = 2e-5
FRAME_REGISTRATION_TOLERANCE_M = 1e-4


@dataclass
class BoxCover:
    points: torch.Tensor
    halves: torch.Tensor
    weights: torch.Tensor
    local_axes: list
    angle_low: float
    angle_step: float
    stats: dict

    def select_boxes(self, angles):
        idx = ((angles-self.angle_low)/self.angle_step).floor().long()
        if ((idx < 0) | (idx >= len(self.points))).any():
            raise ValueError('Aperture outside covered interval')
        return self.points[idx], self.weights[idx], self.halves[idx]


def build_box_cover(model):
    cached = getattr(model, '_ee_red_box_cover', None)
    if cached is not None:
        return cached
    fixed = np.concatenate([p.detach().cpu().double().numpy() for p in model.fixed_parts])
    moving = np.concatenate([p.detach().cpu().double().numpy() for p in model.moving_parts])
    pivot = model.pivot.detach().cpu().double().numpy()
    q = model.moving_q.detach().cpu().double().numpy()
    closed = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix() @ Rotation.from_rotvec([0, -float(model.reference_angle), 0]).as_matrix()
    with np.load(ASSETS/'ee_red_reference.npz', allow_pickle=False) as reference:
        target = reference['fixed']
        if fixed.shape != target.shape or moving.shape != reference['moving'].shape:
            raise ValueError('Gripper collision CAD does not match the red-volume atlas: '
                             f'fixed vertices {fixed.shape} vs {target.shape}, '
                             f'moving vertices {moving.shape} vs {reference["moving"].shape}')
        u, _, vh = np.linalg.svd((fixed-fixed.mean(0)).T @ (target-target.mean(0)))
        alignment = vh.T @ u.T
        if np.linalg.det(alignment) < 0:
            vh[-1] *= -1
            alignment = vh.T @ u.T
        translation = target.mean(0)-fixed.mean(0) @ alignment.T
        aligned = fixed @ alignment.T+translation
        # Compare each immutable part independently of body-pose translation.
        # A displaced/deformed vertex must not be mistaken for frame roundoff.
        offset = 0
        shape_error = 0.
        for part in model.fixed_parts:
            end = offset+len(part)
            actual_part, expected_part = aligned[offset:end], target[offset:end]
            shape_error = max(shape_error, np.linalg.norm(
                (actual_part-actual_part.mean(0))-
                (expected_part-expected_part.mean(0)), axis=-1).max())
            offset = end
        moving_error = np.linalg.norm(moving-reference['moving'], axis=-1).max()
        fixed_error = np.linalg.norm(aligned-target, axis=-1).max()
        pivot_error = np.linalg.norm(pivot @ alignment.T+translation-reference['pivot'])
        angular_error = np.linalg.norm(alignment @ closed-reference['closed'], ord=2)
        rotation_displacement = angular_error*np.linalg.norm(moving, axis=-1).max()
        error = max(fixed_error, pivot_error+rotation_displacement+moving_error)
        source_roundoff = float(getattr(model, 'frame_registration_uncertainty_m', 0.))
        if not np.isfinite(source_roundoff) or source_roundoff < 0:
            raise ValueError('Invalid source frame registration uncertainty')
        registration_limit = max(FRAME_REGISTRATION_TOLERANCE_M, source_roundoff)
        if (max(shape_error, moving_error) >= CAD_SHAPE_TOLERANCE_M
                or error >= registration_limit):
            raise ValueError('Gripper collision CAD does not match the red-volume atlas: '
                             f'shape error {max(shape_error, moving_error):.9g} m '
                             f'(limit {CAD_SHAPE_TOLERANCE_M:g}), registration error '
                             f'{error:.9g} m (limit {registration_limit:g})')
        root = float(target[:, 0].min())
    import json
    with np.load(ASSETS/'ee_red_cuboids.npz', allow_pickle=False) as data:
        meta = json.loads(str(data['meta']))
        points, half, weights = (data[k].copy() for k in ('points', 'halves', 'weights'))
    # The confirmed drawing asset already records its physical root boundary.
    # Do not recrop that asset using the smaller registration-reference subset.
    root = float(meta.get('root_back_local_x_m', root))
    # Exclude the back in the physical hand frame, before TCP registration.
    low = np.maximum(points[..., 0]-half[..., 0], root)
    high = points[..., 0]+half[..., 0]
    alive = (weights > 0) & (high > low)
    points[..., 0] = (low+high)/2
    half[..., 0] = np.maximum((high-low)/2, 0.)
    weights = np.where(alive, weights, 0.)
    half = np.where(alive[..., None], half, 0.)
    points = (points-translation) @ alignment
    axes = Rotation.from_matrix(alignment.T).as_quat()[[3, 0, 1, 2]].tolist()
    half = half+(error+2e-6)*(weights > 0)[..., None]
    device = model.pivot.device
    stats = dict(meta['stats'], rigid_frame_reuse=True, alignment_error_m=float(error),
                 cad_shape_error_m=float(max(shape_error, moving_error)),
                 registration_tolerance_m=registration_limit,
                 source_pose_quantization_bound_m=source_roundoff,
                 joint_exemption=True, exemption_mode='joint_euclidean',
                 packing=meta['packing'], cuboid_counts=meta['cuboid_counts'])
    result = BoxCover(torch.tensor(points, device=device, dtype=torch.float32),
                      torch.tensor(half, device=device, dtype=torch.float32),
                      torch.tensor(weights, device=device), axes,
                      meta['angle_low'], meta['angle_step'], stats)
    model._ee_red_box_cover = result
    return result
