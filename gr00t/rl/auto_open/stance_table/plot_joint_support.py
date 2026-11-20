"""Draw intact feasible stance tuples as XY anchors with heading arrows."""
import numpy as np


def draw_joint_support(ax, points, *, stage, arrow_length_m=.034):
    """Preserve every feasible yaw at each XY; arrows show robot forward.

    Approach alpha=0 faces -X, and positive alpha faces toward normalized +Y.
    Gap yaw is measured directly from +X toward +Y. These are the production
    coordinate mappings, not interchangeable angle conventions.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if stage not in ('approach', 'gap'):
        raise ValueError('Unknown stance coordinate convention')
    if not np.isfinite(points).all():
        raise ValueError('Only finite certified joint tuples can be plotted')
    if len(points):
        xy = np.unique(points[:, :2], axis=0)
        ax.scatter(xy[:, 0], xy[:, 1], s=8, color='#263747', zorder=3)
        angle = np.deg2rad(points[:, 2])
        u = np.cos(angle) * (-1 if stage == 'approach' else 1)
        v = np.sin(angle)
        ax.quiver(points[:, 0], points[:, 1], arrow_length_m*u, arrow_length_m*v,
                  angles='xy', scale_units='xy', scale=1, pivot='tail',
                  color='#176eaa', width=.003, headwidth=3.4, headlength=4.3,
                  headaxislength=3.8, alpha=.75, zorder=2)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
    ax.grid(alpha=.15)
    return len(points)
