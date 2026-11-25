"""Offline immutable-data export; never imported by the GPU planner.

Run as a module after updating the pinned upstream URDF/planner. Only robot
constants, the fixed RNG seed bank and spline derivative bases are exported.
No environment state, trajectory, objective or optimization is evaluated here.
"""

import json
from pathlib import Path

import numpy as np


def export():
    from legged_gym.utils.preset_planner import PresetPlanner
    from gr00t.rl.utils.b2z1_asset import ROBOT_RESOURCES

    planner = PresetPlanner(ROBOT_RESOURCES / 'urdf/b2z1_refined_gripper_collision.urdf',
                            speed=1.6, acceleration=4., payload_radius=.1)
    g = planner.geometry
    zero, half, pi = (g.native_local(angle) for angle in (0., np.pi/2, np.pi))
    const = (zero+pi)/2
    rng = np.random.default_rng(20261124)
    return dict(origins=g.native_origins.tolist(), axes=g.native_axes.tolist(),
                local_const=const.tolist(), local_cos=((zero-pi)/2).tolist(),
                local_sin=(half-const).tolist(), depths=g.depths.tolist(),
                radii=g.radii.tolist(), body=g.body.tolist(),
                lower=g.lower.tolist(), upper=g.upper.tolist(),
                random_seeds=[rng.normal(0.,[.3,.6,.8,.6,.25,.25]).tolist() for _ in range(3)],
                rate_basis=[basis.tolist() for basis in planner.rate_basis],
                grid=planner.grid.tolist(),
                source_commit='37f05e7682f6adaca3a9c4b36ee25837364eec07')


if __name__ == '__main__':
    Path(__file__).with_name('geometry.json').write_text(json.dumps(export(),separators=(',',':'))+'\n')
