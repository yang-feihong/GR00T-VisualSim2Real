"""Release an obstructed gripper without disturbing an already clear retry."""

from types import SimpleNamespace

import torch

from gr00t.rl.pick import drop_recovery


def test_retreat_only_moves_rows_without_enough_existing_clearance(monkeypatch):
    command = torch.tensor([[0., 0., .80], [0., 0., .789]])
    q = torch.tensor([[1., 0., 0., 0.]]).expand(2, -1)
    state = dict(ee_pos=command.clone(), root_states=torch.zeros(2, 13),
                 arm_joint_positions=torch.zeros(2, 6))
    geometry = SimpleNamespace(select=lambda owners: geometry)
    collision = SimpleNamespace(gripper_clearance=lambda scene, p, q, **kw: p[..., 2] - .79)
    monkeypatch.setattr(drop_recovery, 'validate_pick_pose_path',
                        lambda p, q, n, *a, **kw: (torch.ones_like(n, dtype=torch.bool), {}))
    path, physical, report = drop_recovery.plan_drop_retreat(
        state, command, q, torch.zeros(2), .02, limits=torch.tensor([[-3., 3.]] * 6),
        collision=collision, geometry=geometry,
    )
    assert report['recovery_retreat_found'].all()
    torch.testing.assert_close(report['recovery_retreat_selected_rise_m'], torch.tensor([0., .03]))
    torch.testing.assert_close(path[0][:, 0], command)
    torch.testing.assert_close(path[0][0], command[0].expand_as(path[0][0]))
    n = int(path[2][1])
    assert path[0][1, n - 1, 2] >= .81899
    assert (torch.diff(path[0][1, :n], dim=0).norm(dim=-1) / .02).max() <= .05001
