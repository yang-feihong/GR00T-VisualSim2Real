"""EE feedback must follow replaced Isaac Lab buffers, not the previous step."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


SOURCE = Path(__file__).resolve().parents[1] / (
    "third_party/visual_wholebody_lowlevel/legged_gym/envs/manip_loco/manip_loco.py"
)


def feedback_interface():
    tree = ast.parse(SOURCE.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    refresh = next(node for node in cls.body if getattr(node, "name", "") == "_refresh_ee_feedback")
    getter = next(node for node in cls.body if getattr(node, "name", "") == "get_control_state")
    assert isinstance(getter.body[1], ast.Expr)
    assert ast.unparse(getter.body[1]) == "self._refresh_ee_feedback()"
    # Exercise the production snapshot expressions without unrelated contact sensors.
    state = next(node for node in getter.body if isinstance(node, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "state" for t in node.targets))
    fields = {"root_states", "dof_pos", "dof_vel", "ee_pos", "ee_orn", "ee_vel"}
    selected = [(k, v) for k, v in zip(state.value.keys, state.value.values) if k.value in fields]
    getter.body = getter.body[:2] + [ast.Return(ast.Dict(
        keys=[k for k, _ in selected], values=[v for _, v in selected],
    ))]
    namespace = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[refresh, getter], type_ignores=[])),
                 str(SOURCE), "exec"), namespace)
    return type("FeedbackInterface", (), {name: namespace[name] for name in
                                          ("_refresh_ee_feedback", "get_control_state")})()


@pytest.mark.parametrize("velocity_property", [False, True])
def test_replaced_body_buffers_refresh_all_environments_and_preserve_snapshots(velocity_property):
    env = feedback_interface()
    env.gripper_body_name = "gripper_link"
    env.body_names_to_idx = {"gripper_link": 1}
    env.robot = SimpleNamespace(data=SimpleNamespace())
    snapshots = []
    for step in range(3):
        env.robot.data.body_state_w = torch.full((4, 2, 13), float(step))
        if velocity_property:
            env.robot.data.body_vel_w = torch.full((4, 2, 6), float(step))
        env.root_states = torch.full((4, 13), float(step))
        env.dof_pos = torch.full((4, 19), float(step))
        env.dof_vel = torch.full((4, 19), float(step))
        snapshots.append(env.get_control_state())
    for step, snapshot in enumerate(snapshots):
        assert len(snapshot) == 6
        for value in snapshot.values():
            assert torch.all(value == step)


def test_missing_body_invalidates_old_feedback():
    env = feedback_interface()
    env.gripper_body_name = "missing"
    env.body_names_to_idx = {}
    env.ee_pos = env.ee_orn = env.ee_vel = torch.ones(1)
    env._refresh_ee_feedback()
    assert env.ee_pos is env.ee_orn is env.ee_vel is None
