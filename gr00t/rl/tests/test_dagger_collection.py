"""Behavioral checks for the shared model/expert execution boundary."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gr00t.rl.data_collection.dagger import DaggerHooks, DaggerSession, apply_target, physical_state
from gr00t.rl.task_runtime import BatchedTaskLoop

POSE = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.3, 0.0, 0.0]


def target():
    return dict(
        base_velocity=[0.1, 0.0, 0.0],
        base_enabled=True,
        arm_mode="hold",
        gripper_position=0.4,
        complete=False,
        blocked=False,
    )


def chunk(sequence=1, source_step=0, length=50):
    return dict(
        epoch=1,
        sequence=sequence,
        source_step=source_step,
        dt=0.02,
        targets=[target() for _ in range(length)],
    )


class Worker:
    def __init__(self, client, *, execution_clock=None):
        self.client, self.latest, self.submissions, self.closed = client, None, [], False
        self.execution_clock = execution_clock
        self.confirmations = []

    def executed(self, sequence, index):
        self.confirmations.append((sequence, index))

    def submit_latest(self, observation):
        self.submissions.append(deepcopy(observation))

    def pop_latest(self):
        value, self.latest = self.latest, None
        return value

    def close(self):
        self.closed = True


def setup(monkeypatch, tmp_path, mode="RTC", model_seconds=10.0, hooks=None,
          session_class=DaggerSession, **session_options):
    from gr00t.rl.data_collection.schema import B2_JOINT_NAMES

    monkeypatch.setattr("gr00t.rl.data_collection.dagger_async.AsyncModelClient", Worker)
    names = [f"joint{i}" for i in range(1, 7)] + list(B2_JOINT_NAMES) + ["gripper"]
    env = SimpleNamespace(
        dt=0.02,
        device="cpu",
        num_envs=1,
        num_actions=18,
        dof_names=names,
        arm_joint_names=names[:6],
        gripper_joint_ids=torch.tensor([18]),
        cfg=SimpleNamespace(doorman_arm_joint_init_center=[0.0] * 6),
    )
    state = dict(
        root_states=torch.tensor(
            [[3.0, 4.0, 0.6, 1.0, 0.0, 0.0, 0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]]
        ),
        dof_pos=torch.zeros(1, 19),
        dof_vel=torch.ones(1, 19),
        ee_pos=torch.tensor([[3.52, 4.0, 0.7]]),
        ee_orn=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        ee_goal_cart_world=torch.tensor([[3.52, 4.0, 0.7]]),
        ee_goal_orn_quat_world=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        base_command=torch.zeros(1, 3),
        gripper_command=torch.zeros(1, 1),
    )
    frames = {
        0: {
            name: (np.zeros((480, 640, 3), dtype=np.uint8), None)
            for name in ("base_0_rgb", "left_wrist_0_rgb")
        }
    }
    runner = SimpleNamespace(
        env=env,
        rgb_camera_manager=SimpleNamespace(render_images_batch=lambda *args, **kwargs: frames),
    )
    session = session_class(
        runner,
        [7],
        output=tmp_path,
        endpoint="tcp://localhost:1",
        mode=mode,
        model_seconds=model_seconds,
        hooks=hooks,
        client_factory=lambda *args, **kwargs: SimpleNamespace(),
        **session_options,
    )
    session.clock.advance = lambda dt: None
    buffers = SimpleNamespace(
        base=torch.zeros(1, 3),
        gripper=torch.zeros(1, 1),
        arm_joint=torch.zeros(1, 6),
        arm_joint_mode=torch.zeros(1, dtype=torch.bool),
    )
    fsm = SimpleNamespace(stage=torch.ones(1, dtype=torch.long))
    return session, runner, state, buffers, fsm


@pytest.mark.parametrize("mode,skip", [("SYNC", 0), ("RTC", 9)])
def test_reference_chunk_latency_and_first_chunk_exception(monkeypatch, tmp_path, mode, skip):
    session, _, _, _, _ = setup(monkeypatch, tmp_path, mode)
    try:
        session.clients[0].latest = chunk()
        session.install(0, 8)
        assert session.index == [0]  # First result starts at zero in both modes.
        session.clients[0].latest = chunk(2, 1)
        session.install(0, 10)
        assert session.index == [skip]
        session.clients[0].latest = chunk(3, 0, length=2)
        session.install(0, 20)
        assert session.chunks[0]["sequence"] == (2 if mode == "RTC" else 3)
    finally:
        session.close()


@pytest.mark.parametrize("mode", ["SYNC", "RTC"])
def test_reference_new_camera_tick_and_sync_completion_cursor(monkeypatch, tmp_path, mode):
    session, _, state, buffers, fsm = setup(monkeypatch, tmp_path, mode)
    try:
        session.clients[0].latest = chunk(length=13)
        for step in range(26):
            session.command(step, state, fsm, buffers)
            session.after_publish(step)
            session.after_step(step + 1, state)
        submissions = session.clients[0].submissions
        assert [item["source_step"] for item in submissions] == [0, 13, 25]
        assert [item["infer"] for item in submissions] == (
            [True, True, True] if mode == "RTC" else [True, False, True]
        )
        assert submissions[-1]["samples"][-1]["index"] == 13
        assert session.generation == 2  # 4 Hz at 50 Hz: 13/12 alternating steps.
        assert session.clients[0].confirmations[0] == (1, 1)
        assert submissions[-1]["samples"][-1]["command_sampled_ns"] < submissions[-1]["samples"][-1]["sampled_ns"]
    finally:
        session.close()


def test_takeover_discards_pending_results_and_calls_hook_once(monkeypatch, tmp_path):
    calls = []
    hooks = DaggerHooks(on_takeover=lambda *args: calls.append(args))
    session, _, state, buffers, fsm = setup(monkeypatch, tmp_path, model_seconds=0.04, hooks=hooks)
    try:
        assert session.use_model(0, state, fsm, None, buffers)
        session.chunks[0] = chunk()
        session.clients[0].latest = chunk(2)
        assert not session.use_model(2, state, fsm, None, buffers)
        assert not session.use_model(3, state, fsm, None, buffers)
        assert session.clients[0].closed
        assert session.chunks == [None]
        assert len(calls) == 1
    finally:
        session.close()


def test_physical_state_named_groups_and_world_ee_mapping(monkeypatch, tmp_path):
    session, runner, state, buffers, fsm = setup(monkeypatch, tmp_path)
    try:
        physical = physical_state(runner.env, state, 0)
        assert physical["base_pose"] == [3.0, 4.0, 0.0]
        assert np.allclose(physical["base_twist"], [0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
        assert np.allclose(physical["ee_pose"], POSE, atol=1e-6)
        command = dict(target(), arm_mode="target", ee_pose=POSE)
        published = []
        fsm.arm_raw_pose_target = lambda *args: published.append(args)
        apply_target(runner.env, fsm, state, buffers, 0, command)
        assert torch.allclose(published[0][1], state["ee_pos"], atol=1e-6)
        assert torch.allclose(published[0][2], state["ee_orn"])
    finally:
        session.close()


def test_shared_loop_freezes_expert_during_model_and_keeps_capture(monkeypatch, tmp_path):
    session, runner, state, buffers, fsm = setup(monkeypatch, tmp_path, model_seconds=0.04)
    session.clients[0].latest = chunk()
    session.dataset_root = tmp_path / "shards"
    calls = []
    runner.env._clip_teleop_targets = lambda: None
    runner.env._update_effective_teleop_inputs = lambda **kwargs: None
    runner.step_once = lambda: dict(state=state, low_level_action=torch.zeros(1, 18))
    buffers.flush = lambda env: None

    def command(*args, **kwargs):
        calls.append("expert_command")
        buffers.base[:] = -0.1

    def advance(*args, **kwargs):
        calls.append("expert_advance")
        fsm.stage[:] = 9
        return {}

    fsm.command, fsm.advance = command, advance
    planner = SimpleNamespace(plan_events=lambda *args: calls.append("plan"))
    loop = BatchedTaskLoop(runner, [7], max_steps=10, success_stage=9, failure_stage=10)
    timing = dict.fromkeys(
        ("command_s", "teleop_prepare_s", "policy_physics_s", "advance_s", "planning_s"), 0.0
    )
    frames = list(
        loop.run_stages(
            fsm,
            planner,
            state,
            buffers,
            timing=timing,
            dagger=session,
            prepare=lambda *args: calls.append("prepare"),
            capture_before=lambda *args: calls.append("capture"),
        )
    )
    assert len(frames) == loop.physics_steps == 3
    assert calls == [
        "capture",
        "capture",
        "prepare",
        "expert_command",
        "capture",
        "expert_advance",
        "plan",
    ]
    assert session.closed
    assert (tmp_path / "shards/episode-seed7/meta/dagger_control.jsonl").read_bytes() == (
        tmp_path / "dagger_control.jsonl"
    ).read_bytes()
    rows = [
        json.loads(line) for line in (tmp_path / "dagger_control.jsonl").read_text().splitlines()
    ]
    assert [row["source"] for row in rows if row["event"] == "control"] == [
        "model",
        "model",
        "expert",
    ]
    assert [row["step"] for row in rows if row["event"] == "takeover"] == [2]


def test_task_takeover_and_language_hooks(monkeypatch, tmp_path):
    hooks = DaggerHooks(
        instruction=lambda row, state: "task hook prompt",
        should_takeover=lambda step, state: step == 1,
    )
    session, _, state, buffers, fsm = setup(monkeypatch, tmp_path, hooks=hooks)
    try:
        session.command(0, state, fsm, buffers)
        assert session.clients[0].submissions[0]["instruction"] == "task hook prompt"
        assert not session.use_model(1, state, fsm, None, buffers)
    finally:
        session.close()


def test_stale_epoch_rejected(monkeypatch, tmp_path):
    session, _, _, _, _ = setup(monkeypatch, tmp_path)
    try:
        session.clients[0].latest = dict(chunk(), epoch=2)
        with pytest.raises(ValueError, match="incompatible"):
            session.install(0, 0)
    finally:
        session.close()


def test_height_invariant_target_uses_current_base_yaw(monkeypatch, tmp_path):
    session, runner, state, buffers, fsm = setup(monkeypatch, tmp_path)
    try:
        root_quat = torch.tensor([[2**-0.5, 0.0, 0.0, 2**-0.5]])
        state["root_states"][:, 3:7] = root_quat
        state["ee_pos"][:] = torch.tensor([[3.0, 4.52, 0.7]])
        state["ee_orn"][:] = root_quat
        assert np.allclose(physical_state(runner.env, state, 0)["ee_pose"], POSE, atol=1e-6)
        commands = []
        fsm.arm_raw_pose_target = lambda *args: commands.append(args)
        apply_target(
            runner.env, fsm, state, buffers, 0, dict(target(), arm_mode="target", ee_pose=POSE)
        )
        assert torch.allclose(commands[0][1], state["ee_pos"], atol=1e-6)
        assert torch.allclose(commands[0][2], root_quat, atol=1e-6)
    finally:
        session.close()


def test_takeover_completion_does_not_publish_an_extra_motion_frame(monkeypatch,tmp_path):
    session,runner,state,buffers,fsm=setup(monkeypatch,tmp_path)
    calls=[]
    def complete(*args):
        fsm.stage[:]=9
        return False
    session.use_model=complete
    runner.step_once=lambda:pytest.fail('Completed takeover must not step physics')
    loop=BatchedTaskLoop(runner,[7],max_steps=10,success_stage=9,failure_stage=10)
    timing=dict.fromkeys(('command_s','teleop_prepare_s','policy_physics_s','advance_s','planning_s'),0.)
    assert not list(loop.run_stages(fsm,None,state,buffers,timing=timing,
        dagger=session,prepare=lambda *args:calls.append('prepare')))
    assert calls==[] and loop.physics_steps==0 and loop.step_counts.tolist()==[0]


@pytest.mark.parametrize('mode', ['SYNC', 'RTC'])
def test_slow_result_after_chunk_consumption_keeps_model_control(monkeypatch, tmp_path, mode):
    session, _, state, buffers, fsm = setup(monkeypatch, tmp_path, mode)
    now = [100.]
    monkeypatch.setattr('gr00t.rl.data_collection.dagger.time.monotonic', lambda: now[0])
    try:
        session.clients[0].latest = chunk(length=2)
        session.command(0, state, fsm, buffers)
        now[0] += session.timeout + 1  # Slow rendering while a valid chunk executes.
        session.command(1, state, fsm, buffers)
        now[0] += 1
        session.command(2, state, fsm, buffers)
        now[0] += 3600
        session.command(3, state, fsm, buffers)
        assert session.waiting == [True] and not session.expert
        assert not session.clients[0].closed
        session.clients[0].latest = chunk(sequence=2, source_step=4, length=2)
        session.command(4, state, fsm, buffers)
        assert session.sequence == [2] and session.index == [1]
        assert session.waiting == [False]
    finally:
        session.close()
