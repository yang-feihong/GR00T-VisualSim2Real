from types import SimpleNamespace as NS

import pytest
import torch

from gr00t.rl.pick import place_routes as search


def test_height_bank_is_translation_invariant_and_does_not_duplicate_a_bound():
    lower = torch.tensor([0.3, 0.8, 3.3])
    current = torch.tensor([0.5, 0.4, 3.5])
    heights, distinct = search.release_height_bank(lower, current)
    torch.testing.assert_close(heights[0], torch.tensor([0.3, 0.4, 0.5]))
    torch.testing.assert_close(heights[1], torch.tensor([0.8, 0.8, 0.8]))
    torch.testing.assert_close(heights[2] - 3, heights[0])
    assert distinct.tolist() == [[True, True, True], [True, False, False], [True, True, True]]
    assert (heights >= lower[:, None]).all()


@pytest.mark.parametrize("path_free,clear", [(True, True), (False, True), (True, False)])
def test_endpoints_are_pruned_before_bounded_routes(monkeypatch, path_free, clear):
    from gr00t.rl.pick import transfer

    n = 2
    roots = torch.zeros(n, 13)
    roots[:, 3] = 1
    dof = torch.zeros(n, 7)
    state = dict(
        root_states=roots,
        ee_pos=torch.tensor([[0.0, 0.0, 0.5]]).repeat(n, 1),
        ee_orn=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1),
        object_state=roots.clone(),
        dof_pos=dof,
    )
    points = torch.cartesian_prod(*[torch.tensor([-0.01, 0.01])] * 3)[None].repeat(n, 1, 1)
    env = NS(arm_joint_ids=torch.arange(6), gripper_joint_ids=[6], dt=0.02)
    fsm = NS(
        env=env,
        device="cpu",
        num_envs=n,
        arm_path=NS(capacity=4096),
        command_compensation=NS(ground_z=torch.zeros(n)),
        ee_path_start=lambda measured, rows:(measured['ee_pos'][rows]+measured['ee_pos'].new_tensor([.01,0,0]), measured['ee_orn'][rows]),
    )

    class Geometry:
        def select(self, rows):
            return self

    class Model:
        _release_closing_sweep = torch.tensor([[0.0, 0.0, 0.0]])

        def gripper_clearance(self, geometry, p, q, **kwargs):
            return p.new_full(p.shape[:2], 0.0061 if clear else -0.01)

    runtime = NS(
        fsm=fsm,
        points=points,
        point_mask=torch.ones(n, 8, dtype=torch.bool),
        to_basket=False,
        scene=lambda *args: Geometry(),
    )
    coordinator = NS(
        controllers=[NS(collision=Model(), limits=torch.tensor([[-3.0, 3.0]]).repeat(6, 1))]
    )
    calls = []

    def solve(p, q, roots, joints, limits, **kwargs):
        error = p.new_zeros(p.shape)
        error[..., 0] = (p[..., 2] < 0.39).to(p.dtype)  # The 30cm pose is unreachable.
        return NS(
            position_error=error,
            orientation_error=torch.zeros_like(error),
            arm_joint_positions=p.new_zeros(*p.shape[:2], 6),
        )

    monkeypatch.setattr(search, "solve_pose_grid", solve)
    monkeypatch.setattr(
        transfer.CarriedCollision,
        "gripper_clearance",
        lambda self, scene, p, q, **kw: p.new_full(p.shape[:2], 0.0061),
    )

    def route(state, end, q, limits, collision, scene, **kw):
        calls.append(end.clone())
        torch.testing.assert_close(state['ee_pos'][:,0],state['ee_pos'].new_full((len(end),),.01))
        p = torch.stack((state["ee_pos"], end), 1)
        qs = torch.stack((state["ee_orn"], q), 1)
        return p, qs, torch.full((len(end),), 2), torch.full((len(end),), path_free)

    monkeypatch.setattr(search, "plan_ee_path", route)
    monkeypatch.setattr(
        search,
        "validate_pick_pose_path",
        lambda p, *args, **kw: (torch.ones(len(p), dtype=torch.bool), {}),
    )
    base = torch.tensor([[0.1, 0.0, 0.3]]).repeat(n, 1)
    path, valid, report = search.plan_release_search(
        runtime,
        coordinator,
        state,
        torch.arange(n),
        state["ee_orn"],
        base,
        torch.zeros(n),
        base,
        points,
    )
    assert valid.tolist() == [path_free and clear] * n
    assert (report["release_path_attempts"] <= 6).all()
    assert (report["release_endpoint_candidates"] <= 27).all()
    if clear and path_free:
        assert len(calls) == 1
        torch.testing.assert_close(calls[0][:, 2], torch.full((n,), 0.4, dtype=torch.float64))
        assert report["selected_release_candidate"].tolist() == [1, 1]
    if not clear:
        assert calls == []
        assert report["release_path_attempts"].tolist() == [0, 0]
    if clear and not path_free:
        assert report["release_path_attempts"].tolist() == [
            5,
            5,
        ]  # two feasible heights + three fallback paths
