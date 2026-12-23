"""Search a late-opening path through a synthetic clearance corridor."""
from types import SimpleNamespace as NS
import pytest
import torch


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('clear_only', [False, True])
def test_search_changes_timing_without_losing_admitted_base(monkeypatch, device, reverse, clear_only):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from gr00t.rl.auto_open import ee_gradient_route as opt
    from gr00t.rl.auto_open.grasp_routes import retime_grasp_knots
    from gr00t.rl.robot_control import pose_planning as ik

    class Soft:
        def __init__(self, *args, **kwargs):
            self.cover = NS(angle_step=.01, points=torch.zeros(1, 1, 3), stats={'cell_m': .002})

        def distance(self, p, q, a):
            if clear_only:
                return p[..., 0]*0+a*0+.08
            # The corridor is clear when outside its span OR sufficiently
            # open. Closed spans are locally flat with respect to aperture;
            # an existing opening must be moved earlier, not just deepened.
            span = torch.maximum(.04-p[..., 0], p[..., 0]-.075)
            return torch.maximum(span, (-a-.6)*.03).clamp_max(.03)

    monkeypatch.setattr(opt, 'GripperSoftRegion', Soft)
    monkeypatch.setattr(ik, 'solve_pose_grid', lambda p, q, *args, **kwargs: NS(
        position_error=torch.zeros_like(p), orientation_error=torch.zeros_like(p),
        command_position_world=p.clone(), command_orientation_world_wxyz=q.clone()))
    count = 3

    class Guide:
        def __init__(self):
            self.roots = torch.zeros(count, 13, device=device); self.roots[:, 3] = 1
            self.joints = torch.zeros(count, 6, device=device)
            self.limits = torch.tensor([[-3., 3.]]*6, device=device)
            self.lever = None; self.future_clearance_history = []
            self.certificate_attempts = torch.zeros(count, dtype=torch.long, device=device)
            self.mesh_valid = torch.zeros(count, dtype=torch.bool, device=device)
            self.inverse_valid = self.mesh_valid.clone(); self.inverse_checked = self.mesh_valid.clone()
            self.initial_curves = []

        def __call__(self, p, q, a):
            if len(self.initial_curves) < 2:
                self.initial_curves.append(tuple(x.detach().clone() for x in (p, q, a)))
            self.published_values = retime_grasp_knots(p, q, a[:, 0],
                p.new_full((count,), -1.), a[:, -1], dt=.02, capacity=None,
                aperture_knots=a, continuous_clock=True, differentiable_clock=True)
            rp, _, _, _ = self.published_values
            self.published_body_gaps = rp.new_full((*rp.shape[:2], 2), .08)
            cost = p.new_zeros(count); self.future_clearance_history.append(cost.detach())
            return cost, cost, torch.ones(count, dtype=torch.bool, device=device)

        def certify(self, p, q, a, length, *, owners):
            self.certificate_attempts[owners] += 1
            active = torch.arange(p.shape[1]-1, device=device)[None] < length[:, None]-1
            step = p[:, 1:, 0]-p[:, :-1, 0]
            sign = -1 if reverse else 1
            valid = ((step*sign >= -1e-5) | ~active).all(-1)
            valid &= (p[..., 1].abs().amax(-1) < 1e-6)
            valid &= ((p[..., 2]-1).abs().amax(-1) < 1e-6)
            self.mesh_valid[owners] = valid; self.inverse_checked[owners] = valid
            self.inverse_valid[owners] = valid
            return valid

    u = torch.linspace(0, 1, 65, device=device, dtype=torch.float64)
    p = torch.stack((u*.1, u*0, u*0+1), -1)[None].expand(count, -1, -1).clone()
    q = p.new_tensor([1., 0., 0., 0.]).expand(count, 65, 4).clone()
    peaks = p.new_tensor([.75, .80, .85])
    a = -.8*(1-(u[None]-peaks[:, None]).abs()/.15).clamp_min(0)
    a[:, 0] = a[:, -1] = 0
    if reverse:
        p, q, a = p.flip(1), q.flip(1), a.flip(1)
    guide = Guide(); scene = NS()
    opening_budget = 8
    result = opt.optimize_route(p, q, a, torch.full((count,), 65, device=device),
        torch.arange(count, device=device), None, scene, p.new_full((count,), -1.),
        a[:, -1], dt=.02, capacity=512, panel_index=1, guide=guide,
        aperture_evaluations=opening_budget)
    metrics = {key:value.detach().cpu().tolist() if torch.is_tensor(value) else value
               for key,value in scene._ee_gradient_last_metrics.items()}
    assert metrics['main_objective_evaluations'] == 20
    assert metrics['aperture_objective_evaluations'] == opening_budget
    assert metrics['objective_evaluations'] == 20+opening_budget
    first, wide = guide.initial_curves
    assert torch.equal(first[0], wide[0]) and torch.equal(first[1], wide[1])
    assert torch.equal(first[2][:, 0], wide[2][:, 0])
    assert torch.equal(first[2][:, -1], wide[2][:, -1])
    assert (wide[2][:, 1:-1].amin(-1) >= -1.).all()
    assert (wide[2][:, 1:-1].amin(-1) < first[2][:, 1:-1].amin(-1)).all()
    assert metrics['sampled_route_feasible'] == [True]*count
    initial = torch.tensor(metrics['initial_obstacle_cost'])
    final = torch.tensor(metrics['final_obstacle_cost'])
    if clear_only:
        assert (final == 0).all()
        opening=torch.tensor(metrics['evaluated_opening_measures'])
        selected=torch.tensor(metrics['selected_objective_evaluation'])
        assert (opening[torch.arange(count), selected, 0] < opening[:, 0, 0]).all()
        assert (opening[torch.arange(count), selected, 1] < opening[:, 0, 1]).all()
    else:
        assert (final < initial).all(), (initial, final)
    assert any(change > 0 for change in metrics['max_aperture_progress_change']) or any(
        change > 0 for change in metrics['max_aperture_control_change_rad'])
    costs = torch.tensor(metrics['evaluated_costs'])
    certified = torch.tensor(metrics['evaluated_certificates'])
    accepted = torch.tensor(metrics['incumbent_updates'])
    assert not (accepted & ~certified).any()
    primary=torch.tensor(metrics['evaluated_primary_terms'])
    opening=torch.tensor(metrics['evaluated_opening_measures'])
    refinement=torch.tensor(metrics['subordinate_updates'])
    previous=torch.zeros(count, dtype=torch.long)
    for tick in range(costs.shape[1]):
        refining=refinement[:, tick]
        if refining.any():
            rows=torch.where(refining)[0]
            from gr00t.rl.auto_open.aperture_refinement import subordinate_improvement
            assert subordinate_improvement(primary[rows,tick],opening[rows,tick],
                primary[rows,previous[rows]],opening[rows,previous[rows]]).all()
        previous=torch.where(accepted[:,tick], tick, previous)
    # A different aperture basin gets one evaluation within the same cap.
    # Physically zero clock directions may give their slots to descent.
    for channels in metrics['evaluated_channels']:
        assert 15 in channels
        # Revisiting the admitted path cannot be restricted to clock changes:
        # position and aperture amplitude must retain a descent opportunity.
        assert 14 in channels
        # Both timing edges get independent evaluations even when the other
        # one fails; neither consumes/backtracks the other's opportunity.
        assert channels[25:28] == [17,17,19]
    # Subordinate opening improvements may tie the minimum total loss after
    # float rounding. Their later index is valid; the selected loss must still
    # equal the minimum over certified candidates.
    selected = torch.tensor(metrics['selected_objective_evaluation'])
    assert certified[torch.arange(count), selected].all()
    avoidance=primary[...,0].masked_fill(~certified,torch.inf)
    best_avoidance=avoidance.amin(-1)
    assert torch.equal(avoidance[torch.arange(count),selected],best_avoidance)
    tied=certified & (avoidance==best_avoidance[:,None])
    assert torch.equal(costs[torch.arange(count), selected],
                       costs.masked_fill(~tied, torch.inf).amin(-1))
    pp, qq, aa, length = result
    from gr00t.rl.auto_open.grasp_connection_search import published_rates_valid
    assert published_rates_valid(pp, qq, aa, length, dt=.02).all()
    assert torch.equal(pp[:, 0], p[:, 0].float().double())
    rows = torch.arange(count, device=device)
    assert torch.equal(pp[rows, length-1], p[:, -1].float().double())
    assert pp.device == p.device
