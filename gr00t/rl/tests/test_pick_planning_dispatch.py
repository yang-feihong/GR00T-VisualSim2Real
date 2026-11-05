"""Only GPU planning events dispatch the current pick stages."""

from gr00t.rl.pick.tensor_planning import TensorPickPlanningCoordinator


def test_coordinator_has_no_serial_stage_dispatch_or_registered_fallback():
    assert not hasattr(TensorPickPlanningCoordinator, "plan_stage")
    assert "plan_stage" not in TensorPickPlanningCoordinator.planning_events.values()
