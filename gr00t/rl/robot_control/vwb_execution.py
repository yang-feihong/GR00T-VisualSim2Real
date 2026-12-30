"""Assemble the shared Cartesian executor at the VWB robot boundary."""

from gr00t.rl.robot_control.cartesian_conditioning import (
    CartesianInputConditioner, NUMERICAL_FALLBACKS,
)
from gr00t.rl.robot_control.cartesian_contact_limit import ContactCompensationLimit
from gr00t.rl.robot_control.cartesian_execution import CartesianFeedbackExecution
from gr00t.rl.robot_control.vwb_contact import VWBGripperContactForces


def make_vwb_cartesian_execution(env, count, *, config=None, accelerated=True,
                                 numerical_fallback="retain"):
    """Build once before the first reference publication, never at a phase switch.

    The factory warms private prediction kernels without advancing physics or
    touching real filter state. References and timestamps remain caller-owned.
    Joint mode bypass and observation semantics belong to the shared executor.
    Numerical fallback is selected explicitly once; phase changes do not select
    a different policy. The default retains the existing behavior.
    """
    if numerical_fallback not in NUMERICAL_FALLBACKS:
        raise ValueError(f"Unknown numerical fallback: {numerical_fallback!r}")
    if config is None:
        from gr00t.rl.robot_control.cartesian_motion import CartesianFeedbackConfig
        config = CartesianFeedbackConfig(derivative_gain_s=.04, derivative_filter_s=.06)
    from gr00t.rl.robot_control.vwb_input_model import VWBInputModelFactory
    factory = VWBInputModelFactory(env, accelerated=accelerated)
    return CartesianFeedbackExecution(
        count, env.device, config=config,
        input_conditioner=CartesianInputConditioner(count, env.device, factory,
            numerical_fallback=numerical_fallback),
        residual_conditioner=ContactCompensationLimit(VWBGripperContactForces()),
    )
