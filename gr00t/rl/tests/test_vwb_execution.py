"""Robot assembly warms once; tasks inherit one shared execution instance."""
from types import SimpleNamespace
import pytest

from gr00t.rl.robot_control.cartesian_contact_limit import ContactCompensationLimit
from gr00t.rl.robot_control.cartesian_execution import CartesianFeedbackExecution
from gr00t.rl.robot_control.vwb_execution import make_vwb_cartesian_execution
from gr00t.rl.robot_control import vwb_input_model
from gr00t.rl.pick.tensor_fsm import TensorPickFSM
from gr00t.rl.tests.test_pick_tensor_fsm import batch


def test_assembly_initializes_robot_prediction_before_any_reference(monkeypatch):
    calls = []
    env = SimpleNamespace(device='cpu')
    factory = lambda environment: None

    def warm(environment, *, accelerated):
        calls.append((environment, accelerated))
        return factory

    monkeypatch.setattr(vwb_input_model, 'VWBInputModelFactory', warm)
    execution = make_vwb_cartesian_execution(env, 2, accelerated=False)
    assert calls == [(env, False)]
    assert execution.input_conditioner.model_factory is factory
    assert execution.input_conditioner.model is None
    from gr00t.rl.robot_control.vwb_command_mapping import VWBFilteredInverseInputMap
    assert isinstance(execution.input_conditioner.command_mapper, VWBFilteredInverseInputMap)
    assert execution.input_conditioner.command_mapper.filter_s == .06
    assert execution.feedback.config.derivative_gain_s == .04
    assert execution.feedback.config.derivative_filter_s == .06
    assert execution.input_conditioner.numerical_fallback == 'retain'
    assert isinstance(execution.residual_conditioner, ContactCompensationLimit)
    assert not execution.publish_count.any() and not execution.ready.any()


def test_pick_uses_injected_execution_for_commands_and_observation(monkeypatch):
    env, controllers, _ = batch(monkeypatch, count=2)
    execution = CartesianFeedbackExecution(2, 'cpu')
    execution.feedback.offset.fill_(.007)
    fsm = TensorPickFSM(env, controllers, cartesian_execution=execution)
    assert fsm.cartesian_execution is execution
    assert fsm.motion_feedback is execution.feedback
    assert execution.feedback.offset.eq(.007).all()


def test_inverse_offset_filter_can_be_configured_explicitly(monkeypatch):
    from gr00t.rl.robot_control.vwb_command_mapping import VWBFilteredInverseInputMap
    env = SimpleNamespace(device='cpu')
    monkeypatch.setattr(vwb_input_model, 'VWBInputModelFactory',
                        lambda environment, accelerated: lambda current: None)
    execution = make_vwb_cartesian_execution(
        env, 2, inverse_filter_s=.27, accelerated=False)
    mapping = execution.input_conditioner.command_mapper
    assert isinstance(mapping, VWBFilteredInverseInputMap)
    assert mapping.filter_s == .27 and not mapping.ready.any()


@pytest.mark.parametrize('value', [-.01, float('nan'), float('inf')])
def test_invalid_inverse_filter_does_not_warm_robot_model(monkeypatch, value):
    def unexpected(*args, **kwargs):
        raise AssertionError('Invalid filtering must be rejected before model warmup')
    monkeypatch.setattr(vwb_input_model, 'VWBInputModelFactory', unexpected)
    with pytest.raises(ValueError, match='Inverse filter time'):
        make_vwb_cartesian_execution(SimpleNamespace(device='cpu'), 2, inverse_filter_s=value)


def test_assembly_can_select_numerical_withdrawal_explicitly(monkeypatch):
    env = SimpleNamespace(device='cpu')
    monkeypatch.setattr(vwb_input_model, 'VWBInputModelFactory',
                        lambda environment, accelerated: lambda current: None)
    execution = make_vwb_cartesian_execution(
        env, 2, accelerated=False, numerical_fallback='withdraw')
    assert execution.input_conditioner.numerical_fallback == 'withdraw'
    assert not execution.ready.any()


def test_invalid_numerical_fallback_does_not_warm_robot_model(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError('Invalid policy must be rejected before model warmup')
    monkeypatch.setattr(vwb_input_model, 'VWBInputModelFactory', unexpected)
    with pytest.raises(ValueError, match='Unknown numerical fallback'):
        make_vwb_cartesian_execution(
            SimpleNamespace(device='cpu'), 2, numerical_fallback='wait')
