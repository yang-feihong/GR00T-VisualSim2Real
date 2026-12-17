"""Runtime contract checks for the updated wholebody reference interface."""
from types import SimpleNamespace

import pytest

from gr00t.rl.data_collection.dagger_protocol import RuntimeProtocol
from gr00t.rl.data_collection.vla_reference.execution_clock import PublishedClock


def runtime(mode="RTC", *, published=True):
    caps = dict(runtime_rtc_parameters=True)
    if published:
        caps.update(execution_clock_format="execution-clock-v1",
                    inference_timing_format="host-boundaries-v1",
                    prepared_input_admission="latest-ready-v1")
    client = SimpleNamespace(capabilities=caps, mode=mode, negotiate=lambda: None)
    clock = PublishedClock(clock_id="test-simulation")
    clock.publish(1, 0, 1_000_000_000)
    result = RuntimeProtocol(client, clock)
    result.negotiate()
    return result


def observation():
    return dict(epoch=1, source_step=0, samples=[dict(sampled_ns=1_000_000_000)], infer=True)


def model_result(r, sequence=1, reference=-1):
    return dict(chunk=dict(epoch=1, sequence=sequence, request_id=sequence,
        source_step=0, targets=[{}] * 50, rtc_execution_horizon=10,
        inference_timing=dict(rtc_reference_sequence=reference)),
        execution_timing=dict(clock_id=r.clock.snapshot().clock_id, clock_epoch=1,
                              started_ns=1_000_000_000, generated_ns=1_000_000_000))


def test_rtc_prepares_input_and_only_confirms_actually_executed_rows():
    r = runtime()
    fields = r.observation(observation())
    assert fields['preparation_only'] and fields['model_owned_rtc']
    assert fields['execution_clock']['kind'] == 'published'
    assert fields['runtime_clock_id'] == 'test-simulation'
    assert fields['model_execution_confirmation'] == dict(sequence=-1, index=0, applied_ns=0)
    r.received(model_result(r))
    # Receipt does not mean the executor has adopted this result.
    assert r.observation(observation())['model_execution_confirmation']['sequence'] == -1
    r.clock.publish(1, 1, 1_020_000_000)
    r.executed(1, 1)
    assert r.observation(observation())['model_execution_confirmation'] == dict(
        sequence=1, index=1, applied_ns=1_020_000_000)
    r.clock.publish(1, 2, 1_040_000_000)
    r.executed(1, 2)
    assert r.observation(observation())['model_execution_confirmation']['applied_ns'] == 1_020_000_000


@pytest.mark.parametrize('field,value', [('clock_id', 'other'), ('clock_epoch', 2),
                                       ('generated_ns', 2_000_000_000)])
def test_model_owned_result_rejects_wrong_time_domain(field, value):
    r = runtime()
    result = model_result(r)
    result['execution_timing'][field] = value
    with pytest.raises(ValueError, match='clock identity/time'):
        r.received(result)


def test_model_owned_result_requires_immediate_predecessor():
    r = runtime()
    r.received(model_result(r))
    with pytest.raises(ValueError, match='immediate predecessor'):
        r.received(model_result(r, 3, reference=-1))
    r.received(model_result(r, 2, reference=1))


def test_sync_uses_unique_request_ids_and_empty_rtc_reference():
    r = runtime('SYNC')
    for request_id in range(2):
        fields = r.observation(observation())
        assert fields['request_id'] == request_id
        assert fields['rtc'] == dict(reference_sequence=-1, reference_offset=0,
                                    delay_steps=0, execution_horizon=0)
        assert 'preparation_only' not in fields
        r.acknowledged(fields, dict(inference_submitted=False))
    assert not r.timing.requests


def test_runtime_owned_rtc_reuses_reference_estimator_and_waits_for_adoption():
    r = runtime(published=False)
    fields = r.observation(observation())
    result = model_result(r)
    result['chunk']['request_id'] = fields['request_id']
    r.received(result)
    cache_only = r.observation(observation())
    assert cache_only['infer'] is False
    r.acknowledged(cache_only, dict(inference_submitted=False))
    r.clock.publish(1, 1, 1_020_000_000)
    r.executed(1, 1)
    raw = dict(observation(), source_step=1)
    next_fields = r.observation(raw)
    assert next_fields['rtc']['reference_sequence'] == 1
    assert next_fields['rtc']['reference_offset'] == 1


def test_runtime_contract_is_required_before_any_observation():
    r = runtime()
    r.client.capabilities = {}
    with pytest.raises(RuntimeError, match='runtime_rtc_parameters'):
        r.negotiate()


def test_sync_retry_waits_for_complete_execution_of_received_chunk():
    r = runtime('SYNC')
    fields = r.observation(observation())
    result = model_result(r)
    result['chunk']['request_id'] = fields['request_id']
    assert r.sync_ready()
    r.received(result)
    assert not r.sync_ready()
    r.executed(1, 1)
    assert not r.sync_ready()
    r.executed(1, 50)
    assert r.sync_ready()
