import numpy as np
import pytest
import torch
from gr00t.rl.data_collection.device_episode_buffer import DeviceEpisodeBuffer


def test_completed_row_transfers_once_while_other_row_continues():
    buffer = DeviceEpisodeBuffer(2, chunk_frames=2)
    state = torch.zeros(2, 3)
    for i in range(3):
        state.fill_(i)
        buffer.append({'state': state, 'flag': torch.tensor([True, False]), 'time': i})
    state.fill_(99)
    first = buffer.materialize(0)
    np.testing.assert_array_equal(np.concatenate([v['state'] for v in first]), [[0]*3,[1]*3,[2]*3])
    buffer.append({'state': state, 'flag': torch.tensor([True, False]), 'time': 3})
    second = buffer.materialize(1)
    assert len(second) == 4
    assert second[-1]['state'][0, 0] == 99
    assert not second[-1]['flag'][0]
    assert not buffer.chunks
    with pytest.raises(ValueError, match='already'):
        buffer.materialize(0)


def test_late_debug_fields_keep_exact_frame_alignment():
    buffer = DeviceEpisodeBuffer(2, chunk_frames=8)
    buffer.append({'state': torch.zeros(2,3)})
    buffer.append({'state': torch.ones(2,3), 'debug': torch.full((2,4), 7.)})
    result = buffer.materialize(1)
    assert 'debug' not in result[0]
    np.testing.assert_array_equal(result[1]['debug'], [[7.]*4])
    assert len(result) == 2


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_mixed_precision_capture_preserves_values_across_chunks_and_schema_changes(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    buffer = DeviceEpisodeBuffer(2, chunk_frames=2)
    expected = []
    for frame in range(4):
        values = dict(
            world=torch.tensor([[10000.+frame*1e-7], [-10000.-frame*1e-7]],
                               dtype=torch.float64, device=device),
            sensor=torch.tensor([[.125+frame], [.25+frame]], dtype=torch.float32, device=device),
            counter=torch.tensor([2**54+frame, 2**54+frame+8], dtype=torch.int64, device=device),
            flag=torch.tensor([True, False], device=device))
        if frame >= 3:
            values['late'] = values['world'].clone()
        expected.append({name: value.cpu().numpy().copy() for name, value in values.items()})
        buffer.append(values)
        for value in values.values():
            value.zero_()
    for owner in (1, 0):
        actual = buffer.materialize(owner)
        for source, restored in zip(expected, actual):
            assert restored.keys() == source.keys()
            for name, value in restored.items():
                assert value.dtype == source[name].dtype
                np.testing.assert_array_equal(value, source[name][owner:owner+1])
