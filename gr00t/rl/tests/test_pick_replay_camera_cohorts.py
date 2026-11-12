from collections import defaultdict

import pytest

from gr00t.rl.data_collection.replay import render_frame_batches


@pytest.mark.parametrize("pool_size", [1, 2, 3, 8])
def test_camera_pool_renders_every_source_frame_without_repeated_slot_switches(pool_size):
    lengths = [1, 3, 2, 4, 1]
    seen = defaultdict(list)
    owners = {}
    switches = 0
    for frame, rows in render_frame_batches(lengths, pool_size):
        assert len(rows) <= pool_size
        assert len({row % pool_size for row in rows}) == len(rows)
        for row in rows:
            slot = row % pool_size
            if slot in owners and owners[slot] != row:
                # A new owner must never interrupt an unfinished episode.
                assert seen[owners[slot]] == list(range(lengths[owners[slot]]))
                switches += 1
            owners[slot] = row
            seen[row].append(frame)
    assert dict(seen) == {row: list(range(length)) for row, length in enumerate(lengths)}
    assert switches == max(0, len(lengths) - pool_size)


def test_single_cohort_keeps_original_frame_order():
    lengths = [2, 4, 1]
    assert list(render_frame_batches(lengths, 8)) == [
        (frame, [row for row, length in enumerate(lengths) if frame < length])
        for frame in range(max(lengths))
    ]
