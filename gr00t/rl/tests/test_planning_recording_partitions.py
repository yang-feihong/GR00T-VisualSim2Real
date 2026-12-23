"""Planner memory partitions keep non-contiguous global journal ownership."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.data_collection.planning import PlanningJournal, record_search


@pytest.mark.parametrize('recording', [False, True])
def test_pregrasp_memory_partitions_keep_request_owners(monkeypatch, recording):
    from gr00t.rl.pick import rule_grasp
    original = rule_grasp.plan_rule_grasp
    monkeypatch.setattr(rule_grasp, 'PREGRASP_BATCH_SIZE', 2)
    calls = []
    def leaf(state, points, mask, *args, **kwargs):
        values = state['object_state'][:, 0]
        calls.append(values.clone())
        record_search(parameters={'position_world_m': values[:, None, None].expand(-1, 3, 3)},
                      checks={'clear': torch.ones(len(values), 3, dtype=torch.bool)},
                      selected_index=torch.ones(len(values), dtype=torch.long), policy='partition')
        return (points[:, :1], points.new_zeros(len(points), 1, 4), torch.ones(len(points), dtype=torch.long)), {'ids': values}
    monkeypatch.setattr(rule_grasp, 'plan_rule_grasp', leaf)
    owners = torch.tensor([8, 2, 9, 0, 5])
    state = {'object_state': torch.zeros(5, 13)}
    state['object_state'][:, 0] = owners
    points = torch.zeros(5, 4, 3)
    mask = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0], [1, 1, 0, 0]], dtype=torch.bool)
    journal = PlanningJournal()
    def run():
        return original(state, points, mask, torch.zeros(5), None, None, SimpleNamespace(), .02)
    if recording:
        with journal.decision(rows=owners, stage=torch.zeros(5, dtype=torch.long), stage_names={0: 'MOVE'},
                              frame_index=10, label='pregrasp', inputs={}):
            path, report = run()
    else:
        path, report = run()
    assert [len(x) for x in calls] == [2, 2, 1]
    torch.testing.assert_close(report['ids'], owners.double())
    if recording:
        histories = journal.episodes(10)
        for row in owners.tolist():
            searches = histories[row][0]['searches']
            assert len(searches) == 1
            assert searches[0]['parameters']['position_world_m'][0, 0] == row
        assert histories[1] == []
        for row in owners.tolist():
            actual = journal.episode(row)
            assert actual[0]['stage'] == histories[row][0]['stage']
            torch.testing.assert_close(torch.as_tensor(actual[0]['searches'][0]['parameters']['position_world_m']),
                torch.as_tensor(histories[row][0]['searches'][0]['parameters']['position_world_m']))
        assert journal.episode(1) == []


def test_nested_partition_restores_owner_context_after_exception():
    from gr00t.rl.data_collection.planning import recording_subset
    journal = PlanningJournal()
    owners = torch.tensor([7, 3, 9])
    def emit(value):
        record_search(parameters={'value': torch.tensor([[value]])}, checks={},
                      selected_index=torch.tensor([0]), policy='nested')
    with journal.decision(rows=owners, stage=torch.zeros(3, dtype=torch.long), stage_names={0: 'MOVE'},
                          frame_index=0, label='nested', inputs={}):
        with recording_subset(torch.tensor([2, 0])):
            with pytest.raises(RuntimeError):
                with recording_subset(torch.tensor([1])):
                    emit(7)
                    raise RuntimeError('test restoration')
            with recording_subset(torch.tensor([0])):
                emit(9)
        with recording_subset(torch.tensor([1])):
            emit(3)
    histories = journal.episodes(10)
    for row in (7, 3, 9):
        assert histories[row][0]['searches'][0]['parameters']['value'][0] == row
