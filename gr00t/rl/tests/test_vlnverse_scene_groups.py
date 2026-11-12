"""Grouped source selection is reproducible across batch boundaries and motions."""
from gr00t.rl.vlnverse_doors.runtime import grouped_doorway_records


def test_groups_are_independent_of_launch_batch_boundaries():
    candidates = [dict(id=str(i), scene_id=str(i)) for i in range(53)]
    full = grouped_doorway_records(candidates, range(200))
    chunked = []
    for start in range(0, 200, 7):
        chunked.extend(grouped_doorway_records(candidates, range(start, min(start + 7, 200))))
    assert full == chunked
    for start in range(0, 200, 20):
        group = full[start:start + 20]
        assert len({r['id'] for r in group}) == 1
        assert all(r['scene_selection']['scene_seed'] == start // 20 for r in group)
        assert all(r['scene_selection']['episodes_per_scene'] == 20 for r in group)
    full[0]['scene_selection']['scene_seed'] = -1
    assert full[1]['scene_selection']['scene_seed'] == 0
    assert all('scene_selection' not in r for r in candidates)
