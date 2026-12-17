"""Grouped source selection is reproducible across batch boundaries and motions."""
from gr00t.rl.vlnverse_doors.runtime import grouped_doorway_records


def test_groups_are_independent_of_launch_batch_boundaries():
    candidates = [dict(id=f'{scene}_D{door}', scene_id=str(scene))
                  for scene in range(53) for door in range(8)]
    full = grouped_doorway_records(candidates, range(200))
    chunked = []
    for start in range(0, 200, 7):
        chunked.extend(grouped_doorway_records(candidates, range(start, min(start + 7, 200))))
    assert full == chunked
    for start in range(0, 200, 16):
        group = full[start:start + 16]
        assert len({r['scene_id'] for r in group}) == 1
        assert len({r['id'] for r in group}) > 1
        assert all(r['scene_selection']['scene_seed'] == start // 16 for r in group)
        assert all(r['scene_selection']['episodes_per_scene'] == 16 for r in group)
    full[0]['scene_selection']['scene_seed'] = -1
    assert full[1]['scene_selection']['scene_seed'] == 0
    assert all('scene_selection' not in r for r in candidates)


def test_door_scene_selection_is_the_same_shared_policy_as_pick():
    from types import SimpleNamespace
    from gr00t.rl.pick.scene_selection import select_pick_scene
    candidates=[dict(id=f'{scene}_D{door}',scene_id=f'{scene:03d}')
                for scene in range(12) for door in range(4)]
    pick_catalog=[SimpleNamespace(scene_id=f'{scene:03d}') for scene in range(12)]
    expected=grouped_doorway_records(candidates,range(100))
    reversed_rows=grouped_doorway_records(list(reversed(candidates)),reversed(range(100)))
    assert expected==list(reversed(reversed_rows))
    for seed,row in enumerate(expected):
        assert row['scene_id']==select_pick_scene(pick_catalog,seed).scene_id
    for rank in range(4):
        seeds=list(range(rank,100,4))
        assert grouped_doorway_records(candidates,seeds)==[expected[seed] for seed in seeds]
