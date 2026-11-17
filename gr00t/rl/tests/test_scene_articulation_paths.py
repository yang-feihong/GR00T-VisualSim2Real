"""Nested scene mechanisms retain their entity root, not the whole room."""
from types import SimpleNamespace

import torch

from gr00t.rl.third_party.visual_wholebody_lowlevel.legged_gym.envs.manip_loco.grouped_articulation import GroupedArticulation


def test_nested_and_legacy_entity_roots_resolve_from_batched_sdk_paths():
    paths = ['/World/envs/env_0/door_left/root_left',
             '/World/envs/env_1/VlnverseScene/InteractiveDoors/Door_a/root_left']
    asset = SimpleNamespace(root_physx_view=SimpleNamespace(prim_paths=paths), device='cpu')
    grouped = GroupedArticulation([asset], [[0, 1]], 2, entity_paths=[
        '/World/envs/env_0/door_left', '/World/envs/env_1/VlnverseScene/InteractiveDoors/Door_a'])
    assert grouped.prim_path_for_env(0) == '/World/envs/env_0/door_left'
    assert grouped.prim_path_for_env(1) == '/World/envs/env_1/VlnverseScene/InteractiveDoors/Door_a'
    assert grouped.group_env_ids[0].dtype == torch.long


def test_legacy_top_level_articulation_retains_its_entity_root():
    asset = SimpleNamespace(root_physx_view=SimpleNamespace(prim_paths=['/World/envs/env_0/door_left']), device='cpu')
    grouped = GroupedArticulation([asset], [[0]], 1)
    assert grouped.prim_path_for_env(0) == '/World/envs/env_0/door_left'
