"""VLNVerse-only scene reuse policy; task RNG streams retain each episode seed."""

import numpy as np

EPISODES_PER_SCENE = 20


def scene_selection_metadata(seed, *, fixed=False):
    """Describe VLNVerse selection only; Doorman must not use seed grouping."""
    return {
        "policy": "fixed" if fixed else "seed_group",
        "scene_seed": int(seed) // EPISODES_PER_SCENE,
        "episodes_per_scene": EPISODES_PER_SCENE,
    }


def select_scene_key(scene_keys, seed):
    """Choose only a VLNVerse scene; target RNG remains episode-scoped.

    Keep the existing pick permutation and stream salt so migrating callers
    does not change their scene draws. Catalog and GPU iteration order do not
    affect the result.
    """
    keys = sorted(set(scene_keys))
    if not keys:
        raise ValueError("Cannot select a VLNVerse scene from an empty catalog")
    scene_seed = scene_selection_metadata(seed)["scene_seed"]
    cycle, index = divmod(scene_seed, len(keys))
    random = np.random.default_rng(np.random.SeedSequence([cycle, 0x5049434B]))
    return keys[int(random.permutation(len(keys))[index])]
