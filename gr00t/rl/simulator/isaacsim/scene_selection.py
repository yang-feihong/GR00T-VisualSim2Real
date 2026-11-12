"""Scene reuse metadata; task RNG streams retain the individual episode seed."""

EPISODES_PER_SCENE = 20


def scene_selection_metadata(seed, *, fixed=False):
    return {
        "policy": "fixed" if fixed else "seed_group",
        "scene_seed": int(seed) // EPISODES_PER_SCENE,
        "episodes_per_scene": EPISODES_PER_SCENE,
    }
