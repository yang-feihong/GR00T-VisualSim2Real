"""Independent, episode-constant arm paint shared by all manipulation tasks."""

from gr00t.rl.robot_control.appearance import (
    sample_arm_appearance,
    validate_arm_appearance,
    apply_arm_appearance,
    isolate_arm_material_bindings,
)


def configure_door_arm_appearances(args, seeds, recorded=None, recorded_baskets=None):
    """Missing appearance in a replay source means original, regardless of defaults."""
    args.arm_appearances = {}
    args.basket_appearances = {}
    from gr00t.rl.robot_control.basket_appearance import prepare_appearance

    for row, seed in enumerate(seeds):
        episode = {"seed": int(seed)}
        if recorded_baskets is not None and recorded_baskets[row] is not None:
            episode["basket_appearance"] = recorded_baskets[row]
        prepare_appearance(
            episode,
            enabled=getattr(args, "basket_appearance_randomization", "on") == "on",
            replay=recorded is not None or recorded_baskets is not None,
        )
        if "basket_appearance" in episode:
            args.basket_appearances[int(seed)] = episode["basket_appearance"]
        descriptor = (recorded[row] if recorded is not None else
                      sample_arm_appearance(seed, getattr(args, "arm_color_randomization", "on") == "on"))
        if descriptor is not None:
            validate_arm_appearance(descriptor)
            args.arm_appearances[int(seed)] = descriptor


def apply_door_arm_appearances(args, runner, seeds):
    if getattr(args, "collection_camera_mode", "none") == "none":
        return
    stage = runner.env.sim.stage
    if any(not value["original"] for value in args.arm_appearances.values()):
        isolate_arm_material_bindings(stage, [f"/World/envs/env_{row}/Robot" for row in range(len(seeds))])
    from gr00t.rl.robot_control.basket_appearance import apply_appearance

    for row, seed in enumerate(seeds):
        descriptor = args.arm_appearances.get(int(seed))
        if descriptor is not None:
            apply_arm_appearance(stage, f"/World/envs/env_{row}/Robot", descriptor)
        basket = args.basket_appearances.get(int(seed))
        if basket is not None:
            apply_appearance(stage, f"/World/envs/env_{row}/Robot", basket)
