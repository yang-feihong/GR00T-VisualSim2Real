"""Prepare one rank's episodes before Kit starts, in one preprocessing process."""

import argparse
import copy
import json
import sys
from pathlib import Path

LOWLEVEL_ROOT = Path(__file__).resolve().parents[1] / "third_party/visual_wholebody_lowlevel"
sys.path.insert(0, str(LOWLEVEL_ROOT))

from gr00t.rl.pick.basket_preparation import prepare_basket_batch  # noqa: E402
from gr00t.rl.pick.external_preparation import prepare_external_batch  # noqa: E402
from gr00t.rl.pick.prepare import NoValidInitialScene  # noqa: E402
from gr00t.rl.pick.scene_selection import PreparationSceneCache  # noqa: E402


def local_episode_descriptor(episode):
    """Serialized canonical episodes use world coordinates; spawning adds origins."""
    episode = copy.deepcopy(episode)
    for key in ("physics_scene_usd_path", "planning_scene_usd_path", "scene_scope"):
        episode.pop(key, None)
    origin = episode.pop("batch_scene_origin_m", None)
    if origin is not None:
        for descriptor in (
            episode,
            *episode.get("distractors", []),
            *([episode["external_support"]] if "external_support" in episode else []),
        ):
            descriptor["object_position"] = [
                value - offset for value, offset in zip(descriptor["object_position"], origin)
            ]
            descriptor["support_z"] -= origin[2]
        for key in ("base_xy", "station_xy"):
            episode[key] = [value - offset for value, offset in zip(episode[key], origin[:2])]
    return episode


def main():
    from gr00t.rl.batch_workflow import bind_rank_parent_lifetime

    bind_rank_parent_lifetime()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--task", choices=("external", "basket", "place_external"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes-root", type=Path, default=Path("/datasets/vlnverse_scenes"))
    parser.add_argument("--episodes-manifest", type=Path)
    parser.add_argument("--support", default="any")
    parser.add_argument("--semantic-sampling-config", type=Path)
    parser.add_argument("--scene-id")
    parser.add_argument("--asset")
    parser.add_argument("--operation", choices=("pick_place", "pick_only", "place_only"), default="pick_only")
    parser.add_argument("--basket-appearance", choices=("on", "off"), default="on")
    parser.add_argument("--arm-color", choices=("on", "off"), default="on")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if (args.task == "place_external") != (args.operation == "place_only"):
        parser.error("place_external requires place_only")
    print(
        f"[pick:prepare] source_root={Path(__file__).resolve().parents[3]} "
        f"task={args.task} seeds={len(args.seeds)}",
        flush=True,
    )
    supplied = json.loads(args.episodes_manifest.read_text()) if args.episodes_manifest else {}
    rows = []
    scene_cache = PreparationSceneCache()
    requested = [seed for seed in args.seeds if str(seed) not in supplied]
    prepare = prepare_external_batch if args.task == "external" else prepare_basket_batch
    options = {"scene_id": args.scene_id, "asset_name": args.asset}
    if args.task == "external":
        options["support"] = args.support
        options["sampling_config"] = args.semantic_sampling_config
    if args.operation in ("pick_place", "place_only"):
        from gr00t.rl.pick.transfer_preparation import prepare_transfer_batch

        prepare = prepare_transfer_batch
        options.update(task=args.task, support=args.support, sampling_config=args.semantic_sampling_config)
    prepared = (
        prepare(
            requested,
            args.scenes_root,
            scene_cache,
            **options,
        )
        if requested
        else {}
    )
    imported = {}
    for seed in args.seeds:
        if str(seed) not in supplied:
            continue
        raw = json.loads(Path(supplied[str(seed)]).read_text())
        if "rejection" in raw:
            if int(raw["seed"]) != seed:
                raise ValueError("Explicit rejection seed differs from its rank assignment")
            imported[seed] = raw
        else:
            episode = local_episode_descriptor(raw.get("episode", raw))
            if int(episode["seed"]) != seed:
                raise ValueError("Explicit episode seed differs from its rank assignment")
            imported[seed] = {"episode": episode}
    for seed in args.seeds:
        output = args.output.parent / f"seed_{seed}/scene.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        try:
            if str(seed) in supplied:
                supplied_row = imported[seed]
                if "rejection" in supplied_row:
                    rows.append({"seed": seed, "rejection": supplied_row["rejection"]})
                    output.write_text(json.dumps(rows[-1], indent=2) + "\n")
                    continue
                episode = supplied_row["episode"]
                if isinstance(episode, NoValidInitialScene):
                    raise episode
            else:
                episode = prepared[seed]
                if isinstance(episode, NoValidInitialScene):
                    raise episode
            if not args.replay and (args.operation in ("pick_place", "place_only")
                                    or episode.get("pick_operation") in ("pick_place", "place_only")):
                from gr00t.rl.pick.transfer_inputs import validate_transfer_input

                if episode.get("pick_operation") != args.operation:
                    raise NoValidInitialScene("complete_transfer_input_operation_mismatch")
                validate_transfer_input(episode, task=args.task)
            from gr00t.rl.robot_control.appearance import prepare_arm_appearance

            prepare_arm_appearance(episode, enabled=args.arm_color == "on", replay=args.replay)
            from gr00t.rl.robot_control.basket_appearance import prepare_appearance

            prepare_appearance(
                episode, enabled=args.basket_appearance == "on", replay=args.replay
            )
            output.write_text(json.dumps(episode, indent=2) + "\n")
            rows.append({"seed": seed, "episode": episode})
        except NoValidInitialScene as error:
            rows.append(
                {"seed": seed, "rejection": {"reason": str(error), "details": error.details}}
            )
            output.write_text(json.dumps(rows[-1], indent=2) + "\n")
    args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
