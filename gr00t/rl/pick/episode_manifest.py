"""Snapshot prepared episodes and initial rejections without resampling."""

import argparse
import json
from pathlib import Path


def build_manifests(prepared, seeds, output):
    """Snapshot every requested row, including initial scene rejection rows."""
    from gr00t.rl.task_runtime import BatchIdentity

    seeds = BatchIdentity(tuple(seeds)).seeds
    records = {}
    for path in prepared:
        for row in json.loads(Path(path).read_text()):
            seed = int(row["seed"])
            if seed in records and records[seed] != row:
                raise ValueError(f"Conflicting prepared scene descriptors for seed {seed}")
            records[seed] = row
    missing = set(seeds) - records.keys()
    if missing:
        raise ValueError(f"Missing prepared seed descriptors: {sorted(missing)}")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite immutable scene manifest: {output}")
    paths, scenes = {}, set()
    for seed in seeds:
        row = records[seed]
        if "episode" in row:
            episode = row["episode"]
            if int(episode["seed"]) != seed:
                raise ValueError(f"Prepared episode differs from its seed key: {seed}")
            scenes.add(str(Path(episode["scene_usd_path"]).resolve()))
        elif "rejection" not in row:
            raise ValueError(f"Prepared seed has neither episode nor rejection: {seed}")
    output.mkdir(parents=True)
    episodes = output / "episodes"
    episodes.mkdir()
    for seed in seeds:
        destination = episodes / f"seed_{seed}.json"
        destination.write_text(json.dumps(records[seed], indent=2) + "\n")
        paths[str(seed)] = str(destination.resolve())
    (output / "episodes.json").write_text(json.dumps(paths, indent=2) + "\n")
    (output / "metadata.json").write_text(
        json.dumps(
            {
                "seed_count": len(seeds),
                "scene_count": len(scenes),
                "prepared_sources": [str(Path(path).resolve()) for path in prepared],
                "initial_rejections": sum("rejection" in records[seed] for seed in seeds),
            },
            indent=2,
        )
        + "\n"
    )
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--prepared", type=Path, nargs="+", required=True)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--seed-end", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = build_manifests(
        args.prepared, range(args.seed_start, args.seed_end + 1), args.output
    )
    print(json.dumps({"output": str(args.output), "seeds": len(paths)}), flush=True)


if __name__ == "__main__":
    main()
