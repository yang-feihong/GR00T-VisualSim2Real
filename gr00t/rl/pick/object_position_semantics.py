"""Object/room/relation compatibility shared by external initialization and placement."""
import json
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def position_rules():
    return json.loads((Path(__file__).resolve().parents[1] / "config/pick/object_position_rules.json").read_text())


def object_position_rule(asset):
    category = asset.get("category")
    return next((name for name, rule in position_rules()["rules"].items()
                 if category in rule["objects"]), None)


def compatible_regions(asset, entries):
    """Unconfigured categories retain the existing distribution; configured ones are strict."""
    name = object_position_rule(asset)
    if name is None:
        return [True] * len(entries)
    config = position_rules()
    rule = config["rules"][name]
    surface = config["rules"][rule.get("surface_rule", name)]
    regions = surface.get("regions", []) + (config["floor_regions"] if rule.get("allows_floor") else [])
    return [any(entry["room_id"].rsplit("_", 1)[0] in region["rooms"]
                and entry["relation"] in region["relations"]
                and ("anchors" not in region or entry.get("anchor_class") in region["anchors"])
                for region in regions) for entry in entries]
