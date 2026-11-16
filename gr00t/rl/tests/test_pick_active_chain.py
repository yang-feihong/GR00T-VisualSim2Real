"""The shipped pick package contains only wired modules and current task stages."""

import ast
from pathlib import Path

import pytest

from gr00t.rl.pick.entry import TOOLS
from gr00t.rl.pick.stages import PickStage, stage_definitions

ROOT = Path(__file__).parents[1] / "pick"


@pytest.mark.parametrize("basket", [False, True])
def test_both_tasks_use_the_complete_current_stage_graph(basket):
    stage, specs, interfaces = stage_definitions(basket=basket)
    assert stage is PickStage
    assert {s.name for s in stage} == {
        "APPROACH_OBJECT",
        "MOVE_TO_GRASP",
        "AXIAL_INSERT",
        "GRASP_OBJECT",
        "LIFT_OBJECT",
        "RECOVER_DROPPED_OBJECT",
        "SUCCESS",
        "FAILURE",
        "PREPARE_BASKET",
        "TRANSFER_PRESET",
        "MOVE_TO_PLACE",
        "RELEASE_OBJECT",
        "CLOSE_AFTER_PLACE",
        "RETURN_MIDDLE",
        "RETRACT_AFTER_PLACE",
        "CLEAR_FOR_RESET",
    }
    assert set(specs) == set(interfaces) == set(stage)
    assert specs[stage.MOVE_TO_GRASP].successors[0] == stage.AXIAL_INSERT
    assert specs[stage.AXIAL_INSERT].successors == (stage.GRASP_OBJECT,)
    assert specs[stage.LIFT_OBJECT].successors[0] == stage.SUCCESS
    restart = ((stage.MOVE_TO_GRASP,) if basket else (stage.APPROACH_OBJECT, stage.MOVE_TO_GRASP))
    assert specs[stage.RECOVER_DROPPED_OBJECT].successors == restart


def test_every_pick_module_is_reachable_from_the_shared_entry_or_supported_tools():
    modules = {p.stem: ast.parse(p.read_text()) for p in ROOT.glob("*.py")}
    # The wiring check treats each top-level package as one module node.
    for package in ROOT.iterdir():
        if package.is_dir() and (package / '__init__.py').is_file():
            body = [node for source in package.rglob('*.py')
                    for node in ast.parse(source.read_text()).body]
            modules[package.name] = ast.Module(body=body, type_ignores=[])
    edges = {}
    for name, tree in modules.items():
        deps = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            if node.module.startswith("gr00t.rl.pick."):
                dependency = node.module.split(".")[3]
                assert dependency in modules, (name, dependency)
                deps.add(dependency)
            elif node.module == "gr00t.rl.pick":
                deps.update(alias.name for alias in node.names)
        edges[name] = deps
    pending = ["scene", "prepare_batch", "entry", "cameras", "__init__", *TOOLS.values()]
    reached = set()
    while pending:
        name = pending.pop()
        if name in reached:
            continue
        reached.add(name)
        pending.extend(edges[name] - reached)
    assert reached == set(modules), sorted(set(modules) - reached)
