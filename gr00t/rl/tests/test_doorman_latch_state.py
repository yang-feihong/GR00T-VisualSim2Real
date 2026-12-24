"""The real authored bolt/strike supplies the shared door lock observation."""
from types import SimpleNamespace
import math

import pytest
import torch
from pxr import Usd, UsdGeom, UsdPhysics

from gr00t.rl.isaac_utils.playground.env_rand.latch_geometry import build_latch_bolt, build_strike_pocket
from gr00t.rl.scene.doorman_latch_state import DoorManLatchState
from gr00t.rl.robot_control.motion_math import _quat_rotate, _quat_multiply


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('opening', [-1, 1])
def test_bolt_return_after_opening_is_unlocked_and_reclosing_relocks(side, opening):
    stage = Usd.Stage.CreateInMemory()
    root = '/Door'
    UsdGeom.Xform.Define(stage, root)
    UsdGeom.Xform.Define(stage, root + '/frame')
    UsdGeom.Xform.Define(stage, root + '/panel')
    UsdGeom.Xform.Define(stage, root + '/latch_link')
    build_latch_bolt(stage, root + '/latch_link/latch_geom', side, opening)
    UsdPhysics.CollisionAPI.Apply(UsdGeom.Xform.Define(stage, root + '/frame/strike').GetPrim())
    build_strike_pocket(stage, root + '/frame/strike', .45, .1, 1., side, 1.)
    hinge = UsdPhysics.RevoluteJoint.Define(stage, root + '/frame/hinge_joint')
    hinge.CreateBody0Rel().SetTargets([root + '/frame'])
    hinge.CreateBody1Rel().SetTargets([root + '/panel'])
    latch = UsdPhysics.PrismaticJoint.Define(stage, root + '/panel/latch_joint')
    latch.CreateBody1Rel().SetTargets([root + '/latch_link'])
    door = SimpleNamespace(prim_path_for_env=lambda row: root,
                           body_names_for_env=lambda row: ['frame', 'panel', 'latch_link'])
    model = DoorManLatchState(stage, door, 5, 'cpu')
    # Closed; closed/retracted; open/bolt returned; open/retracted; reclosed.
    angle = torch.tensor([0., 0., .2 * opening, .2 * opening, 0.], dtype=torch.float64)
    retraction = torch.tensor([0., .025, 0., .025, 0.], dtype=torch.float64)
    orientation = torch.zeros(5, 4, dtype=torch.float64)
    orientation[:, 0] = torch.cos(angle / 2)
    orientation[:, 3] = torch.sin(angle / 2)
    hinge_pos = torch.tensor([0., -side * .45, 0.], dtype=torch.float64)
    offset = torch.zeros(5, 3, dtype=torch.float64)
    offset[:, 1] = side * (.9 - retraction)
    bolt_pos = hinge_pos + _quat_rotate(orientation, offset)
    bolt_pos[:, 2] = 1.
    # A rotated/translated environment must leave engagement unchanged.
    frame_q = torch.tensor([math.cos(.35), 0., 0., math.sin(.35)], dtype=torch.float64).repeat(5, 1)
    frame_pos = torch.tensor([250., -500., 2.], dtype=torch.float64).repeat(5, 1)
    bodies = torch.zeros(5, 3, 13, dtype=torch.float64)
    bodies[:, 0, :3] = frame_pos
    bodies[:, 0, 3:7] = frame_q
    bodies[:, 2, :3] = frame_pos + _quat_rotate(frame_q, bolt_pos)
    bodies[:, 2, 3:7] = _quat_multiply(frame_q, orientation)
    state = {'door_body_state_w': bodies}
    locked = model.locked(state)
    assert locked.tolist() == [True, False, False, False, True]
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.device = torch.device('cpu')
    state['door_latch_locked'] = locked
    assert fsm.handle_unlocked(state, torch.arange(5)).tolist() == [False, True, True, True, False]
    from gr00t.rl.data_collection.auto_open_collector import AutoOpenStandardEpisodeCollector
    collector = AutoOpenStandardEpisodeCollector.__new__(AutoOpenStandardEpisodeCollector)
    assert collector._door_latch_label({'door_latch_locked': locked[2:3],
        'door_latch_state_source': 'doorman_bolt_strike_geometry'}) == 'unlocked'
    assert collector._latch_state_source == 'doorman_bolt_strike_geometry'
