"""Scene asset formats share policy, including hinge goal and floor gating."""
import math
from types import SimpleNamespace
import pytest
import torch
from pxr import Usd,UsdPhysics
from gr00t.rl.auto_open.scene_adapters import opening_goal_from_asset,floor_support_from_env


@pytest.mark.parametrize('asset',['doorman','vlnverse'])
@pytest.mark.parametrize('upper',[80.,90.,105.])
def test_identical_hinge_target_policy(asset,upper):
    stage=Usd.Stage.CreateInMemory();stage.DefinePrim('/Door','Xform')
    hinge=UsdPhysics.RevoluteJoint.Define(stage,'/Door/hinge_joint')
    hinge.CreateUpperLimitAttr(upper)
    assert opening_goal_from_asset(stage,'/Door',math.pi/2)==pytest.approx(math.radians(min(90.,upper)))


def test_flat_scene_has_same_support_contract():
    support=floor_support_from_env(SimpleNamespace())
    support.prepare(torch.tensor([0]))
    corners=torch.zeros(1,4,8,3)
    assert support(torch.tensor([0]),corners).item()
    corners[0,0,0,0]=float('nan')
    assert not support(torch.tensor([0]),corners).item()
