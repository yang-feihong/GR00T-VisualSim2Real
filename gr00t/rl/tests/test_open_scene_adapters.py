"""Scene asset formats share policy, including the same hinge goal."""
import math
import pytest
from pxr import Usd,UsdPhysics
from gr00t.rl.auto_open.scene_adapters import opening_goal_from_asset


@pytest.mark.parametrize('asset',['doorman','vlnverse'])
@pytest.mark.parametrize('upper',[80.,90.,105.])
def test_identical_hinge_target_policy(asset,upper):
    stage=Usd.Stage.CreateInMemory();stage.DefinePrim('/Door','Xform')
    hinge=UsdPhysics.RevoluteJoint.Define(stage,'/Door/hinge_joint')
    hinge.CreateUpperLimitAttr(upper)
    assert opening_goal_from_asset(stage,'/Door',math.pi/2)==pytest.approx(math.radians(min(90.,upper)))
