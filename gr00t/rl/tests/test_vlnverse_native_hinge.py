"""The batch hinge gate preserves source geometry and exposes its limited scope."""
import pytest
from pxr import Usd,UsdPhysics
from gr00t.rl.tests.test_vlnverse_native_articulation import native_fixture
from gr00t.rl.vlnverse_doors.native_hinge import build_hinge_probe


@pytest.mark.parametrize('sign',[-1,1])
def test_hinge_probe_preserves_all_hardware_and_original_world_geometry(tmp_path,sign):
    record,_=native_fixture(tmp_path,.37)
    stage=Usd.Stage.CreateInMemory();result=build_hinge_probe(stage,record,sign)
    assert result['initial_geometry_audit']['geometry_count']==4
    assert result['initial_geometry_audit']['max_world_vertex_error_m']<1e-7
    assert sum(r['body']=='door_panel' for r in result['copied_geometry'])==3
    joint=UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(result['hinge_joint']))
    assert joint.GetUpperLimitAttr().Get()==12.
    assert not result['complete_adaptation_verified']
    assert result['handle_latch_gate']=='not_part_of_this_hinge_probe'


def test_unassigned_geometry_requires_explicit_ownership_and_is_never_discarded(tmp_path):
    record,_=native_fixture(tmp_path,0.)
    record['meshes'][0]['role']='unassigned_auxiliary'
    with pytest.raises(ValueError,match='ownership needs review'):
        build_hinge_probe(Usd.Stage.CreateInMemory(),record,1)
