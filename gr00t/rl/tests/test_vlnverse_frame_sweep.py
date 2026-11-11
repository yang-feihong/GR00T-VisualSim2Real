"""Frame-stop evidence must respect holes and distinguish intrinsic geometry."""
import numpy as np
from shapely.geometry import Point
from pxr import Usd,UsdGeom

from gr00t.rl.tests.test_vlnverse_dimensions import box
from gr00t.rl.vlnverse_doors.catalog import mesh_triangles
from gr00t.rl.vlnverse_doors.frame_sweep import section_geometry,probe_sections


def triangles(center,half):
    stage=Usd.Stage.CreateInMemory();box(stage,'/box',center,half)
    return mesh_triangles(stage.GetPrimAtPath('/box'),UsdGeom.XformCache())


def test_closed_box_section_and_hollow_frame_keep_different_interiors():
    outer=triangles([0,0,1],[1,1,1])
    inner=triangles([0,0,1],[.5,.5,1])
    solid=section_geometry(outer,.71)
    hollow=section_geometry(np.concatenate([outer,inner]),.71)
    assert solid.area==4.
    assert hollow.area==3.
    assert solid.contains(Point(0,0))
    assert not hollow.contains(Point(0,0))


def test_frame_probe_keeps_evidence_without_claiming_original_opening_sign():
    leaf=[triangles([.5,0,1],[.5,.02,1])]
    # Rebate on one face of the free edge: negative rotation crosses it.
    frame=[triangles([.97,-.08,1],[.05,.04,1])]
    result=probe_sections(frame,leaf,[0,0],[.7,1.3])
    assert result['status']=='one_direction_has_sampled_frame_interference'
    assert result['signs']['-1']['sampled_angles_with_increased_solid_overlap']
    assert not result['signs']['1']['sampled_angles_with_increased_solid_overlap']
    assert result['inferred_opening_sign'] is None
    assert not result['source_opening_direction_verified']
    assert not result['environment_or_robot_used']
