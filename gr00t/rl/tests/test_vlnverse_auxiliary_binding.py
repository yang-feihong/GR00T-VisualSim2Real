import numpy as np
import pytest
from gr00t.rl.vlnverse_doors.auxiliary_binding import assign_auxiliary


def box(lo,hi):
    return np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])


@pytest.mark.parametrize('yaw',[0.,.8,2.1])
def test_common_ownership_is_geometric_and_tracks_world_transform(yaw):
    c,s=np.cos(yaw),np.sin(yaw);rotation=np.array([[c,s,0],[-s,c,0],[0,0,1]])
    offset=np.array([2.,-3.,1.7])
    leaf=box([-.02,0,0],[.02,.8,2])@rotation+offset
    parts={'threshold':box([-.1,0,-.001],[.1,.8,0]),'inset':box([.01,.1,.1],[.01,.7,1.9]),
           '/upper/panel':box([-.02,0,2.01],[.02,.8,2.4]),'detached':box([8,8,0],[8.001,8.7,1.8])}
    parts={k:v@rotation+offset for k,v in parts.items()}
    r=assign_auxiliary(parts,leaf,[c,s],{'upper_panel_groups':['/upper']})
    assert r['assignments']=={'threshold':'source_frame','inset':'door_panel','/upper/panel':'source_frame','detached':'source_frame'}
    assert not r['unresolved'] and not r['original_auxiliary_motion_verified']


def test_nearby_unclassified_hardware_is_not_silently_assigned():
    leaf=box([-.02,0,0],[.02,.8,2]);parts={'unknown':box([.1,.5,.8],[.2,.6,.9])}
    r=assign_auxiliary(parts,leaf,[1,0],{})
    assert r['unresolved']==['unknown'] and not r['assignments']
