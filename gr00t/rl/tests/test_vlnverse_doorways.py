"""Room constraints must survive native door yaw and cannot jump through walls."""

from gr00t.rl.data_collection.episode import EpisodeData
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gr00t.rl.vlnverse_doors.catalog import rectangle, sweep_limit
from gr00t.rl.scene.collision_grid import CollisionGrid
from gr00t.rl.vlnverse_doors.runtime import robot_side
from gr00t.rl.vlnverse_doors.scene_queries import RoomClearance


def clearance_from_fixture(grid, origins):
    """Path unit tests inject maps; real USD generation is tested separately."""
    from unittest.mock import patch
    record = dict(source_usd='synthetic-scene', source_prim='/TargetDoor', center=[0, 0, 0])
    with patch('gr00t.rl.vlnverse_doors.room_geometry.load_room_grid', return_value=grid):
        return RoomClearance([dict(record) for _ in origins], origins, 'cpu')


def test_hinge_relative_push_and_pull_choose_opposite_sides():
    assert robot_side({'door_open_io':'in'},'push') == 'positive_x'
    assert robot_side({'door_open_io':'in'},'pull') == 'negative_x'
    assert robot_side({'door_open_io':'out'},'push') == 'negative_x'
    assert robot_side({'door_open_io':'out'},'pull') == 'positive_x'


def test_clear_destination_does_not_justify_crossing_a_wall():
    grid=CollisionGrid([-3,-3],[3,3],.02)
    grid.occupied[:,grid.pixels([0,0])[0]]=1
    assert not grid.line_free(np.array([-1.,0]),np.array([1.,0]),.35)
    assert grid.line_free(np.array([-2.,0]),np.array([-1.,0]),.35)


def test_environment_can_limit_only_one_swing_direction():
    grid=CollisionGrid([-2,-2],[2,2],.01)
    import cv2
    obstacle=rectangle(np.array([.65,.55]),np.array([1.,0]),np.array([0.,1]),.20,.10)
    cv2.fillConvexPoly(grid.occupied,grid.pixels(obstacle),1)
    panel=rectangle(np.array([.5,0]),np.array([0.,1]),np.array([1.,0]),.02,.45)
    positive=sweep_limit(grid,panel,np.zeros(2),1)
    negative=sweep_limit(grid,panel,np.zeros(2),-1)
    assert 5 < positive < 80
    assert negative >= 90


@pytest.mark.parametrize('yaw',[0.,.37,math.pi/2,math.pi,-math.pi/2])
def test_obstacle_shortens_traversal_in_native_door_frame(tmp_path,yaw):
    import cv2
    grid=CollisionGrid([-4,-4],[4,4],.02)
    n=np.array([math.cos(yaw),math.sin(yaw)])
    t=np.array([-n[1],n[0]])
    obstacle=rectangle(2*n,n,t,.05,2.)
    cv2.fillConvexPoly(grid.occupied,grid.pixels(obstacle),1)
    p=tmp_path/'grid.npz';grid.save(p)
    q=clearance_from_fixture(grid,torch.zeros(1,3))
    fsm=SimpleNamespace(num_envs=1,device='cpu',door_forward=torch.tensor([[*n,0]],dtype=torch.float32),
        through_command_xy=torch.tensor([1.334*n],dtype=torch.float32),initial_door_root=torch.zeros(1,7))
    q.fit_traversal(fsm)
    depth=float((fsm.through_command_xy[0]*torch.tensor(n)).sum())
    assert .5 <= depth < 1.3
    assert abs(float((fsm.through_command_xy[0]*torch.tensor(t)).sum())) < 1e-6


@pytest.mark.parametrize('yaw',[0.,.47,math.pi/2,math.pi])
@pytest.mark.parametrize('blocked',[False,True])
def test_traversal_preserves_sampled_lateral_and_only_reduces_forward_target(tmp_path,yaw,blocked):
    import cv2
    grid=CollisionGrid([-4,-4],[4,4],.01)
    n=np.array([math.cos(yaw),math.sin(yaw)])
    t=np.array([-n[1],n[0]])
    if blocked:
        cv2.fillConvexPoly(grid.occupied,grid.pixels(rectangle(1.8*n+.12*t,n,t,.03,.15)),1)
    path=tmp_path/'fixed_lateral.npz';grid.save(path)
    room=clearance_from_fixture(grid,torch.zeros(1,3))
    original=torch.tensor([1.334*n+.12*t],dtype=torch.float32)
    fsm=SimpleNamespace(num_envs=1,device='cpu',
        door_forward=torch.tensor([[*n,0]],dtype=torch.float32),
        through_command_xy=original.clone(),initial_door_root=torch.zeros(1,7),
        through_lateral_offset=torch.tensor([.12]),passage_requested_offset=torch.tensor([.12]),
        panel_station_command_xy=torch.tensor([[-.85,.12]]))
    station=fsm.panel_station_command_xy.clone()
    room.fit_traversal(fsm)
    delta=original-fsm.through_command_xy
    shortening=(delta*torch.tensor(n)).sum().item()
    assert abs(float((delta*torch.tensor(t)).sum()))<1e-6
    assert fsm.through_lateral_offset.item()==pytest.approx(.12)
    assert fsm.passage_requested_offset.item()==pytest.approx(.12)
    torch.testing.assert_close(fsm.panel_station_command_xy,station,atol=0.,rtol=0.)
    if blocked:
        assert shortening>0.
    else:
        torch.testing.assert_close(fsm.through_command_xy,original,atol=0.,rtol=0.)


@pytest.mark.parametrize('body,allowed',[('FL_foot',True),('link06',False),('FR_calf',False)])
def test_native_floor_contact_retains_nonfoot_rejection(body,allowed):
    from gr00t.rl.data_collection.door_acceptance import _contact_acceptance_summary
    episode=EpisodeData(episode_index=0,seed=0,observation_state=np.zeros((1,58)),action=np.zeros((1,25)),images={},raw_audit={},raw_contacts=[dict(frame_index=0,body_a_path='/World/envs/env_0/Robot/'+body,body_b_path='/World/envs/env_0/VlnverseScene/Meshes/floor/floor_0000/Meshes/floor_0000/group_0000/mesh_0000',max_contact_force=20.,max_penetration_depth=.001,max_normal_impulse=.1)])
    result=_contact_acceptance_summary(episode,np.array(['PASS_THROUGH_DOORWAY']))
    assert (not result['abnormal']) == allowed


def test_floor_lamp_is_not_ground():
    from gr00t.rl.simulator.isaacsim.scene_semantics import is_walkable_ground_path
    assert not is_walkable_ground_path('/World/envs/env_0/VlnverseScene/Meshes/other/floor_lamp_0000')


@pytest.mark.parametrize('root', ['/World/envs/env_0/door_left',
    '/World/envs/env_0/VlnverseScene/InteractiveDoors/Door_test'])
def test_selected_door_frame_cannot_be_reclassified_as_native_ground(root):
    from gr00t.rl.data_collection.door_acceptance import _contact_acceptance_summary
    row=dict(frame_index=0,body_a_path='/World/envs/env_0/Robot/FL_foot',
        body_b_path=root+'/source_frame/native_cad/source_0000',max_contact_force=20.,
        max_penetration_depth=.001,max_normal_impulse=.1,
        contact_point_world=[0.,0.,0.],contact_normal_world=[0.,0.,1.])
    episode=EpisodeData(episode_index=0,seed=0,observation_state=np.zeros((1,58)),
        action=np.zeros((1,25)),images={},raw_audit={},raw_contacts=[row],
        provenance=dict(vlnverse_doorway=dict(center=[0.,0.,0.]),
                        door_asset=dict(stage_prim_path=root)))
    result=_contact_acceptance_summary(episode,np.array(['PASS_THROUGH_DOORWAY']))
    assert result['abnormal'][0]['reason']=='unclassified_robot_environment_contact'
    assert result['class_maxima']['foot_ground']['rows']==0


@pytest.mark.parametrize('yaw',[0.,.37,1.91])
def test_room_route_uses_height_and_separate_rigid_bodies(yaw):
    from gr00t.rl.vlnverse_doors.room_geometry import RoomGeometry
    # A tabletop: the same XY footprint can be below, above, or intersect it.
    triangles=np.array([[[-2,-2,.8],[2,-2,.8],[2,2,.8]],
                        [[-2,-2,.8],[2,2,.8],[-2,2,.8]]],np.float32)
    geometry=RoomGeometry(triangles,'cpu')
    signs=torch.tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    corners=signs[None]*torch.tensor([.20,.12,.10])
    rotation=torch.tensor([[math.cos(yaw),-math.sin(yaw),0.],
                           [math.sin(yaw),math.cos(yaw),0.],[0.,0.,1.]])
    corners=corners@rotation.T+torch.tensor([[0.,0.,.4],[0.,0.,.8],[0.,0.,1.2]])[:,None]
    assert geometry.clear(corners).tolist()==[True,False,True]
    # Crossing a triangle through the middle of a box must be detected even
    # when none of its corners lies close to the surface.
    assert not bool(geometry.clear(corners[1:2],margin=0.)[0])


@pytest.mark.parametrize('shape_name,axis,expected',[
    ('Cylinder','X',[.1,.015,.015]),('Cylinder','Y',[.015,.1,.015]),
    ('Capsule','Z',[.015,.015,.115]),('Cube','Z',[.1,.1,.1]),
])
def test_reset_bounds_use_authored_shape_dimensions(shape_name,axis,expected):
    from pxr import Usd,UsdGeom,UsdPhysics
    from gr00t.rl.envs.door.reset_sampling import collider_boxes
    stage=Usd.Stage.CreateInMemory()
    root=UsdGeom.Xform.Define(stage,'/Root').GetPrim()
    shape=getattr(UsdGeom,shape_name).Define(stage,'/Root/handle')
    if shape_name=='Cube':
        shape.CreateSizeAttr(.2)
    else:
        shape.CreateRadiusAttr(.015);shape.CreateHeightAttr(.2);shape.CreateAxisAttr(axis)
    # Deliberately stale authored extent must not turn a 3cm handle into metres.
    shape.CreateExtentAttr([(-1.,-1.,-1.),(1.,1.,1.)])
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    boxes=collider_boxes(stage,root)
    assert len(boxes)==1
    np.testing.assert_allclose(boxes[0][3],expected,atol=1e-7)


def test_portable_catalog_checks_source_identity(tmp_path,monkeypatch):
    import hashlib
    from gr00t.rl.vlnverse_doors.runtime import resolve_records
    source=tmp_path/'room'/'start_result_navigation.usd'
    source.parent.mkdir();source.write_bytes(b'immutable-source')
    grid=tmp_path/'grid.npz';grid.write_bytes(b'existing-cache')
    monkeypatch.setenv('VLNVERSE_SCENES_ROOT',str(tmp_path))
    record=dict(id='fixture',native_candidate_result='fixture-candidate.json',
                source_usd='room/start_result_navigation.usd',collision_grid=str(grid),
                source_root_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    assert resolve_records([record])[0]['source_usd']==str(source)
    source.write_bytes(b'changed-source')
    with pytest.raises(ValueError,match='remeasure doorway catalog'):
        resolve_records([record])


@pytest.mark.parametrize('body,z,normal,allowed',[
    ('FR_foot',0.,[0.,0.,1.],True),('FR_foot',.006,[0.,0.,1.],True),('FR_foot',0.,[1.,0.,0.],False),
    ('FR_foot',.1,[0.,0.,1.],False),('FR_calf',0.,[0.,0.,1.],False),
    ('FR_foot',.001,[.238,0.,.971],True),('FR_foot',.001,[.57,0.,.82],False),
])
def test_native_wall_ground_faces_only_allow_level_foot_support(body,z,normal,allowed):
    from gr00t.rl.data_collection.door_acceptance import _native_door_ground_support
    episode=SimpleNamespace(provenance={'vlnverse_doorway':{'center':[0.,0.,.009]}})
    robot='/World/envs/env_0/Robot/'+body
    scene='/World/envs/env_0/VlnverseScene/Meshes/wall/wall_0014/Meshes/wall_0014/mesh_0000'
    row={'contact_point_world':[1.,2.,z],'contact_normal_world':normal}
    assert _native_door_ground_support(episode,row,robot,scene)==allowed
    episode.provenance={}
    assert not _native_door_ground_support(episode,row,robot,scene)



@pytest.mark.parametrize('yaw',[.37,math.pi/2,-math.pi])
@pytest.mark.parametrize('io',['in','out'])
@pytest.mark.parametrize('motion',['push','pull'])
def test_recorded_initial_heading_recovers_native_source_motion(yaw,io,motion):
    from gr00t.rl.vlnverse_doors.runtime import recorded_motion
    record={'normal_xy':[math.cos(yaw),math.sin(yaw)],'door_open_io':io}
    positive=robot_side(record,motion)=='positive_x'
    heading=yaw+math.pi if positive else yaw
    provenance={'initial_root_pose_w':[0.,0.,.545,math.cos(heading/2),0.,0.,math.sin(heading/2)]}
    assert recorded_motion(record,provenance)==motion


def test_room_collision_excludes_disabled_mesh_and_ground_wall_faces(tmp_path):
    from pxr import Usd,UsdGeom,UsdPhysics
    from gr00t.rl.vlnverse_doors.room_geometry import room_triangles
    source=tmp_path/'room.usda'
    stage=Usd.Stage.CreateNew(str(source))
    UsdGeom.Xform.Define(stage,'/Root/door')
    vertices=[(-1.,-1.,0.),(1.,-1.,0.),(1.,1.,0.), # ground face
              (0.,0.,0.),(0.,1.,0.),(0.,0.,1.), # vertical wall
              (-1.,-1.,1.),(1.,-1.,1.),(1.,1.,1.)] # raised tabletop-like face
    for name,enabled in [('wall_0001',True),('wall_0002',False)]:
        mesh=UsdGeom.Mesh.Define(stage,'/Root/Meshes/wall/'+name+'/mesh')
        mesh.CreatePointsAttr(vertices);mesh.CreateFaceVertexCountsAttr([3,3,3])
        mesh.CreateFaceVertexIndicesAttr(list(range(9)))
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(enabled)
    stage.GetRootLayer().Save()
    record={'source_usd':str(source),'source_prim':'/Root/door','collision_grid':str(tmp_path/'grid.npz'),'center':[0.,0.,.009]}
    triangles=room_triangles(record)
    assert triangles.shape==(2,3,3)
    assert not (np.abs(triangles[:,:,2])<=.005).all(-1).any()


def test_env0_clone_retains_each_rooms_native_door_schemas():
    from pxr import Sdf,Usd,UsdGeom,UsdPhysics
    from gr00t.rl.simulator.isaacsim.scene_physics import clone_preserving_asset_specs
    stage=Usd.Stage.CreateInMemory();paths=[]
    for row,side in enumerate(('right','left')):
        prefix=f'/World/envs/env_{row}'
        scene=UsdGeom.Xform.Define(stage,prefix+'/VlnverseScene').GetPrim()
        scene.SetCustomDataByKey('native_scene',str(row))
        door=UsdGeom.Xform.Define(stage,prefix+'/door_'+side).GetPrim()
        body=UsdGeom.Cube.Define(stage,str(door.GetPath())+'/handle').GetPrim()
        UsdPhysics.CollisionAPI.Apply(body)
        UsdPhysics.RigidBodyAPI.Apply(body)
        paths.extend([str(scene.GetPath()),str(door.GetPath())])
    def clone():
        Sdf.CopySpec(stage.GetRootLayer(),'/World/envs/env_0',stage.GetRootLayer(),'/World/envs/env_1')
    clone_preserving_asset_specs(stage,paths,clone)
    assert stage.GetPrimAtPath('/World/envs/env_1/VlnverseScene').GetCustomDataByKey('native_scene')=='1'
    handle=stage.GetPrimAtPath('/World/envs/env_1/door_left/handle')
    assert handle.HasAPI(UsdPhysics.CollisionAPI)
    assert handle.HasAPI(UsdPhysics.RigidBodyAPI)


def test_low_sill_missing_from_body_grid_is_added_without_overwriting_it(tmp_path):
    from pxr import Usd,UsdGeom,UsdPhysics
    source=tmp_path/'scene.usda';stage=Usd.Stage.CreateNew(str(source))
    UsdGeom.Xform.Define(stage,'/Root/door')
    mesh=UsdGeom.Mesh.Define(stage,'/Root/Meshes/wall/low_sill')
    mesh.CreatePointsAttr([(.8,-1.,.02),(.8,1.,.02),(.8,1.,.06),(.8,-1.,.06)])
    mesh.CreateFaceVertexCountsAttr([3,3]);mesh.CreateFaceVertexIndicesAttr([0,1,2,0,2,3])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim());stage.GetRootLayer().Save()
    path=tmp_path/'body_grid.npz';CollisionGrid([-2,-2],[2,2],.02).save(path)
    record={'source_usd':str(source),'source_prim':'/Root/door','collision_grid':str(path),'center':[0.,0.,.009]}
    query=RoomClearance([record],torch.zeros(1,3),'cpu')
    assert float(query.clearance(torch.tensor([0]),torch.tensor([[[.8,0.]]]))[0,0])==0.
    assert 'low_obstacles_included' not in record
    assert not path.with_name('body_grid_ground015_v1.npz').exists()
    assert CollisionGrid.load(path).occupied.sum()==0


def test_unvalidated_pull_workspace_is_excluded_from_default_but_can_be_debugged():
    from gr00t.rl.vlnverse_doors.runtime import catalog_candidates
    push_only={'id':'narrow:1','scene_id':'narrow','enabled_motions':['push'],'task_environment':{'classification':'interior'}}
    both={'id':'open:1','scene_id':'open','enabled_motions':['push','pull'],'task_environment':{'classification':'interior'}}
    data={'doorways':[push_only,both]}
    assert catalog_candidates(data,'pull')==[both]
    assert catalog_candidates(data,'push')==[push_only,both]
    assert catalog_candidates(data,'pull',doorway_id='narrow:1')==[push_only]


def test_entrance_and_unclassified_doors_cannot_bypass_task_filter_with_explicit_id():
    from gr00t.rl.vlnverse_doors.runtime import catalog_candidates
    interior={'id':'room:1','scene_id':'room','task_environment':{'classification':'interior'}}
    entrance={'id':'house:1','scene_id':'house','task_environment':{'classification':'exterior'}}
    unknown={'id':'unknown:1','scene_id':'unknown'}
    data={'doorways':[interior,entrance,unknown]}
    for motion in ('push','pull'):
        assert catalog_candidates(data,motion)==[interior]
        assert catalog_candidates(data,motion,doorway_id=entrance['id'])==[]
        assert catalog_candidates(data,motion,scene_id=entrance['scene_id'])==[]
        assert catalog_candidates(data,motion,doorway_id=unknown['id'])==[]


def test_traversal_keeps_lateral_foot_swing_before_next_door_jamb(tmp_path):
    import cv2
    grid=CollisionGrid([-3,-3],[4,3],.01)
    # The frozen foot fits at y=.20, but its gait reaches the side jamb at .27.
    cv2.fillConvexPoly(grid.occupied,grid.pixels(rectangle(np.array([1.65,.30]),
        np.array([1.,0]),np.array([0.,1]),.05,.03)),1)
    path=tmp_path/'next_jamb.npz';grid.save(path)
    room=clearance_from_fixture(grid,torch.zeros(1,3))
    class Geometry:
        half=torch.tensor([[.30,.20,.10]])
        def local_boxes(self,joints):
            return torch.zeros(1,1,3),torch.eye(3)[None,None]
    env=SimpleNamespace(_door_robot_reset_geometry=Geometry(),arm_joint_ids=[0],
                        robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros(1,1))))
    fsm=SimpleNamespace(num_envs=1,device='cpu',door_forward=torch.tensor([[1.,0,0]]),
        through_command_xy=torch.tensor([[1.8,0]]),initial_door_root=torch.zeros(1,7),
        env=env,middle_arm_joint_target=torch.zeros(1,1))
    room.fit_traversal(fsm)
    assert .5 <= float(fsm.room_traversal_depth[0]) < 1.2


def test_blocked_traversal_does_not_abort_door_initialization_or_change_line(tmp_path):
    grid=CollisionGrid([-3,-3],[4,3],.02)
    grid.occupied[:]=1
    path=tmp_path/'blocked.npz';grid.save(path)
    room=clearance_from_fixture(grid,torch.zeros(1,3))
    original=torch.tensor([[1.334,.12]])
    fsm=SimpleNamespace(num_envs=1,device='cpu',door_forward=torch.tensor([[1.,0,0]]),
                        through_command_xy=original.clone(),initial_door_root=torch.zeros(1,7))
    room.fit_traversal(fsm)
    assert not fsm.room_traversal_available.item()
    torch.testing.assert_close(fsm.through_command_xy,original)


def test_crossing_entry_resets_coupled_path_before_stage_planning():
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    calls=[]
    from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory
    fsm=SimpleNamespace(
        through_trajectory=BasePoseTrajectory(1, 'cpu'),
        env=SimpleNamespace(arm_joint_safety_targets=torch.zeros(1,6)),
        through_retracted_joint_target=torch.ones(1,6),
        Stage=SimpleNamespace(PASS_THROUGH_DOORWAY=17),
        transition=lambda rows,stage:calls.append(('stage',rows.tolist(),stage)))
    for name in ('through_path_previous_index','through_best_station_error',
                 'through_no_progress_steps','through_settle_steps','through_middle_ready_steps',
                 'through_motion_ready','through_entry_stable_steps','stage_steps',
                 'through_arm_only','through_reset_started'):
        setattr(fsm,name,torch.zeros(1))
    fsm.reset_base_arrival = lambda rows,profile: None
    TensorDoorFSM.begin_pass_through_doorway(fsm,torch.tensor([0]))
    assert calls==[('stage',[0],17)]
    assert not fsm.through_trajectory.length.any()
    assert not fsm.through_retracted_joint_target.any()
    assert fsm.stage_steps.item()==1


def test_repeated_room_grids_build_one_distance_field_and_keep_env_offsets(tmp_path, monkeypatch):
    import gr00t.rl.vlnverse_doors.scene_queries as queries
    path=tmp_path/'shared.npz'
    grid=CollisionGrid([-2,-2],[2,2],.02)
    grid.occupied[90:110,90:110]=1
    grid.save(path)
    calls=[]
    transform=queries.distance_transform_edt
    def counted(values):
        calls.append(values.shape)
        return transform(values)
    monkeypatch.setattr(queries,'distance_transform_edt',counted)
    origins=torch.tensor([[0.,0.,0.],[40.,0.,0.],[80.,0.,0.]])
    query=clearance_from_fixture(grid,origins)
    assert len(calls)==1
    assert query.distance.shape[0]==1
    assert query.grids[0] is query.grids[2]
    points=origins[:,:2,None].transpose(1,2)+torch.tensor([[[0.,0.],[1.,1.]]])
    distances=query.clearance(torch.arange(3),points)
    assert torch.equal(distances[0],distances[1])
    assert torch.equal(distances[1],distances[2])
    assert (distances[:,0]==0).all() and (distances[:,1]>.5).all()
