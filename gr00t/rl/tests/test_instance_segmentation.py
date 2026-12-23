"""Native identity snapshots, exact label transforms, and shared episode export."""
import ast
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
from types import MethodType, SimpleNamespace as NS

import numpy as np
import pytest
import torch

from gr00t.rl.data_collection.instance_segmentation import (
    ANNOTATOR, CameraCapture, InstanceSegmentationRecorder, camera_instance_snapshot,
    read_instance_frame,
)
from gr00t.rl.data_collection.episode import EpisodeReader, EpisodeWriter
from gr00t.rl.data_collection.schema import camera_streams_for_mode

ROOT=Path(__file__).resolve().parents[1]


def layout():
    return {'test':dict(key='observation.images.test', source_shape=(2,3,3),shape=(3,2,3),
                        transform='rot90_counterclockwise')}


def capture(path='/World/A',value=1):
    ids=np.array([[0,value,2**31+3],[7,2**32-1,11]],dtype=np.uint32)
    valid=np.array([[False,True,True],[False,True,False]])
    return CameraCapture({'test':[np.zeros((2,3,3),np.uint8)]},instance_ids={
        'test':[dict(ids=ids,valid=valid,info={'idToLabels':{str(value):path}})]})


@pytest.mark.parametrize('tiled',[False,True])
def test_snapshot_reads_native_ints_and_copies_same_frame_metadata_without_update(tiled):
    ids=torch.tensor([[[[0],[1],[2]],[[3],[4],[5]]]],dtype=torch.int32)
    info={ANNOTATOR:{'idToLabels':{1:'/World/Cube'}}}
    camera=NS(data=NS(output={ANNOTATOR:ids},info=info if tiled else [info]),
              update=lambda *args:pytest.fail('Labels must not update/render independently'))
    snapshot=camera_instance_snapshot(camera,0,dict(valid_circle_mask={
        'center':[1,0],'radius':1,'feather':0}))
    assert snapshot['ids'].dtype==np.uint32
    assert snapshot['info']['idToLabels']=={'0':'BACKGROUND','1':'/World/Cube'}
    assert snapshot['valid'].tolist()==[[True,True,True],[False,True,False]]
    ids.fill_(99);info[ANNOTATOR]['idToLabels'][1]='/World/Other'
    assert snapshot['ids'][0,1]==1
    assert snapshot['info']['idToLabels']['1']=='/World/Cube'


def test_missing_native_output_or_mapping_is_an_error():
    camera=NS(data=NS(output={},info={}))
    with pytest.raises(RuntimeError,match='required'):camera_instance_snapshot(camera,0,{})
    camera.data.output[ANNOTATOR]=torch.ones(1,2,3,1,dtype=torch.int32)
    with pytest.raises(RuntimeError,match='mapping'):camera_instance_snapshot(camera,0,{})
    camera.data.output[ANNOTATOR]=torch.ones(1,2,3,4,dtype=torch.uint8)
    with pytest.raises(ValueError,match='not colorized'):camera_instance_snapshot(camera,0,{})


def test_lossless_uint32_mask_rotation_and_mapping_revisions(tmp_path):
    recorder=InstanceSegmentationRecorder(tmp_path,layout())
    originals=[]
    for frame,path in enumerate(['/World/A','/World/B','/World/B']):
        rendered=capture(path)
        originals.append(rendered)
        recorder.append(rendered,frame,frame*20_000_000)
    indexes=recorder.finish();assert recorder.finish()==indexes
    index_path=indexes['observation.images.test']
    index=json.loads(index_path.read_text())
    assert len(index['mappings'])==2
    assert [f['mapping'] for f in index['frames']]==[0,1,1]
    for frame,rendered in enumerate(originals):
        ids,valid,info=read_instance_frame(index_path,frame)
        np.testing.assert_array_equal(ids,np.rot90(rendered.instance_ids['test'][0]['ids']))
        np.testing.assert_array_equal(valid,np.rot90(rendered.instance_ids['test'][0]['valid']))
        assert ids.max()==2**32-1
        assert info['idToLabels']['1']==('/World/A' if frame==0 else '/World/B')
    with pytest.raises(RuntimeError,match='closed'):recorder.append(capture(),3,60_000_000)


def test_alignment_errors_are_not_silently_dropped_and_switch_allocates_nothing(tmp_path):
    off=InstanceSegmentationRecorder(tmp_path/'off',layout(),enabled=False)
    off.append({},123,0);assert off.finish()=={}
    assert not (tmp_path/'off').exists()
    recorder=InstanceSegmentationRecorder(tmp_path/'on',layout())
    with pytest.raises(RuntimeError,match='same cameras'):recorder.append({},0,0)
    with pytest.raises(ValueError,match='contiguous'):recorder.append(capture(),1,0)
    bad=capture();bad.instance_ids['test'][0]['ids']=np.zeros((1,1),np.uint32)
    with pytest.raises(ValueError,match='shape'):recorder.append(bad,0,0)
    recorder.append(capture(),0,0)
    with pytest.raises(ValueError,match='times'):recorder.append(capture(),1,0)
    recorder.finish()


@pytest.mark.parametrize('rejected',[False,True])
def test_episode_writer_reader_registers_exact_camera_aligned_labels(tmp_path,rejected):
    from gr00t.rl.tests.test_unified_episode import episode
    recorder=InstanceSegmentationRecorder(tmp_path/'staged',layout())
    for frame in range(3):recorder.append(capture(),frame,frame*20_000_000)
    data=episode('door_open');data.instance_segmentation=recorder.finish()
    EpisodeWriter(tmp_path/'dataset').write(data,reasons=['failure'] if rejected else [],
        camera_shapes={'observation.images.test':(3,2,3)})
    reader=EpisodeReader(tmp_path/'dataset')
    index=reader.manifest['instance_segmentation']['observation.images.test']
    assert index.startswith('quarantine/' if rejected else 'instance_segmentation/')
    assert reader.manifest['availability']['instance_segmentation']=='recorded'
    ids,valid,info=reader.instance_frame('observation.images.test',2)
    np.testing.assert_array_equal(ids,np.rot90(capture().instance_ids['test'][0]['ids']))
    assert info['idToLabels']['1']=='/World/A'
    assert reader.execution()['action'].shape==(3,25)


def test_wrong_episode_frame_count_cannot_publish_complete_manifest(tmp_path):
    from gr00t.rl.tests.test_unified_episode import episode
    recorder=InstanceSegmentationRecorder(tmp_path/'staged',layout())
    recorder.append(capture(),0,0)
    data=episode('door_open');data.instance_segmentation=recorder.finish()
    with pytest.raises(ValueError,match='frame count'):
        EpisodeWriter(tmp_path/'dataset').write(data,camera_shapes={'observation.images.test':(3,2,3)})
    with pytest.raises(ValueError,match='completely published'):EpisodeReader(tmp_path/'dataset')


def test_canonical_replay_attaches_labels_without_changing_execution(tmp_path):
    from gr00t.rl.tests.test_unified_episode import episode
    from gr00t.rl.data_collection.recording import StreamingVideoEncoder
    key='observation.images.test'
    streams={'test':dict(key=key,source_shape=(16,16,3),shape=(16,16,3),transform='identity')}
    recorder=InstanceSegmentationRecorder(tmp_path/'staged',streams)
    video=tmp_path/'videos/test.mp4';encoder=StreamingVideoEncoder(video,(16,16,3))
    for frame in range(3):
        image=np.full((16,16,3),frame,np.uint8);encoder.append(image)
        rendered=CameraCapture({'test':[image]},instance_ids={'test':[dict(
            ids=np.full((16,16),frame,np.uint32),valid=np.ones((16,16),bool),
            info={'idToLabels':{str(frame):'/World/Cube'}})]})
        recorder.append(rendered,frame,frame*20_000_000)
    encoder.close()
    writer=EpisodeWriter(tmp_path);writer.write(episode('object_pick'))
    execution=(EpisodeReader(tmp_path).directory/'execution.npz').read_bytes()
    writer.attach_replay_cameras(videos={key:'videos/test.mp4'},camera_shapes={key:(16,16,3)},
        camera_timing=[dict(camera=key,frame_index=k) for k in range(3)],provenance={},
        instance_segmentation=recorder.finish())
    reader=EpisodeReader(tmp_path)
    assert (reader.directory/'execution.npz').read_bytes()==execution
    assert (reader.instance_frame(key,2)[0]==2).all()


def test_shared_dagger_cache_preserves_label_snapshots_and_rig_filter():
    path=ROOT/'third_party/visual_wholebody_lowlevel/legged_gym/scripts/rgb_camera_debug.py'
    spec=importlib.util.spec_from_file_location('instance_camera_manager',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    manager=module.SimRgbCameraManager.__new__(module.SimRgbCameraManager)
    manager.enabled=True
    calls=[]
    def render(rows,rigs):
        calls.append(1)
        return {row:CameraCapture({'test':[np.zeros((2,3,3),np.uint8)],'extra':[]},
            instance_ids={'test':capture().instance_ids['test'],'extra':[]}) for row in rows}
    manager._render_image_groups=render
    manager.begin_shared_capture([0,1],['test','extra'])
    model=manager.render_images_batch([0],['test'])
    recorded=manager.render_images_batch([0,1],['test'])
    assert len(calls)==1
    assert isinstance(recorded[0],CameraCapture)
    assert set(recorded[0].instance_ids)=={'test'}
    assert model[0].instance_ids['test'] is recorded[0].instance_ids['test']


@pytest.mark.parametrize('mode',['dual','six'])
def test_autoopen_collector_saves_default_labels_from_the_supplied_rgb_snapshot(tmp_path,mode):
    from gr00t.rl.data_collection.auto_open_collector import AutoOpenStandardEpisodeCollector
    collector=AutoOpenStandardEpisodeCollector.__new__(AutoOpenStandardEpisodeCollector)
    collector.seed=1;collector.env_id=0;collector.episode_index=0
    collector.env=NS(cfg=NS(rgb_camera_instance_ids=True))
    collector.camera_streams=camera_streams_for_mode(mode);collector.camera_mode=mode
    collector.capture_images=True;collector._pending=None;collector.video_staging_root=None
    collector._instance_recorder=None;collector._fisheye_borders={}
    collector.states=[];collector.actions=[];collector.contacts=[];collector.events={};collector.video_encoders={}
    collector.images=defaultdict(list);collector.audit=defaultdict(list);collector.timing=defaultdict(float)
    collector._snapshot_state=lambda state:{'packed_state':np.zeros(58,np.float32)}
    collector._append_state_audit=lambda *args:None
    collector.runner=NS(rgb_camera_manager=NS(enabled=True,
        camera_spec_for_env=lambda *args:{},last_capture_timing={0:{
            name:{'readback_start_monotonic_ns':1,'readback_end_monotonic_ns':2}
            for name in collector.camera_streams}}))
    rendered=CameraCapture(instance_ids={})
    for name,stream in collector.camera_streams.items():
        shape=stream['source_shape'][:2]
        rendered[name]=[np.zeros((*shape,3),np.uint8)]
        rendered.instance_ids[name]=[dict(ids=np.full(shape,17,np.uint32),
            valid=np.ones(shape,bool),info={'idToLabels':{'17':'/World/Door/Handle'}})]
    collector.capture_before_step(None,np.zeros(25),door_gap_m=.03,stage_name='TEST',
        begin_contact_tick=False,rendered_images=rendered)
    indexes=collector._instance_recorder.finish()
    for key,index in indexes.items():
        ids,valid,info=read_instance_frame(index,0)
        assert ids.shape==collector.images[key][0].shape[:2]
        assert (ids==17).all()
        assert info['idToLabels']['17']=='/World/Door/Handle'


@pytest.mark.parametrize('dagger',[False,True])
def test_collection_default_off_and_explicit_opt_in(dagger):
    from gr00t.rl.apps.manipulation_cli import _parser
    from legged_gym.utils.helpers import _apply_cli_rgb_camera_args
    extra=['--dagger'] if dagger else []
    for option,enabled in [([],False),(['--collection_instance_ids','off'],False),
                           (['--collection_instance_ids','on'],True)]:
        args=_parser().parse_args(['--collection_camera_mode','dual',*extra,*option])
        cfg=NS();_apply_cli_rgb_camera_args(cfg,args)
        assert cfg.rgb_camera_instance_ids is enabled
    args=_parser().parse_args(['--collection_camera_mode','none',
                              '--collection_instance_ids','on',*extra])
    cfg=NS();_apply_cli_rgb_camera_args(cfg,args)
    assert not cfg.rgb_camera_instance_ids  # No label render during physics-only collection.


@pytest.mark.parametrize('backend',['camera','tiled'])
@pytest.mark.parametrize('enabled',[False,True])
def test_native_label_readback_never_adds_a_render_or_sensor_update(backend,enabled):
    path=ROOT/'third_party/visual_wholebody_lowlevel/legged_gym/envs/manip_loco/manip_loco.py'
    tree=ast.parse(path.read_text())
    names={'render_stereo_rgb_camera_rigs','render_stereo_rgb_camera_rigs_batch',
           '_camera_rgb_to_numpy','_tiled_camera_rgb_to_numpy','_apply_rgb_camera_valid_circle_mask'}
    methods=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in names]
    namespace={'np':np}
    exec(compile(ast.Module(body=methods,type_ignores=[]),str(path),'exec'),namespace)
    calls={'render':0,'update':0}
    rgb=torch.zeros(1,2,3,3,dtype=torch.uint8)
    ids=torch.zeros(1,2,3,1,dtype=torch.int32)
    mapping={ANNOTATOR:{'idToLabels':{}}}
    sensor=NS(data=NS(output={'rgb':rgb,**({ANNOTATOR:ids} if enabled else {})},
        info=mapping if backend=='tiled' else [mapping]))
    def update(*args,**kwargs):
        calls['update']+=1
        rgb.fill_(calls['render']);ids.fill_(calls['render'])
        mapping[ANNOTATOR]['idToLabels']={calls['render']:f'/World/Object_{calls["render"]}'}
    sensor.update=update
    rig=dict(backend=backend,mode='mono',pose_update=True,
             cameras={'tiled' if backend=='tiled' else 'mono':sensor},eyes=[dict(name='mono',sensor_index=0)])
    env=NS(dt=.02,cfg=NS(rgb_camera_instance_ids=enabled),_rgb_camera_rigs={'test':rig},
        _activate_rgb_camera_env=lambda *args:None,_update_rgb_camera_world_poses=lambda *args:None,
        _render_rgb_camera_frame=lambda *args,**kwargs:calls.__setitem__('render',calls['render']+1))
    for name in names:
        setattr(env,name,namespace[name] if name=='_apply_rgb_camera_valid_circle_mask'
                else MethodType(namespace[name],env))
    first=env.render_stereo_rgb_camera_rigs_batch([0],['test'])[0]
    assert calls=={'render':1,'update':1}
    assert isinstance(first,CameraCapture)
    if enabled:
        assert first.instance_ids['test'][0]['ids'][0,0]==first['test'][0][0,0,0]==1
        assert first.instance_ids['test'][0]['info']['idToLabels']['1']=='/World/Object_1'
        ids.fill_(99)
        assert first.instance_ids['test'][0]['ids'][0,0]==1
    else:
        assert not first.instance_ids


def test_mismatched_label_time_is_rejected_before_publication(tmp_path):
    from gr00t.rl.tests.test_unified_episode import episode
    recorder=InstanceSegmentationRecorder(tmp_path/'staged',layout())
    for frame in range(3):recorder.append(capture(),frame,frame*20_000_000+1)
    data=episode('door_open');data.instance_segmentation=recorder.finish()
    with pytest.raises(ValueError,match='timestamps'):
        EpisodeWriter(tmp_path/'dataset').write(data,camera_shapes={'observation.images.test':(3,2,3)})


@pytest.mark.parametrize('tiled',[False,True])
def test_readiness_checks_native_buffers_without_rendering(tiled):
    from gr00t.rl.data_collection.instance_segmentation import native_instance_readback_ready
    value={'data':np.empty((0,),dtype=np.int32),'info':{'idToLabels':{}}}
    reader=NS(get_data=lambda:value)
    sensor=NS(cfg=NS(height=2,width=3),
        _rep_registry={} if tiled else {ANNOTATOR:[reader]},
        _annotators={ANNOTATOR:reader} if tiled else {},
        _tiled_image_shape=lambda:(6,4))
    assert not native_instance_readback_ready(sensor)
    value['data']=np.zeros((4,6) if tiled else (2,3),dtype=np.int32)
    assert native_instance_readback_ready(sensor)
    value['info']={}
    assert not native_instance_readback_ready(sensor)


@pytest.mark.parametrize('enabled',[False,True])
def test_both_sensor_configurations_request_raw_native_ids_when_enabled(enabled):
    source=ROOT/'third_party/visual_wholebody_lowlevel/legged_gym/envs/base/legged_robot.py'
    calls=[n for n in ast.walk(ast.parse(source.read_text())) if isinstance(n,ast.Call)
           and isinstance(n.func,ast.Name) and n.func.id in ('CameraCfg','tiled_camera_cfg_cls')]
    assert len(calls)==2
    for call in calls:
        keywords={kw.arg:kw.value for kw in call.keywords}
        data_types=eval(compile(ast.Expression(keywords['data_types']),str(source),'eval'),
                        {'self':NS(cfg=NS(rgb_camera_instance_ids=enabled))})
        assert data_types==(['rgb',ANNOTATOR] if enabled else ['rgb'])
        assert ast.literal_eval(keywords['colorize_instance_id_segmentation']) is False
