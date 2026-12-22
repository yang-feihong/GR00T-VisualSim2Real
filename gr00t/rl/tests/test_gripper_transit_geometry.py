from types import SimpleNamespace

import torch
import pytest

from gr00t.rl.auto_open.gripper_transit_geometry import GripperTransitGeometry
from gr00t.rl.auto_open.joint_grasp import rotate
from gr00t.rl.robot_control.ee_planning import sampled_ee_contact_clear
from gr00t.rl.robot_control.scene_collision import BoxSceneCollision


def model():
    signs = torch.tensor([[x,y,z] for x in (-1,1) for y in (-1,1)
                          for z in (-1,1)], dtype=torch.float64)
    def moving_pose(angle):
        return torch.stack(((angle/2).cos(),angle*0,(angle/2).sin(),angle*0),-1)
    class Model(SimpleNamespace):
        @property
        def original_mesh_spec(self):
            from gr00t.rl.robot_control.convex_mesh_collision import ConvexParts
            return ConvexParts(list(self.fixed_box_corners)+list(self.moving_box_corners))
    return Model(
        fixed_box_corners=(signs*.005)[None],
        moving_box_corners=(signs*.003+signs.new_tensor([.1,0.,0.]))[None],
        moving_pose=moving_pose, pivot=signs.new_zeros(3),
    )


def obstacle(center):
    center = torch.as_tensor(center, dtype=torch.float64).reshape(1,1,3)
    scene = BoxSceneCollision(center,torch.eye(3,dtype=torch.float64)[None,None],
                              center.new_full((1,1,3),.001))
    scene.update = lambda state: None
    return scene


def poses(count):
    p=torch.zeros(1,count,3,dtype=torch.float64)
    q=p.new_tensor([1.,0.,0.,0.]).reshape(1,1,4).expand(1,count,4)
    return p,q


def test_closing_finger_cannot_pass_through_a_mid_sweep_obstacle_missed_by_open_bounds():
    m=model();angles=torch.tensor([[-torch.pi/3,-.55,0.]],dtype=torch.float64)
    contact=rotate(m.moving_pose(angles[:,1]),torch.tensor([[.1,0.,0.]],dtype=torch.float64))[0]
    scene=obstacle(contact);rows=torch.tensor([0]);p,q=poses(3)
    opened=GripperTransitGeometry(scene,rows,m,angles[:,:1])
    timed=GripperTransitGeometry(scene,rows,m,angles)
    assert sampled_ee_contact_clear(opened,opened,p,q,torch.tensor([3]),.02).item()
    assert not sampled_ee_contact_clear(timed,timed,p,q,torch.tensor([3]),.02).item()


def test_full_fixed_hand_parts_are_checked_alongside_the_moving_finger():
    m=model();m.fixed_box_corners=torch.cat((m.fixed_box_corners,
        m.fixed_box_corners+m.pivot.new_tensor([-.08,0.,0.])),0)
    geometry=GripperTransitGeometry(obstacle([-.08,0.,0.]),torch.tensor([0]),m,
                                    torch.zeros(1,1))
    p,q=poses(1)
    assert (geometry.clearance(p,q,.0061,None)<=0).item()


def test_bisection_reuses_exact_clear_components_without_losing_near_contact():
    m=model();m.fixed_box_corners=torch.cat((m.fixed_box_corners,
        m.fixed_box_corners+m.pivot.new_tensor([.2,0.,0.])),0)
    scene=obstacle([.0055,0.,0.]);counts=[]
    def clear_convex_pairs(rows,vertices,spec,margin):
        counts.append(len(spec.parts))
        pairs=spec.box_pairs(vertices,scene.centers[rows],scene.axes[rows],scene.half[rows],margin,affine_topology=True)
        return pairs,torch.isfinite(vertices).all((-1,-2))
    scene.clear_convex_pairs=clear_convex_pairs
    geometry=GripperTransitGeometry(scene,torch.tensor([0]),m,torch.zeros(1,1))
    p,q=poses(1);gap=geometry.clearance(p,q,.0061,None)
    assert counts[0]==3 and counts[1:]==[1]*13
    assert abs(float(gap)+.0005-1e-7)<=float((torch.maximum(
        (m.fixed_box_corners.amax(-2)-m.fixed_box_corners.amin(-2)).amax(),
        (m.moving_box_corners.amax(-2)-m.moving_box_corners.amin(-2)).amax())/2+.0061)/2**12)


def test_query_mask_and_selected_environment_identity_survive_bounded_batches():
    m=model();seen=[]
    class Scene:
        def clear_convex_pairs(self,rows,corners,spec,margin):
            seen.extend(rows.tolist())
            assert len(rows)<=2
            return torch.ones((*corners.shape[:2],0),dtype=torch.bool),torch.ones(corners.shape[:2],dtype=torch.bool)
    geometry=GripperTransitGeometry(Scene(),torch.tensor([9,3,7]),m,
                                    torch.zeros(3,1)).select(torch.tensor([2,0]))
    geometry.query_batch_size=2
    p,q=poses(3);p=p.expand(2,-1,-1);q=q.expand(2,-1,-1)
    mask=torch.tensor([[True,False,True],[False,True,False]])
    gap=geometry.clearance(p,q,.0061,mask)
    assert seen==[7,7,9]
    torch.testing.assert_close(gap,torch.full_like(gap,.0061))
    empty=geometry.select(torch.empty(0,dtype=torch.long))
    assert empty.clearance(p[:0],q[:0],.0061,None).shape==(0,3)


@pytest.mark.parametrize('kind',['transit','frozen'])
@pytest.mark.parametrize('change',['none','new_pair','recontact','uncleared','too_slow'])
def test_saturated_penetration_bound_does_not_replace_pair_departure(kind,change):
    from gr00t.rl.auto_open.gripper_route_geometry import GripperRouteGeometry
    m=model();scene=obstacle([0.,0.,0.]);scene.half.fill_(.02)
    if change=='new_pair':
        scene.centers=torch.cat((scene.centers,scene.centers+.05),1);scene.centers[:,1,1:]=0
        scene.axes=scene.axes.expand(-1,2,-1,-1).clone()
        scene.half=torch.cat((scene.half,torch.full_like(scene.half,.001)),1)
    if kind=='transit':
        g=GripperTransitGeometry(scene,torch.tensor([0]),m,torch.zeros(1,1))
    else:
        from gr00t.rl.robot_control.convex_mesh_collision import OriginalMeshScene,ConvexParts
        original=OriginalMeshScene(scene,ConvexParts(list(m.fixed_box_corners)))
        g=GripperRouteGeometry(original,torch.tensor([0]),torch.zeros(1,1,3,dtype=torch.float64),
            torch.eye(3,dtype=torch.float64)[None,None],torch.full((1,1,3),.005,dtype=torch.float64))
    p,q=poses(9);p[0,:,0]=torch.tensor([0.,.001,.002,.015,.03,.05,.06,.07,.08])
    if change=='recontact':p[0,7,0]=0
    if change=='uncleared':p[0,-1,0]=0
    dt=.6 if change=='too_slow' else .02
    gap=g.clearance(p,q,.0061,None)
    assert gap[0,0]==-torch.inf
    assert sampled_ee_contact_clear(g,g,p,q,torch.tensor([9]),dt).item()==(change=='none')


@pytest.mark.parametrize('screen_only',[False,True])
def test_ee_edge_deep_contact_inherits_only_the_real_start(monkeypatch,screen_only):
    from gr00t.rl.robot_control.ee_planning import check_edges
    from gr00t.rl.robot_control import pose_planning
    monkeypatch.setattr(pose_planning,'validate_pose_path',lambda p,q,*a,**k:
        (torch.ones(len(p),dtype=torch.bool),{}))
    scene=obstacle([0.,0.,0.]);scene.half.fill_(.02)
    g=GripperTransitGeometry(scene,torch.tensor([0]),model(),torch.zeros(1,1))
    p,q=poses(2);p[0,-1,0]=.08
    state=dict(ee_pos=p[:,0].clone(),ee_orn=q[:,0],root_states=torch.zeros(1,13),arm_joint_positions=torch.zeros(1,6))
    limits=torch.tensor([[-3.,3.]]*6)
    assert check_edges(state,p[:,0],q[:,0],p[:,-1],q[:,-1],limits,g,g,
        max_samples=64,screen_only=screen_only,inverse_probe=False).item()
    state['ee_pos']+=1
    assert not check_edges(state,p[:,0],q[:,0],p[:,-1],q[:,-1],limits,g,g,
        max_samples=64,screen_only=screen_only,inverse_probe=False).item()


def test_exact_margin_predicate_keeps_contacts_and_aperture_sweep():
    m=model();angles=torch.tensor([[-torch.pi/3,-.55,0.]],dtype=torch.float64)
    contact=rotate(m.moving_pose(angles[:,1]),torch.tensor([[.1,0.,0.]],dtype=torch.float64))[0]
    geometry=GripperTransitGeometry(obstacle(contact),torch.tensor([0]),m,angles)
    p,q=poses(3)
    assert geometry.clear_at_margin(p,q,.0031).tolist()==[[True,False,True]]
    assert geometry.clear_at_margin(p,q,.0031,torch.tensor([[True,False,True]])).all()
