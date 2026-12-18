from gr00t.rl.auto_open import gripper_soft_region
from types import SimpleNamespace as NS
import torch
from gr00t.rl.auto_open import ee_gradient_route as module


def test_full_published_contact_detects_transition_missed_by_65_points(monkeypatch):
    class Cover:
        local_axes=[1.,0.,0.,0.]
        stats={'cell_m':.003}
        angle_step=.01
        points=torch.zeros(1,1,3)
        @property
        def halves(self):
            return self.select_boxes(self.points.new_zeros(1,1))[2]
        @property
        def weights(self):
            return self.select_boxes(self.points.new_zeros(1,1))[1]

        def select_boxes(self,angles):
            p=torch.zeros(*angles.shape,1,3)
            return p,torch.ones(*angles.shape,1),torch.full_like(p,.001)
    from gr00t.rl.auto_open import ee_red_box_cover,ee_red_boxes_gpu
    monkeypatch.setattr(ee_red_box_cover,'build_box_cover',lambda model:Cover())
    counter=[]
    class Scene:
        def __init__(self,*args):pass
        def overlap(self,p,q,local,halves,axes):
            counter.append(1)
            return local.new_full(local.shape[:-1],.03),torch.zeros_like(local),torch.zeros_like(local)
    monkeypatch.setattr(ee_red_boxes_gpu,'PackedRedBoxScene',Scene)
    monkeypatch.setattr(gripper_soft_region,'soft_scene',lambda scene,*args:scene)
    class Lever:
        def __init__(self):self.history=[]
        def gaps(self,owners,model,p,q,angles,**kwargs):
            depth=torch.where((p[:,0]-.07).abs()<.0002,.0075,0.)
            fg=.8-p[:,2]-depth;mg=torch.full_like(fg,.01)
            normal=torch.zeros_like(p);normal[:,2]=1
            contacts=torch.zeros(len(p),2,3,dtype=p.dtype)
            contacts[:,0,2]=fg;contacts[:,1,2]=.01
            self.history.append((len(p),float(fg.min())))
            return fg,mg,normal,-normal,contacts
    t=torch.linspace(0,1,65,dtype=torch.float64)
    p=torch.stack((.1*t,t*0,t*0+.8),-1)[None]
    q=torch.tensor([[[1.,0.,0.,0.]]],dtype=torch.float64).expand(1,65,4).clone()
    a=torch.full((1,65),-1.,dtype=torch.float64);lever=Lever();scene=NS(room=None,mesh_groups=[],box_groups=[])
    # The 65 optimization query points all miss the narrow transition.
    assert not ((p[0,:,0]-.07).abs()<.0002).any()
    pp,qq,aa,length=module.optimize_route(p,q,a,torch.tensor([65]),torch.tensor([0]),NS(moving_pose=lambda a:torch.stack((torch.ones_like(a),a*0,a*0,a*0),-1),axis=torch.tensor([0.,1.,0.]),pivot=torch.zeros(3)),scene,torch.tensor([-1.]),torch.tensor([-1.]),dt=.02,capacity=1024,panel_index=1,lever=lever)
    assert lever.history[0][0]==1  # Read the fixed goal as a boundary, not a gate.
    assert lever.history[2][0]>65 and lever.history[2][1]<-.007
    assert len(counter)==40 and len(lever.history)==22
    assert torch.isfinite(pp).all() and torch.isfinite(qq).all()
    metrics=scene._ee_gradient_last_metrics[0]
    assert metrics['final_contact_barrier']<metrics['initial_contact_barrier']
    active=int(length[0]);depth=torch.where((pp[0,:active,0]-.07).abs()<.0002,.0075,0.)
    gap=.8-pp[0,:active,2]-depth
    assert gap.min()>=-.0005


def test_soft_scene_excludes_panel_without_dropping_room_or_handle():
    import torch
    room=object();frame=object();panel=object();hardware=object()
    scene=NS(room=room,mesh_groups=[(1,panel),(0,frame)],box_groups=[(1,None,None,None),(0,None,None,None)])
    lever=NS(_ee_soft_target_geometries=[hardware],root_target_indices=torch.tensor([0]),pose=torch.tensor([[0.,0.,0.,1.,0.,0.,0.]]))
    result=gripper_soft_region.soft_scene(scene,1,lever)
    assert result.room is room
    assert result.mesh_groups[0]==(0,frame)
    assert result.mesh_groups[-1][1].geometries==[hardware]
    assert all(index!=1 for index,*_ in result.box_groups)
    assert scene.mesh_groups==[(1,panel),(0,frame)]
