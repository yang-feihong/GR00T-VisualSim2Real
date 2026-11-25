import torch
from gr00t.rl.auto_open.gap_contact_scene import GapContactScene,GapContactRouteGeometry
from gr00t.rl.robot_control.scene_collision import BoxSceneCollision


class Scene:
    def __init__(self):
        self.panel=BoxSceneCollision(torch.tensor([[[0.,0.,.5]]]),torch.eye(3)[None,None],torch.tensor([[[.02,1.,.5]]]))
        self.other=BoxSceneCollision(torch.tensor([[[0.,2.,.5]]]),torch.eye(3)[None,None],torch.tensor([[[.02,.02,.5]]]))
    def select_parts(self,parts):
        assert parts.tolist()==[0]
        return self
    def clearance_query(self,rows,corners,maximum_distance,**kwargs):
        return lambda margin: self.clear_pairs_at_panel_angle(rows,corners,margin)[0].all(-1)
    def panel_clear(self,rows,corners,margin,index):
        return self.panel.clear(rows,corners,margin)
    def clear_pairs_at_panel_angle(self,rows,corners,margin,*args):
        if margin.ndim > 1:
            pairs=torch.cat([self.other.clear_pairs(rows[i:i+1],corners[i:i+1],margin[i].expand(3))
                             for i in range(len(rows))])
        else:
            pairs=self.other.clear_pairs(rows,corners,margin)
        return pairs,torch.ones(corners.shape[:-2],dtype=torch.bool)


def test_panel_and_hardware_both_require_three_mm_clearance():
    scene=GapContactScene(Scene(),torch.zeros(1,3),0)
    g=GapContactRouteGeometry(scene,torch.tensor([0]),torch.zeros(1,1,3),torch.eye(3)[None,None],torch.full((1,1,3),.01))
    # 3mm panel gap, touching, 1mm penetration, and 1mm hardware gap.
    p=torch.tensor([[[-.033001,0.,.5],[-.030001,0.,.5],[-.029,0.,.5],[-.031,2.,.5]]],dtype=torch.float64)
    q=torch.tensor([1.,0.,0.,0.],dtype=torch.float64).expand(1,4,4)
    clearance=g.clearance(p,q,.0031,None)
    assert clearance[0,0]>=.003
    assert clearance[0,1]<0
    assert clearance[0,2]<0
    assert clearance[0,3]<.003
    signs=p.new_tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)])
    corners=p[0,:,None,None]+signs[None,None]*.01
    pairs,strict=scene.clear_pairs(torch.zeros(4,dtype=torch.long),corners,p.new_full((3,),.003))
    assert (strict & pairs.all(-1)).all(-1).tolist()==[True,False,False,False]
