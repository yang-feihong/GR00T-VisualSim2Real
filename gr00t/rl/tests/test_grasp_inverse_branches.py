from types import SimpleNamespace as NS
import torch


def test_endpoint_inverse_retries_only_failed_targets_and_preserves_input(monkeypatch):
    from gr00t.rl.auto_open.grasp_kinematics import endpoint_inverse
    calls=[]
    def solve(p,q,roots,joints,limits):
        calls.append(joints.shape)
        good=joints[...,5]<0
        error=torch.zeros(*joints.shape[:-1],1,3,dtype=p.dtype)
        error[...,0,0]=torch.where(good,0.,.1)
        return NS(arm_joint_positions=joints[...,None,:].clone(),position_error=error,
                  orientation_error=torch.zeros_like(error))
    monkeypatch.setattr('gr00t.rl.robot_control.pose_planning.solve_pose_grid',solve)
    p=torch.zeros(3,3,dtype=torch.float64)
    q=torch.tensor([[1.,0.,0.,0.]],dtype=p.dtype).repeat(3,1)
    joints=torch.zeros(3,6,dtype=p.dtype);joints[:,5]=torch.tensor([-.2,2.,1.])
    original=joints.clone()
    good,solved=endpoint_inverse(p,q,torch.zeros(3,13,dtype=p.dtype),joints,
                                 torch.tensor([[-3.,3.]]*6,dtype=p.dtype))
    assert good.all()
    assert calls==[torch.Size([3,6]),torch.Size([10,2,6])]
    torch.testing.assert_close(joints,original)
    torch.testing.assert_close(solved[0],joints[0])
    assert (solved[1:,5]<0).all()


def test_endpoint_inverse_does_not_convert_unsolved_branches_to_success(monkeypatch):
    from gr00t.rl.auto_open.grasp_kinematics import endpoint_inverse
    def solve(p,q,roots,joints,limits):
        error=torch.ones(*joints.shape[:-1],1,3,dtype=p.dtype)
        return NS(arm_joint_positions=joints[...,None,:].clone(),position_error=error,
                  orientation_error=torch.zeros_like(error))
    monkeypatch.setattr('gr00t.rl.robot_control.pose_planning.solve_pose_grid',solve)
    p=torch.zeros(2,3,dtype=torch.float64)
    good,_=endpoint_inverse(p,torch.tensor([[1.,0.,0.,0.]],dtype=p.dtype).repeat(2,1),
        torch.zeros(2,13,dtype=p.dtype),torch.zeros(2,6,dtype=p.dtype),
        torch.tensor([[-3.,3.]]*6,dtype=p.dtype))
    assert not good.any()


def test_branch_path_rejects_joint_jumps_and_wrong_start_witness(monkeypatch):
    from gr00t.rl.robot_control import pose_planning as module
    p=torch.zeros(2,5,3,dtype=torch.float64)
    q=torch.tensor([1.,0.,0.,0.],dtype=p.dtype).expand(2,5,4)
    guide=torch.zeros(2,5,6,dtype=p.dtype)
    guide[1,:,0]=.5  # This branch does not start at the actual joint state.
    def inverse(p,q,*args,**kwargs):
        solution=kwargs['sample_seeds'].clone()
        solution[0,2,0]=1.  # Exact endpoint IK still cannot admit a joint jump.
        return NS(position_error=torch.zeros_like(p),orientation_error=torch.zeros_like(p),
                  arm_joint_positions=solution)
    monkeypatch.setattr(module,'solve_pose_grid',inverse)
    good,report=module.validate_pose_path(p,q,torch.tensor([5,5]),torch.zeros(2,13,dtype=p.dtype),
        torch.zeros(2,6,dtype=p.dtype),torch.tensor([[-3.,3.]]*6,dtype=p.dtype),
        sample_seeds=guide,max_joint_step_rad=.06)
    assert good.tolist()==[False,False]
    assert report['first_unreachable_sample'].tolist()==[2,0]


def test_pose_grid_delivers_each_sample_its_own_branch_seed():
    from dataclasses import dataclass
    from gr00t.rl.robot_control.pose_planning import solve_pose_grid
    @dataclass
    class Result:
        position_error:torch.Tensor
        orientation_error:torch.Tensor
        arm_joint_positions:torch.Tensor
    p=torch.zeros(2,3,3,dtype=torch.float64)
    q=torch.tensor([1.,0.,0.,0.],dtype=p.dtype).expand(2,3,4)
    seeds=torch.arange(36,dtype=p.dtype).reshape(2,3,6)
    def inverse(p,q,**kwargs):
        return Result(torch.zeros_like(p),torch.zeros_like(p),kwargs['initial_arm_joint_positions'].clone())
    result=solve_pose_grid(p,q,torch.zeros(2,13,dtype=p.dtype),seeds[:,0],
        torch.tensor([[-100.,100.]]*6,dtype=p.dtype),sample_seeds=seeds,max_requests=2,solver=inverse)
    torch.testing.assert_close(result.arm_joint_positions,seeds)
