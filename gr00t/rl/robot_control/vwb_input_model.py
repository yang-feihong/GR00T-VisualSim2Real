"""Read-only input model of the unchanged VWB lower; no task or phase state.

Predict the existing next-step goal transform/filter/IK without calling any
stateful method on the real lower. Only a private copy of filter state advances.
"""
import copy
import torch
from legged_gym.utils.isaaclab_math import (
    euler_from_quat,quat_from_euler_xyz,quat_mul,quat_conjugate,quat_apply,
    orientation_error,wrap_to_pi,
)
from legged_gym.utils.batch_invariant_math import fixed_normalize
from legged_gym.utils.constrained_ik import batched_constrained_dls_delta


class VWBInputModelFactory:
    """Initialize private prediction before the caller starts its EE clock.

    Live robot/filter state is captured only in ``__call__``. Numerical
    workspaces are shared between these snapshots, never with the real lower.
    Construct one factory per environment, before trajectory execution.
    """

    def __init__(self, env, *, accelerated=True):
        self.environment_id = id(env)
        self.damping = float(env.cfg.goal_ee.ik_damping)
        self.ik_solver = None
        self.public_transform = None
        self.ik_capacities = []
        device = env.dof_pos.device
        self.accelerated = bool(
            accelerated and device.type == 'cuda'
            and env.dof_pos.dtype == torch.float32
            and env.teleop_raw_ee_goal_cart.dtype == torch.float32
        )
        if self.accelerated:
            from gr00t.rl.robot_control.vwb_ik_prediction import (
                GraphBackend, MAX_CAPACITY, MAX_CACHED,
            )
            from gr00t.rl.robot_control.vwb_goal_prediction import make_goal_backend
            self.ik_solver = GraphBackend()
            self.public_transform = make_goal_backend()
            capacities = {MAX_CAPACITY}
            for rows in range(1, len(env.dof_pos) + 1):
                capacity = 1 << ((rows * 39 - 1).bit_length())
                if capacity <= MAX_CAPACITY:
                    capacities.add(capacity)
            if len(capacities) > MAX_CACHED:
                raise ValueError('Prediction warmup exceeds the private IK cache')
            self.ik_capacities = sorted(capacities)
            for capacity in self.ik_capacities:
                self.ik_solver.workspace(capacity, device, torch.float32, self.damping)
            for power in range(MAX_CAPACITY.bit_length()):
                self.public_transform.workspace(1 << power, device)
            torch.cuda.synchronize(device)
        self.capture_baseline = self._captures()

    def _captures(self):
        if not self.accelerated:
            return (0, 0)
        return (len(self.ik_solver.cold_captures), len(self.public_transform.cold_captures))

    def runtime_cold_captures(self):
        return tuple(now - initial for now, initial in zip(self._captures(), self.capture_baseline))

    def __call__(self, env):
        if id(env) != self.environment_id:
            raise ValueError('A prediction factory belongs to one environment')
        if float(env.cfg.goal_ee.ik_damping) != self.damping:
            raise ValueError('Actuator damping changed after prediction initialization')
        return VWBInputModel(
            env, ik_solver=self.ik_solver, public_transform=self.public_transform,
        )

class VWBInputModel:
    def __init__(self,env,*,ik_solver=None,public_transform=None):
        self.ik_solver=ik_solver or batched_constrained_dls_delta
        self.public_transform=public_transform
        self.env=env
        self.root=env.robot.data.root_pos_w.clone()
        self.root_q=env.base_quat.clone()
        self.ground_origin=env.get_invariant_goal_reference_origin().clone()
        self.base_yaw=torch.zeros_like(self.root_q)
        w,x,y,z=self.root_q.unbind(-1)
        yaw=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        self.base_yaw[:,0]=torch.cos(yaw*.5);self.base_yaw[:,3]=torch.sin(yaw*.5)
        self.filter=copy.copy(env._trunk_control_filter)
        self.filter.stages=None if self.filter.stages is None else self.filter.stages.clone()
        self.filter.valid=None if self.filter.valid is None else self.filter.valid.clone()
        roll,pitch,_=euler_from_quat(self.root_q)
        measured=torch.stack((self.root[:,2]-self.ground_origin[:,2],roll,pitch),-1)
        selected=self.filter.update((env.global_steps+1)*float(env.dt),measured)
        self.filtered_position=self.root.clone()
        self.filtered_position[:,2]=self.ground_origin[:,2]+selected[:,0]
        # The real filter gets yaw from euler_from_quat, which normalizes input.
        _,_,filter_yaw=euler_from_quat(self.root_q)
        filtered_q=quat_from_euler_xyz(selected[:,1],selected[:,2],filter_yaw)
        self.correction=quat_mul(self.root_q,quat_conjugate(filtered_q))
        view=env.robot.root_physx_view
        jac=view.get_jacobians()
        floating=jac.shape[-1]-env.num_dofs
        self.J=jac[:,env.gripper_idx,:6,env.arm_joint_ids+floating].clone()
        self.q=env.dof_pos[:,env.arm_joint_ids].clone()
        self.limits=env.dof_pos_limits[env.arm_joint_ids].clone()
        bodies=env.robot.data.body_state_w
        self.actual=bodies[:,env.gripper_idx,:3].clone()
        self.actual_q=bodies[:,env.gripper_idx,3:7].clone()
        self.damping=float(env.cfg.goal_ee.ik_damping)
        self.orientation_gain=float(getattr(env.cfg.goal_ee,'teleop_ik_orientation_gain',1.))

    def follow_mask(self, rows, local):
        """Query the unchanged height-reference selector without computing poses.

        Fixed-reference modes do not depend on position. Automatic selection
        retains the lower's input clipping and spherical yaw convention.
        This read-only query never advances model, filter or IK state.
        """
        env = self.env
        shape = local.shape[:2]
        if not env.uses_goal_height_reference_mask:
            return torch.zeros(shape, device=local.device, dtype=torch.bool)
        if not bool(env.cfg.env.teleop_auto_height_reference):
            return env.goal_height_follow_mask[rows, None].expand(shape)
        from legged_gym.envs.manip_loco.manip_loco import cart2sphere
        clipped = local.clone()
        for dim, limits in enumerate((env.cfg.env.teleop_ee_goal_x_limit,
                                     env.cfg.env.teleop_ee_goal_y_limit,
                                     env.cfg.env.teleop_ee_goal_z_limit)):
            clipped[:, :, dim].clamp_(float(limits[0]), float(limits[1]))
        sphere = cart2sphere(clipped.reshape(-1, 3)).reshape(*shape, 3)
        return wrap_to_pi(sphere[:, :, 2] - env.arm_mount_yaw_offset).abs() > (.5 * torch.pi)

    def goals(self,rows,local,quaternion):
        """local/quaternion have shape (rows,candidates,3/4), float32 boundary."""
        env=self.env
        from legged_gym.envs.manip_loco.manip_loco import cart2sphere, _compute_ee_goal_pose_from_ref
        local=local.clone()
        for dim,limits in enumerate((env.cfg.env.teleop_ee_goal_x_limit,env.cfg.env.teleop_ee_goal_y_limit,env.cfg.env.teleop_ee_goal_z_limit)):
            local[:,:,dim].clamp_(float(limits[0]),float(limits[1]))
        shape=local.shape[:2]
        sphere=cart2sphere(local.reshape(-1,3)).reshape(*shape,3)
        follow=torch.zeros(shape,device=local.device,dtype=torch.bool)
        if env.uses_goal_height_reference_mask:
            if bool(env.cfg.env.teleop_auto_height_reference):
                follow=wrap_to_pi(sphere[:,:,2]-env.arm_mount_yaw_offset).abs()>(.5*torch.pi)
            else:follow=env.goal_height_follow_mask[rows,None].expand(shape)
        qref=torch.where(follow[:,:,None],self.root_q[rows,None],self.base_yaw[rows,None])
        origin=torch.where(follow[:,:,None],self.root[rows,None],self.ground_origin[rows,None])
        center=env.ee_goal_center_offset[rows,None].expand_as(local)
        if env.uses_goal_height_reference_mask:
            name=env.cfg.goal_ee.sphere_center.trunk_follow_anchor
            anchor={'arm_base':env.arm_base_offset,'arm_waist':env.arm_waist_offset,'arm_shoulder':env.arm_shoulder_offset}[name]
            center=torch.where(follow[:,:,None],anchor[rows,None],center)
        # Match the real scripted arithmetic, including its world rounding.
        transform=self.public_transform or _compute_ee_goal_pose_from_ref
        public,_=transform(qref.reshape(-1,4),origin.reshape(-1,3),center.reshape(-1,3),local.reshape(-1,3),sphere.reshape(-1,3),torch.zeros_like(local).reshape(-1,3),env.arm_induced_pitch)
        public=public.reshape(*shape,3)
        cq=self.correction[rows,None].expand(*shape,4)
        position=self.root[rows,None]+quat_apply(cq.reshape(-1,4),(public-self.filtered_position[rows,None]).reshape(-1,3)).reshape(*shape,3)
        orientation=quat_mul(cq.reshape(-1,4),quaternion.reshape(-1,4)).reshape(*shape,4)
        position=torch.where(follow[:,:,None],public,position)
        orientation=torch.where(follow[:,:,None],quaternion,orientation)
        return position,orientation,public,follow

    def error(self,rows,local,quaternion):
        position,orientation,public,follow=self.goals(rows,local,quaternion)
        n,k=local.shape[:2]
        actual_q=fixed_normalize(self.actual_q[rows],eps=1e-8)[:,None].expand(n,k,4)
        rot=orientation_error(orientation.reshape(-1,4),actual_q.reshape(-1,4)).reshape(n,k,3)*self.orientation_gain
        return torch.cat((position-self.actual[rows,None],rot),-1),(position,orientation,public,follow)

    def solve(self,rows,local,quaternion):
        error,goals=self.error(rows,local,quaternion)
        n,k=local.shape[:2]
        J=self.J[rows,None].expand(n,k,6,6).reshape(-1,6,6)
        q=self.q[rows,None].expand(n,k,6).reshape(-1,6)
        limits=self.limits.expand(n*k,6,2)
        delta=self.ik_solver(J,error.reshape(-1,6),q,limits,self.damping)
        residual=(J@delta[:,:,None]).squeeze(-1)-error.reshape(-1,6)
        grad=(J.transpose(1,2)@residual[:,:,None]).squeeze(-1)+(self.damping**2)*delta
        lo=limits[:,:,0]+.001-q;hi=limits[:,:,1]-.001-q
        score=torch.where((delta-lo).abs()<1e-5,(-grad).clamp_min(0),torch.where((delta-hi).abs()<1e-5,grad.clamp_min(0),grad.abs())).amax(-1)
        return (q+delta).reshape(n,k,6),score.reshape(n,k),goals
