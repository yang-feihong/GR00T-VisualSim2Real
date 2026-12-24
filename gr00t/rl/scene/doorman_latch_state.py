"""Observe DoorMan's physical bolt/strike engagement without driving physics."""
import numpy as np
import torch

from gr00t.rl.robot_control.planning_geometry import _quat_rotate


class DoorManLatchState:
    """Cache authored geometry once; evaluate live body poses on the device.

    The bolt is free if it has retracted behind the jamb's inner plane, or
    has moved entirely past the jamb's front/back face as the door opens.
    Reclosing the door therefore restores the locked label automatically.
    """

    def __init__(self, stage, door, num_envs, device):
        from pxr import Usd, UsdGeom, UsdPhysics

        cache = UsdGeom.XformCache()
        points, bounds, sides, root_ids, bolt_ids = [], [], [], [], []
        for row in range(num_envs):
            path = door.prim_path_for_env(row)
            root = stage.GetPrimAtPath(path)
            joints = {p.GetName(): UsdPhysics.Joint(p) for p in Usd.PrimRange(root)
                      if p.IsA(UsdPhysics.Joint)}
            frame = stage.GetPrimAtPath(joints['hinge_joint'].GetBody0Rel().GetTargets()[0])
            bolt = stage.GetPrimAtPath(joints['latch_joint'].GetBody1Rel().GetTargets()[0])
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(str(bolt.GetPath()) + '/latch_geom'))
            if not mesh:
                raise ValueError('DoorMan latch geometry is missing: ' + path)
            strikes = [p for p in frame.GetChildren() if p.GetChild('pocket_back')]
            if len(strikes) != 1:
                raise ValueError('DoorMan requires one authored strike pocket: ' + path)
            strike = strikes[0]
            root_inverse = cache.GetLocalToWorldTransform(frame).GetInverse()
            bolt_transform = np.asarray(cache.GetLocalToWorldTransform(mesh.GetPrim())
                                        * cache.GetLocalToWorldTransform(bolt).GetInverse())
            vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
            points.append(vertices @ bolt_transform[:3, :3] + bolt_transform[3, :3])
            strike_points = []
            for prim in Usd.PrimRange(strike):
                if not prim.IsA(UsdGeom.Cube):
                    continue
                half = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
                vertices = np.array([[x, y, z] for x in (-half, half)
                                     for y in (-half, half) for z in (-half, half)])
                transform = np.asarray(cache.GetLocalToWorldTransform(prim) * root_inverse)
                strike_points.append(vertices @ transform[:3, :3] + transform[3, :3])
            vertices = np.concatenate(strike_points)
            side = 1. if vertices[:, 1].mean() > 0 else -1.
            sides.append(side)
            bounds.append([vertices[:, 0].min(), vertices[:, 0].max(),
                           (side * vertices[:, 1]).min()])
            names = door.body_names_for_env(row)
            root_ids.append(names.index(frame.GetName()))
            bolt_ids.append(names.index(bolt.GetName()))
        self.points = torch.tensor(np.stack(points), dtype=torch.float64, device=device)
        self.bounds = torch.tensor(bounds, dtype=torch.float64, device=device)
        self.sides = torch.tensor(sides, dtype=torch.float64, device=device)
        self.root_ids = torch.tensor(root_ids, device=device)
        self.bolt_ids = torch.tensor(bolt_ids, device=device)
        self.rows = torch.arange(num_envs, device=device)

    def locked(self, state):
        bodies = state['door_body_state_w']
        frame = bodies[self.rows, self.root_ids, :7].double()
        bolt = bodies[self.rows, self.bolt_ids, :7].double()
        relative = ((bolt[:, :3] - frame[:, :3])[:, None]
                    + _quat_rotate(bolt[:, None, 3:7], self.points))
        inverse = frame[:, 3:7].clone()
        inverse[:, 1:] *= -1
        vertices = _quat_rotate(inverse[:, None], relative)
        normal = vertices[..., 0]
        retracted = (vertices[..., 1] * self.sides[:, None]).amax(-1) <= self.bounds[:, 2] + 1.e-6
        departed = ((normal.amin(-1) > self.bounds[:, 1] + 1.e-6)
                    | (normal.amax(-1) < self.bounds[:, 0] - 1.e-6))
        return ~(retracted | departed)
