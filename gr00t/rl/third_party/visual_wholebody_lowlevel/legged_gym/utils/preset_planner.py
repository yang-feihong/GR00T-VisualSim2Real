"""CPU-only soft-clearance joint spline planner; no preset-name branches.

Body collision boxes are read verbatim from URDF (the basket remains hollow).
Moving primitives/convex pieces are conservatively covered by spheres. This
planner checks body clearance, not arm self-collision or external obstacles.
"""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import os
import platform
import subprocess
import tempfile
import ctypes
from types import SimpleNamespace
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


@lru_cache(maxsize=1)
def _native():
    # Build at planner initialization, never inside the timed planning request.
    source = Path(__file__).with_name('_preset_planner_native.cpp')
    identity = hashlib.sha256(source.read_bytes() + platform.machine().encode()).hexdigest()[:24]
    directory = Path(tempfile.gettempdir()) / ('visual_preset_' + str(os.getuid())) / identity
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    library = directory / 'kernel.so'
    if not library.exists():
        with tempfile.TemporaryDirectory(dir=directory) as staging:
            target = Path(staging) / 'kernel.so'
            subprocess.run(['c++', '-O3', '-std=c++17', '-shared', '-fPIC', str(source), '-o', str(target)], check=True, capture_output=True)
            os.replace(target, library)
    return ctypes.CDLL(str(library))


def _vector(text):
    return np.fromstring(text, sep=" ")


def _origin(node):
    value = np.eye(4)
    if node is not None:
        value[:3, :3] = Rotation.from_euler("xyz", _vector(node.get("rpy", "0 0 0"))).as_matrix()
        value[:3, 3] = _vector(node.get("xyz", "0 0 0"))
    return value


def _cover(geometry, directory):
    """Enclosing sphere covers; positive result is a conservative clearance."""
    cylinder = geometry.find("cylinder")
    sphere = geometry.find("sphere")
    box = geometry.find("box")
    mesh = geometry.find("mesh")
    if sphere is not None:
        return np.zeros((1, 3)), np.array([float(sphere.get("radius"))])
    if cylinder is not None:
        radius, length = float(cylinder.get("radius")), float(cylinder.get("length"))
        count = max(1, int(np.ceil(length / .025)))
        dz = length / count
        centers = np.zeros((count, 3))
        centers[:, 2] = (np.arange(count) + .5) * dz - length / 2
        return centers, np.full(count, np.hypot(radius, dz / 2))
    if box is not None:
        size = _vector(box.get("size"))
        count = np.maximum(1, np.ceil(size / .025).astype(int))
        cell = size / count
        axes = [(np.arange(n) + .5) * step - side / 2 for n, step, side in zip(count, cell, size)]
        centers = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        return centers, np.full(len(centers), np.linalg.norm(cell) / 2)
    if mesh is not None:
        filename = (directory / mesh.get("filename")).resolve()
        if filename.suffix.lower() != ".obj":
            raise ValueError(f"Moving collision mesh must be OBJ: {filename}")
        vertices = np.array([_vector(line[2:])[:3] for line in filename.read_text().splitlines() if line.startswith("v ")])
        vertices *= _vector(mesh.get("scale", "1 1 1"))
        center = (vertices.max(axis=0) + vertices.min(axis=0)) / 2
        return center[None], np.array([np.linalg.norm(vertices - center, axis=1).max()])
    raise ValueError("Unsupported moving collision geometry")


class BodyClearance:
    def __init__(self, urdf, payload_radius=0.):
        path = Path(urdf)
        root = ET.parse(path).getroot()
        boxes = root.findall("link[@name='base_link']/collision")
        if not boxes or any(c.find("geometry/box") is None for c in boxes):
            raise ValueError("Expected explicit base_link collision boxes")
        transforms = np.stack([_origin(c.find("origin")) for c in boxes])
        self.box_centers = transforms[:, :3, 3]
        self.box_rotations = transforms[:, :3, :3]
        self.box_half = np.array([_vector(c.find("geometry/box").get("size")) / 2 for c in boxes])
        self.box_aabb_half = np.einsum("bij,bj->bi", np.abs(self.box_rotations), self.box_half)
        joints = {j.find("child").get("link"): j for j in root.findall("joint")}
        self.chain = []
        link = "gripperMover"
        while link != "base_link":
            joint = joints[link]
            self.chain.append(joint)
            link = joint.find("parent").get("link")
        self.chain.reverse()
        self.lower, self.upper = [], []
        self.spheres = []
        self.names = []
        for joint in self.chain:
            name = joint.get("name")
            active = name in {f"joint{i}" for i in range(1, 7)}
            idx = int(name[-1]) - 1 if active else -1
            if active:
                limit = joint.find("limit")
                self.lower.append(float(limit.get("lower")))
                self.upper.append(float(limit.get("upper")))
            child = joint.find("child").get("link")
            # link00 is bolted to the body; its contact is intentional.
            if child == "link00":
                continue
            for collision in root.findall(f"link[@name='{child}']/collision"):
                points, radii = _cover(collision.find("geometry"), path.parent)
                origin = _origin(collision.find("origin"))
                points = points @ origin[:3, :3].T + origin[:3, 3]
                self.spheres.append((child, points, radii))
                self.names.extend([child] * len(points))
            if child == 'gripperStator' and payload_radius > 0:
                tcp = root.find("joint[@name='ee_gripper']/origin")
                self.spheres.append((child, _origin(tcp)[None, :3, 3], np.array([payload_radius])))
                self.names.append(child)
        self.lower, self.upper = np.array(self.lower), np.array(self.upper)
        self.radii = np.concatenate([r for _, _, r in self.spheres])
        self._pieces = {}
        for child, points, radii in self.spheres:
            self._pieces.setdefault(child, []).append(points)
        self._pieces = {k: np.concatenate(v) for k, v in self._pieces.items()}
        self.gripper_mask = np.array([n.startswith("gripper") for n in self.names])
        self.kernel = _native().sphere_boxes
        pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
        self.kernel.argtypes = [ctypes.c_int,ctypes.c_int,ctypes.c_int,pointer,pointer,pointer,ctypes.c_double,pointer,pointer]
        self.body = np.ascontiguousarray(np.c_[self.box_centers,self.box_rotations.reshape(-1,9),self.box_half,self.box_aabb_half])
        self.native_cost = _native().joint_cost
        integers = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
        self.native_cost.argtypes = [ctypes.c_int,ctypes.c_int,ctypes.c_int,pointer,pointer,pointer,pointer,integers,pointer,pointer,pointer,pointer,pointer]
        self.native_cost.restype = ctypes.c_double
        accumulated = np.eye(4)
        origins, axes, depth = [], [], {}
        count = 0
        self.zero_frames = []
        absolute = np.eye(4)
        for joint in self.chain:
            accumulated = accumulated @ _origin(joint.find('origin'))
            absolute = absolute @ _origin(joint.find('origin'))
            if joint.get('name') in {f'joint{i}' for i in range(1,7)}:
                origins.append(np.r_[accumulated[:3,:3].ravel(), accumulated[:3,3]])
                axes.append(_vector(joint.find('axis').get('xyz')))
                self.zero_frames.append(absolute.copy())
                accumulated = np.eye(4)
                count += 1
            depth[joint.find('child').get('link')] = count
        self.native_origins, self.native_axes = np.array(origins), np.array(axes)
        self.depths = np.array([depth[n] for n in self.names], dtype=np.int32)

    def native_local(self, gripper):
        points = self.centers(np.zeros(6), gripper)[0]
        frames = np.array(self.zero_frames)[self.depths-1]
        return np.ascontiguousarray(np.einsum('pi,pij->pj',points-frames[:,:3,3],frames[:,:3,:3]))



    def centers(self, q, gripper=0., jacobian=False):
        q = np.atleast_2d(q)
        n = len(q)
        transform = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
        axes, origins, positions, jacobians = [], [], [], []
        for joint in self.chain:
            transform = transform @ _origin(joint.find("origin"))
            name = joint.get("name")
            active = name in {f"joint{i}" for i in range(1, 7)}
            if joint.get("type") in ("revolute", "continuous"):
                axis = _vector(joint.find("axis").get("xyz"))
                if active:
                    axes.append(transform[:, :3, :3] @ axis)
                    origins.append(transform[:, :3, 3].copy())
                    angles = q[:, int(name[-1]) - 1]
                else:
                    angles = np.full(n, gripper)
                transform[:, :3, :3] = transform[:, :3, :3] @ Rotation.from_rotvec(angles[:, None] * axis).as_matrix()
            child = joint.find("child").get("link")
            if child in self._pieces:
                points = self._pieces[child]
                world = np.einsum("nij,pj->npi", transform[:, :3, :3], points) + transform[:, None, :3, 3]
                positions.append(world)
                if jacobian:
                    j = np.zeros((n, len(points), 3, 6))
                    for k, (axis_world, center) in enumerate(zip(axes, origins)):
                        j[:, :, :, k] = np.cross(axis_world[:, None], world - center[:, None])
                    jacobians.append(j)
        points = np.concatenate(positions, axis=1)
        return (points, np.concatenate(jacobians, axis=1)) if jacobian else points

    def distances(self, q, gripper=0., gradient=False, cutoff=None):
        points, jac = self.centers(q, gripper, True) if gradient else (self.centers(q, gripper), None)
        distances = np.empty(points.shape[:2])
        directions = np.empty_like(points)
        self.kernel(len(points),len(self.radii),len(self.box_half),np.ascontiguousarray(points),self.radii,self.body,
                    float('inf') if cutoff is None else cutoff,distances,directions)
        return (distances,np.einsum('npi,npik->npk',directions,jac)) if gradient else distances


@dataclass
class JointPlan:
    spline: BSpline
    duration: float
    status: str
    planning_ms: float
    start_clearance: float
    min_clearance: float
    recovery_fraction: float
    max_speed: float
    max_acceleration: float
    contact_release_s: float
    recontact_after_release: bool

    def sample(self, seconds):
        return self.spline(np.clip(np.asarray(seconds) / self.duration, 0., 1.))


class PresetPlanner:
    def __init__(self, urdf, clearance=.025, speed=1.6, acceleration=4., payload_radius=0., max_evaluations=8):
        self.geometry = BodyClearance(urdf, payload_radius)
        self.clearance, self.speed, self.acceleration = clearance, speed, acceleration
        self.max_evaluations = max_evaluations
        if clearance < 0 or speed <= 0 or acceleration <= 0 or payload_radius < 0 or not 1 <= max_evaluations <= 8:
            raise ValueError("Invalid clearance, rate, payload or planning budget")
        self.count = 11
        self.knots = np.r_[np.zeros(6), np.linspace(0, 1, self.count - 4)[1:-1], np.ones(6)]
        self.grid = np.unique(np.r_[np.linspace(0, 1, 41), np.linspace(0, .12, 25)])
        self.basis = BSpline(self.knots, np.eye(self.count), 5)(self.grid)
        self.free = self.basis[:, 3:-3]
        self.d2 = np.diff(np.eye(self.count), n=2, axis=0)
        rate_grid=np.linspace(0,1,121)
        unit=BSpline(self.knots,np.eye(self.count),5)
        self.rate_basis=[unit.derivative(order)(rate_grid) for order in (1,2)]

    def _rate_bounds(self, spline):
        # Samples plus a Lipschitz envelope remain bounds between samples.
        # This avoids the unnecessarily slow raw control-hull time scaling.
        derivatives=[spline.derivative(order) for order in (1,2,3)]
        hull=[float(np.abs(d.c).max()) for d in derivatives]
        acceleration=min(hull[1],float(np.abs(self.rate_basis[1]@spline.c).max())+hull[2]/240.)
        velocity=min(hull[0],float(np.abs(self.rate_basis[0]@spline.c).max())+acceleration/240.)
        return velocity,acceleration

    def _duration(self, spline):
        velocity,acceleration=self._rate_bounds(spline)
        return max(.1, velocity / self.speed, np.sqrt(acceleration / self.acceleration))

    def contact_check(self, phase, distance, duration):
        """First sampled separation, not last contact: reentry is never hidden.

        Exact zero counts as contact. Finite sampling is not a continuous proof.
        """
        released = np.flatnonzero(distance > 0.)
        release_s = float(phase[released[0]] * duration) if len(released) else float('inf')
        recontact = bool(np.any(distance[released[0]:] <= 0.)) if len(released) else False
        return release_s, recontact


    def plan(self, start, goal, gripper=0.):
        then = time.perf_counter()
        # Wall time is diagnostic only. A clock-dependent cutoff changes the
        # trajectory under scheduling jitter, even with a fixed random seed.
        start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
        if start.shape != (6,) or goal.shape != (6,) or not np.isfinite([start, goal]).all():
            raise ValueError("Expected finite six-joint vectors")
        g = self.geometry
        # Collision is never an admission test. Out-of-limit endpoints are a
        # distinct invalid request; do not silently clip the robot's state.
        if np.any(np.minimum(start, goal) < g.lower - 1e-6) or np.any(np.maximum(start, goal) > g.upper + 1e-6):
            raise ValueError("Endpoint violates URDF joint limits")
        controls = np.linspace(start, goal, self.count)
        controls[:3], controls[-3:] = start, goal
        grid, basis = self.grid.copy(), self.basis.copy()
        free = basis[:, 3:-3]
        fixed = basis[:, :3] @ controls[:3] + basis[:, -3:] @ controls[-3:]
        initial_distance = g.distances(start, gripper)[0]
        native_local = g.native_local(gripper)
        initial_margin = np.minimum(initial_distance, self.clearance + .006)
        duration_hint = self._duration(BSpline(self.knots,controls,5))
        bounds = list(zip(np.tile(g.lower, self.count - 6), np.tile(g.upper, self.count - 6)))
        evaluations = 0
        incumbent = [float('inf'), controls[3:-3].ravel().copy()]

        class EvaluationLimit(Exception):
            pass

        class CandidateReady(Exception):
            def __init__(self,x):
                self.x=x.copy()

        def objective(x):
            nonlocal evaluations
            if evaluations >= self.max_evaluations:
                raise EvaluationLimit()
            evaluations += 1
            control = controls.copy()
            control[3:-3] = x.reshape(-1, 6)
            # Drive separation before the physical deadline, not a fixed phase.
            # Fixed within an optimization solve, preserving the analytic
            # gradient. Final acceptance always uses the resulting duration.
            ramp = np.clip(grid * duration_hint / .8, 0., 1.)
            ramp = ramp**3 * (10 - 15*ramp + 6*ramp**2)
            requested_margin = np.ascontiguousarray(initial_margin[None] + ramp[:,None] *
                                                     (self.clearance + .006 - initial_margin))
            q = fixed + free @ control[3:-3]
            gradient = np.empty_like(q)
            cost = g.native_cost(len(q),len(g.radii),len(g.box_half),np.ascontiguousarray(q),
                                 g.native_origins,g.native_axes,native_local,g.depths,g.radii,g.body,
                                 requested_margin,initial_distance,gradient)
            grad = free.T @ gradient
            second = self.d2 @ control
            cost += .03 * np.sum(second**2)
            grad += (.06 * self.d2.T @ second)[3:-3]
            displacement = np.diff(control, axis=0)
            cost += .003 * np.sum(displacement**2)
            full_grad = np.zeros_like(control)
            full_grad[:-1] -= .006 * displacement
            full_grad[1:] += .006 * displacement
            grad += full_grad[3:-3]
            if cost < incumbent[0]:
                incumbent[:] = [cost,x.copy()]
            return cost, grad.ravel()

        best = None
        rng = np.random.default_rng(20261124)
        seeds = [np.zeros(6)] + [rng.normal(0., [.3, .6, .8, .6, .25, .25]) for _ in range(3)]
        escape_trials=[]
        if initial_distance.min() < self.clearance:
            _, jac = g.distances(start, gripper, True)
            direction = jac[0, initial_distance.argmin()]
            if np.linalg.norm(direction) > 1e-9:
                direction = direction / np.linalg.norm(direction)
                seeds.insert(1, np.linspace(1.5, 0., self.count-6)[:,None] * direction)
                for length in (.15,.4):
                    candidate=controls[3:-3].copy()
                    candidate[0]=start+length*direction
                    candidate[1]=start+1.5*length*direction+.1*(goal-start)
                    escape_trials.append(np.clip(candidate,g.lower,g.upper))
        trials = []
        candidates=[]
        # Generic joint-space arch seeds, ranked by the same geometry cost.
        # They are initial guesses, not named-preset rules or execution stages.
        for scale in (.7, 1.):
            arch = controls[3:-3].copy()
            folded = (g.lower + g.upper) / 2
            folded[2] = .6*g.lower[2]
            folded[3] = .8*g.upper[3]
            arch[:,1:4] = (1-scale)*arch[:,1:4] + scale*folded[None,1:4]
            arch[0,0] = start[0]
            arch[1,0] = .8*start[0]+.2*goal[0]
            seeds.append(arch-controls[3:-3])
        for seed in seeds:
            trial = np.clip(controls[3:-3] + seed, g.lower, g.upper)
            if seed.any():
                trial = trial * .85 + np.linspace(start, goal, self.count)[3:-3] * .15
            candidates.append(trial)
        candidates.extend(escape_trials)

        def assess(spline, count):
            duration=self._duration(spline)
            # Include the deadline and sample the escape second more densely.
            times=np.unique(np.r_[np.linspace(0,1,count), np.linspace(0,min(1.,1./duration),61)])
            all_distances=g.distances(spline(times),gripper,cutoff=self.clearance+.01)
            d=all_distances.min(axis=1)
            clear=d>=self.clearance-.0001
            suffix=np.logical_and.accumulate(clear[::-1])[::-1]
            recovery=np.flatnonzero(suffix)
            recovery=float(times[recovery[0]]) if len(recovery) else 1.
            release_s,recontact=self.contact_check(times,d,duration)
            if initial_distance.min()>=self.clearance-.0001:
                valid=bool(clear.all())
            else:
                valid=bool(recovery<1. and release_s<=1. and not recontact)
            return d,recovery,valid,release_s,recontact

        def quality(assessment):
            distance,recovery,valid,release_s,_=assessment
            return (not valid, max(0.,release_s-1.) if not valid else 0.,
                    recovery if not valid else 0.,float(np.mean(np.minimum(distance,0.)**2)))

        # Already-valid smooth candidates need no iterative optimization.
        for trial in candidates:
            c=controls.copy()
            c[3:-3]=trial
            spline=BSpline(self.knots,c,5)
            assessment=assess(spline,61)
            dense=False
            if assessment[2]:
                assessment=assess(spline,301)
                dense=True
                # At most one dense check on the fast path. A narrow missed
                # collision changes the quality flag, not the work budget.
                return self._finish(spline,*assessment,float(initial_distance.min()),then)
            key=quality(assessment)
            trials.append((key,trial))
            if best is None or key<best[0]:
                best=(key,spline,assessment,dense)

        for _,trial in sorted(trials, key=lambda item:item[0]):
            if evaluations >= self.max_evaluations:
                break
            incumbent[:] = [float('inf'),trial.ravel().copy()]
            c=controls.copy()
            c[3:-3]=trial
            duration_hint=self._duration(BSpline(self.knots,c,5))
            iterations=[0]
            def on_iteration(x):
                iterations[0]+=1
                if iterations[0]%3:
                    return
                c=controls.copy()
                c[3:-3]=x.reshape(-1,6)
                valid=assess(BSpline(self.knots,c,5),151)[2]
                if valid:
                    raise CandidateReady(x)
            try:
                result = minimize(objective, trial.ravel(), jac=True, bounds=bounds, method="L-BFGS-B",
                                  callback=on_iteration,
                                  options={"maxiter": self.max_evaluations, "ftol": 1e-8, "maxls": self.max_evaluations})
            except EvaluationLimit:
                result = SimpleNamespace(x=incumbent[1],fun=incumbent[0])
            except CandidateReady as ready:
                result = SimpleNamespace(x=ready.x,fun=incumbent[0])
            c = controls.copy()
            c[3:-3] = result.x.reshape(-1, 6)
            spline = BSpline(self.knots, c, 5)
            assessment = assess(spline,301)
            distance,recovery,valid,release_s,recontact=assessment
            # Always return a joint/rate-bounded trajectory. Collision checks
            # rank candidates; they are not permission to reject the start.
            key = quality(assessment)
            if best is None or key < best[0]:
                best = (key, spline, assessment,True)
            if valid:
                break
            if evaluations >= self.max_evaluations:
                break
            # Refine where independent dense checks found a missed collision,
            # rather than spending every request on a uniformly dense grid.
            times = np.linspace(0,1,301)
            violation = g.distances(spline(times),gripper,cutoff=self.clearance+.01).min(axis=1)
            bad = times[np.argsort(violation)[:5]]
            grid = np.unique(np.r_[grid, bad, np.clip(bad-.003,0,1), np.clip(bad+.003,0,1)])
            basis = BSpline(self.knots,np.eye(self.count),5)(grid)
            free = basis[:,3:-3]
            fixed = basis[:,:3]@controls[:3] + basis[:,-3:]@controls[-3:]
        _, spline, assessment,dense = best
        if not dense:
            assessment=assess(spline,301)
        return self._finish(spline,*assessment,float(initial_distance.min()),then)

    def _finish(self,spline,distance,recovery,valid,release_s,recontact,start_distance,then):
        velocity,acceleration = self._rate_bounds(spline)
        duration = max(.1, velocity / self.speed, np.sqrt(acceleration / self.acceleration))
        return JointPlan(spline, duration, "clear" if valid and recovery == 0. else "escape" if valid else "best_effort",
                         (time.perf_counter() - then) * 1000, start_distance, float(distance.min()),
                         recovery, velocity / duration, acceleration / duration**2,release_s,recontact)
