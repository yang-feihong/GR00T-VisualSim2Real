"""Shared per-episode hinge and handle settings for all three door providers."""
import numpy as np


POLICY = 'hinge_friction_handle_spring_v1'
HINGE_FRICTION_RANGE = (0.001, 0.005)
HANDLE_STIFFNESS_RANGE = (20., 100.)
FIXED_DYNAMICS = dict(
    hingeDriveDamping=0., hingeDriveMaxForce=0., hingeDriveStiffness=0.,
    handleJointFriction=0., handleDriveDamping=.5, handleDriveMaxForce=1.,
    handleDriveTargetPosition=0.,
)


def sample_hinge_friction(rng, cfg=None):
    """Draw once from a single continuous interval, without a band choice."""
    interval = getattr(cfg, 'hinge_friction_range', HINGE_FRICTION_RANGE)
    if (len(interval) != 2 or not np.isfinite(interval).all()
            or interval[0] < 0. or interval[1] < interval[0]):
        raise ValueError('Invalid hinge friction range: ' + str(interval))
    return float(rng.uniform(*interval))


def sample_joint_dynamics(physics_seed=None, cfg=None):
    """Use a local physical stream, independent of geometry and appearance draws."""

    rng = np.random if physics_seed is None else np.random.RandomState(int(physics_seed) % (2**32))
    friction = sample_hinge_friction(rng, cfg)

    def override(name, value):
        explicit = getattr(cfg, name, None)
        return float(value if explicit is None else explicit)

    interval = getattr(cfg, 'handle_drive_stiffness_range', HANDLE_STIFFNESS_RANGE)
    if (len(interval) != 2 or not np.isfinite(interval).all()
            or interval[0] < 0. or interval[1] < interval[0]):
        raise ValueError('Invalid handle stiffness range: ' + str(interval))
    return dict(
        hingeResistanceBand=0,  # Fixed metadata tag; no band is sampled.
        hingeJointFriction=override('rand_hinge_joint_friction', friction),
        hingeDriveDamping=override('rand_hinge_drive_damping', FIXED_DYNAMICS['hingeDriveDamping']),
        hingeDriveMaxForce=override('rand_hinge_drive_max_force', FIXED_DYNAMICS['hingeDriveMaxForce']),
        hingeDriveStiffness=FIXED_DYNAMICS['hingeDriveStiffness'],
        handleJointFriction=FIXED_DYNAMICS['handleJointFriction'],
        handleDriveStiffness=float(rng.uniform(*interval)),
        handleDriveDamping=FIXED_DYNAMICS['handleDriveDamping'],
        handleDriveMaxForce=override('rand_handle_drive_max_force', FIXED_DYNAMICS['handleDriveMaxForce']),
        handleDriveTargetPosition=FIXED_DYNAMICS['handleDriveTargetPosition'],
    )


def author_joint_dynamics(hinge, handle, values):
    """Author only physics opinions in the caller's stage edit target."""
    from pxr import Sdf, UsdPhysics

    for prim, prefix in ((hinge, 'hinge'), (handle, 'handle')):
        if not prim or not prim.IsA(UsdPhysics.RevoluteJoint):
            raise ValueError('Missing revolute joint for ' + prefix)
        prim.AddAppliedSchema('PhysxJointAPI')
        prim.CreateAttribute('physxJoint:jointFriction', Sdf.ValueTypeNames.Float).Set(values[prefix + 'JointFriction'])
        drive = UsdPhysics.DriveAPI.Apply(prim, 'angular')
        drive.CreateTypeAttr('force')
        drive.CreateStiffnessAttr(values[prefix + 'DriveStiffness'])
        drive.CreateDampingAttr(values[prefix + 'DriveDamping'])
        drive.CreateMaxForceAttr(values[prefix + 'DriveMaxForce'])
        drive.CreateTargetPositionAttr(values.get(prefix + 'DriveTargetPosition', 0.))
        drive.CreateTargetVelocityAttr(0.)


def author_metadata(root, values):
    """Match USD float precision so recorded metadata and attributes agree."""
    for key, value in values.items():
        root.SetCustomDataByKey(key, int(value) if key == 'hingeResistanceBand' else float(np.float32(value)))
