"""Shared per-episode hinge and handle settings for all three door providers."""
import numpy as np


POLICY = 'hinge_friction_handle_spring_v1'
HINGE_RESISTANCE_MIXTURE = (
    (0.75, (0.0002, 0.0012), (0., 0.), (0., 0.)),
    (0.25, (0.0012, 0.0036), (0., 0.), (0., 0.)),
)
HANDLE_STIFFNESS_RANGE = (20., 100.)
FIXED_DYNAMICS = dict(
    hingeDriveDamping=0., hingeDriveMaxForce=0., hingeDriveStiffness=0.,
    handleJointFriction=0., handleDriveDamping=.5, handleDriveMaxForce=1.,
    handleDriveTargetPosition=0.,
)


def sample_joint_dynamics(physics_seed=None, cfg=None):
    """Use a local physical stream, independent of geometry and appearance draws."""
    from .door_parameters import sample_hinge_resistance
    from types import SimpleNamespace

    rng = np.random if physics_seed is None else np.random.RandomState(int(physics_seed) % (2**32))
    cfg = cfg or SimpleNamespace(hinge_resistance_mixture=HINGE_RESISTANCE_MIXTURE)
    band, friction, _, _ = sample_hinge_resistance(cfg, rng)

    def override(name, value):
        explicit = getattr(cfg, name, None)
        return float(value if explicit is None else explicit)

    interval = getattr(cfg, 'handle_drive_stiffness_range', HANDLE_STIFFNESS_RANGE)
    if (len(interval) != 2 or not np.isfinite(interval).all()
            or interval[0] < 0. or interval[1] < interval[0]):
        raise ValueError('Invalid handle stiffness range: ' + str(interval))
    return dict(
        hingeResistanceBand=band,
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
