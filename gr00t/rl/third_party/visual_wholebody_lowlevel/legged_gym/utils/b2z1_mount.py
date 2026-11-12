import math


VALID_MOUNT_DEGREES = (0, 90, 180, 270)


def normalize_mount_deg(mount_deg):
    mount_deg = int(round(float(mount_deg))) % 360
    if mount_deg not in VALID_MOUNT_DEGREES:
        raise ValueError(f"Unsupported mount_deg={mount_deg}. Expected one of {VALID_MOUNT_DEGREES}.")
    return mount_deg


def mount_deg_to_rad(mount_deg):
    return math.radians(normalize_mount_deg(mount_deg))
