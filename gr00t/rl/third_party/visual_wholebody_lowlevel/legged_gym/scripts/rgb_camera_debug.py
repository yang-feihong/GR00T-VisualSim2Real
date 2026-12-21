from gr00t.rl.startup_timing import startup_phase, get_startup_timing
import os
import json
import time

import numpy as np


REPRESENTATIVE_RGB_CAMERA_BODY_HINTS = {
    "base_link": "B2 trunk/base representative. Use this for fixed front sensors on the dog body.",
    "trunk": "B1 trunk/base representative. Use this for fixed front sensors on the dog body.",
    "link00": "Z1 arm base / shoulder mount representative.",
    "link03": "Z1 elbow/forearm moving segment.",
    "link05": "Z1 wrist forearm-roll moving segment.",
    "link06": "Z1 wrist/end moving segment. Default wrist stereo mount.",
    "gripper_link": "B2Z1 gripper / end-effector representative.",
    "ee_gripper_link": "B1Z1 gripper / end-effector representative.",
    "FL_foot": "Front-left foot representative.",
    "FR_foot": "Front-right foot representative.",
    "RL_foot": "Rear-left foot representative.",
    "RR_foot": "Rear-right foot representative.",
}


def parse_optional_vec3(value, name):
    if value is None or str(value).strip() == "":
        return None
    parts = [part.strip() for part in str(value).split(",")]
    if len(parts) != 3:
        raise ValueError(f"{name} must contain exactly three comma-separated values.")
    return tuple(float(part) for part in parts)


def parse_vec3(value, name):
    if isinstance(value, str):
        parsed = parse_optional_vec3(value, name)
    else:
        parsed = value
    if parsed is None or len(parsed) != 3:
        raise ValueError(f"{name} must contain exactly three values.")
    return tuple(float(part) for part in parsed)


def load_rgb_camera_config(path):
    path = str(path or "").strip()
    if not path:
        return None
    if not os.path.isfile(path):
        raise FileNotFoundError(f"RGB camera config not found: {path}")

    suffix = os.path.splitext(path)[1].lower()
    with open(path, "r", encoding="utf-8") as config_file:
        if suffix in (".yaml", ".yml"):
            try:
                import yaml
            except Exception as exc:
                raise RuntimeError(
                    "YAML camera configs require PyYAML. Use JSON or install PyYAML."
                ) from exc
            return yaml.safe_load(config_file)
        return json.load(config_file)


def require_config_value(config, key, context):
    if key not in config:
        raise ValueError(f"{context} must set '{key}'.")
    return config[key]


def rgb_camera_specs_from_config(config):
    if not isinstance(config, dict):
        raise ValueError("RGB camera config must be a JSON/YAML object.")
    if not config or not bool(require_config_value(config, "enabled", "RGB camera config")):
        return {
            "enabled": False,
            "draw_in_viewer": False,
            "preview_window": False,
            "preview_scale": 1.0,
            "preview_fps": 0.0,
            "cameras": [],
            "sensor_update_period_s": None,
        }

    defaults = dict(require_config_value(config, "defaults", "RGB camera config"))
    preview_scale = float(require_config_value(config, "preview_scale", "RGB camera config"))
    if preview_scale <= 0.0:
        raise ValueError("RGB camera config preview_scale must be positive.")

    camera_configs = require_config_value(config, "cameras", "RGB camera config")
    if not isinstance(camera_configs, list) or len(camera_configs) == 0:
        raise ValueError("RGB camera config must contain a non-empty 'cameras' list.")

    diagnostic_configs = {}
    for section_name, section in config.items():
        if not isinstance(section, dict) or "camera_name" not in section:
            continue
        camera_name = str(section["camera_name"]).strip()
        if not camera_name:
            raise ValueError(f"RGB camera section '{section_name}' has an empty camera_name.")
        required_keys = (
            "target_reference",
            "target_offset_leaf_m",
            "view_axis_reference",
            "view_axis_local",
            "axis_distance_m",
        )
        if any(key not in section for key in required_keys):
            continue
        if camera_name in diagnostic_configs:
            raise ValueError(f"Duplicate door diagnostic config for camera: {camera_name}")
        target_reference = str(section["target_reference"])
        view_axis_reference = str(section["view_axis_reference"])
        door_face_reference = str(section.get("door_face_reference", "robot"))
        if target_reference not in ("handle_joint", "door_leaf_bounds_center"):
            raise ValueError(
                f"Door diagnostic camera '{camera_name}' has unsupported "
                f"target_reference={target_reference!r}."
            )
        if view_axis_reference not in ("handle_body", "door_leaf", "robot_side"):
            raise ValueError(
                f"Door diagnostic camera '{camera_name}' has unsupported "
                f"view_axis_reference={view_axis_reference!r}."
            )
        mount_frame = str(section.get("mount_frame", "door_leaf"))
        if mount_frame not in ("door_leaf", "world"):
            raise ValueError(
                f"Door diagnostic camera '{camera_name}' has unsupported "
                f"mount_frame={mount_frame!r}."
            )
        direction_mode = str(section.get("view_axis_direction_mode", "explicit"))
        if direction_mode not in ("explicit", "handle_end"):
            raise ValueError(
                f"Door diagnostic camera '{camera_name}' has unsupported "
                f"view_axis_direction_mode={direction_mode!r}."
            )
        direction_sign = float(section.get("view_axis_direction_sign", 1.0))
        if not np.isfinite(direction_sign) or direction_sign == 0.0:
            raise ValueError(
                f"Door diagnostic camera '{camera_name}' "
                "view_axis_direction_sign must be finite and non-zero."
            )
        axis_distance = float(section["axis_distance_m"])
        if axis_distance <= 0.0:
            raise ValueError(f"Door diagnostic camera '{camera_name}' axis_distance_m must be positive.")
        diagnostic_configs[camera_name] = {
            **section,
            "camera_name": camera_name,
            "door_face_reference": door_face_reference,
            "mount_frame": mount_frame,
            "view_axis_direction_mode": direction_mode,
            "view_axis_direction_sign": direction_sign,
            "minimum_robot_side_offset_m": float(
                section.get("minimum_robot_side_offset_m", 0.05)
            ),
            "fill_light_up_offset_m": float(section.get("fill_light_up_offset_m", 0.0)),
            "fill_light_right_offset_m": float(section.get("fill_light_right_offset_m", 0.0)),
            "fill_light_intensity": float(section.get("fill_light_intensity", 0.0)),
            "fill_light_radius_m": float(section.get("fill_light_radius_m", 0.035)),
            "target_offset_leaf_m": parse_vec3(
                section["target_offset_leaf_m"], f"{section_name}.target_offset_leaf_m"
            ),
            "view_axis_local": parse_vec3(
                section["view_axis_local"], f"{section_name}.view_axis_local"
            ),
            "axis_distance_m": axis_distance,
        }

    specs = []
    names = set()
    for index, camera_cfg in enumerate(camera_configs):
        if not isinstance(camera_cfg, dict):
            raise ValueError(f"RGB camera config #{index} must be a JSON/YAML object.")
        if not bool(require_config_value(camera_cfg, "enabled", f"RGB camera config #{index}")):
            continue

        camera_name = str(camera_cfg["name"]).strip()
        if not camera_name:
            raise ValueError(f"Camera config #{index} has an empty name.")
        if camera_name in names:
            raise ValueError(f"Duplicate RGB camera name: {camera_name}")
        names.add(camera_name)

        body_name = str(require_config_value(camera_cfg, "body_name", f"Camera '{camera_name}'")).strip()
        if not body_name:
            raise ValueError(f"Camera '{camera_name}' has an empty body_name.")
        pose_reference = str(camera_cfg.get("pose_reference", "body")).strip()
        if pose_reference not in ("body", "base_height_invariant"):
            raise ValueError(
                f"Camera '{camera_name}' has unsupported pose_reference="
                f"{pose_reference!r}."
            )

        camera_mode = str(camera_cfg.get("mode", require_config_value(defaults, "mode", "RGB camera defaults"))).strip().lower()
        if camera_mode not in ("mono", "stereo"):
            raise ValueError(f"Camera '{camera_name}' has unsupported mode: {camera_mode}")

        mono_offset = parse_vec3(
            camera_cfg.get("mono_offset", require_config_value(defaults, "mono_offset", "RGB camera defaults")),
            f"{camera_name}.mono_offset",
        )
        left_offset = parse_vec3(
            camera_cfg.get("left_offset", require_config_value(defaults, "left_offset", "RGB camera defaults")),
            f"{camera_name}.left_offset",
        )
        right_offset = parse_vec3(
            camera_cfg.get("right_offset", require_config_value(defaults, "right_offset", "RGB camera defaults")),
            f"{camera_name}.right_offset",
        )
        if "position" not in camera_cfg and "local_position" not in camera_cfg:
            raise ValueError(f"Camera '{camera_name}' must set position/local_position.")
        if "rotation" not in camera_cfg and "local_rotation" not in camera_cfg:
            raise ValueError(f"Camera '{camera_name}' must set rotation/local_rotation.")

        projection_type = str(camera_cfg.get("projection_type", defaults.get("projection_type", "pinhole"))).strip()
        supported_projection_types = {
            "pinhole",
            "opencvFisheye",
            "fisheyePolynomial",
            "fisheyeSpherical",
            "fisheyeKannalaBrandtK3",
            "fisheyeRadTanThinPrism",
            "omniDirectionalStereo",
        }
        if projection_type not in supported_projection_types:
            raise ValueError(
                f"Camera '{camera_name}' has unsupported projection_type={projection_type!r}; "
                f"expected one of {sorted(supported_projection_types)}."
            )

        width = int(camera_cfg.get("width", require_config_value(defaults, "width", "RGB camera defaults")))
        height = int(camera_cfg.get("height", require_config_value(defaults, "height", "RGB camera defaults")))
        if width <= 0 or height <= 0:
            raise ValueError(f"Camera '{camera_name}' width and height must be positive.")

        valid_circle_cfg = camera_cfg.get("valid_circle_mask", defaults.get("valid_circle_mask"))
        valid_circle_mask = None
        if valid_circle_cfg is not None and bool(valid_circle_cfg.get("enabled", True)):
            center = valid_circle_cfg.get("center", (0.5 * width, 0.5 * height))
            if not isinstance(center, (list, tuple)) or len(center) != 2:
                raise ValueError(f"Camera '{camera_name}' valid_circle_mask.center must contain two values.")
            radius = float(require_config_value(valid_circle_cfg, "radius", f"Camera '{camera_name}' valid_circle_mask"))
            feather = float(valid_circle_cfg.get("feather", 2.0))
            if radius <= 0.0 or feather < 0.0 or feather > radius:
                raise ValueError(
                    f"Camera '{camera_name}' valid_circle_mask requires radius > 0 and 0 <= feather <= radius."
                )
            valid_circle_mask = {
                "center": (float(center[0]), float(center[1])),
                "radius": radius,
                "feather": feather,
            }

        lens_spec = {"projection_type": projection_type}
        if projection_type == "pinhole":
            lens_spec["horizontal_fov"] = float(
                camera_cfg.get(
                    "horizontal_fov",
                    camera_cfg.get("fov", require_config_value(defaults, "horizontal_fov", "RGB camera defaults")),
                )
            )
        elif projection_type == "opencvFisheye":
            for key in ("fx", "fy", "cx", "cy"):
                lens_spec[key] = float(camera_cfg.get(key, require_config_value(defaults, key, "RGB camera defaults")))
            lens_spec["skew"] = float(camera_cfg.get("skew", defaults.get("skew", 0.0)))
            coefficients = camera_cfg.get(
                "distortion_coefficients",
                require_config_value(defaults, "distortion_coefficients", "RGB camera defaults"),
            )
            if not isinstance(coefficients, (list, tuple)) or len(coefficients) != 4:
                raise ValueError(
                    f"Camera '{camera_name}' distortion_coefficients must contain exactly four values "
                    "for projection_type='opencvFisheye'."
                )
            lens_spec["distortion_coefficients"] = tuple(float(value) for value in coefficients)
        else:
            fisheye_keys = (
                "fisheye_nominal_width",
                "fisheye_nominal_height",
                "fisheye_optical_centre_x",
                "fisheye_optical_centre_y",
                "focal_length_mm",
                "fisheye_max_fov",
                "fisheye_polynomial_a",
                "fisheye_polynomial_b",
                "fisheye_polynomial_c",
                "fisheye_polynomial_d",
                "fisheye_polynomial_e",
                "fisheye_polynomial_f",
            )
            for key in fisheye_keys:
                lens_spec[key] = float(camera_cfg.get(key, require_config_value(defaults, key, "RGB camera defaults")))

        spec = {
                "name": camera_name,
                "mode": camera_mode,
                "body_name": body_name,
                "pose_reference": pose_reference,
                "topic_prefix": str(require_config_value(camera_cfg, "topic_prefix", f"Camera '{camera_name}'")).rstrip("/"),
                "width": width,
                "height": height,
                "fps": float(camera_cfg.get("fps", require_config_value(defaults, "fps", "RGB camera defaults"))),
                "mono_offset": mono_offset,
                "left_offset": left_offset,
                "right_offset": right_offset,
                "local_position": parse_vec3(
                    camera_cfg.get("position", camera_cfg.get("local_position")),
                    f"{camera_name}.position",
                ),
                "local_rotation": parse_vec3(
                    camera_cfg.get("rotation", camera_cfg.get("local_rotation")),
                    f"{camera_name}.rotation",
                ),
                "valid_circle_mask": valid_circle_mask,
                **lens_spec,
            }
        if camera_name in diagnostic_configs:
            spec["door_diagnostic"] = diagnostic_configs[camera_name]
        specs.append(spec)

    unknown_diagnostics = sorted(set(diagnostic_configs) - names)
    if unknown_diagnostics:
        raise ValueError(
            "Door diagnostic configs reference cameras that are not enabled: "
            + ", ".join(unknown_diagnostics)
        )

    return {
        "enabled": True,
        "draw_in_viewer": bool(require_config_value(config, "draw_in_viewer", "RGB camera config")),
        "preview_window": bool(require_config_value(config, "preview_window", "RGB camera config")),
        "preview_scale": preview_scale,
        "preview_fps": float(require_config_value(config, "preview_fps", "RGB camera config")),
        "door_diagnostics": diagnostic_configs,
        "sensor_update_period_s": (
            None
            if config.get("sensor_update_period_s") is None
            else float(config["sensor_update_period_s"])
        ),
        "cameras": specs,
    }


class SimRgbCameraManager:
    @startup_phase('camera.manager_initialize')
    def __init__(self, env, config_path):
        self.enabled = False
        self.env = env
        self.rigs = []
        self.preview_enabled = False
        self.preview_scale = None
        self.preview_period = 0.0
        self.preview_last_wall_time = 0.0
        self.publish_time_s = 0.0
        self.preview_window_name = "RGB Cameras"
        self._cv2 = None
        self._episode_specs = {}
        self._camera_specs = {}
        self._configured_env_by_slot = {}
        self._shared_capture = None

        config = load_rgb_camera_config(config_path)
        if config is None:
            return
        if not all(hasattr(self.env, name) for name in ("render_stereo_rgb_camera_rigs", "enable_stereo_rgb_camera_debug_draw")):
            print("[rgb_camera][warn] RGB camera config ignored: IsaacLab RGB camera backend is not available yet.")
            return
        self._create_rigs_from_config(config)

    def set_episode_camera_configs(self, configs_by_env):
        parsed = {}
        for env_id, config in dict(configs_by_env).items():
            value = rgb_camera_specs_from_config(config)
            if not value["enabled"]:
                raise ValueError("episode camera configuration must be enabled")
            parsed[int(env_id)] = value["cameras"]
        self._episode_specs = parsed
        self._configured_env_by_slot = {}

    def camera_spec_for_env(self, camera_name, env_id=0):
        """Return the effective source calibration, not a sidecar slot's spec."""
        if self._episode_specs:
            specs = self._episode_specs[int(env_id)]
            return next(spec for spec in specs if spec["name"] == camera_name)
        return self._camera_specs[camera_name]

    def _configure_episode_camera(self, env_id):
        if not self._episode_specs:
            return False
        env_id = int(env_id)
        if env_id not in self._episode_specs:
            raise KeyError(f"missing camera configuration for environment {env_id}")
        rigs = self.env._rgb_camera_rigs
        pool_sizes = {
            int(rig.get("sidecar_pool_size", self.env.num_envs))
            for rig in rigs.values()
        }
        if len(pool_sizes) != 1:
            raise RuntimeError(f"RGB camera rigs use inconsistent pool sizes: {pool_sizes}")
        slot = env_id % next(iter(pool_sizes))
        if self._configured_env_by_slot.get(slot) == env_id:
            return False
        self.env.configure_rgb_camera_specs(
            self._episode_specs[env_id], env_id=env_id
        )
        self._configured_env_by_slot[slot] = env_id
        return True

    def _create_rigs_from_config(self, config):
        parsed = rgb_camera_specs_from_config(config)
        if not parsed["enabled"]:
            return

        self._camera_specs = {spec["name"]: spec for spec in parsed["cameras"]}

        draw_in_viewer = bool(parsed["draw_in_viewer"])
        self.preview_enabled = bool(parsed["preview_window"])
        self.preview_scale = float(parsed["preview_scale"])
        preview_fps = float(parsed["preview_fps"])
        self.preview_period = 1.0 / preview_fps if preview_fps > 0.0 else 0.0

        env_rigs = self.env._rgb_camera_rigs
        for spec in parsed["cameras"]:
            camera_name = spec["name"]
            camera_mode = spec["mode"]
            if camera_name not in env_rigs:
                print(f"[rgb_camera][warn] configured camera {camera_name!r} was not created by the environment.")
                continue
            fps = float(spec["fps"])
            period = 1.0 / fps if fps > 0.0 else 0.0
            camera_update_period = float(self.env.cfg.rgb_camera_update_period_s)
            if camera_update_period > 0.0:
                period = max(period, camera_update_period)
            self.rigs.append(
                {
                    "name": camera_name,
                    "mode": camera_mode,
                    "topic_prefix": spec["topic_prefix"],
                    "publish_period": period,
                    "last_publish_wall_time": 0.0,
                    "last_publish_sim_time": -float("inf"),
                }
            )
            topic = f"{spec['topic_prefix']}/image_raw" if camera_mode == "mono" else f"{spec['topic_prefix']}/{{left,right}}/image_raw"
            print(
                f"[rgb_camera] {camera_name}: mode={camera_mode}, topic={topic}, fps={fps:.2f}"
            )

        if len(self.rigs) == 0:
            print("[rgb_camera] camera config loaded, but no cameras are enabled.")
            return

        self.enabled = True
        if draw_in_viewer:
            self.env.enable_stereo_rgb_camera_debug_draw(True)
        if self.preview_enabled:
            self._open_preview_window()

    def _open_preview_window(self):
        has_display = os.name == "nt" or os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
        if not has_display:
            self.preview_enabled = False
            print("[rgb_camera] preview disabled: no DISPLAY or WAYLAND_DISPLAY is set")
            return
        try:
            import cv2
            self._cv2 = cv2
            cv2.namedWindow(self.preview_window_name, cv2.WINDOW_NORMAL)
            print("[rgb_camera] preview window enabled")
        except Exception as exc:
            self.preview_enabled = False
            print(f"[rgb_camera] preview disabled: {exc}")

    def render_images(self, env_id=0, rig_names=None, update=False):
        if not self.enabled:
            return {}
        env_id = int(env_id)
        changed = self._configure_episode_camera(env_id)
        start_wall, start_mono = time.time_ns(), time.monotonic_ns()
        images = self.env.render_stereo_rgb_camera_rigs(
            env_id=env_id,
            rig_names=rig_names,
            update=bool(update or changed),
        )
        self._record_capture_timing([env_id], {env_id: images}, start_wall, start_mono)
        return images

    def _record_capture_timing(self, env_ids, images, start_wall, start_mono):
        span = {"render_start_unix_ns": start_wall, "readback_end_unix_ns": time.time_ns(),
                "render_start_monotonic_ns": start_mono,
                "readback_end_monotonic_ns": time.monotonic_ns()}
        if not hasattr(self, "last_capture_timing"):
            self.last_capture_timing = {}
        for row in env_ids:
            self.last_capture_timing[row] = {name: dict(span) for name in images[row]}

    def begin_shared_capture(self, env_ids, rig_names):
        """Share one immutable scene snapshot until the next physics step.

        The first consumer renders the full declared union, including rows only
        needed by recording. Explicit lifetime prevents reuse across state steps.
        """
        if getattr(self, '_shared_capture', None) is not None:
            raise RuntimeError('A shared camera capture is already active')
        self._shared_capture = dict(rows=tuple(int(row) for row in env_ids),
                                    rigs=tuple(rig_names), images=None)

    def end_shared_capture(self):
        self._shared_capture = None

    @startup_phase('camera.render_batch')
    def render_images_batch(self, env_ids, rig_names=None):
        if not self.enabled:
            return {}
        env_ids = [int(env_id) for env_id in env_ids]
        if not env_ids:
            return {}
        shared = getattr(self, '_shared_capture', None)
        if shared is not None:
            requested = set(shared['rigs']) if rig_names is None else set(rig_names)
            if not set(env_ids).issubset(shared['rows']) or not requested.issubset(shared['rigs']):
                raise ValueError('Camera request is outside the declared shared snapshot')
            if shared['images'] is None:
                shared['images'] = self._render_image_groups(list(shared['rows']), list(shared['rigs']))
                get_startup_timing().mark('camera.shared_capture_created', environments=len(shared['rows']))
            else:
                get_startup_timing().mark('camera.shared_capture_reused', environments=len(env_ids))
            from gr00t.rl.data_collection.instance_segmentation import CameraCapture
            return {row: (shared['images'][row].select(requested)
                          if isinstance(shared['images'][row], CameraCapture) else
                          {name: value for name, value in shared['images'][row].items() if name in requested})
                    for row in env_ids}
        return self._render_image_groups(env_ids, rig_names)

    def _render_image_groups(self, env_ids, rig_names):
        selected = set(rig_names) if rig_names is not None else None
        pool_sizes = {
            int(rig.get("sidecar_pool_size", self.env.num_envs))
            for name, rig in self.env._rgb_camera_rigs.items()
            if selected is None or name in selected
        }
        if len(pool_sizes) != 1 or min(pool_sizes) < 1:
            raise RuntimeError(f"RGB camera batch requires one positive pool size: {pool_sizes}")
        pool_size = next(iter(pool_sizes))
        groups = {}
        for env_id in env_ids:
            groups.setdefault(env_id // pool_size, []).append(env_id)
        images = {}
        # Reused slots must be rendered and read before another row reconfigures them.
        for group in groups.values():
            for env_id in group:
                self._configure_episode_camera(env_id)
            start_wall, start_mono = time.time_ns(), time.monotonic_ns()
            rendered = self.env.render_stereo_rgb_camera_rigs_batch(
                env_ids=group, rig_names=rig_names
            )
            self._record_capture_timing(group, rendered, start_wall, start_mono)
            images.update(rendered)
        return images

    def due_rigs(self, now_wall):
        return [
            rig for rig in self.rigs
            if rig["publish_period"] <= 0.0
            or now_wall - rig["last_publish_wall_time"] >= rig["publish_period"]
        ]

    def mark_published(self, rig, now_wall):
        rig["last_publish_wall_time"] = now_wall

    def advance_publish_time(self):
        self.publish_time_s += float(self.env.dt)
        return self.publish_time_s

    def due_rigs_at_sim_time(self, sim_time):
        return [
            rig for rig in self.rigs
            if rig["publish_period"] <= 0.0
            or float(sim_time) - rig["last_publish_sim_time"] >= rig["publish_period"]
        ]

    def mark_published_at_sim_time(self, rig, sim_time):
        rig["last_publish_sim_time"] = float(sim_time)
        rig["last_publish_wall_time"] = time.monotonic()

    def _make_preview_tile(self, rgb, label):
        cv2 = self._cv2
        tile = np.ascontiguousarray(rgb, dtype=np.uint8)
        if self.preview_scale != 1.0:
            width = max(1, int(tile.shape[1] * self.preview_scale))
            height = max(1, int(tile.shape[0] * self.preview_scale))
            tile = cv2.resize(tile, (width, height), interpolation=cv2.INTER_AREA)

        label_h = 26
        preview = np.zeros((tile.shape[0] + label_h, tile.shape[1], 3), dtype=np.uint8)
        preview[label_h:, :, :] = tile
        cv2.putText(
            preview,
            label,
            (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return preview[:, :, ::-1]

    def show_preview_window(self, images_by_name):
        if not self.preview_enabled or self._cv2 is None:
            return

        rows = []
        for rig in self.rigs:
            images = images_by_name.get(rig["name"])
            if images is None:
                continue
            if rig["mode"] == "mono":
                rows.append(self._make_preview_tile(images[0], rig["name"]))
            else:
                left_rgb, right_rgb = images
                left_tile = self._make_preview_tile(left_rgb, f"{rig['name']} / left")
                right_tile = self._make_preview_tile(right_rgb, f"{rig['name']} / right")
                rows.append(np.concatenate([left_tile, right_tile], axis=1))
        if len(rows) == 0:
            return

        max_width = max(row.shape[1] for row in rows)
        padded_rows = []
        for row in rows:
            if row.shape[1] < max_width:
                pad = np.zeros((row.shape[0], max_width - row.shape[1], 3), dtype=np.uint8)
                row = np.concatenate([row, pad], axis=1)
            padded_rows.append(row)
        mosaic = np.concatenate(padded_rows, axis=0)

        try:
            self._cv2.imshow(self.preview_window_name, mosaic)
            self._cv2.waitKey(1)
        except Exception as exc:
            self.preview_enabled = False
            print(f"[rgb_camera] preview disabled after imshow failure: {exc}")

    def maybe_update_preview(self, env_id=0):
        if not self.enabled or not self.preview_enabled:
            return {}
        now_wall = time.monotonic()
        if self.preview_period > 0.0 and now_wall - self.preview_last_wall_time < self.preview_period:
            return {}
        images_by_name = self.render_images(env_id=env_id)
        self.show_preview_window(images_by_name)
        self.preview_last_wall_time = now_wall
        return images_by_name
