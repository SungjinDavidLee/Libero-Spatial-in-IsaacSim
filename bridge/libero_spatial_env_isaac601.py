#!/usr/bin/env python3
"""LIBERO-Spatial scene loader for Isaac Sim 6.0.1.

This file intentionally does not reuse the can/sponge environment.  It builds
the LIBERO-Spatial scene from the four supplied movable-object assets and the
fixed-object USD:

  - black bowl: instantiated twice, because the LIBERO scene has two bowls
  - cookies / cookie box
  - plate
  - ramekin
  - fixed_objects.usd: table, walls, cabinet, stove, and related fixtures
  - Isaac Sim default GroundPlane
  - Isaac Sim official Franka USD
  - a selectable D405-like or native-LIBERO agentview camera

Run with Isaac Sim's Python, for example:

  ~/isaacsim/python.sh libero_spatial_env_isaac601.py \
      --config libero_spatial_environment.yaml --task-id 0

Press ESC in an OpenCV window to stop.  RGB and depth windows are both
640x360, matching the supplied multi-camera environment viewer.

Important coordinate convention:
  - positions are LIBERO world coordinates in meters
  - quaternions in the YAML are WXYZ
  - USD camera optical values are millimeters

The task positions below use the LIBERO task-region centers present in the
provided MuJoCo/XML reference.  Asset-specific object height is measured from
the imported USD AABB at runtime, so a different mesh origin does not change
the support/contact height.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    # Resolve these through environment variables or --pose-json-path.  Do
    # not bake a workstation-specific /home/... path into a reusable loader.
    "pose_json_path": "${LIBERO_ROOT}/libero_spatial_task_poses.json",
    "simulation": {
        "headless": False,
        "physics_hz": 60.0,
        "rendering_hz": 30.0,
    },
    "fixed_objects": {
        "usd_path": "../assets/fixed_objects.usd",
        "prim_path": "/World/FixedObjects",
        # fixed_objects.usd contains copies of some scene elements.  These
        # are hidden because this loader supplies the official GroundPlane and
        # official Isaac Sim Franka separately.
        "hide_embedded_floor": True,
        "hide_embedded_franka": True,
    },
    "ground": {
        "prim_path": "/World/GroundPlane",
        "size": 6.0,
        "z": 0.0,
    },
    "robot": {
        "prim_path": "/World/Franka",
        "name": "franka",
        "usd_path": "",  # resolved from Isaac Sim's asset root
        "position": [-0.66, 0.0, 0.912],
        "orientation_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
        # Explicit frame contract shared with the Isaac/Lula adapter.
        "base_frame": "/World/Franka/panda_link0",
        "ee_prim_path": "/World/Franka/panda_hand",
        "lula_ee_frame": "right_gripper",
        # Recorded LIBERO EEF poses represent the visible hand pose.  The
        # bridge composes the fixed panda_hand -> Lula frame transform.
        "libero_eef_frame": "panda_hand",
        "action_frame": "world",
        # This viewer is an idle-scene check. Set false when an external
        # controller/VLA is ready to command the articulation.
        "hold_position": False,
        # Task-0 LIBERO reset pose calibrated once from the recorded
        # right_gripper EEF pose.  The YAML is authoritative when supplied;
        # this fallback keeps direct-script execution consistent and avoids
        # requiring a runtime NPZ alignment for the pure-VLA baseline.
        "initial_arm_joint_positions": [
            0.01090,
            -0.20140,
            -0.03533,
            -2.48730,
            -0.00952,
            2.28230,
            0.76810,
        ],
        "initial_finger_joint_positions": [0.04, 0.04],
        # Robot-side contact tuning only.  This binds a high-friction USD
        # physics material to the Franka finger collision geometry after the
        # robot reference is loaded.  It does not create a thick proxy, move
        # the hand, change the bowl, change gravity, or alter OpenVLA actions.
        "gripper_contact_material": {
            "enabled": True,
            "material_path": "/World/Materials/OpenVLAFrankaFingerHighFriction",
            "static_friction": 5.0,
            "dynamic_friction": 5.0,
            "restitution": 0.0,
            "finger_link_paths": [
                "/World/Franka/panda_leftfinger",
                "/World/Franka/panda_rightfinger",
            ],
            # These names cover the contact paths used by earlier Franka
            # asset/proxy revisions without authoring a new proxy here.
            "known_proxy_suffixes": [
                "OpenVLAFingerCollisionProxy",
                "Stage2FingertipCollisionProxy",
            ],
        },
    },
    "libero_reference": {
        "table_top_z": 0.900,
        # Keep LIBERO X/Y and quaternion as the source of truth.  In
        # task_support mode only the spawn Z is corrected for the imported
        # Isaac asset's actual support geometry.
        "object_support_alignment_mode": "task_support",
        "support_source_z_tolerance_m": 0.025,
        "cabinet_main_position": [0.0356106, -0.277635, 0.905],
        "cabinet_main_orientation_quat_wxyz": [
            0.218233,
            0.0,
            0.0,
            0.975897,
        ],
        "stove_main_position": [-0.417133, -0.131107, 0.905],
        "stove_main_orientation_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
        "table_regions_xy": {
            "plate": [0.060, 0.200],
            "next_to_plate": [0.010, 0.310],
            "cookie_box": [0.070, 0.030],
            "next_to_cookie_box": [0.130, -0.070],
            "between_plate_ramekin": [-0.050, 0.200],
            "ramekin": [-0.200, 0.200],
            "next_to_ramekin": [-0.180, 0.320],
            "table_center": [-0.075, 0.000],
            "stove": [-0.267133, -0.131107],
        },
        # These two values come from the XML drawer/top-region definitions
        # after composing them with wooden_cabinet_1_main's world pose.
        "top_drawer_center": [0.02783836, -0.28644346, 1.09063],
        "cabinet_top_center": [0.02573322, -0.29030457, 1.12652],
        "stove_burner_surface_z": 0.950,
        "distractor_bowl_xy": [0.34, -0.40],
    },
    "objects": {
        "target_bowl": {
            "name": "target_black_bowl",
            "prim_path": "/World/Objects/TargetBlackBowl",
            "usd_path": (
                "../assets/black_bowl/"
                "black_bowl_obj/akita_black_bowl_isaacsim/"
                "akita_black_bowl_isaacsim.usda"
            ),
            # Keep the direct-script default identical to the supplied YAML.
            # The YAML remains authoritative when a config is loaded.
            "scale": [1.0, 1.0, 1.0],
        },
        "distractor_bowl": {
            "name": "distractor_black_bowl",
            "prim_path": "/World/Objects/DistractorBlackBowl",
            "usd_path": (
                "../assets/black_bowl/"
                "black_bowl.usd"
            ),
            "scale": [1.0, 1.0, 1.0],
        },
        "cookies": {
            "name": "cookies",
            "prim_path": "/World/Objects/Cookies",
            "usd_path": (
                "../assets/cookies/cookies.usda"
            ),
            "scale": [1.1, 1.1, 1.1],
        },
        "plate": {
            "name": "plate",
            "prim_path": "/World/Objects/Plate",
            "usd_path": (
                "../assets/plate/plate.usdc"
            ),
            "scale": [0.5, 0.5, 0.5],
        },
        "ramekin": {
            "name": "ramekin",
            "prim_path": "/World/Objects/Ramekin",
            "usd_path": (
                "../assets/Ramekin/Ramekin.usdc"
            ),
            "scale": [1.0, 1.0, 1.0],
        },
    },
    "camera": {
        "enabled": True,
        "prim_path": "/World/agentview",
        # OpenVLA success-first default: recover the original LIBERO policy
        # observation geometry. The recorded NPZ stores the post-server
        # 224x224 image; the source Isaac camera is 640x480 with this pose/FOV.
        # The previous 256x256, 45-degree camera was mislabeled as native.
        "profile": "libero_agentview",
        "resolution": [640, 480],
        "frequency": 30.0,
        "horizontal_fov_deg": 87.0,
        "vertical_fov_deg": 58.0,
        "focal_length_mm": 1.93,
        "depth_min_m": 0.07,
        "d405_ideal_depth_max_m": 0.50,
        "render_clip_far_m": 5.0,
        "position": [0.658613, 0.0, 1.610350],
        "orientation_quat_wxyz": [
            0.638018,
            0.304850,
            0.304850,
            0.638018,
        ],
        "display_size": [480, 360],
        "window_position": [1000, 40],
        "depth_window_position": [1000, 430],
        # Isaac's RTX agentview buffer is horizontally mirrored relative to
        # the RGB convention stored by native LIBERO/OpenVLA. Apply this
        # image-only correction before both previews and policy requests.
        # It does not change the camera pose, intrinsics, object poses, or
        # any rigid-body/physics setting.
        "flip_horizontal": True,
        # The current Isaac RTX camera output is already upright for the
        # calibrated LIBERO pose. Keep this false unless a captured frame
        # proves that a specific camera backend needs image rotation.
        "rotate_180": False,
        "openvla_display_size": [360, 360],
        "openvla_window_position": [1500, 40],
        # D405-aligned depth preview/post-processing range only. This does not
        # change camera pose/RGB rendering or object/physics configuration.
        "depth_display_range_m": [0.07, 0.50],
        # Rebase only the camera translation to the loaded Isaac table asset.
        # The camera quaternion and image-orientation flags are intentionally
        # preserved so a table-asset offset cannot turn the image upside down.
        "asset_relative_calibration": {
            "enabled": True,
            "mode": "table_aabb_top_center_translation",
            "anchor_prim_path": "/World/FixedObjects/table/Table",
            "reference_anchor_point_m": [0.0, 0.0, 0.900],
            "max_translation_correction_m": 0.250,
            "preserve_orientation": True,
            "log_alignment": True,
        },
    },
    # These are observation profiles only. They do not alter any object,
    # rigid-body, collision, gravity, or spawn settings.
    "camera_profiles": {
        "d405": {
            "profile": "d405",
            "position": [0.658613, 0.0, 1.610350],
            "orientation_quat_wxyz": [
                0.638018,
                0.304850,
                0.304850,
                0.638018,
            ],
            "resolution": [640, 480],
            "horizontal_fov_deg": 87.0,
            "vertical_fov_deg": 58.0,
            "focal_length_mm": 1.93,
            "display_size": [480, 360],
            "flip_horizontal": True,
            "rotate_180": False,
            "openvla_display_size": [360, 360],
            "openvla_window_position": [1500, 40],
        },
        "libero_d405_hybrid": {
            "profile": "libero_d405_hybrid",
            # LIBERO agentview extrinsics with D405-like RGB/depth optics.
            # This is a synthetic D405 mounted at the LIBERO camera pose;
            # it is intentionally separate from native LIBERO agentview.
            "position": [0.5, 0.0, 1.35],
            "orientation_quat_wxyz": [
                0.65328148,
                0.27059805,
                0.27059805,
                0.65328148,
            ],
            # Keep the bridge's current D405 stream size. If the physical
            # D405 is run at another active mode, override this profile's
            # resolution with that exact stream size and intrinsics.
            "resolution": [640, 480],
            "horizontal_fov_deg": 87.0,
            "vertical_fov_deg": 58.0,
            "focal_length_mm": 1.93,
            "display_size": [480, 360],
            "window_position": [1000, 40],
            "depth_window_position": [1000, 430],
            # Isaac's RTX buffer is mirrored for this agentview pose too;
            # keep the same image-only correction as the native profile.
            "flip_horizontal": True,
            "rotate_180": False,
            "openvla_display_size": [360, 360],
            "openvla_window_position": [1500, 40],
        },
        "libero_agentview": {
            "profile": "libero_agentview",
            # Native LIBERO-style policy observation recovered from the
            # original environment YAML and checked against the recorded NPZ
            # RGB convention. The policy-side square crop happens after this
            # 640x480 source frame is captured.
            "position": [0.658613, 0.0, 1.610350],
            "orientation_quat_wxyz": [
                0.638018,
                0.304850,
                0.304850,
                0.638018,
            ],
            "resolution": [640, 480],
            "horizontal_fov_deg": 87.0,
            "vertical_fov_deg": 58.0,
            "focal_length_mm": 1.93,
            "display_size": [480, 360],
            "window_position": [1000, 40],
            "depth_window_position": [1000, 430],
            "flip_horizontal": True,
            "rotate_180": False,
            "openvla_display_size": [360, 360],
            "openvla_window_position": [1500, 40],
        },
        "libero_agentview_hand_visible": {
            "profile": "libero_agentview_hand_visible",
            # Camera-only hand-visible policy-observation variant. The
            # earlier local-X pitch made the hand visible but changed the
            # policy image enough to produce a large spurious upward Z action.
            # Use the previously validated native camera orientation and move
            # only the camera upward to include the hand without rotating the
            # table/object image. This changes camera framing only; it does
            # not alter the Franka base, EE target, scene/object poses, or
            # physics.
            # This profile does not alter scene/object poses, collision,
            # gravity, or robot control.
            "position": [0.5, 0.0, 1.55],
            "orientation_quat_wxyz": [
                0.65328148,
                0.27059805,
                0.27059805,
                0.65328148,
            ],
            "resolution": [256, 256],
            "horizontal_fov_deg": 45.0,
            "vertical_fov_deg": 45.0,
            "focal_length_mm": 1.93,
            "display_size": [360, 360],
            "window_position": [1000, 40],
            "depth_window_position": [1000, 430],
            "flip_horizontal": True,
            "rotate_180": False,
            "openvla_display_size": [360, 360],
            "openvla_window_position": [1380, 40],
        },
        "d405_libero_policy": {
            "profile": "d405_libero_policy",
            # Keep the hand-visible camera extrinsics that were already
            # checked in the RGB preview.  The optical model below is the
            # D405 depth-camera model; OpenVLA receives a separate central
            # crop declared in ``policy_crop`` rather than a different USD
            # camera.  No robot, object, or physics setting is changed.
            "position": [0.5, 0.0, 1.55],
            "orientation_quat_wxyz": [
                0.65328148,
                0.27059805,
                0.27059805,
                0.65328148,
            ],
            "resolution": [1280, 720],
            "frequency": 30.0,
            "horizontal_fov_deg": 87.0,
            "vertical_fov_deg": 58.0,
            "focal_length_mm": 1.93,
            "display_size": [480, 360],
            "window_position": [1000, 40],
            "depth_window_position": [1000, 430],
            # Keep the same image convention as the hand-visible run. This
            # affects only RGB/depth pixels, never world poses or controls.
            "flip_horizontal": True,
            "rotate_180": False,
            "openvla_display_size": [360, 360],
            "openvla_window_position": [1500, 40],
            # Convert the 87x58 D405 optical image into an effective square
            # 45x45 policy view before the official 90%-area crop. The raw
            # camera window remains the full D405 observation.
            "policy_crop": {
                "source_horizontal_fov_deg": 87.0,
                "source_vertical_fov_deg": 58.0,
                "target_horizontal_fov_deg": 45.0,
                "target_vertical_fov_deg": 45.0,
            },
        },
    },
    "task": {
        "task_id": 0,
        "settle_steps": 30,
        "placement_clearance_m": 0.008,
        # Placement is not terminal until the policy opens and lifts the
        # gripper clear of the bowl.  The runner observes these values and
        # does not inject a scripted retreat.
        "success_require_gripper_release": True,
        "success_gripper_open_joint_m": 0.025,
        "success_gripper_clearance_m": 0.040,
        "target_inside_drawer_center_z": 1.055,
        "tasks": {
            "0": {
                "instruction": (
                    "pick up the black bowl between the plate and "
                    "the ramekin and place it on the plate"
                ),
                "target_anchor": "between_plate_ramekin",
            },
            "1": {
                "instruction": (
                    "pick up the black bowl next to the ramekin "
                    "and place it on the plate"
                ),
                "target_anchor": "next_to_ramekin",
            },
            "2": {
                "instruction": (
                    "pick up the black bowl from the center of the "
                    "table and place it on the plate"
                ),
                "target_anchor": "table_center",
            },
            "3": {
                "instruction": (
                    "pick up the black bowl on the cookie box and "
                    "place it on the plate"
                ),
                "target_anchor": "on_cookies",
            },
            "4": {
                "instruction": (
                    "pick up the black bowl in the top drawer of the "
                    "wooden cabinet and place it on the plate"
                ),
                "target_anchor": "top_drawer",
                "open_top_drawer": True,
                "top_drawer_open_distance_m": 0.16,
            },
            "5": {
                "instruction": (
                    "pick up the black bowl on the ramekin and place "
                    "it on the plate"
                ),
                "target_anchor": "on_ramekin",
            },
            "6": {
                "instruction": (
                    "pick up the black bowl next to the cookie box "
                    "and place it on the plate"
                ),
                "target_anchor": "next_to_cookie_box",
            },
            "7": {
                "instruction": (
                    "pick up the black bowl on the stove and place it "
                    "on the plate"
                ),
                "target_anchor": "on_stove",
            },
            "8": {
                "instruction": (
                    "pick up the black bowl next to the plate and "
                    "place it on the plate"
                ),
                "target_anchor": "next_to_plate",
            },
            "9": {
                "instruction": (
                    "pick up the black bowl on the wooden cabinet and "
                    "place it on the plate"
                ),
                "target_anchor": "on_cabinet",
            },
        },
    },
}


LOGGER = logging.getLogger("LIBEROSpatialIsaac601")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def apply_camera_profile(config: dict[str, Any], profile: str) -> str:
    """Apply one complete observation profile to the effective config.

    Camera profiles only change the camera pose, projection, image
    orientation, and preview layout. They intentionally do not touch the
    scene/object sections or any PhysX attributes.
    """
    profile = str(profile).strip()
    profiles = config.get("camera_profiles", {})
    if not isinstance(profiles, dict) or profile not in profiles:
        available = sorted(profiles) if isinstance(profiles, dict) else []
        raise ValueError(
            f"unknown camera profile {profile!r}; available profiles: {available}"
        )
    selected = profiles[profile]
    if not isinstance(selected, dict):
        raise TypeError(f"camera_profiles.{profile} must be a mapping")
    config["camera"] = deep_merge(
        dict(config.get("camera", {})),
        copy.deepcopy(selected),
    )
    config["camera"]["profile"] = profile
    return profile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--task-id", type=int, default=None)
    parser.add_argument(
        "--pose-json-path",
        type=Path,
        default=None,
        help=(
            "override pose_json_path; relative paths are resolved from the "
            "YAML directory"
        ),
    )
    parser.add_argument("--headless", action="store_true")
    return parser.parse_args()


ARGS = parse_args()
with ARGS.config.expanduser().open("r", encoding="utf-8") as file:
    user_config = yaml.safe_load(file) or {}
if not isinstance(user_config, dict):
    raise TypeError("YAML root must be a mapping")

CONFIG = deep_merge(DEFAULT_CONFIG, user_config)
configured_camera_profile = str(CONFIG.get("camera", {}).get("profile", "d405"))
apply_camera_profile(CONFIG, configured_camera_profile)
if ARGS.task_id is not None:
    CONFIG["task"]["task_id"] = int(ARGS.task_id)
if ARGS.pose_json_path is not None:
    CONFIG["pose_json_path"] = str(ARGS.pose_json_path)


def validate_runtime_config(config: dict[str, Any]) -> None:
    """Validate effective YAML/runtime values before Isaac Sim starts."""
    camera = config["camera"]
    profile = str(camera.get("profile", "custom"))
    h_fov = float(camera["horizontal_fov_deg"])
    v_fov = float(camera["vertical_fov_deg"])
    depth_min = float(camera["depth_min_m"])
    ideal_max = float(camera["d405_ideal_depth_max_m"])
    clip_far = float(camera["render_clip_far_m"])

    print(
        "[Config] camera",
        f"resolution={camera['resolution']}",
        f"display_size={camera.get('display_size')}",
        f"window_position={camera.get('window_position')}",
        f"depth_window_position={camera.get('depth_window_position')}",
        f"fov={h_fov:.2f}x{v_fov:.2f}deg",
        f"flip_horizontal={bool(camera.get('flip_horizontal', False))}",
        f"rotate_180={bool(camera.get('rotate_180', False))}",
        f"profile={profile}",
        sep=" | ",
    )
    d405_profiles = {"d405", "libero_d405_hybrid", "d405_libero_policy"}
    if profile in d405_profiles:
        profile_label = {
            "d405": "D405",
            "libero_d405_hybrid": "D405/LIBERO hybrid",
            "d405_libero_policy": "D405/LIBERO policy crop",
        }[profile]
        if abs(h_fov - 87.0) > 1e-3 or abs(v_fov - 58.0) > 1e-3:
            print(
                f"[D405 Check] WARNING ({profile_label}): configured FOV differs "
                "from D405 depth FOV 87x58 deg"
            )
        else:
            print(
                f"[D405 Check] PASS ({profile_label}): depth FOV is within "
                "the D405 native 87x58 deg specification"
            )
        if depth_min < 0.07 - 1e-6 or ideal_max > 0.50 + 1e-6:
            print(
                f"[D405 Check] WARNING ({profile_label}): configured depth "
                "range exceeds the D405 ideal 0.07-0.50 m range"
            )
        else:
            print(
                f"[D405 Check] PASS ({profile_label}): configured ideal depth "
                "range is within 0.07-0.50 m"
            )
        if clip_far > ideal_max:
            print(
                f"[D405 Check] NOTE ({profile_label}): render_clip_far_m exceeds "
                "the physical ideal range; "
                "this affects only Isaac Sim rendering, not the D405 claim"
            )
    else:
        print(
            f"[Camera Check] {profile}: D405 range checks skipped; "
            "this is a policy-observation profile, not a D405 claim"
        )
    camera_position = np.asarray(camera["position"], dtype=np.float64)
    table_z = float(config["libero_reference"]["table_top_z"])
    table_center_distance = float(
        np.linalg.norm(camera_position - np.array([0.0, 0.0, table_z]))
    )
    if profile in d405_profiles:
        if table_center_distance > ideal_max:
            print(
                "[D405 Check] WARNING: camera-to-table-center distance is "
                f"{table_center_distance:.3f} m, beyond the D405 ideal {ideal_max:.2f} m"
            )
        else:
            print(
                "[D405 Check] PASS: camera-to-table-center distance is "
                f"{table_center_distance:.3f} m"
            )
    else:
        print(
            f"[Camera Check] {profile}: camera-to-table-center distance is "
            f"{table_center_distance:.3f} m"
        )

    robot = config["robot"]
    print(
        "[Config] robot",
        f"position={robot['position']}",
        f"initial_arm_joints={robot['initial_arm_joint_positions']}",
        sep=" | ",
    )
    print(
        "[Config] scales",
        ", ".join(
            f"{name}={cfg['scale']}"
            for name, cfg in config["objects"].items()
        ),
    )

validate_runtime_config(CONFIG)

TASK_ID = int(CONFIG["task"].get("task_id", 0))
TASK_TABLE = CONFIG["task"]["tasks"]
TASK_CFG = TASK_TABLE.get(str(TASK_ID))
if TASK_CFG is None:
    raise ValueError(f"Unknown LIBERO Spatial task id: {TASK_ID}")


# SimulationApp must be created before Isaac Sim extension imports.
from isaacsim import SimulationApp

simulation_app = SimulationApp(
    {
        "headless": bool(ARGS.headless or CONFIG["simulation"].get("headless")),
        "anti_aliasing": 0,
    }
)

import carb
import omni.usd
from isaacsim.core.api.objects import GroundPlane
from isaacsim.core.api.world import World
from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
from isaacsim.core.utils.stage import add_reference_to_stage, is_stage_loading
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
from isaacsim.storage.native import get_assets_root_path
from pxr import (
    Gf,
    Sdf,
    Usd,
    UsdGeom,
    UsdLux,
    UsdPhysics,
    UsdShade,
)


def resolve_file(path_value: str, label: str) -> Path:
    """Resolve a config path without assuming the author's workstation.

    Environment variables are expanded first.  A relative path is tried
    against the YAML directory, then the current working directory, and then
    this loader's directory.  This makes the same YAML usable from a cloned
    repository while still allowing the current LIBERO pose file to live in a
    separate checkout.
    """
    raw = str(path_value)
    expanded = os.path.expandvars(os.path.expanduser(raw))
    if "$" in expanded:
        raise FileNotFoundError(
            f"{label} path has an unresolved environment variable: {raw}. "
            "Set the variable, or pass --pose-json-path with an explicit path."
        )

    path = Path(expanded)
    if path.is_absolute():
        candidates = [path]
    else:
        config_dir = ARGS.config.expanduser().resolve().parent
        candidates = [
            config_dir / path,
            Path.cwd() / path,
            Path(__file__).resolve().parent / path,
        ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    tried = "\n  ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"{label} not found; tried:\n  {tried}")


def normalize_quat_wxyz(value: Any) -> np.ndarray:
    quat = np.asarray(value, dtype=np.float64)
    if quat.shape != (4,):
        raise ValueError(f"Quaternion must have shape (4,), got {quat.shape}")
    norm = float(np.linalg.norm(quat))
    if norm <= 1e-12:
        raise ValueError("Quaternion norm must be nonzero")
    return quat / norm


def gf_quat_wxyz(value: Any) -> Gf.Quatd:
    q = normalize_quat_wxyz(value)
    return Gf.Quatd(float(q[0]), Gf.Vec3d(float(q[1]), float(q[2]), float(q[3])))


def set_xform_pose(prim: Usd.Prim, position: Any, quat_wxyz: Any) -> None:
    xformable = UsdGeom.Xformable(prim)
    # Some imported USD assets already contain xformOp:orient as quatf.
    # Isaac Sim 6.0.1 cannot add a quatd op with the same name/type. Reuse
    # the asset's existing precision when it is present.
    existing_orient = prim.GetAttribute("xformOp:orient")
    existing_type = str(existing_orient.GetTypeName()) if existing_orient.IsValid() else ""

    xformable.ClearXformOpOrder()
    translate_op = xformable.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    translate_op.Set(Gf.Vec3d(*[float(v) for v in position]))

    if existing_type == "quatf":
        q = normalize_quat_wxyz(quat_wxyz)
        orient_op = xformable.AddOrientOp(UsdGeom.XformOp.PrecisionFloat)
        orient_op.Set(
            Gf.Quatf(
                float(q[0]),
                Gf.Vec3f(float(q[1]), float(q[2]), float(q[3])),
            )
        )
    else:
        orient_op = xformable.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        orient_op.Set(gf_quat_wxyz(quat_wxyz))


def get_prim_world_pose(prim: Usd.Prim) -> tuple[np.ndarray, np.ndarray]:
    """Return an Xformable prim's world position and WXYZ quaternion."""
    if not prim.IsValid() or not prim.IsA(UsdGeom.Xformable):
        raise ValueError(f"Invalid or non-Xformable prim: {prim.GetPath()}")
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default()
    )
    position = np.asarray(matrix.ExtractTranslation(), dtype=np.float64)
    quat = matrix.ExtractRotation().GetQuaternion()
    orientation = np.asarray(
        [quat.GetReal(), *quat.GetImaginary()], dtype=np.float64
    )
    norm = float(np.linalg.norm(orientation))
    if norm > 1e-12:
        orientation /= norm
    return position, orientation


def set_local_translation(prim: Usd.Prim, translation: Any) -> None:
    """Set or create a local translate op without clearing asset transforms."""
    if not prim.IsValid() or not prim.IsA(UsdGeom.Xformable):
        raise ValueError(f"Prim is not a valid Xformable: {prim.GetPath()}")
    xformable = UsdGeom.Xformable(prim)
    for op in xformable.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            op.Set(Gf.Vec3d(*[float(v) for v in translation]))
            return
    xformable.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Vec3d(*[float(v) for v in translation])
    )


def should_hide_embedded_prim(prim: Usd.Prim, *, floor: bool, franka: bool) -> bool:
    name = prim.GetName().lower()
    if floor and name in {"floor", "ground", "groundplane", "floorplane"}:
        return True
    if franka:
        if name in {"franka", "panda", "robot", "robot0", "robot0_base"}:
            return True
        if name.startswith(("panda_", "robot0_", "franka_")) and "table" not in name:
            return True
    return False


def hide_embedded_parts(stage: Usd.Stage, root_path: str, cfg: dict[str, Any]) -> None:
    """Remove duplicate floor/Franka prims from the fixed reference.

    Visibility/collision flags alone are not sufficient for an embedded
    articulated Franka: its joints/articulation can still participate in
    PhysX.  The loader supplies the official GroundPlane and Franka, so the
    duplicate subtrees are removed from this scene layer entirely.
    """
    root = root_path.rstrip("/")
    remove_paths: list[str] = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if path != root and not path.startswith(root + "/"):
            continue
        if should_hide_embedded_prim(
            prim,
            floor=bool(cfg.get("hide_embedded_floor", True)),
            franka=bool(cfg.get("hide_embedded_franka", True)),
        ):
            if not any(path.startswith(parent + "/") for parent in remove_paths):
                remove_paths.append(path)

    for path in remove_paths:
        stage.RemovePrim(Sdf.Path(path))
        print(f"[Fixed USD] removed embedded duplicate: {path}")


def create_scene_lights(stage: Usd.Stage) -> None:
    """Add renderer-independent RGB illumination for the referenced scene."""
    dome = UsdLux.DomeLight.Define(stage, "/World/Lighting/DomeLight")
    dome.CreateIntensityAttr(700.0)
    dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))

    key = UsdLux.SphereLight.Define(stage, "/World/Lighting/KeyLight")
    key.CreateIntensityAttr(5000.0)
    key.CreateRadiusAttr(0.5)
    key.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.90))
    key_xform = UsdGeom.Xformable(key.GetPrim())
    key_xform.AddTranslateOp().Set(Gf.Vec3d(0.0, -0.8, 3.0))

    fill = UsdLux.SphereLight.Define(stage, "/World/Lighting/FillLight")
    fill.CreateIntensityAttr(3000.0)
    fill.CreateRadiusAttr(0.5)
    fill.CreateColorAttr(Gf.Vec3f(0.82, 0.90, 1.0))
    fill_xform = UsdGeom.Xformable(fill.GetPrim())
    fill_xform.AddTranslateOp().Set(Gf.Vec3d(1.0, 1.0, 2.3))

    print("[Lighting] DomeLight + key/fill SphereLights created")


def find_articulation_root(stage: Usd.Stage, root_path: str) -> str:
    root = stage.GetPrimAtPath(root_path)
    if root.IsValid() and root.HasAPI(UsdPhysics.ArticulationRootAPI):
        return root_path

    candidates = []
    prefix = root_path.rstrip("/") + "/"
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if path.startswith(prefix) and prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            candidates.append(path)
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one Franka articulation root under {root_path}; got {candidates}")
    return candidates[0]


def find_rigid_body_root(stage: Usd.Stage, reference_path: str) -> str:
    prefix = reference_path.rstrip("/") + "/"
    candidates = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if path == reference_path or path.startswith(prefix):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                candidates.append(path)

    if not candidates:
        raise RuntimeError(
            f"No native RigidBodyAPI authored under {reference_path}; "
            "physics was not injected into the referenced asset"
        )

    # Prefer the shallowest rigid body, which is normally the asset root.
    candidates.sort(key=lambda value: (value.count("/"), value))
    return candidates[0]


def bbox_world(stage: Usd.Stage, path: str) -> tuple[np.ndarray, np.ndarray]:
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        raise RuntimeError(f"Cannot compute AABB; prim not found: {path}")

    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
        useExtentsHint=True,
        ignoreVisibility=False,
    )
    aligned = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return (
        np.asarray(aligned.GetMin(), dtype=np.float64),
        np.asarray(aligned.GetMax(), dtype=np.float64),
    )


def aperture_from_fov(focal_length_mm: float, fov_deg: float) -> float:
    return 2.0 * focal_length_mm * math.tan(math.radians(fov_deg) * 0.5)


def depth_to_colormap(depth: np.ndarray, display_range: tuple[float, float]) -> np.ndarray:
    near, far = display_range
    array = np.asarray(depth, dtype=np.float32)
    if array.ndim == 3:
        array = array[..., 0]

    valid = np.isfinite(array) & (array >= near) & (array <= far)
    value = np.zeros(array.shape, dtype=np.uint8)
    # Near objects are bright; far objects are dark.
    value[valid] = np.clip(
        255.0 * (far - array[valid]) / (far - near), 0.0, 255.0
    ).astype(np.uint8)
    color = cv2.applyColorMap(value, cv2.COLORMAP_TURBO)
    color[~valid] = 0
    return color


class LiberoSpatialScene:
    def __init__(self, config: dict[str, Any], task_id: int):
        self.config = config
        self.task_id = task_id
        self.task_cfg = config["task"]["tasks"][str(task_id)]
        self.task_pose_data = self._load_task_pose_data()
        self.stage: Usd.Stage | None = None
        self.world: World | None = None
        self.robot: SingleArticulation | None = None
        self.object_wrappers: dict[str, SingleRigidPrim] = {}
        self.object_rigid_paths: dict[str, str] = {}
        self.object_root_paths: dict[str, str] = {}
        self.object_bottom_offsets: dict[str, float] = {}
        # Shape offsets are measured relative to each rigid body's world-pose
        # origin.  Keeping offsets (instead of absolute AABB heights) is
        # important because the table objects are first initialized at a
        # temporary pose and then moved to their LIBERO poses.
        self.object_top_offsets: dict[str, float] = {}
        self.object_top_z: dict[str, float] = {}
        self.requested_task_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.sensor: CameraSensor | None = None
        self.rtx_camera: RtxCamera | None = None
        self.camera_path = str(config["camera"]["prim_path"])
        self.robot_root_path = ""
        self.franka_collision_root_path = ""
        self.franka_finger_collision_paths: list[str] = []
        self.gripper_contact_bound_paths: list[str] = []
        self.gripper_contact_material_path = ""
        self.initial_joint_positions: np.ndarray | None = None
        self.physics_view_invalidated = False
        self.camera_world_position: np.ndarray | None = None
        self.camera_world_orientation_wxyz: np.ndarray | None = None
        self.camera_anchor_info: dict[str, Any] = {}
        self.camera_frame_index = 0

    def _load_task_pose_data(self) -> dict[str, Any]:
        """Load the exact LIBERO init_state_id=0 poses for this task."""
        pose_path = resolve_file(
            str(self.config.get("pose_json_path", "")),
            "libero_spatial_task_poses.json",
        )
        with pose_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        task_data = data.get("tasks", {}).get(str(self.task_id))
        if not isinstance(task_data, dict) or not isinstance(task_data.get("poses"), dict):
            raise RuntimeError(
                f"Task {self.task_id} pose data is missing in {pose_path}"
            )

        required = {
            "akita_black_bowl_1_main",
            "akita_black_bowl_2_main",
            "plate_1_main",
            "glazed_rim_porcelain_ramekin_1_main",
            "cookies_1_main",
        }
        missing = sorted(required - set(task_data["poses"]))
        if missing:
            raise RuntimeError(
                f"Task {self.task_id} pose data is missing objects: {missing}"
            )

        print(f"[Pose JSON] loaded: {pose_path}")
        print(f"[Pose JSON] task={self.task_id}; init_state_id={data.get('init_state_id')}")
        return task_data

    def build(self) -> None:
        self._new_world()
        self._create_ground()
        self._create_fixed_objects()
        create_scene_lights(self.stage)
        self._create_franka()
        # Bind contact material before the first physics reset.  This is a
        # robot-side material operation only; camera, objects, poses, gravity,
        # and the OpenVLA/Lula action path remain unchanged.
        self._configure_gripper_contact_material()
        self._create_dynamic_objects()
        self._create_agentview_d405()
        assert self.world is not None
        self.world.reset()
        self._initialize_runtime()
        self._place_task_objects()
        self._set_reset_defaults()
        self._settle()
        self._log_camera_asset_alignment()

    def _new_world(self) -> None:
        omni.usd.get_context().new_stage()
        self.world = World(
            physics_dt=1.0 / float(self.config["simulation"]["physics_hz"]),
            rendering_dt=1.0 / float(self.config["simulation"]["rendering_hz"]),
            stage_units_in_meters=1.0,
        )
        self.stage = self.world.stage
        carb.settings.get_settings().set("/rtx/post/aa/op", 0)

    def _create_ground(self) -> None:
        assert self.world is not None
        cfg = self.config["ground"]
        ground = GroundPlane(
            prim_path=str(cfg["prim_path"]),
            size=float(cfg.get("size", 6.0)),
            z_position=float(cfg.get("z", 0.0)),
            color=np.array([0.55, 0.55, 0.55]),
        )
        self.world.scene.add(ground)
        print(f"[Ground] Isaac Sim default GroundPlane: {cfg['prim_path']}")

    def _create_fixed_objects(self) -> None:
        assert self.stage is not None
        cfg = self.config["fixed_objects"]
        fixed_path = resolve_file(cfg["usd_path"], "fixed_objects.usd")
        root_path = str(cfg["prim_path"])
        add_reference_to_stage(str(fixed_path), root_path)
        while is_stage_loading():
            simulation_app.update()
        hide_embedded_parts(self.stage, root_path, cfg)
        # Keep the original stove/cabinet rigid bodies and joints.  They are
        # placed at the LIBERO pose but are not forcibly converted to static
        # bodies here; doing so creates invalid static-body joint errors.
        self._apply_fixed_task_pose()
        print(f"[Fixed objects] referenced: {fixed_path} -> {root_path}")

    def _apply_fixed_task_pose(self) -> None:
        """Apply the task cabinet pose before and after a world reset."""
        assert self.stage is not None
        pose = self.task_pose_data["poses"].get("wooden_cabinet_1_main")
        cabinet_path = "/World/FixedObjects/wooden_cabinet"
        if pose is None:
            return

        cabinet_prim = self.stage.GetPrimAtPath(cabinet_path)
        if not cabinet_prim.IsValid():
            print(f"[Pose Warning] cabinet prim not found: {cabinet_path}")
            return

        set_xform_pose(
            cabinet_prim,
            pose["position_xyz"],
            pose["orientation_wxyz"],
        )
        print(
            f"[Pose Applied] wooden_cabinet_1_main -> {cabinet_path}",
            f"position={pose['position_xyz']}",
            f"orientation_wxyz={pose['orientation_wxyz']}",
            sep="\n  ",
        )

        if not bool(self.task_cfg.get("open_top_drawer", False)):
            return

        drawer_path = cabinet_path + "/Geometry/Body/object/base/cabinet_top"
        drawer_prim = self.stage.GetPrimAtPath(drawer_path)
        if not drawer_prim.IsValid():
            print(f"[Drawer Warning] top drawer prim not found: {drawer_path}")
            return

        open_distance = float(
            self.task_cfg.get("top_drawer_open_distance_m", 0.16)
        )
        # wooden_cabinet.xml: top_level slide axis=(0,1,0), range=(-0.16, 0.01).
        set_local_translation(drawer_prim, [0.0, -open_distance, 0.0])
        print(
            "[Drawer Applied] top drawer opened",
            f"path={drawer_path}",
            f"local_y={-open_distance:.4f} m",
            sep=" | ",
        )

    def _create_franka(self) -> None:
        assert self.stage is not None and self.world is not None
        cfg = self.config["robot"]
        asset_root = get_assets_root_path()
        configured = str(cfg.get("usd_path", "")).strip()
        if configured:
            franka_path = configured
        elif asset_root:
            franka_path = (
                str(asset_root).rstrip("/")
                + "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"
            )
        else:
            franka_path = "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"

        root_path = str(cfg["prim_path"])
        add_reference_to_stage(franka_path, root_path)
        while is_stage_loading():
            simulation_app.update()

        set_xform_pose(
            self.stage.GetPrimAtPath(root_path),
            cfg["position"],
            cfg["orientation_quat_wxyz"],
        )

        self.robot_root_path = find_articulation_root(self.stage, root_path)
        self.robot = self.world.scene.add(
            SingleArticulation(
                prim_path=self.robot_root_path,
                name=str(cfg.get("name", "franka")),
            )
        )
        print(f"[Franka] {franka_path} -> {root_path}; articulation={self.robot_root_path}")

    @staticmethod
    def _is_geometry_prim(prim: Usd.Prim) -> bool:
        """Return whether a prim can carry authored collision geometry."""
        if not prim.IsValid():
            return False
        type_name = str(prim.GetTypeName()).lower()
        return any(
            token in type_name
            for token in (
                "mesh",
                "cube",
                "sphere",
                "capsule",
                "cylinder",
                "cone",
                "plane",
                "nurb",
                "curve",
                "points",
                "pointinstancer",
            )
        )

    @staticmethod
    def _collision_schema_names(prim: Usd.Prim) -> list[str]:
        """Return applied USD schemas whose names identify collision data."""
        try:
            applied = [str(name) for name in prim.GetAppliedSchemas()]
        except Exception:
            applied = []
        return sorted(name for name in applied if "collision" in name.lower())

    def _iter_prims_under(self, root_path: str):
        """Traverse a loaded USD subtree, including referenced/instance paths."""
        assert self.stage is not None
        root = self.stage.GetPrimAtPath(root_path)
        if not root.IsValid():
            return

        prefix = root_path.rstrip("/")
        seen: set[str] = set()

        def emit(prim: Usd.Prim):
            if not prim.IsValid():
                return None
            path = str(prim.GetPath())
            if path != prefix and not path.startswith(prefix + "/"):
                return None
            if path in seen:
                return None
            seen.add(path)
            return prim

        first = emit(root)
        if first is not None:
            yield first

        try:
            candidates = self.stage.TraverseAll()
        except Exception:
            candidates = Usd.PrimRange(root)
        for prim in candidates:
            item = emit(prim)
            if item is not None:
                yield item

    def _is_collision_prim(self, prim: Usd.Prim) -> bool:
        """Recognize native/USD/PhysX collision prims without false joint hits."""
        if not prim.IsValid():
            return False
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            return True
        if self._collision_schema_names(prim):
            return True

        # Only geometry prims may be recognized by the fallback attribute;
        # joints can expose a schema attribute with the same name.
        if not self._is_geometry_prim(prim):
            return False
        collision_attr = prim.GetAttribute("physics:collisionEnabled")
        return collision_attr.IsValid() and collision_attr.HasAuthoredValue()

    def _collision_is_enabled(self, prim: Usd.Prim) -> bool:
        """Read a collision enabled flag; an unauthored flag means enabled."""
        try:
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                enabled_attr = UsdPhysics.CollisionAPI(
                    prim
                ).GetCollisionEnabledAttr()
            else:
                enabled_attr = prim.GetAttribute("physics:collisionEnabled")
        except Exception:
            return True

        if not enabled_attr.IsValid() or not enabled_attr.HasAuthoredValue():
            return True
        try:
            return bool(enabled_attr.Get())
        except Exception:
            return True

    def _define_gripper_contact_material(self, cfg: dict[str, Any]) -> UsdShade.Material:
        """Create/update one robot-only high-friction PhysX material."""
        assert self.stage is not None
        material_path = str(
            cfg.get(
                "material_path",
                "/World/Materials/OpenVLAFrankaFingerHighFriction",
            )
        ).strip()
        if not material_path.startswith("/"):
            raise ValueError("robot.gripper_contact_material.material_path must be absolute")

        static_friction = float(cfg.get("static_friction", 5.0))
        dynamic_friction = float(cfg.get("dynamic_friction", 5.0))
        restitution = float(cfg.get("restitution", 0.0))
        if not all(
            np.isfinite(value)
            for value in (static_friction, dynamic_friction, restitution)
        ):
            raise ValueError("gripper contact material values must be finite")
        if static_friction < 0.0 or dynamic_friction < 0.0:
            raise ValueError("gripper friction values must be non-negative")
        if restitution < 0.0 or restitution > 1.0:
            raise ValueError("gripper restitution must be in [0, 1]")

        material = UsdShade.Material.Define(self.stage, material_path)
        physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics_material.CreateStaticFrictionAttr(static_friction)
        physics_material.CreateDynamicFrictionAttr(dynamic_friction)
        physics_material.CreateRestitutionAttr(restitution)
        self.gripper_contact_material_path = material_path
        print(
            "[Gripper Contact Material] defined",
            f"path={material_path}",
            f"static_friction={static_friction:.3f}",
            f"dynamic_friction={dynamic_friction:.3f}",
            f"restitution={restitution:.3f}",
            sep=" | ",
        )
        return material

    def _configure_gripper_contact_material(self) -> None:
        """Bind high friction to existing Franka finger colliders only.

        The latest calibrated environment had no contact-material authoring,
        so the bowl could be picked but slide out during lift.  This method
        deliberately does not create a proxy: a new/thick proxy can change
        the approach geometry and prevent the gripper from closing.  It
        instead finds the native finger collision prims (or previously
        authored thin proxy paths) and binds a robot-side physics material.
        If no child collision prim is exposed, the material is bound to each
        finger link as an inherited fallback and the log reports that fact.
        """
        assert self.stage is not None
        robot_cfg = self.config.get("robot", {})
        cfg = robot_cfg.get("gripper_contact_material", {})
        if not isinstance(cfg, dict):
            raise TypeError("robot.gripper_contact_material must be a mapping")

        self.franka_collision_root_path = str(
            robot_cfg.get("prim_path", "/World/Franka")
        )
        if not bool(cfg.get("enabled", False)):
            print("[Gripper Contact Material] disabled")
            return

        material = self._define_gripper_contact_material(cfg)
        default_links = [
            self.franka_collision_root_path.rstrip("/") + "/panda_leftfinger",
            self.franka_collision_root_path.rstrip("/") + "/panda_rightfinger",
        ]
        link_paths = cfg.get("finger_link_paths", default_links)
        if not isinstance(link_paths, (list, tuple)) or len(link_paths) != 2:
            raise ValueError(
                "robot.gripper_contact_material.finger_link_paths must contain "
                "the left and right finger links"
            )
        proxy_suffixes = cfg.get("known_proxy_suffixes", [])
        if not isinstance(proxy_suffixes, (list, tuple)):
            raise ValueError(
                "robot.gripper_contact_material.known_proxy_suffixes must be a list"
            )

        collision_paths: list[str] = []
        bound_paths: list[str] = []
        fallback_links: list[str] = []
        for raw_link_path in link_paths:
            link_path = str(raw_link_path)
            link_prim = self.stage.GetPrimAtPath(link_path)
            if not link_prim.IsValid():
                print(f"[Gripper Contact Material] missing finger link: {link_path}")
                continue

            candidates: list[Usd.Prim] = []
            for prim in self._iter_prims_under(link_path):
                if not self._is_collision_prim(prim):
                    continue
                if not self._collision_is_enabled(prim):
                    continue
                candidates.append(prim)

            # Keep compatibility with earlier runs that authored a thin
            # robot-side proxy, without creating or resizing one here.
            for suffix in proxy_suffixes:
                proxy_path = link_path.rstrip("/") + "/" + str(suffix).lstrip("/")
                proxy_prim = self.stage.GetPrimAtPath(proxy_path)
                if (
                    proxy_prim.IsValid()
                    and self._is_collision_prim(proxy_prim)
                    and self._collision_is_enabled(proxy_prim)
                    and all(str(item.GetPath()) != proxy_path for item in candidates)
                ):
                    candidates.append(proxy_prim)

            if candidates:
                for prim in candidates:
                    path = str(prim.GetPath())
                    UsdShade.MaterialBindingAPI(prim).Bind(material)
                    if path not in collision_paths:
                        collision_paths.append(path)
                    if path not in bound_paths:
                        bound_paths.append(path)
            else:
                # USD material bindings inherit down the subtree.  This does
                # not make a non-colliding link collide; it only prepares the
                # link for a referenced child collider and makes the absence
                # explicit in the runtime log.
                UsdShade.MaterialBindingAPI(link_prim).Bind(material)
                if link_path not in bound_paths:
                    bound_paths.append(link_path)
                fallback_links.append(link_path)

        self.franka_finger_collision_paths = collision_paths
        self.gripper_contact_bound_paths = bound_paths
        print(
            "[Gripper Contact Material] applied",
            f"native_collision_prims={len(collision_paths)}",
            f"material_bindings={len(bound_paths)}",
            f"material={self.gripper_contact_material_path}",
            sep=" | ",
        )
        if fallback_links:
            print(
                "[Gripper Contact Material] WARNING: no child collision prims "
                "were exposed under these finger links; inherited fallback "
                f"bindings={fallback_links}"
            )

    def _create_dynamic_objects(self) -> None:
        assert self.stage is not None and self.world is not None
        temp_positions = {
            "target_bowl": [-0.05, 0.20, 1.20],
            "distractor_bowl": [0.34, -0.40, 1.20],
            "cookies": [0.07, 0.03, 1.20],
            "plate": [0.06, 0.20, 1.20],
            "ramekin": [-0.20, 0.20, 1.20],
        }

        for key, cfg in self.config["objects"].items():
            root_path = str(cfg["prim_path"])
            usd_path = resolve_file(cfg["usd_path"], f"{key} USD")
            add_reference_to_stage(str(usd_path), root_path)
            while is_stage_loading():
                simulation_app.update()

            rigid_path = find_rigid_body_root(self.stage, root_path)
            wrapper = self.world.scene.add(
                SingleRigidPrim(
                    prim_path=rigid_path,
                    name=str(cfg["name"]),
                    position=np.asarray(temp_positions[key], dtype=np.float32),
                    orientation=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                    # The YAML scale is authoritative.  Do not silently reset
                    # an omitted or customized object scale to 1.0.
                    scale=np.asarray(cfg["scale"], dtype=np.float32),
                )
            )
            self.object_wrappers[key] = wrapper
            self.object_root_paths[key] = root_path
            self.object_rigid_paths[key] = rigid_path
            print(f"[Object] {key}: {usd_path} -> {root_path}; rigid={rigid_path}")

    def _resolve_camera_pose(self) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Resolve the camera pose without changing its orientation.

        The original camera values are the LIBERO/MuJoCo reference pose.  The
        imported Isaac table can have a small translation/origin difference,
        so the optional calibration translates the camera by the measured
        difference between the reference table-top anchor and the actual
        Isaac table anchor.  No look-at calculation, axis swap, quaternion
        inversion, or image rotation is performed here.
        """
        cfg = self.config["camera"]
        nominal_position = np.asarray(cfg["position"], dtype=np.float64).reshape(3)
        nominal_orientation = normalize_quat_wxyz(cfg["orientation_quat_wxyz"])
        calibration = cfg.get("asset_relative_calibration", {})
        if not isinstance(calibration, dict) or not bool(calibration.get("enabled", False)):
            return nominal_position, nominal_orientation, {
                "enabled": False,
                "nominal_position_m": nominal_position.copy(),
                "effective_position_m": nominal_position.copy(),
                "orientation_preserved": True,
                "delta_m": np.zeros(3, dtype=np.float64),
                "status": "disabled",
            }

        anchor_path = str(
            calibration.get(
                "anchor_prim_path",
                self.config.get("libero_reference", {}).get(
                    "table_prim_path", "/World/FixedObjects/table/Table"
                ),
            )
        )
        reference_anchor = np.asarray(
            calibration.get("reference_anchor_point_m", [0.0, 0.0, 0.900]),
            dtype=np.float64,
        ).reshape(3)
        mode = str(calibration.get("mode", "table_aabb_top_center_translation")).strip().lower()
        anchor_prim = self.stage.GetPrimAtPath(anchor_path) if self.stage is not None else None
        if anchor_prim is None or not anchor_prim.IsValid():
            print(
                "[Camera Calibration] WARNING: anchor prim is unavailable; "
                f"using nominal camera pose path={anchor_path}"
            )
            return nominal_position, nominal_orientation, {
                "enabled": True,
                "nominal_position_m": nominal_position.copy(),
                "effective_position_m": nominal_position.copy(),
                "orientation_preserved": True,
                "delta_m": np.zeros(3, dtype=np.float64),
                "anchor_path": anchor_path,
                "status": "anchor_missing_fallback",
            }

        if mode == "table_aabb_top_center_translation":
            minimum, maximum = bbox_world(self.stage, anchor_path)
            actual_anchor = np.asarray(
                [
                    0.5 * (minimum[0] + maximum[0]),
                    0.5 * (minimum[1] + maximum[1]),
                    maximum[2],
                ],
                dtype=np.float64,
            )
        elif mode == "table_prim_origin_translation":
            actual_anchor, _ = get_prim_world_pose(anchor_prim)
            actual_anchor = np.asarray(actual_anchor, dtype=np.float64).reshape(3)
        else:
            raise ValueError(
                "camera.asset_relative_calibration.mode must be "
                "table_aabb_top_center_translation or "
                "table_prim_origin_translation"
            )

        delta = actual_anchor - reference_anchor
        max_correction = float(calibration.get("max_translation_correction_m", 0.250))
        if not np.isfinite(max_correction) or max_correction <= 0.0:
            raise ValueError(
                "camera.asset_relative_calibration.max_translation_correction_m "
                "must be positive"
            )
        raw_norm = float(np.linalg.norm(delta))
        clipped = raw_norm > max_correction
        if clipped:
            delta = delta * (max_correction / raw_norm)

        effective_position = nominal_position + delta
        # Orientation preservation is a hard safety contract for this fix.
        # The field is still read and reported so an accidental config change
        # cannot silently create a look-at/axis-conversion behavior.
        orientation_preserved = bool(calibration.get("preserve_orientation", True))
        if not orientation_preserved:
            print(
                "[Camera Calibration] WARNING: preserve_orientation=false is "
                "unsupported for the safe calibration path; keeping the nominal "
                "WXYZ quaternion"
            )
        info = {
            "enabled": True,
            "mode": mode,
            "anchor_path": anchor_path,
            "reference_anchor_m": reference_anchor.copy(),
            "actual_anchor_m": actual_anchor.copy(),
            "raw_delta_m": (actual_anchor - reference_anchor).copy(),
            "delta_m": delta.copy(),
            "nominal_position_m": nominal_position.copy(),
            "effective_position_m": effective_position.copy(),
            "orientation_preserved": True,
            "orientation_wxyz": nominal_orientation.copy(),
            "clipped": clipped,
            "status": "rebased" if np.linalg.norm(delta) > 1e-9 else "already_aligned",
        }
        return effective_position, nominal_orientation, info

    def _create_agentview_d405(self) -> None:
        assert self.stage is not None
        cfg = self.config["camera"]
        if not bool(cfg.get("enabled", True)):
            return

        camera_position, camera_orientation, anchor_info = self._resolve_camera_pose()
        self.camera_world_position = camera_position.copy()
        self.camera_world_orientation_wxyz = camera_orientation.copy()
        self.camera_anchor_info = anchor_info

        old = self.stage.GetPrimAtPath(self.camera_path)
        if old.IsValid():
            self.stage.RemovePrim(Sdf.Path(self.camera_path))

        # Keyword path is required for the Isaac Sim 6.0.1 authoring API.
        self.rtx_camera = RtxCamera(
            path=self.camera_path,
            tick_rate=float(cfg.get("frequency", 30.0)),
        )

        camera_prim = self.stage.GetPrimAtPath(self.camera_path)
        set_xform_pose(
            camera_prim,
            camera_position,
            camera_orientation,
        )

        focal = float(cfg.get("focal_length_mm", 1.93))
        h_fov = float(cfg.get("horizontal_fov_deg", 87.0))
        v_fov = float(cfg.get("vertical_fov_deg", 58.0))
        camera = UsdGeom.Camera(camera_prim)
        camera.GetFocalLengthAttr().Set(focal)
        camera.GetHorizontalApertureAttr().Set(aperture_from_fov(focal, h_fov))
        camera.GetVerticalApertureAttr().Set(aperture_from_fov(focal, v_fov))
        # Do not use 0.50 m as render far clipping. It is the D405 ideal depth
        # range, while the LIBERO agentview is farther from the table.
        camera.GetClippingRangeAttr().Set(
            Gf.Vec2f(
                float(cfg.get("depth_min_m", 0.07)),
                float(cfg.get("render_clip_far_m", 5.0)),
            )
        )

        width, height = [int(v) for v in cfg.get("resolution", [1280, 720])]
        self.sensor = CameraSensor(
            self.rtx_camera,
            resolution=(height, width),
            annotators=["rgb", "distance_to_image_plane"],
        )
        print(
            "[Camera] agentview",
            f"profile={cfg.get('profile', 'custom')}",
            f"path={self.camera_path}",
            f"nominal_position={np.round(cfg['position'], 6).tolist()}",
            f"effective_position={np.round(camera_position, 6).tolist()}",
            f"orientation_wxyz={np.round(camera_orientation, 6).tolist()}",
            f"asset_anchor_delta={np.round(anchor_info.get('delta_m', np.zeros(3)), 6).tolist()}",
            "orientation_transform=none",
            f"flip_horizontal={bool(cfg.get('flip_horizontal', False))}",
            f"rotate_180={bool(cfg.get('rotate_180', False))}",
            f"resolution={width}x{height}",
            f"fov={h_fov}x{v_fov}",
            sep="\n  ",
        )
        if bool(cfg.get("asset_relative_calibration", {}).get("log_alignment", True)):
            print(
                "[Camera Calibration]",
                f"status={anchor_info.get('status')}",
                f"mode={anchor_info.get('mode', 'disabled')}",
                f"anchor={anchor_info.get('anchor_path', '')}",
                f"delta_m={np.round(anchor_info.get('delta_m', np.zeros(3)), 6).tolist()}",
                f"clipped={bool(anchor_info.get('clipped', False))}",
                "orientation_preserved=True",
                sep=" | ",
            )

    def _report_robot_frames(self) -> None:
        """Print the actual world poses used by the adapter contract."""
        assert self.stage is not None
        robot_cfg = self.config["robot"]
        base_path = str(robot_cfg.get("base_frame", "/World/Franka/panda_link0"))
        ee_path = str(robot_cfg.get("ee_prim_path", "/World/Franka/panda_hand"))
        lula_frame = str(robot_cfg.get("lula_ee_frame", "right_gripper"))
        action_frame = str(robot_cfg.get("action_frame", "world"))

        print(
            "[Frame Contract]",
            f"base={base_path}",
            f"ee_prim={ee_path}",
            f"lula_ee_frame={lula_frame}",
            f"action_frame={action_frame}",
            sep=" | ",
        )

        for label, path in (("base", base_path), ("ee", ee_path)):
            prim = self.stage.GetPrimAtPath(path)
            if not prim.IsValid():
                print(f"[Frame Contract] ERROR: {label} prim not found: {path}")
                continue
            try:
                position, orientation = get_prim_world_pose(prim)
                print(
                    f"[Frame Pose] {label}",
                    f"path={path}",
                    f"position={np.round(position, 6).tolist()}",
                    f"orientation_wxyz={np.round(orientation, 6).tolist()}",
                    sep=" | ",
                )
            except Exception as error:
                print(f"[Frame Contract] ERROR: cannot read {label} pose: {error}")

    def _initialize_runtime(self) -> None:
        assert self.world is not None and self.robot is not None
        self.robot.initialize()

        robot_cfg = self.config["robot"]
        arm = np.asarray(robot_cfg["initial_arm_joint_positions"], dtype=np.float32)
        fingers = np.asarray(robot_cfg["initial_finger_joint_positions"], dtype=np.float32)
        joints = np.concatenate([arm, fingers])
        if self.robot.num_dof != 9:
            raise RuntimeError(f"Expected 9 Franka DOFs, got {self.robot.num_dof}: {self.robot.dof_names}")
        self.robot.set_joints_default_state(positions=joints)
        self.robot.set_joint_positions(joints)
        self.robot.set_joint_velocities(np.zeros(9, dtype=np.float32))
        self.initial_joint_positions = joints.copy()
        self._apply_franka_hold()

        for key, wrapper in self.object_wrappers.items():
            wrapper.initialize()
            print(f"[Runtime] initialized {key}")

        for _ in range(3):
            self._apply_franka_hold()
            self.world.step(render=True)

        self._report_robot_frames()

        for key in self.object_wrappers:
            minimum, maximum = bbox_world(self.stage, self.object_root_paths[key])
            position, _ = self.object_wrappers[key].get_world_pose()
            position = np.asarray(position, dtype=np.float64)
            self.object_bottom_offsets[key] = float(position[2] - minimum[2])
            self.object_top_offsets[key] = float(maximum[2] - position[2])
            self.object_top_z[key] = float(maximum[2])
            print(
                f"[AABB] {key}",
                f"min={np.round(minimum, 5)}",
                f"max={np.round(maximum, 5)}",
                f"bottom_offset={self.object_bottom_offsets[key]:.5f}",
                sep="\n  ",
            )

    def _table_xy(self, anchor: str) -> np.ndarray:
        regions = self.config["libero_reference"]["table_regions_xy"]
        if anchor not in regions:
            raise KeyError(f"Unknown table region: {anchor}")
        return np.asarray(regions[anchor], dtype=np.float64)

    def _target_xy_z(self) -> tuple[np.ndarray, float, str]:
        ref = self.config["libero_reference"]
        task_cfg = self.task_cfg
        anchor = str(task_cfg["target_anchor"])
        table_z = float(ref["table_top_z"])
        clearance = float(self.config["task"].get("placement_clearance_m", 0.008))

        if anchor in {
            "between_plate_ramekin",
            "next_to_ramekin",
            "table_center",
            "next_to_cookie_box",
            "next_to_plate",
        }:
            return self._table_xy(anchor), table_z + clearance + self.object_bottom_offsets["target_bowl"], "table"

        if anchor == "on_cookies":
            return (
                self._table_xy("cookie_box"),
                self.object_top_z["cookies"] + clearance + self.object_bottom_offsets["target_bowl"],
                "cookies",
            )

        if anchor == "on_ramekin":
            return (
                self._table_xy("ramekin"),
                self.object_top_z["ramekin"] + clearance + self.object_bottom_offsets["target_bowl"],
                "ramekin",
            )

        if anchor == "on_stove":
            xy = self._table_xy("stove")
            z = float(ref.get("stove_burner_surface_z", 0.950))
            return xy, z + clearance + self.object_bottom_offsets["target_bowl"], "stove"

        if anchor == "top_drawer":
            center = np.asarray(ref["top_drawer_center"], dtype=np.float64)
            z = float(self.config["task"].get("target_inside_drawer_center_z", center[2]))
            return center[:2], z, "top_drawer"

        if anchor == "on_cabinet":
            center = np.asarray(ref["cabinet_top_center"], dtype=np.float64)
            return center[:2], center[2] + clearance + self.object_bottom_offsets["target_bowl"], "cabinet_top"

        raise KeyError(f"Unknown task target anchor: {anchor}")

    def _support_alignment_enabled(self) -> bool:
        mode = str(
            self.config.get("libero_reference", {}).get(
                "object_support_alignment_mode", "disabled"
            )
        ).strip().lower()
        return mode not in {"", "disabled", "none", "off"}

    def _target_support_name(self) -> str:
        return {
            "on_cookies": "cookies",
            "on_ramekin": "ramekin",
            "on_stove": "stove",
            "top_drawer": "top_drawer",
            "on_cabinet": "cabinet_top",
        }.get(str(self.task_cfg["target_anchor"]), "table")

    def _infer_distractor_support_name(self, source_z: float) -> str:
        """Infer the distractor support from the recorded LIBERO height.

        The pose JSON stores poses, not semantic support labels.  The
        LIBERO-Spatial init state uses stable source heights for the table,
        stove, cookie/ramekin, drawer, and cabinet-top locations.  This
        preserves the recorded X/Y while keeping the second bowl on its
        intended support.
        """
        ref = self.config["libero_reference"]
        tolerance = float(ref.get("support_source_z_tolerance_m", 0.025))
        bands = {
            "table": 0.97,
            "stove": 1.01,
            "cookies": 1.08,
            "cabinet_top": 1.23152,
            "top_drawer": 1.15063,
        }
        closest_name, closest_reference = min(
            bands.items(), key=lambda item: abs(float(source_z) - item[1])
        )
        if abs(float(source_z) - closest_reference) <= tolerance:
            # Task 5's distractor bowl is on the cookie box while the target
            # bowl is on the ramekin; both are stored at the same source Z.
            return closest_name

        print(
            "[Pose Alignment] WARNING: unknown distractor source height; "
            f"source_z={source_z:.6f}; using table"
        )
        return "table"

    def _support_name_for_object(self, key: str, source_position: Any) -> str:
        if not self._support_alignment_enabled():
            return "libero_pose"
        if key in {"plate", "ramekin", "cookies"}:
            return "table"
        if key == "target_bowl":
            return self._target_support_name()
        if key == "distractor_bowl":
            return self._infer_distractor_support_name(
                float(np.asarray(source_position, dtype=np.float64)[2])
            )
        return "table"

    def _support_top_z(self, support_name: str) -> float:
        ref = self.config["libero_reference"]
        if support_name == "table":
            return float(ref["table_top_z"])
        if support_name == "stove":
            return float(ref.get("stove_burner_surface_z", 0.950))
        if support_name == "top_drawer":
            return float(
                self.config["task"].get(
                    "target_inside_drawer_center_z",
                    ref["top_drawer_center"][2],
                )
            )
        if support_name == "cabinet_top":
            minimum, maximum = bbox_world(
                self.stage, "/World/FixedObjects/wooden_cabinet"
            )
            print(
                "[Support AABB] cabinet_top",
                f"min={np.round(minimum, 5)}",
                f"max={np.round(maximum, 5)}",
                sep="\n  ",
            )
            return float(maximum[2])
        if support_name in self.object_root_paths:
            minimum, maximum = bbox_world(
                self.stage, self.object_root_paths[support_name]
            )
            print(
                f"[Support AABB] {support_name}",
                f"min={np.round(minimum, 5)}",
                f"max={np.round(maximum, 5)}",
                sep="\n  ",
            )
            return float(maximum[2])
        raise KeyError(f"Unknown support: {support_name}")

    def _aligned_object_position(
        self,
        key: str,
        source_position: Any,
        support_name: str,
    ) -> np.ndarray:
        source = np.asarray(source_position, dtype=np.float64)
        if support_name == "libero_pose":
            return source.copy()

        clearance = float(self.config["task"].get("placement_clearance_m", 0.008))
        support_z = self._support_top_z(support_name)
        aligned = source.copy()
        aligned[2] = support_z + clearance + self.object_bottom_offsets[key]
        print(
            "[Pose Alignment]",
            f"object={key}",
            f"support={support_name}",
            f"source_z={source[2]:.6f}",
            f"support_top_z={support_z:.6f}",
            f"aligned_z={aligned[2]:.6f}",
            f"bottom_offset={self.object_bottom_offsets[key]:.6f}",
            sep=" | ",
        )
        return aligned

    def _set_object_pose(
        self,
        key: str,
        position: Any,
        orientation: Any = (1.0, 0.0, 0.0, 0.0),
    ) -> None:
        self.object_wrappers[key].set_world_pose(
            position=np.asarray(position, dtype=np.float32),
            orientation=normalize_quat_wxyz(orientation).astype(np.float32),
        )
        self.object_wrappers[key].set_linear_velocity(np.zeros(3, dtype=np.float32))
        self.object_wrappers[key].set_angular_velocity(np.zeros(3, dtype=np.float32))

    def _apply_franka_hold(self) -> bool:
        """Keep the idle Franka at its configured pose during viewer steps."""
        if (
            self.robot is None
            or self.initial_joint_positions is None
            or not bool(self.config["robot"].get("hold_position", True))
        ):
            return True
        if self.physics_view_invalidated:
            return False

        try:
            self.robot.get_articulation_controller().apply_action(
                ArticulationAction(joint_positions=self.initial_joint_positions)
            )
            return True
        except Exception as error:
            # Editing/deleting a nested rigid prim while the simulation is
            # running invalidates PhysX's tensor view.  Do not call it again.
            self.physics_view_invalidated = True
            print("[Physics] articulation tensor view invalidated; stopping safely")
            print(f"[Physics] {error}")
            return False

    def _place_task_objects(self) -> None:
        """Apply task poses, correcting only support-contact height.

        LIBERO X/Y and WXYZ orientation remain the source of truth.  The
        imported Isaac asset can have a different rigid-body origin and
        support geometry, so task_support mode changes only Z.  No mass,
        gravity, collision, material, or scale attribute is authored here.
        """
        pose_by_name = self.task_pose_data["poses"]
        object_map = {
            "target_bowl": "akita_black_bowl_1_main",
            "distractor_bowl": "akita_black_bowl_2_main",
            "plate": "plate_1_main",
            "ramekin": "glazed_rim_porcelain_ramekin_1_main",
            "cookies": "cookies_1_main",
        }

        # Fixed objects must be in the Task pose before support AABBs are
        # queried.  This call is also what makes a post-reset replay
        # deterministic for the cabinet/drawer.
        self._apply_fixed_task_pose()
        placement_order = [
            "plate",
            "ramekin",
            "cookies",
            "target_bowl",
            "distractor_bowl",
        ]
        for key in placement_order:
            body_name = object_map[key]
            pose = pose_by_name[body_name]
            support_name = self._support_name_for_object(
                key, pose["position_xyz"]
            )
            position = self._aligned_object_position(
                key, pose["position_xyz"], support_name
            )
            orientation = normalize_quat_wxyz(pose["orientation_wxyz"])
            self._set_object_pose(
                key,
                position,
                orientation,
            )
            self.requested_task_poses[key] = (position.copy(), orientation.copy())
            print(
                f"[Pose Applied] {body_name} -> {key}",
                f"position={np.round(position, 6).tolist()}",
                f"source_position={pose['position_xyz']}",
                f"support={support_name}",
                f"orientation_wxyz={np.round(orientation, 6).tolist()}",
                sep="\n  ",
            )

        print(
            f"[Task {self.task_id}] {self.task_cfg['instruction']}",
            (
                "placement_mode=libero_xy_quat_plus_task_support_z"
                if self._support_alignment_enabled()
                else "placement_mode=exact_libero_pose_json"
            ),
            sep="\n  ",
        )

        for _ in range(3):
            self._apply_franka_hold()
            self.world.step(render=True)

    def _set_reset_defaults(self) -> None:
        """Make a later World.reset() return to this Task's spawn poses."""
        for key, (position, orientation) in self.requested_task_poses.items():
            self.object_wrappers[key].set_default_state(
                position=np.asarray(position, dtype=np.float32),
                orientation=np.asarray(orientation, dtype=np.float32),
            )
            print(
                f"[Reset Default] {key}",
                f"position={np.round(position, 6).tolist()}",
                f"orientation_wxyz={np.round(orientation, 6).tolist()}",
                sep=" | ",
            )

    def reset_task(self, *, settle: bool = True) -> None:
        """Reset and reapply this task instead of temporary object poses."""
        assert self.world is not None
        self.world.reset()
        self._apply_fixed_task_pose()
        self._initialize_runtime()
        self._place_task_objects()
        self._set_reset_defaults()
        if settle:
            self._settle()
            self._log_camera_asset_alignment()

    def _settle(self) -> None:
        steps = int(self.config["task"].get("settle_steps", 30))
        for _ in range(max(0, steps)):
            self._apply_franka_hold()
            self.world.step(render=True)

        for key, wrapper in self.object_wrappers.items():
            try:
                position, orientation = wrapper.get_world_pose()
                print(
                    f"[Final Pose] {key}",
                    f"position={np.asarray(position).round(6).tolist()}",
                    f"orientation_wxyz={np.asarray(orientation).round(6).tolist()}",
                    sep=" | ",
                )
            except Exception as error:
                print(f"[Final Pose] {key} unavailable after runtime scene edit: {error}")

    def get_object_world_pose(self, key: str) -> tuple[np.ndarray, np.ndarray]:
        """Read an object's current world pose for diagnostics only."""
        wrapper = self.object_wrappers.get(str(key))
        if wrapper is None:
            raise KeyError(f"unknown object wrapper: {key}")
        position, orientation = wrapper.get_world_pose()
        return (
            np.asarray(position, dtype=np.float64).reshape(3),
            normalize_quat_wxyz(orientation),
        )

    def evaluate_task_success(self) -> dict[str, Any]:
        """Evaluate the common LIBERO-Spatial bowl-on-plate terminal state.

        Tasks 0--9 differ in the bowl's source location, but all ten task
        instructions in this bridge have the same terminal relation: the
        target bowl must be resting on the plate.  A valid placement requires
        the bowl footprint to be inside the plate's usable footprint, the
        bowl bottom to be in a narrow support-height band at the plate top,
        and the bowl to be sufficiently stable.  The previous 80 mm upper
        tolerance classified a bowl that was merely lifted above the plate as
        supported.  This evaluator uses the current Isaac AABBs and
        rigid-body velocity, not the requested spawn pose or a robot/target
        coordinate override.
        """
        result: dict[str, Any] = {
            "task_id": int(self.task_id),
            "instruction": str(self.task_cfg.get("instruction", "")),
            "success": False,
        }
        try:
            bowl_min, bowl_max = bbox_world(
                self.stage,
                self.object_root_paths["target_bowl"],
            )
            plate_min, plate_max = bbox_world(
                self.stage,
                self.object_root_paths["plate"],
            )
            bowl_min = np.asarray(bowl_min, dtype=np.float64)
            bowl_max = np.asarray(bowl_max, dtype=np.float64)
            plate_min = np.asarray(plate_min, dtype=np.float64)
            plate_max = np.asarray(plate_max, dtype=np.float64)
            bowl_center = 0.5 * (bowl_min + bowl_max)
            plate_center = 0.5 * (plate_min + plate_max)

            task_cfg = self.config.get("task", {})
            xy_error = float(np.linalg.norm(bowl_center[:2] - plate_center[:2]))
            # Positive values mean the bowl is lifted above the plate. Small
            # negative values cover mesh/AABB penetration at resting contact.
            vertical_gap = float(bowl_min[2] - plate_max[2])
            bowl_half_xy = 0.5 * (bowl_max[:2] - bowl_min[:2])
            plate_half_xy = 0.5 * (plate_max[:2] - plate_min[:2])
            # Allow a small edge/asset-origin discrepancy, while requiring
            # the bowl's projected footprint to remain on the plate.
            xy_tolerance = float(
                task_cfg.get("success_xy_tolerance_m", 0.055)
            )
            support_penetration_tolerance = float(
                task_cfg.get("success_support_penetration_tolerance_m", 0.015)
            )
            support_lift_tolerance = float(
                task_cfg.get("success_support_lift_tolerance_m", 0.012)
            )
            max_linear_speed = float(
                task_cfg.get("success_max_bowl_linear_speed_mps", 0.080)
            )
            max_angular_speed = float(
                task_cfg.get("success_max_bowl_angular_speed_radps", 1.000)
            )
            for name, value in (
                ("success_xy_tolerance_m", xy_tolerance),
                (
                    "success_support_penetration_tolerance_m",
                    support_penetration_tolerance,
                ),
                ("success_support_lift_tolerance_m", support_lift_tolerance),
                ("success_max_bowl_linear_speed_mps", max_linear_speed),
                ("success_max_bowl_angular_speed_radps", max_angular_speed),
            ):
                if not math.isfinite(value) or value < 0.0:
                    raise ValueError(f"{name} must be finite and non-negative")

            footprint_margin = np.maximum(plate_half_xy - bowl_half_xy, 0.0)
            footprint_error = np.maximum(
                np.abs(bowl_center[:2] - plate_center[:2]) - footprint_margin,
                0.0,
            )
            footprint_ok = bool(np.all(footprint_error <= xy_tolerance))
            support_height_ok = bool(
                vertical_gap >= -support_penetration_tolerance
                and vertical_gap <= support_lift_tolerance
            )

            # A bowl that is momentarily within the height band while still
            # moving should not terminate the episode. Isaac's
            # SingleRigidPrim exposes these velocities in normal runtime. If
            # a legacy build does not expose an accessor, keep the geometric
            # support check usable and report that limitation diagnostically.
            linear_speed: float | None = None
            angular_speed: float | None = None
            motion_check_available = False
            motion_check_reason = "velocity accessors unavailable"
            motion_stable_ok = True
            bowl_wrapper = self.object_wrappers.get("target_bowl")
            if bowl_wrapper is not None:
                get_linear_velocity = getattr(bowl_wrapper, "get_linear_velocity", None)
                get_angular_velocity = getattr(bowl_wrapper, "get_angular_velocity", None)
                if callable(get_linear_velocity) and callable(get_angular_velocity):
                    try:
                        linear_velocity = np.asarray(
                            get_linear_velocity(), dtype=np.float64
                        ).reshape(-1)
                        angular_velocity = np.asarray(
                            get_angular_velocity(), dtype=np.float64
                        ).reshape(-1)
                        if linear_velocity.size != 3 or angular_velocity.size != 3:
                            raise ValueError(
                                "rigid-body velocity accessors did not return 3-vectors"
                            )
                        if not np.all(np.isfinite(linear_velocity)) or not np.all(
                            np.isfinite(angular_velocity)
                        ):
                            raise ValueError("rigid-body velocity contains non-finite values")
                        linear_speed = float(np.linalg.norm(linear_velocity))
                        angular_speed = float(np.linalg.norm(angular_velocity))
                        motion_check_available = True
                        motion_check_reason = "velocity thresholds passed"
                        motion_stable_ok = bool(
                            linear_speed <= max_linear_speed
                            and angular_speed <= max_angular_speed
                        )
                        if not motion_stable_ok:
                            motion_check_reason = "bowl is still moving"
                    except Exception as velocity_error:
                        motion_check_reason = f"velocity check unavailable: {velocity_error}"

            # Preserve the old key for benchmark consumers, but make it mean
            # support-height-and-stability rather than an airborne 80-mm band.
            supported_ok = bool(support_height_ok and motion_stable_ok)
            success = bool(footprint_ok and supported_ok)
            result.update(
                {
                    "success": success,
                    "target_bowl_aabb_min_m": bowl_min.tolist(),
                    "target_bowl_aabb_max_m": bowl_max.tolist(),
                    "target_bowl_aabb_center_m": bowl_center.tolist(),
                    "plate_aabb_min_m": plate_min.tolist(),
                    "plate_aabb_max_m": plate_max.tolist(),
                    "plate_aabb_center_m": plate_center.tolist(),
                    "xy_error_m": xy_error,
                    "footprint_error_m": footprint_error.tolist(),
                    "vertical_gap_m": vertical_gap,
                    "xy_tolerance_m": xy_tolerance,
                    "support_penetration_tolerance_m": support_penetration_tolerance,
                    "support_lift_tolerance_m": support_lift_tolerance,
                    "linear_speed_mps": linear_speed,
                    "angular_speed_radps": angular_speed,
                    "max_linear_speed_mps": max_linear_speed,
                    "max_angular_speed_radps": max_angular_speed,
                    "footprint_ok": footprint_ok,
                    "support_height_ok": support_height_ok,
                    "motion_check_available": motion_check_available,
                    "motion_check_reason": motion_check_reason,
                    "motion_stable_ok": motion_stable_ok,
                    "supported_ok": supported_ok,
                }
            )
            if success:
                result["reason"] = "target bowl is resting on the plate"
            elif not footprint_ok and not support_height_ok:
                result["reason"] = "bowl footprint is not on the plate and bowl is not at support height"
            elif not footprint_ok:
                result["reason"] = "bowl footprint is not within the plate tolerance"
            elif not support_height_ok:
                result["reason"] = "bowl is lifted from or below the plate support band"
            else:
                result["reason"] = f"bowl is not stable: {motion_check_reason}"
        except Exception as error:
            result["reason"] = f"success evaluator error: {error}"
            print(f"[Task Success] evaluator error: {error}")
        return result

    def get_camera_metadata(self) -> dict[str, Any]:
        """Return the effective camera contract without changing the scene."""
        cfg = self.config.get("camera", {})
        position = (
            np.zeros(3, dtype=np.float64)
            if self.camera_world_position is None
            else self.camera_world_position.copy()
        )
        orientation = (
            normalize_quat_wxyz(cfg.get("orientation_quat_wxyz", [1.0, 0.0, 0.0, 0.0]))
            if self.camera_world_orientation_wxyz is None
            else self.camera_world_orientation_wxyz.copy()
        )
        resolution = [int(v) for v in cfg.get("resolution", [640, 480])]
        return {
            "profile": str(cfg.get("profile", "custom")),
            "prim_path": self.camera_path,
            "position_m": position.tolist(),
            "orientation_wxyz": orientation.tolist(),
            "resolution": resolution,
            "horizontal_fov_deg": float(cfg.get("horizontal_fov_deg", 87.0)),
            "vertical_fov_deg": float(cfg.get("vertical_fov_deg", 58.0)),
            "flip_horizontal": bool(cfg.get("flip_horizontal", False)),
            "rotate_180": bool(cfg.get("rotate_180", False)),
            "frame_index": int(self.camera_frame_index),
            "asset_relative_calibration": copy.deepcopy(self.camera_anchor_info),
        }

    def _log_camera_asset_alignment(self) -> None:
        """Report camera/table/bowl geometry; never alter a pose or action."""
        if self.camera_world_position is None:
            return
        camera_position = self.camera_world_position
        camera_cfg = self.config.get("camera", {})
        anchor_info = self.camera_anchor_info
        table_path = str(
            anchor_info.get(
                "anchor_path",
                camera_cfg.get("asset_relative_calibration", {}).get(
                    "anchor_prim_path",
                    self.config.get("libero_reference", {}).get(
                        "table_prim_path", "/World/FixedObjects/table/Table"
                    ),
                ),
            )
        )
        try:
            table_min, table_max = bbox_world(self.stage, table_path)
            table_anchor = np.asarray(
                [
                    0.5 * (table_min[0] + table_max[0]),
                    0.5 * (table_min[1] + table_max[1]),
                    table_max[2],
                ],
                dtype=np.float64,
            )
            print(
                "[Camera Geometry] table_aabb",
                f"min={np.round(table_min, 6).tolist()}",
                f"max={np.round(table_max, 6).tolist()}",
                f"top_center={np.round(table_anchor, 6).tolist()}",
                f"camera_to_table_top=%.4f m" % float(np.linalg.norm(camera_position - table_anchor)),
                sep=" | ",
            )
        except Exception as error:
            print(f"[Camera Geometry] table AABB unavailable: {error}")

        try:
            bowl_position, _ = self.get_object_world_pose("target_bowl")
            bowl_min, bowl_max = bbox_world(
                self.stage,
                self.object_root_paths["target_bowl"],
            )
            bowl_center = 0.5 * (bowl_min + bowl_max)
            print(
                "[Camera Geometry] target_bowl",
                f"rigid_origin={np.round(bowl_position, 6).tolist()}",
                f"aabb_center={np.round(bowl_center, 6).tolist()}",
                f"aabb_min={np.round(bowl_min, 6).tolist()}",
                f"aabb_max={np.round(bowl_max, 6).tolist()}",
                f"camera_to_bowl_center=%.4f m" % float(np.linalg.norm(camera_position - bowl_center)),
                sep=" | ",
            )
        except Exception as error:
            print(f"[Camera Geometry] target bowl AABB unavailable: {error}")

        print(
            "[Camera Contract] effective_pose",
            f"position={np.round(camera_position, 6).tolist()}",
            f"orientation_wxyz={np.round(self.camera_world_orientation_wxyz, 6).tolist()}",
            f"flip_horizontal={bool(camera_cfg.get('flip_horizontal', False))}",
            f"rotate_180={bool(camera_cfg.get('rotate_180', False))}",
            "camera_orientation_changed=False",
            "image_rotation_injected=False",
            sep=" | ",
        )

    def get_images(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        if self.sensor is None:
            return None, None

        def to_numpy(frame: Any) -> np.ndarray:
            """Convert Isaac Sim 6.0.1 NumPy/Warp camera output safely."""
            # CameraSensor returns a warp.array for the RTX annotators in
            # Isaac Sim 6.0.1.  Calling np.asarray(warp_array) directly can
            # trigger Warp's invalid multidimensional indexing path.
            if hasattr(frame, "numpy"):
                frame = frame.numpy()
            return np.asarray(frame)

        rgb_data, _ = self.sensor.get_data("rgb")
        depth_data, _ = self.sensor.get_data("distance_to_image_plane")
        rgb = to_numpy(rgb_data)
        depth = to_numpy(depth_data).astype(np.float32, copy=False)
        if rgb.ndim == 4:
            rgb = rgb[0]
        if rgb.ndim == 3 and rgb.shape[-1] > 3:
            rgb = rgb[..., :3]
        if depth.ndim == 3:
            depth = depth[..., 0]

        if bool(self.config["camera"].get("rotate_180", False)):
            rgb = cv2.rotate(rgb, cv2.ROTATE_180)
            depth = cv2.rotate(depth, cv2.ROTATE_180)
        if bool(self.config["camera"].get("flip_horizontal", True)):
            rgb = cv2.flip(rgb, 1)
            depth = cv2.flip(depth, 1)

        self.camera_frame_index += 1
        return np.ascontiguousarray(rgb), np.ascontiguousarray(depth)

    def run_viewer(self) -> None:
        if ARGS.headless:
            print("[Viewer] headless mode; OpenCV viewer disabled")
            return

        display_width, display_height = [
            int(v) for v in self.config["camera"].get("display_size", [640, 360])
        ]
        depth_range = tuple(
            float(v) for v in self.config["camera"].get("depth_display_range_m", [0.07, 0.50])
        )

        cv2.namedWindow("AGENTVIEW RGB", cv2.WINDOW_NORMAL)
        cv2.namedWindow("AGENTVIEW Depth", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("AGENTVIEW RGB", display_width, display_height)
        cv2.resizeWindow("AGENTVIEW Depth", display_width, display_height)
        rgb_x, rgb_y = [
            int(v) for v in self.config["camera"].get("window_position", [0, 0])
        ]
        depth_x, depth_y = [
            int(v)
            for v in self.config["camera"].get(
                "depth_window_position", [rgb_x, rgb_y + display_height + 30]
            )
        ]
        cv2.moveWindow("AGENTVIEW RGB", rgb_x, rgb_y)
        cv2.moveWindow("AGENTVIEW Depth", depth_x, depth_y)

        print("[Viewer] press ESC in either OpenCV window to stop")
        while simulation_app.is_running():
            if not self._apply_franka_hold():
                print("[Viewer] Physics view invalid; continuing without Franka hold")
            self.world.step(render=True)
            rgb, depth = self.get_images()
            if rgb is not None:
                cv2.imshow("AGENTVIEW RGB", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if depth is not None:
                cv2.imshow("AGENTVIEW Depth", depth_to_colormap(depth, depth_range))
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break

    def close(self) -> None:
        try:
            if self.sensor is not None:
                self.sensor.detach_annotators(["rgb", "distance_to_image_plane"])
        except Exception:
            LOGGER.exception("Camera sensor cleanup failed")
        cv2.destroyAllWindows()


def main() -> int:
    scene: LiberoSpatialScene | None = None
    try:
        scene = LiberoSpatialScene(CONFIG, TASK_ID)
        scene.build()
        print(f"[READY] LIBERO Spatial Task {TASK_ID}")
        scene.run_viewer()
        return 0
    except Exception:
        LOGGER.exception("LIBERO Spatial Isaac Sim environment failed")
        return 1
    finally:
        if scene is not None:
            scene.close()
        simulation_app.close()


if __name__ == "__main__":
    sys.exit(main())
