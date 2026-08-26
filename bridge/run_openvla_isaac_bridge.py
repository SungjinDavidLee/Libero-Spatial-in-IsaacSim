#!/usr/bin/env python3
"""Run OpenVLA actions in the existing LIBERO Spatial Isaac Sim scene.

This process must be started with Isaac Sim's Python.  The OpenVLA model is
kept in a separate process by ``openvla_server.py`` so the two environments do
not fight over Python, CUDA, or Qt dependencies.
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import logging
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np


LOGGER = logging.getLogger("OpenVLAIsaacRunner")
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from adapters.action_contract import (  # noqa: E402
    CanonicalAction,
    canonicalize_action,
)
from adapters.isaac_adapter import (  # noqa: E402
    IKFailure,
    IsaacAdapter,
    Pose,
    WorkspaceSafetyStop,
    compose_pose,
    quat_wxyz_to_matrix,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env-script",
        type=Path,
        default=HERE / "libero_spatial_env_isaac601.py",
        help="existing LIBERO Spatial Isaac environment loader",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=HERE / "libero_spatial_environment.yaml",
    )
    parser.add_argument(
        "--pose-json-path",
        type=Path,
        default=None,
        help=(
            "override the LIBERO init-state pose JSON; relative paths are "
            "resolved by the environment loader"
        ),
    )
    parser.add_argument(
        "--camera-profile",
        choices=[
            "d405",
            "libero_d405_hybrid",
            "libero_agentview",
            "libero_agentview_hand_visible",
            "d405_libero_policy",
        ],
        default=None,
        help=(
            "override camera.profile from YAML: d405 uses the D405 optical "
            "profile, libero_d405_hybrid combines LIBERO agentview pose with "
            "D405-like optics, libero_agentview is the success-first native "
            "OpenVLA/LIBERO policy observation, and "
            "libero_agentview_hand_visible raises that camera only for a "
            "hand-visible RGB framing; d405_libero_policy keeps the "
            "hand-visible extrinsics, renders D405 optics, and sends a "
            "native-size central policy crop. The latter profiles are "
            "observation ablations, not success-first settings."
        ),
    )
    parser.add_argument(
        "--pure-vla-baseline",
        action="store_true",
        help=(
            "freeze the first OpenVLA baseline: force native libero_agentview, "
            "use the environment reset pose, query OpenVLA online, and reject "
            "replay/initial-EE/mock/action-recovery overrides"
        ),
    )
    parser.add_argument("--task-id", type=int, default=0, choices=range(10))
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="reproducibility seed recorded for this episode; default is the LIBERO benchmark seed",
    )
    parser.add_argument("--server-url", default="http://127.0.0.1:8000")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument(
        "--task-success-confirmation-samples",
        type=int,
        default=3,
        help=(
            "number of consecutive terminal-state evaluations required before "
            "early task termination; default is 3"
        ),
    )
    parser.add_argument(
        "--task-success-confirmation-physics-steps",
        type=int,
        default=10,
        help=(
            "physics steps between early-success confirmation samples; default is 10"
        ),
    )
    parser.add_argument("--request-timeout-s", type=float, default=15.0)
    parser.add_argument(
        "--translation-scale-m",
        type=float,
        default=0.05,
        help="native LIBERO translation action scale in metres per normalized unit",
    )
    parser.add_argument(
        "--rotation-scale-rad",
        type=float,
        default=0.5,
        help="native LIBERO rotation action scale in radians per normalized unit",
    )
    parser.add_argument(
        "--sim-steps-per-action",
        type=int,
        default=10,
        help="Isaac physics/render steps after each VLA action; 10 is 1/6 s at 60 Hz",
    )
    parser.add_argument(
        "--close-approach-settle-steps",
        type=int,
        default=60,
        help=(
            "extra Isaac physics steps before an online/replay close command; "
            "during this phase the arm keeps the fingers open and repeatedly "
            "solves Lula IK"
        ),
    )
    parser.add_argument(
        "--target-position-tolerance-m",
        type=float,
        default=0.012,
        help="position tolerance used before closing the gripper during pose replay",
    )
    parser.add_argument(
        "--target-rotation-tolerance-deg",
        type=float,
        default=5.0,
        help="rotation tolerance used before closing the gripper during pose replay",
    )
    parser.add_argument(
        "--gripper-settle-steps",
        type=int,
        default=30,
        help="physics steps used to settle the finger command after approach",
    )
    parser.add_argument(
        "--ik-orientation-fallback",
        choices=["current", "none"],
        default="current",
        help=(
            "when Lula rejects a target orientation, retry the same position with "
            "the measured current orientation; use none for strict replay diagnosis"
        ),
    )
    parser.add_argument("--instruction", default=None)
    parser.add_argument("--ee-prim-path", default="/World/Franka/panda_hand")
    parser.add_argument("--ee-frame", default="right_gripper")
    parser.add_argument(
        "--libero-eef-frame",
        choices=["panda_hand", "right_gripper"],
        default=None,
        help=(
            "physical Isaac frame represented by the recorded LIBERO EEF pose; "
            "default is robot.libero_eef_frame from YAML or right_gripper; "
            "official LIBERO robot0_eef_pos is gripper0_grip_site"
        ),
    )
    parser.add_argument(
        "--ik-seed",
        choices=["libero_default", "current"],
        default="current",
        help=(
            "joint configuration used before the first IK call; "
            "libero_default selects LIBERO's Panda branch, current keeps "
            "the YAML/scene joint state (recommended for this Isaac USD scene)"
        ),
    )
    parser.add_argument(
        "--rotation-frame",
        choices=["body", "world"],
        default="world",
        help=(
            "interpret OpenVLA rotation_delta in the current EE body or world frame; "
            "LIBERO OSC_POSE uses world-frame rotation deltas"
        ),
    )
    parser.add_argument(
        "--action-frame",
        choices=["libero_world", "isaac_world"],
        default="libero_world",
        help=(
            "frame in which native OpenVLA/LIBERO deltas are expressed; "
            "LIBERO Spatial uses libero_world"
        ),
    )
    parser.add_argument(
        "--gripper-mode",
        choices=["auto", "signed", "unit_interval", "binary"],
        default="auto",
    )
    parser.add_argument("--open-finger-width-m", type=float, default=0.04)
    parser.add_argument("--close-finger-width-m", type=float, default=0.0)
    parser.add_argument(
        "--no-cv-display",
        action="store_true",
        help="disable the OpenCV RGB/depth preview windows",
    )
    parser.add_argument(
        "--display-size",
        type=int,
        nargs=2,
        default=None,
        metavar=("WIDTH", "HEIGHT"),
        help="override RGB/depth OpenCV window size; otherwise use the YAML camera setting",
    )
    parser.add_argument(
        "--rgb-window-position",
        type=int,
        nargs=2,
        default=None,
        metavar=("X", "Y"),
        help="override RGB OpenCV window position",
    )
    parser.add_argument(
        "--depth-window-position",
        type=int,
        nargs=2,
        default=None,
        metavar=("X", "Y"),
        help="override depth OpenCV window position",
    )
    parser.add_argument(
        "--openvla-window-position",
        type=int,
        nargs=2,
        default=None,
        metavar=("X", "Y"),
        help=(
            "override the OpenVLA preprocessed-RGB window position; by default "
            "it is placed to the right of the camera RGB window"
        ),
    )
    parser.add_argument(
        "--openvla-display-size",
        type=int,
        nargs=2,
        default=None,
        metavar=("WIDTH", "HEIGHT"),
        help=(
            "override the OpenVLA preprocessed-RGB window size; by default it "
            "is a square using the camera display height"
        ),
    )
    parser.add_argument(
        "--depth-min-m",
        type=float,
        default=None,
        help="override camera.depth_display_range_m[0] for the depth preview",
    )
    parser.add_argument(
        "--depth-max-m",
        type=float,
        default=None,
        help="override camera.depth_display_range_m[1] for the depth preview",
    )
    parser.add_argument(
        "--display-every-n-steps",
        type=int,
        default=1,
        help="refresh the preview every N policy steps",
    )
    parser.add_argument(
        "--camera-geometry-log-every",
        type=int,
        default=10,
        help=(
            "log the effective camera pose/frame index every N policy steps; "
            "set to 1 for frame-by-frame synchronization diagnosis"
        ),
    )
    parser.add_argument(
        "--max-translation-step-m",
        type=float,
        default=None,
        help="optional safety clamp; omitted means preserve the OpenVLA delta",
    )
    parser.add_argument(
        "--max-rotation-step-rad",
        type=float,
        default=None,
        help="optional safety clamp; omitted means preserve the OpenVLA delta",
    )
    parser.add_argument(
        "--max-episode-translation-m",
        type=float,
        default=None,
        help=(
            "optional fail-safe limit on integrated EE displacement from the first "
            "pose; this is not part of action conversion"
        ),
    )
    parser.add_argument(
        "--no-episode-safety",
        action="store_true",
        help="explicitly disable the optional episode displacement safety limit",
    )
    parser.add_argument(
        "--workspace-bounds",
        type=float,
        nargs=6,
        default=None,
        metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
        help="optional Isaac-world EE bounds in metres",
    )
    parser.add_argument(
        "--ik-failure-policy",
        choices=["stop", "hold", "observe", "raise"],
        default="stop",
        help=(
            "stop cleanly with diagnostics (default), hold the last valid arm "
            "pose and request a fresh policy action, observe to continue holding "
            "until --steps is exhausted, or raise"
        ),
    )
    parser.add_argument(
        "--ik-recovery-max-consecutive-failures",
        type=int,
        default=3,
        help=(
            "maximum consecutive IK failures allowed with --ik-failure-policy hold "
            "before a safe stop; ignored by observe"
        ),
    )
    parser.add_argument(
        "--online-close-failure-policy",
        choices=["stop", "continue"],
        default="stop",
        help=(
            "when an online close target cannot settle, leave the gripper open "
            "and either stop (default) or continue with a fresh RGB/policy action"
        ),
    )
    parser.add_argument(
        "--online-close-failure-retries",
        type=int,
        default=3,
        help=(
            "maximum online close-approach failures to recover from when "
            "--online-close-failure-policy continue is selected"
        ),
    )
    parser.add_argument(
        "--action-period-s",
        type=float,
        default=None,
        help="optional wall-clock period between policy actions, e.g. 0.10 for 10 Hz",
    )
    parser.add_argument(
        "--disable-image-flip",
        action="store_true",
        help="disable the YAML camera horizontal flip for a calibration ablation",
    )
    parser.add_argument(
        "--disable-camera-asset-rebase",
        action="store_true",
        help=(
            "disable the YAML table-asset camera translation rebase for an "
            "A/B comparison; camera orientation and image transforms are unchanged"
        ),
    )
    parser.add_argument(
        "--frame-rotation",
        type=float,
        nargs=9,
        default=None,
        metavar="R",
        help="optional row-major 3x3 policy-to-Isaac rotation; identity is assumed when omitted",
    )
    parser.add_argument(
        "--mock-action",
        type=float,
        nargs=7,
        default=None,
        metavar="A",
        help="run bridge/IK without HTTP using one fixed 7D action, for smoke testing",
    )
    parser.add_argument(
        "--action-replay",
        type=Path,
        default=None,
        help=(
            "replay a saved LIBERO episode instead of querying OpenVLA; "
            "the NPZ must contain raw_actions with shape [N, 7]"
        ),
    )
    parser.add_argument(
        "--replay-action-field",
        choices=["libero_actions", "raw_actions"],
        default="libero_actions",
        help=(
            "NPZ action field to replay; official LIBERO actions use "
            "-1=open and +1=close and are automatically converted to the "
            "Isaac internal +1=open/-1=close contract"
        ),
    )
    parser.add_argument(
        "--invert-replay-gripper",
        action="store_true",
        help=(
            "toggle the automatic replay gripper conversion; normally leave "
            "disabled for libero_actions, and use only for a custom NPZ"
        ),
    )
    parser.add_argument(
        "--replay-reference",
        choices=["integrated_action", "libero_eef_pose"],
        default="integrated_action",
        help=(
            "replay target source: integrated_action applies the native action "
            "scale directly; libero_eef_pose replays the recorded LIBERO EEF "
            "trajectory through Isaac Lula IK and is the recommended adapter "
            "diagnostic mode"
        ),
    )
    parser.add_argument(
        "--libero-world-offset-m",
        type=float,
        nargs=3,
        default=None,
        metavar=("DX", "DY", "DZ"),
        help=(
            "fixed LIBERO-world to Isaac-world translation applied only to "
            "absolute libero_eef_pose replay targets; default is [0, 0, "
            "0] because the calibrated environment aligns the imported "
            "table/objects instead"
        ),
    )
    parser.add_argument(
        "--align-initial-ee",
        action="store_true",
        help=(
            "before replay or online inference, align Isaac's Lula "
            "right_gripper to the first LIBERO EEF pose stored in a "
            "reference NPZ"
        ),
    )
    parser.add_argument(
        "--online-initial-ee-replay",
        type=Path,
        default=None,
        help=(
            "online-only LIBERO reference NPZ used for initial EE alignment; "
            "its action stream is never replayed and OpenVLA HTTP inference "
            "remains active"
        ),
    )
    parser.add_argument(
        "--scale-aware-grasp",
        action="store_true",
        help=(
            "apply a geometry-based EE approach correction during the first "
            "gripper-close transition; this uses the live target-bowl AABB "
            "and does not replace the VLA target with an object coordinate"
        ),
    )
    parser.add_argument(
        "--grasp-reference-scale",
        type=float,
        default=1.0,
        help=(
            "target-bowl scale that the recorded LIBERO grasp geometry assumes; "
            "set this to the actual calibrated reference, not automatically 1.0"
        ),
    )
    parser.add_argument(
        "--grasp-correction-gain",
        type=float,
        default=1.0,
        help="multiplier for the scale-derived approach correction",
    )
    parser.add_argument(
        "--grasp-max-correction-m",
        type=float,
        default=0.03,
        help="maximum upward world-Z grasp correction in metres",
    )
    parser.add_argument(
        "--grasp-correction-steps",
        type=int,
        default=6,
        help="number of policy frames for which the close correction is held",
    )
    parser.add_argument(
        "--grasp-approach-mode",
        choices=["recorded", "world_up"],
        default="recorded",
        help=(
            "direction for the scale correction: recorded backs away from the "
            "final replay approach vector and generalizes across task locations; "
            "world_up is a fixed +Z correction"
        ),
    )
    parser.add_argument(
        "--libero-eef-quat-order",
        choices=["xyzw", "wxyz"],
        default="wxyz",
        help="quaternion order stored in LIBERO eef_quat (default: wxyz)",
    )
    parser.add_argument(
        "--initial-align-steps",
        type=int,
        default=240,
        help="maximum physics steps used by the closed-loop initial EE alignment",
    )
    parser.add_argument(
        "--initial-align-position-tolerance-m",
        type=float,
        default=0.005,
        help="maximum accepted initial EE position error",
    )
    parser.add_argument(
        "--initial-align-rotation-tolerance-deg",
        type=float,
        default=2.0,
        help="maximum accepted initial EE rotation error in degrees",
    )
    parser.add_argument(
        "--startup-open-steps",
        type=int,
        default=30,
        help=(
            "physics steps for the mandatory startup open-gripper command; "
            "set to 0 only with --no-startup-gripper-open"
        ),
    )
    parser.add_argument(
        "--no-startup-gripper-open",
        action="store_true",
        help=(
            "disable the default startup open-gripper command for an ablation; "
            "normal replay should leave this disabled"
        ),
    )
    parser.add_argument(
        "--pre-replay-open-steps",
        type=int,
        default=60,
        help=(
            "physics steps to keep the gripper open after optional EE alignment "
            "and before replay action 0; this exposes the LIBERO reset state "
            "without changing the recorded action stream"
        ),
    )
    parser.add_argument(
        "--replay-output",
        type=Path,
        default=None,
        help="optional NPZ path for Isaac target poses and canonical replay actions",
    )
    parser.add_argument(
        "--capture-dir",
        type=Path,
        default=None,
        help=(
            "save this episode's original agentview RGB, exact server-returned "
            "OpenVLA RGB, depth preview, and episode_result.json under this directory"
        ),
    )
    parser.add_argument(
        "--capture-every-n-steps",
        type=int,
        default=1,
        help="write one captured observation every N policy steps",
    )
    parser.add_argument(
        "--episode-id",
        default=None,
        help="optional batch label stored in episode_result.json",
    )
    args = parser.parse_args()
    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    if args.align_initial_ee and args.initial_align_steps < 240:
        print(
            "[Alignment] initial-align-steps=%d is too short for closed-loop "
            "EE alignment; using 240 steps" % args.initial_align_steps
        )
        args.initial_align_steps = 240
    if args.no_episode_safety:
        args.max_episode_translation_m = None
    if args.mock_action is not None and args.action_replay is not None:
        parser.error("--mock-action and --action-replay are mutually exclusive")
    if args.mock_action is not None and args.online_initial_ee_replay is not None:
        parser.error("--mock-action and --online-initial-ee-replay are mutually exclusive")
    if args.online_initial_ee_replay is not None and args.action_replay is not None:
        parser.error(
            "--online-initial-ee-replay cannot be combined with --action-replay; "
            "choose online inference or action replay"
        )
    if args.online_initial_ee_replay is not None and not args.align_initial_ee:
        parser.error("--online-initial-ee-replay requires --align-initial-ee")
    if args.replay_output is not None and args.action_replay is None:
        parser.error("--replay-output requires --action-replay")
    if args.replay_reference != "integrated_action" and args.action_replay is None:
        parser.error("--replay-reference libero_eef_pose requires --action-replay")
    if (
        args.align_initial_ee
        and args.action_replay is None
        and args.online_initial_ee_replay is None
    ):
        parser.error(
            "--align-initial-ee requires --action-replay or "
            "--online-initial-ee-replay"
        )
    if args.grasp_reference_scale <= 0.0:
        parser.error("--grasp-reference-scale must be positive")
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if args.task_success_confirmation_samples < 1:
        parser.error("--task-success-confirmation-samples must be at least 1")
    if args.task_success_confirmation_physics_steps < 1:
        parser.error("--task-success-confirmation-physics-steps must be at least 1")
    if args.grasp_correction_gain < 0.0:
        parser.error("--grasp-correction-gain must be non-negative")
    if args.grasp_max_correction_m < 0.0:
        parser.error("--grasp-max-correction-m must be non-negative")
    if args.grasp_correction_steps < 1:
        parser.error("--grasp-correction-steps must be at least 1")
    if args.startup_open_steps < 1 and not args.no_startup_gripper_open:
        parser.error("--startup-open-steps must be at least 1 unless startup opening is disabled")
    if args.pre_replay_open_steps < 0:
        parser.error("--pre-replay-open-steps must be non-negative")
    if args.capture_every_n_steps < 1:
        parser.error("--capture-every-n-steps must be at least 1")
    if args.close_approach_settle_steps < 0:
        parser.error("--close-approach-settle-steps must be non-negative")
    if args.gripper_settle_steps < 1:
        parser.error("--gripper-settle-steps must be at least 1")
    if args.target_position_tolerance_m <= 0.0:
        parser.error("--target-position-tolerance-m must be positive")
    if args.target_rotation_tolerance_deg <= 0.0:
        parser.error("--target-rotation-tolerance-deg must be positive")
    if args.ik_recovery_max_consecutive_failures < 1:
        parser.error("--ik-recovery-max-consecutive-failures must be at least 1")
    if args.online_close_failure_retries < 1:
        parser.error("--online-close-failure-retries must be at least 1")
    if args.display_every_n_steps < 1:
        parser.error("--display-every-n-steps must be at least 1")
    if args.camera_geometry_log_every < 1:
        parser.error("--camera-geometry-log-every must be at least 1")
    if args.pure_vla_baseline:
        incompatible = []
        if args.camera_profile not in (None, "libero_agentview"):
            incompatible.append("--camera-profile other than libero_agentview")
        if args.action_replay is not None:
            incompatible.append("--action-replay")
        if args.online_initial_ee_replay is not None:
            incompatible.append("--online-initial-ee-replay")
        if args.align_initial_ee:
            incompatible.append("--align-initial-ee")
        if args.mock_action is not None:
            incompatible.append("--mock-action")
        if args.scale_aware_grasp:
            incompatible.append("--scale-aware-grasp")
        if args.disable_image_flip:
            incompatible.append("--disable-image-flip")
        if args.disable_camera_asset_rebase:
            incompatible.append("--disable-camera-asset-rebase")
        if args.action_frame != "libero_world":
            incompatible.append("--action-frame other than libero_world")
        if args.rotation_frame != "world":
            incompatible.append("--rotation-frame other than world")
        if args.ik_failure_policy != "stop":
            incompatible.append("--ik-failure-policy other than stop")
        if args.online_close_failure_policy != "stop":
            incompatible.append("--online-close-failure-policy continue")
        if incompatible:
            parser.error(
                "--pure-vla-baseline cannot be combined with: "
                + ", ".join(incompatible)
            )
    if args.libero_world_offset_m is not None:
        offset = np.asarray(args.libero_world_offset_m, dtype=np.float64)
        if offset.shape != (3,) or not np.all(np.isfinite(offset)):
            parser.error("--libero-world-offset-m must contain three finite values")
    if (
        args.action_replay is not None
        and args.pre_replay_open_steps > 0
        and args.no_startup_gripper_open
    ):
        parser.error(
            "--pre-replay-open-steps requires startup gripper opening; "
            "remove --no-startup-gripper-open"
        )
    return args


def load_replay_actions(path: Path, field: str) -> tuple[np.ndarray, bool]:
    """Load an action stream and report whether it uses LIBERO gripper signs."""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"action replay file not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        if field not in data.files:
            raise ValueError(
                f"action replay file must contain '{field}'; found {data.files}"
            )
        actions = np.asarray(data[field], dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != 7:
        raise ValueError(
            f"{field} must have shape [N, 7], received {actions.shape}"
        )
    if actions.shape[0] == 0:
        raise ValueError(f"{field} is empty")
    if not np.all(np.isfinite(actions)):
        raise ValueError(f"{field} contains non-finite values")
    LOGGER.info(
        "[Replay] loaded %d actions field=%s from %s",
        actions.shape[0],
        field,
        path,
    )
    # Official OpenVLA LIBERO evaluation applies invert_gripper_action()
    # before env.step(), so libero_actions use -1=open and +1=close.
    return actions, False


def log_grasp_diagnostic(scene: Any, bridge: Any, step: int, phase: str) -> None:
    """Log the geometric state at the first gripper-close transition.

    This deliberately does not fake an attachment or alter physics.  It only
    reports the actual Lula EE pose, target-bowl pose, their distance, and the
    two finger joint positions so a failed grasp can be separated from an IK
    failure.
    """
    try:
        right_position, _ = bridge.kinematics.compute_end_effector_pose()
        right_position = np.asarray(right_position, dtype=np.float64).reshape(3)
        hand_position, _ = bridge._world_pose_from_prim(bridge.ee_prim_path)
        hand_position = np.asarray(hand_position, dtype=np.float64).reshape(3)
        get_object_pose = getattr(scene, "get_object_world_pose", None)
        if callable(get_object_pose):
            bowl_position, _ = get_object_pose("target_bowl")
        else:
            # Older environment revisions do not expose a public pose helper,
            # but their native SingleRigidPrim wrapper is already the source
            # of truth. Read it for diagnostics only; do not alter the asset.
            bowl_wrapper = getattr(scene, "object_wrappers", {}).get("target_bowl")
            if bowl_wrapper is None or not hasattr(bowl_wrapper, "get_world_pose"):
                LOGGER.warning("[Grasp Diagnostic] target-bowl pose reader is unavailable")
                return
            bowl_position, _ = bowl_wrapper.get_world_pose()
        bowl_position = np.asarray(bowl_position, dtype=np.float64).reshape(3)
        joints = np.asarray(bridge.robot.get_joint_positions(), dtype=np.float64).reshape(-1)
        finger_positions = joints[7:9].tolist() if joints.size >= 9 else []
        collision_paths = list(getattr(scene, "franka_finger_collision_paths", []))
        contact_bound_paths = list(getattr(scene, "gripper_contact_bound_paths", []))
        contact_material_path = str(
            getattr(scene, "gripper_contact_material_path", "")
        )
        LOGGER.info(
            "[Grasp Diagnostic] phase=%s step=%d panda_hand=%s right_gripper=%s "
            "bowl=%s right_bowl_distance=%.4f m hand_bowl_distance=%.4f m "
            "finger_q=%s franka_finger_collision_prims=%d "
            "contact_material_bindings=%d contact_material=%s",
            phase,
            step,
            np.round(hand_position, 6).tolist(),
            np.round(right_position, 6).tolist(),
            np.round(bowl_position, 6).tolist(),
            float(np.linalg.norm(right_position - bowl_position)),
            float(np.linalg.norm(hand_position - bowl_position)),
            np.round(finger_positions, 6).tolist(),
            len(collision_paths),
            len(contact_bound_paths),
            contact_material_path or "<none>",
        )
        if collision_paths:
            LOGGER.info(
                "[Grasp Diagnostic] Franka finger collision paths=%s",
                collision_paths,
            )
        if contact_bound_paths:
            LOGGER.info(
                "[Grasp Diagnostic] gripper contact material bound paths=%s",
                contact_bound_paths,
            )
        else:
            LOGGER.warning(
                "[Grasp Diagnostic] no native Franka finger collision prims "
                "were enumerated and no contact-material binding was reported"
            )
    except Exception as error:
        LOGGER.warning("[Grasp Diagnostic] unavailable at step %d (%s): %s", step, phase, error)


def evaluate_gripper_release_state(
    scene: Any,
    bridge: Any,
    env_module: Any,
) -> dict[str, Any]:
    """Read-only check that the policy released and lifted away from the bowl.

    This function deliberately does not command a joint, move the EE, attach an
    object, or change a pose.  The next OpenVLA action must produce the open and
    retreat behavior; this function only observes the measured Franka state and
    the current bowl AABB.
    """
    task_cfg = getattr(scene, "config", {}).get("task", {})
    if not isinstance(task_cfg, dict):
        task_cfg = {}
    require_release = bool(task_cfg.get("success_require_gripper_release", True))
    open_threshold = float(
        task_cfg.get("success_gripper_open_joint_m", 0.025)
    )
    clearance_threshold = float(
        task_cfg.get("success_gripper_clearance_m", 0.040)
    )
    if not np.isfinite(open_threshold) or open_threshold < 0.0:
        raise ValueError("success_gripper_open_joint_m must be finite and non-negative")
    if not np.isfinite(clearance_threshold) or clearance_threshold < 0.0:
        raise ValueError("success_gripper_clearance_m must be finite and non-negative")

    metrics: dict[str, Any] = {
        "release_required": require_release,
        "gripper_command_open": False,
        "gripper_open_joint_mean_m": None,
        "gripper_open_joint_threshold_m": open_threshold,
        "gripper_right_position_m": None,
        "bowl_aabb_max_m": None,
        "gripper_clearance_z_m": None,
        "gripper_clearance_required_m": clearance_threshold,
        "gripper_open_ok": False,
        "gripper_clear_ok": False,
        "gripper_release_ok": not require_release,
        "gripper_release_reason": "release check disabled",
    }
    if not require_release:
        return metrics

    try:
        current_joints_fn = getattr(bridge, "_current_joint_positions", None)
        finger_indices = np.asarray(
            getattr(bridge, "finger_indices", [7, 8]), dtype=np.int64
        ).reshape(-1)
        if not callable(current_joints_fn) or finger_indices.size != 2:
            raise RuntimeError("Franka finger state is unavailable")
        joints = np.asarray(current_joints_fn(), dtype=np.float64).reshape(-1)
        if np.any(finger_indices < 0) or np.any(finger_indices >= joints.size):
            raise RuntimeError(
                f"finger indices {finger_indices.tolist()} are outside joint vector"
            )
        finger_positions = joints[finger_indices]
        finger_mean = float(np.mean(finger_positions))
        command_open = float(getattr(bridge, "last_gripper", -1.0)) > 0.0
        open_ok = bool(
            command_open
            and np.all(np.isfinite(finger_positions))
            and finger_mean >= open_threshold
        )

        bbox_fn = getattr(env_module, "bbox_world", None)
        object_root_paths = getattr(scene, "object_root_paths", {})
        bowl_path = object_root_paths.get("target_bowl")
        if not callable(bbox_fn) or not bowl_path:
            raise RuntimeError("target bowl AABB reader is unavailable")
        _, bowl_max = bbox_fn(scene.stage, str(bowl_path))
        bowl_max = np.asarray(bowl_max, dtype=np.float64).reshape(3)
        ee_pose = bridge.get_current_ee_pose()
        ee_position = np.asarray(ee_pose.position, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(ee_position)) or not np.all(np.isfinite(bowl_max)):
            raise RuntimeError("gripper or bowl pose contains non-finite values")
        clearance_z = float(ee_position[2] - bowl_max[2])
        clear_ok = bool(clearance_z >= clearance_threshold)
        release_ok = bool(open_ok and clear_ok)

        metrics.update(
            {
                "gripper_command_open": command_open,
                "gripper_open_joint_mean_m": finger_mean,
                "gripper_right_position_m": ee_position.tolist(),
                "bowl_aabb_max_m": bowl_max.tolist(),
                "gripper_clearance_z_m": clearance_z,
                "gripper_open_ok": open_ok,
                "gripper_clear_ok": clear_ok,
                "gripper_release_ok": release_ok,
            }
        )
        if release_ok:
            metrics["gripper_release_reason"] = (
                "gripper is open and above the bowl clearance threshold"
            )
        elif not open_ok:
            metrics["gripper_release_reason"] = (
                "gripper is not measurably open after the placement"
            )
        else:
            metrics["gripper_release_reason"] = (
                "gripper is open but has not retreated above the bowl"
            )
        return metrics
    except Exception as error:
        metrics["gripper_release_reason"] = f"release check unavailable: {error}"
        return metrics


def evaluate_scene_task_success(
    scene: Any,
    bridge: Any | None = None,
    env_module: Any | None = None,
) -> dict[str, Any]:
    """Evaluate placement and, during a run, the required release/retreat state."""
    evaluator = getattr(scene, "evaluate_task_success", None)
    if not callable(evaluator):
        LOGGER.error("[Task Success] environment has no success evaluator")
        return {
            "success": False,
            "reason": "environment does not expose evaluate_task_success()",
        }
    try:
        metrics = evaluator()
        if not isinstance(metrics, dict):
            raise TypeError(
                "evaluate_task_success() must return a dictionary, "
                f"received {type(metrics).__name__}"
            )
        result = dict(metrics)
        result["success"] = bool(result.get("success", False))
        if bridge is not None and env_module is not None:
            placement_success = bool(result.get("success", False))
            release_metrics = evaluate_gripper_release_state(
                scene,
                bridge,
                env_module,
            )
            result.update(release_metrics)
            result["placement_success"] = placement_success
            result["post_release_stability_ok"] = bool(
                result.get("motion_stable_ok", True)
            )
            result["success"] = bool(
                placement_success and release_metrics["gripper_release_ok"]
            )
            if result["success"]:
                result["reason"] = (
                    "target bowl is resting on the plate and gripper is released and clear"
                )
            elif placement_success:
                result["reason"] = (
                    "bowl placement detected, but "
                    f"{release_metrics['gripper_release_reason']}"
                )
        return result
    except Exception as error:
        LOGGER.exception("[Task Success] evaluator failed")
        return {
            "success": False,
            "reason": f"success evaluator error: {error}",
        }


def confirm_scene_task_success(
    scene: Any,
    simulation_app: Any,
    bridge: Any,
    env_module: Any,
    *,
    step: int,
    samples: int,
    physics_steps: int,
) -> tuple[bool, dict[str, Any]]:
    """Confirm placement, release, retreat, and stability without a new action.

    The confirmation advances physics without requesting another OpenVLA action.
    This prevents a transient overlap or a bowl still held above the plate from
    being treated as a completed placement, while also preventing the policy
    from moving the robot away after a genuine placement.
    """
    latest_metrics: dict[str, Any] = {}
    sample_count = max(1, int(samples))
    settle_steps = max(1, int(physics_steps))
    for sample_index in range(sample_count):
        latest_metrics = evaluate_scene_task_success(scene, bridge, env_module)
        if not bool(latest_metrics.get("success", False)):
            return False, latest_metrics
        if sample_index >= sample_count - 1:
            continue
        for _ in range(settle_steps):
            if not simulation_app.is_running():
                return False, {
                    "success": False,
                    "reason": "simulation closed during success confirmation",
                }
            scene.world.step(render=True)
    LOGGER.info(
        "[Task Success] confirmed early terminal state at step=%d samples=%d "
        "reason=%s",
        int(step),
        sample_count,
        latest_metrics.get("reason", "task evaluator passed"),
    )
    return True, latest_metrics


class ScaleAwareGraspCompensator:
    """Apply a small geometry-derived approach correction at grasp time.

    The correction is deliberately based on the target bowl's current world
    AABB, not on a hard-coded world coordinate and not on the plate/bowl scale
    ratio.  For a uniformly scaled asset, the vertical correction is half of
    the difference between the reference and current bowl heights.  A smaller
    bowl therefore moves the EE target upward; a larger bowl moves it downward.

    This changes only the EE target during a configured close window.  It does
    not attach the bowl, teleport it, or feed the bowl coordinate to OpenVLA.
    The option is disabled unless ``--scale-aware-grasp`` is supplied.
    """

    def __init__(self, scene: Any, args: argparse.Namespace) -> None:
        self.scene = scene
        self.args = args
        self.object_key = "target_bowl"
        object_cfg = scene.config.get("objects", {}).get(self.object_key, {})
        scale = np.asarray(object_cfg.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
        if scale.size != 3 or not np.all(np.isfinite(scale)) or np.any(scale <= 0.0):
            raise ValueError(f"invalid target_bowl scale in YAML: {scale.tolist()}")
        self.current_scale_z = float(scale[2])
        self.reference_scale_z = float(args.grasp_reference_scale)
        self.gain = float(args.grasp_correction_gain)
        self.max_correction = float(args.grasp_max_correction_m)
        self._logged = False

    def _current_aabb(self) -> tuple[np.ndarray, np.ndarray]:
        from pxr import Usd, UsdGeom

        root_path = getattr(self.scene, "object_root_paths", {}).get(self.object_key)
        if not root_path:
            raise RuntimeError("target_bowl USD root path is unavailable")
        prim = self.scene.stage.GetPrimAtPath(root_path)
        if not prim.IsValid():
            raise RuntimeError(f"target_bowl USD root is invalid: {root_path}")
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

    def correction(self) -> float:
        minimum, maximum = self._current_aabb()
        current_height = float(maximum[2] - minimum[2])
        if not np.isfinite(current_height) or current_height <= 1e-6:
            raise RuntimeError(f"target_bowl AABB height is invalid: {current_height}")

        reference_height = current_height * self.reference_scale_z / self.current_scale_z
        delta_z = 0.5 * (reference_height - current_height) * self.gain
        delta_z = float(np.clip(delta_z, -self.max_correction, self.max_correction))

        if not self._logged:
            LOGGER.info(
                "[Scale Grasp] object=%s current_scale_z=%.4f reference_scale_z=%.4f "
                "current_height=%.5f reference_height=%.5f correction_dz=%.5f "
                "plate_scale_is_not_used_for_grasp=%s",
                self.object_key,
                self.current_scale_z,
                self.reference_scale_z,
                current_height,
                reference_height,
                delta_z,
                True,
            )
            self._logged = True
        return delta_z

    def back_direction(
        self,
        pose: Pose,
        previous_position: np.ndarray | None,
    ) -> np.ndarray:
        if self.args.grasp_approach_mode == "world_up":
            return np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
        if previous_position is not None:
            approach = np.asarray(pose.position, dtype=np.float64).reshape(3) - np.asarray(
                previous_position, dtype=np.float64
            ).reshape(3)
            norm = float(np.linalg.norm(approach))
            if norm > 1e-5:
                # The replay delta points into the object during the final
                # approach; the correction must move opposite that delta.
                return -approach / norm
        LOGGER.warning(
            "[Scale Grasp] recorded approach vector unavailable; falling back to world +Z"
        )
        return np.asarray([0.0, 0.0, 1.0], dtype=np.float64)

    def apply(self, pose: Pose, back_direction: np.ndarray) -> Pose:
        position = np.asarray(pose.position, dtype=np.float64).reshape(3).copy()
        direction = np.asarray(back_direction, dtype=np.float64).reshape(3)
        direction_norm = float(np.linalg.norm(direction))
        if direction_norm <= 1e-8:
            raise ValueError("grasp correction direction has zero length")
        position += direction / direction_norm * self.correction()
        return Pose(position=position, rotation=np.asarray(pose.rotation, dtype=np.float64).reshape(3, 3).copy())


def load_replay_initial_ee(
    path: Path, quat_order: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Load the first LIBERO EEF pose for optional Isaac initial alignment."""
    path = path.expanduser().resolve()
    with np.load(path, allow_pickle=False) as data:
        required = {"eef_pos", "eef_quat"}
        missing = sorted(required.difference(data.files))
        if missing:
            raise ValueError(
                "--align-initial-ee requires replay NPZ fields "
                f"{sorted(required)}; missing {missing}"
            )
        position = np.asarray(data["eef_pos"], dtype=np.float64)
        quaternion = np.asarray(data["eef_quat"], dtype=np.float64)
        gripper = (
            np.asarray(data["gripper_qpos"], dtype=np.float64)
            if "gripper_qpos" in data.files
            else None
        )

    if position.ndim != 2 or position.shape[1] != 3 or position.shape[0] == 0:
        raise ValueError(f"eef_pos must have shape [N,3], got {position.shape}")
    if quaternion.ndim != 2 or quaternion.shape[1] != 4 or quaternion.shape[0] == 0:
        raise ValueError(f"eef_quat must have shape [N,4], got {quaternion.shape}")
    if position.shape[0] != quaternion.shape[0]:
        raise ValueError("eef_pos and eef_quat have different episode lengths")
    if not np.all(np.isfinite(position[0])) or not np.all(np.isfinite(quaternion[0])):
        raise ValueError("first LIBERO EEF pose contains non-finite values")

    q = quaternion[0].copy()
    if quat_order == "xyzw":
        q = np.asarray([q[3], q[0], q[1], q[2]], dtype=np.float64)
    q_norm = float(np.linalg.norm(q))
    if q_norm <= 1e-12:
        raise ValueError("first LIBERO EEF quaternion has zero norm")
    q /= q_norm
    first_gripper = None
    if gripper is not None:
        if gripper.ndim != 2 or gripper.shape[0] != position.shape[0]:
            raise ValueError(f"gripper_qpos has incompatible shape {gripper.shape}")
        first_gripper = gripper[0].copy()
    return position[0].copy(), q, first_gripper


def load_replay_eef_poses(
    path: Path, quat_order: str
) -> tuple[np.ndarray, np.ndarray]:
    """Load the complete recorded LIBERO EEF trajectory for pose replay."""
    path = path.expanduser().resolve()
    with np.load(path, allow_pickle=False) as data:
        required = {"eef_pos", "eef_quat"}
        missing = sorted(required.difference(data.files))
        if missing:
            raise ValueError(
                "--replay-reference libero_eef_pose requires NPZ fields "
                f"{sorted(required)}; missing {missing}"
            )
        positions = np.asarray(data["eef_pos"], dtype=np.float64)
        quaternions = np.asarray(data["eef_quat"], dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] == 0:
        raise ValueError(f"eef_pos must have shape [N,3], got {positions.shape}")
    if quaternions.ndim != 2 or quaternions.shape[1] != 4:
        raise ValueError(f"eef_quat must have shape [N,4], got {quaternions.shape}")
    if positions.shape[0] != quaternions.shape[0]:
        raise ValueError("eef_pos and eef_quat have different episode lengths")
    if not np.all(np.isfinite(positions)) or not np.all(np.isfinite(quaternions)):
        raise ValueError("recorded LIBERO EEF trajectory contains non-finite values")
    if quat_order == "xyzw":
        quaternions = quaternions[:, [3, 0, 1, 2]]
    norms = np.linalg.norm(quaternions, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("recorded LIBERO EEF trajectory contains zero quaternions")
    return positions, quaternions / norms


def load_environment_module(env_script: Path, config: Path, task_id: int):
    """Import the user's environment loader without executing its viewer main."""
    env_script = env_script.expanduser().resolve()
    if not env_script.is_file():
        raise FileNotFoundError(f"environment script not found: {env_script}")

    requested_config = config.expanduser().resolve()
    config_candidates = [
        requested_config,
        env_script.parent / requested_config.name,
        env_script.parent / "config" / requested_config.name,
        HERE.parent / requested_config.name,
        HERE.parent / "config" / requested_config.name,
    ]
    config = next((candidate for candidate in config_candidates if candidate.is_file()), None)
    if config is None:
        tried = "\n  ".join(str(candidate) for candidate in config_candidates)
        raise FileNotFoundError(
            f"environment YAML not found; tried:\n  {tried}"
        )
    if config != requested_config:
        LOGGER.warning(
            "[Config] requested YAML was not found; using fallback: %s",
            config,
        )

    module_name = "libero_spatial_env_for_openvla"
    spec = importlib.util.spec_from_file_location(module_name, env_script)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load environment script: {env_script}")

    saved_argv = sys.argv[:]
    sys.argv = [str(env_script), "--config", str(config), "--task-id", str(task_id)]
    try:
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    finally:
        sys.argv = saved_argv
    return module


class OpenVLAClient:
    def __init__(
        self,
        base_url: str,
        timeout_s: float,
        policy_crop: dict[str, Any] | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.policy_crop = (
            dict(policy_crop) if isinstance(policy_crop, dict) else None
        )
        if self.policy_crop is not None:
            LOGGER.info(
                "[OpenVLA Observation] request crop=%s; raw camera RGB remains "
                "available in the camera preview",
                self.policy_crop,
            )

    def health(self) -> dict[str, Any]:
        with urllib.request.urlopen(self.base_url + "/health", timeout=self.timeout_s) as response:
            return json.loads(response.read().decode("utf-8"))

    def predict(self, rgb: np.ndarray, instruction: str) -> tuple[np.ndarray, np.ndarray]:
        import cv2

        total_start = time.perf_counter()
        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError(f"expected RGB image HxWx3, got {rgb.shape}")
        ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError("could not encode Isaac RGB frame as PNG")
        encode_ms = 1000.0 * (time.perf_counter() - total_start)
        request_payload: dict[str, Any] = {
            "instruction": instruction,
            "image_base64": base64.b64encode(encoded.tobytes()).decode("ascii"),
        }
        if self.policy_crop is not None:
            request_payload["policy_crop"] = self.policy_crop
        payload = json.dumps(request_payload).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + "/predict",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            request_start = time.perf_counter()
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                result = json.loads(response.read().decode("utf-8"))
            request_ms = 1000.0 * (time.perf_counter() - request_start)
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenVLA server HTTP {error.code}: {detail}") from error
        action = np.asarray(result.get("action"), dtype=np.float64).reshape(-1)
        if not bool(result.get("ok")) or action.size != 7:
            raise RuntimeError(f"invalid OpenVLA response: {result}")
        if self.policy_crop is not None and not bool(
            result.get("policy_crop_applied")
        ):
            raise RuntimeError(
                "OpenVLA server did not apply the requested policy_crop; "
                "restart the updated openvla_server.py"
            )
        processed_b64 = result.get("openvla_rgb_base64")
        if not isinstance(processed_b64, str) or not processed_b64:
            raise RuntimeError(
                "OpenVLA server did not return openvla_rgb_base64; restart the "
                "updated openvla_server.py before using the policy-input preview"
            )
        try:
            processed_bytes = base64.b64decode(processed_b64, validate=True)
        except (ValueError, TypeError) as error:
            raise RuntimeError("OpenVLA server returned invalid policy RGB base64") from error
        processed_bgr = cv2.imdecode(
            np.frombuffer(processed_bytes, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if processed_bgr is None or processed_bgr.ndim != 3:
            raise RuntimeError("OpenVLA server returned an unreadable policy RGB image")
        processed_rgb = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)
        total_ms = 1000.0 * (time.perf_counter() - total_start)
        LOGGER.info(
            "[OpenVLA Timing] encode_ms=%.1f http_infer_ms=%.1f total_ms=%.1f "
            "input_shape=%s policy_shape=%s",
            encode_ms,
            request_ms,
            total_ms,
            tuple(rgb.shape),
            tuple(processed_rgb.shape),
        )
        return action, np.asarray(processed_rgb, dtype=np.uint8)


class EpisodeRecorder:
    """Persist the two RGB contracts used by one OpenVLA episode.

    ``raw_rgb.mp4`` is the RGB frame returned by the Isaac camera after the
    environment's explicit image-orientation contract.  ``openvla_rgb.mp4``
    is the exact processed RGB image returned by the inference server and
    shown in the OpenVLA preview window.  The recorder never feeds a modified
    image back into the policy; it is an observation/audit path only.
    """

    def __init__(
        self,
        root: Path,
        camera_cfg: dict[str, Any],
        task_id: int,
        instruction: str,
        episode_id: str | None,
        capture_every_n_steps: int,
        camera_metadata: dict[str, Any] | None,
    ) -> None:
        import cv2

        self.cv2 = cv2
        self.root = root.expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.task_id = int(task_id)
        self.instruction = str(instruction)
        self.episode_id = episode_id
        self.capture_every_n_steps = max(1, int(capture_every_n_steps))
        self.camera_cfg = dict(camera_cfg)
        configured_range = self.camera_cfg.get("depth_display_range_m", [0.07, 0.50])
        self.depth_min_m = float(configured_range[0])
        self.depth_max_m = float(configured_range[1])
        if self.depth_max_m <= self.depth_min_m:
            self.depth_min_m, self.depth_max_m = 0.07, 0.50
        self.camera_metadata = camera_metadata or {}
        self.started_at = time.time()
        self._writers: dict[str, Any] = {}
        self._sizes: dict[str, tuple[int, int]] = {}
        self._first_frames: dict[str, np.ndarray] = {}
        self._last_frames: dict[str, np.ndarray] = {}
        self.frame_counts: dict[str, int] = {
            "raw_rgb": 0,
            "openvla_rgb": 0,
            "depth_preview": 0,
        }
        self._finalized = False

        self.metadata: dict[str, Any] = {
            "task_id": self.task_id,
            "episode_id": self.episode_id,
            "instruction": self.instruction,
            "capture_every_n_steps": self.capture_every_n_steps,
            "camera": self.camera_metadata,
            "files": {
                "raw_rgb": "raw_rgb.mp4",
                "openvla_rgb": "openvla_rgb.mp4",
                "depth_preview": "depth_preview.mp4",
            },
        }

    @staticmethod
    def _rgb_uint8(frame: np.ndarray) -> np.ndarray:
        array = np.asarray(frame)
        if array.ndim == 4:
            array = array[0]
        if array.ndim != 3 or array.shape[-1] < 3:
            raise ValueError(f"expected RGB HxWx3, got {array.shape}")
        array = array[..., :3]
        if array.dtype != np.uint8:
            array = np.asarray(np.clip(array, 0.0, 255.0), dtype=np.uint8)
        return np.ascontiguousarray(array)

    def _depth_bgr(self, depth: np.ndarray | None) -> np.ndarray | None:
        if depth is None:
            return None
        array = np.asarray(depth)
        if array.ndim == 3:
            array = array[..., 0]
        if array.ndim != 2:
            raise ValueError(f"expected depth HxW or HxWx1, got {array.shape}")
        valid = np.isfinite(array) & (array > 0.0)
        normalized = (array.astype(np.float32) - self.depth_min_m) / (
            self.depth_max_m - self.depth_min_m
        )
        normalized = np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=0.0)
        normalized = np.clip(normalized, 0.0, 1.0)
        gray = np.asarray(np.round(normalized * 255.0), dtype=np.uint8)
        gray[~valid] = 0
        colored = self.cv2.applyColorMap(gray, self.cv2.COLORMAP_TURBO)
        colored[~valid] = 0
        return np.ascontiguousarray(colored)

    def _writer_for(self, name: str, frame_bgr: np.ndarray) -> Any:
        height, width = frame_bgr.shape[:2]
        size = (int(width), int(height))
        writer = self._writers.get(name)
        if writer is not None:
            if self._sizes[name] != size:
                raise RuntimeError(
                    f"capture frame size changed for {name}: "
                    f"{self._sizes[name]} -> {size}"
                )
            return writer

        path = self.root / f"{name}.mp4"
        fourcc = self.cv2.VideoWriter_fourcc(*"mp4v")
        writer = self.cv2.VideoWriter(str(path), fourcc, 30.0, size)
        if not writer.isOpened():
            raise RuntimeError(f"could not open capture video writer: {path}")
        self._writers[name] = writer
        self._sizes[name] = size
        return writer

    def _write(self, name: str, frame_rgb_or_bgr: np.ndarray, *, is_rgb: bool) -> None:
        frame = np.asarray(frame_rgb_or_bgr)
        if is_rgb:
            frame = self._rgb_uint8(frame)
            frame_bgr = self.cv2.cvtColor(frame, self.cv2.COLOR_RGB2BGR)
        else:
            frame_bgr = np.asarray(frame, dtype=np.uint8)
            if frame_bgr.ndim != 3 or frame_bgr.shape[-1] != 3:
                raise ValueError(f"expected BGR HxWx3, got {frame_bgr.shape}")
            frame_bgr = np.ascontiguousarray(frame_bgr)

        self._writer_for(name, frame_bgr).write(frame_bgr)
        self.frame_counts[name] += 1
        if name not in self._first_frames:
            self._first_frames[name] = frame_bgr.copy()
        self._last_frames[name] = frame_bgr.copy()

    def capture_raw(
        self,
        rgb: np.ndarray,
        depth: np.ndarray | None,
        policy_step: int,
    ) -> None:
        if int(policy_step) % self.capture_every_n_steps != 0:
            return
        self._write("raw_rgb", rgb, is_rgb=True)
        depth_bgr = self._depth_bgr(depth)
        if depth_bgr is not None:
            self._write("depth_preview", depth_bgr, is_rgb=False)

    def capture_policy(self, rgb: np.ndarray, policy_step: int) -> None:
        if int(policy_step) % self.capture_every_n_steps != 0:
            return
        self._write("openvla_rgb", rgb, is_rgb=True)

    @staticmethod
    def _json_safe(value: Any) -> Any:
        if isinstance(value, dict):
            return {str(key): EpisodeRecorder._json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [EpisodeRecorder._json_safe(item) for item in value]
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, (np.bool_,)):
            return bool(value)
        return value

    def finalize(self, result: dict[str, Any]) -> None:
        if self._finalized:
            return
        for writer in self._writers.values():
            writer.release()
        self._writers.clear()

        for name, frame in self._first_frames.items():
            self.cv2.imwrite(str(self.root / f"{name}_first.png"), frame)
        for name, frame in self._last_frames.items():
            self.cv2.imwrite(str(self.root / f"{name}_last.png"), frame)

        self.metadata.update(
            {
                "finished_at": time.time(),
                "duration_s": time.time() - self.started_at,
                "frame_counts": dict(self.frame_counts),
                "result": self._json_safe(result),
            }
        )
        with (self.root / "episode_result.json").open("w", encoding="utf-8") as file:
            json.dump(self._json_safe(self.metadata), file, indent=2, ensure_ascii=False)
        self._finalized = True

    def close(self) -> None:
        if self._finalized:
            return
        for writer in self._writers.values():
            writer.release()
        self._writers.clear()


class OpenCVPreview:
    """Display camera RGB, exact policy RGB, and depth without altering inputs."""

    def __init__(self, camera_cfg: dict[str, Any], args: argparse.Namespace):
        import cv2

        self.cv2 = cv2
        configured_depth_range = camera_cfg.get("depth_display_range_m", [0.07, 3.0])
        if len(configured_depth_range) != 2:
            raise ValueError("camera.depth_display_range_m must contain [min_m, max_m]")
        self.depth_min_m = float(
            configured_depth_range[0] if args.depth_min_m is None else args.depth_min_m
        )
        self.depth_max_m = float(
            configured_depth_range[1] if args.depth_max_m is None else args.depth_max_m
        )
        if self.depth_max_m <= self.depth_min_m:
            raise ValueError("--depth-max-m must be greater than --depth-min-m")

        configured_size = camera_cfg.get("display_size", [640, 360])
        size = args.display_size or configured_size
        if len(size) != 2:
            raise ValueError("camera.display_size must contain [width, height]")
        self.display_width = int(size[0])
        self.display_height = int(size[1])
        if self.display_width <= 0 or self.display_height <= 0:
            raise ValueError("display width and height must be positive")

        configured_rgb_pos = camera_cfg.get("window_position", [0, 0])
        rgb_pos = args.rgb_window_position or configured_rgb_pos
        if len(rgb_pos) != 2:
            raise ValueError("camera.window_position must contain [x, y]")

        configured_depth_pos = camera_cfg.get(
            "depth_window_position",
            [int(rgb_pos[0]), int(rgb_pos[1]) + self.display_height + 30],
        )
        depth_pos = args.depth_window_position or configured_depth_pos
        if len(depth_pos) != 2:
            raise ValueError("camera.depth_window_position must contain [x, y]")

        configured_policy_size = camera_cfg.get(
            "openvla_display_size",
            [self.display_height, self.display_height],
        )
        policy_size = args.openvla_display_size or configured_policy_size
        if len(policy_size) != 2:
            raise ValueError("camera.openvla_display_size must contain [width, height]")
        self.policy_display_width = int(policy_size[0])
        self.policy_display_height = int(policy_size[1])
        if self.policy_display_width <= 0 or self.policy_display_height <= 0:
            raise ValueError("OpenVLA display width and height must be positive")

        configured_policy_pos = camera_cfg.get(
            "openvla_window_position",
            [int(rgb_pos[0]) + self.display_width + 20, int(rgb_pos[1])],
        )
        policy_pos = args.openvla_window_position or configured_policy_pos
        if len(policy_pos) != 2:
            raise ValueError("camera.openvla_window_position must contain [x, y]")

        profile_label = str(camera_cfg.get("profile", "unknown"))
        self.rgb_window = f"AGENTVIEW RGB - camera [{profile_label}]"
        self.policy_window = f"OpenVLA RGB - sent [{profile_label}]"
        self.depth_window = f"AGENTVIEW Depth - preview [{profile_label}]"
        try:
            self.cv2.namedWindow(self.rgb_window, self.cv2.WINDOW_NORMAL)
            self.cv2.namedWindow(self.policy_window, self.cv2.WINDOW_NORMAL)
            self.cv2.namedWindow(self.depth_window, self.cv2.WINDOW_NORMAL)
            self.cv2.resizeWindow(self.rgb_window, self.display_width, self.display_height)
            self.cv2.resizeWindow(
                self.policy_window,
                self.policy_display_width,
                self.policy_display_height,
            )
            self.cv2.resizeWindow(self.depth_window, self.display_width, self.display_height)
            self.cv2.moveWindow(self.rgb_window, int(rgb_pos[0]), int(rgb_pos[1]))
            self.cv2.moveWindow(self.policy_window, int(policy_pos[0]), int(policy_pos[1]))
            self.cv2.moveWindow(self.depth_window, int(depth_pos[0]), int(depth_pos[1]))
        except self.cv2.error as error:
            raise RuntimeError(
                "OpenCV GUI could not be created. Use --no-cv-display in a headless session."
            ) from error

        LOGGER.info(
            "[CV2] camera RGB=%s; OpenVLA RGB=%s; depth=%s; camera size=%sx%s; "
            "camera position=%s; OpenVLA position=%s; depth position=%s",
            self.rgb_window,
            self.policy_window,
            self.depth_window,
            self.display_width,
            self.display_height,
            [int(rgb_pos[0]), int(rgb_pos[1])],
            [int(policy_pos[0]), int(policy_pos[1])],
            [int(depth_pos[0]), int(depth_pos[1])],
        )
        LOGGER.info(
            "[CV2] camera RGB is the original Isaac frame; OpenVLA RGB is the "
            "lossless preprocessed image returned by the server before tensorization"
        )
        LOGGER.info("[CV2] depth is preview-only; the current OpenVLA server receives RGB only")

    def _depth_to_bgr(self, depth: np.ndarray | None) -> np.ndarray:
        if depth is None:
            return np.zeros((self.display_height, self.display_width, 3), dtype=np.uint8)

        depth = np.asarray(depth)
        if depth.ndim == 3:
            depth = depth[..., 0]
        if depth.ndim != 2:
            raise ValueError(f"expected depth HxW or HxWx1, got {depth.shape}")

        valid = np.isfinite(depth) & (depth > 0.0)
        normalized = (depth.astype(np.float32) - self.depth_min_m) / (
            self.depth_max_m - self.depth_min_m
        )
        normalized = np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=0.0)
        normalized = np.clip(normalized, 0.0, 1.0)
        gray = np.asarray(np.round(normalized * 255.0), dtype=np.uint8)
        gray[~valid] = 0
        colored = self.cv2.applyColorMap(gray, self.cv2.COLORMAP_TURBO)
        colored[~valid] = 0
        return colored

    def _prepare_rgb(self, rgb: np.ndarray) -> np.ndarray:
        rgb = np.asarray(rgb)
        if rgb.ndim == 4:
            rgb = rgb[0]
        if rgb.ndim != 3 or rgb.shape[-1] < 3:
            raise ValueError(f"expected RGB HxWx3, got {rgb.shape}")
        rgb = rgb[..., :3]
        if rgb.dtype != np.uint8:
            rgb = np.asarray(np.clip(rgb, 0.0, 255.0), dtype=np.uint8)
        return rgb

    def show(self, rgb: np.ndarray, depth: np.ndarray | None) -> bool:
        rgb = self._prepare_rgb(rgb)

        self.cv2.imshow(self.rgb_window, self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2BGR))
        self.cv2.imshow(self.depth_window, self._depth_to_bgr(depth))
        key = self.cv2.waitKey(1) & 0xFF
        return key not in (27, ord("q"))

    def show_policy(self, rgb: np.ndarray) -> bool:
        """Show the exact RGB image returned by the inference server."""

        rgb = self._prepare_rgb(rgb)
        self.cv2.imshow(self.policy_window, self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2BGR))
        key = self.cv2.waitKey(1) & 0xFF
        return key not in (27, ord("q"))

    def close(self) -> None:
        try:
            self.cv2.destroyWindow(self.rgb_window)
            self.cv2.destroyWindow(self.policy_window)
            self.cv2.destroyWindow(self.depth_window)
        except self.cv2.error:
            self.cv2.destroyAllWindows()


def matrix_to_quat_wxyz(matrix: np.ndarray) -> np.ndarray:
    """Convert a proper 3x3 rotation matrix to Isaac/Lula WXYZ quaternion."""
    m = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(m)):
        raise ValueError("rotation matrix contains non-finite values")
    if not np.allclose(m.T @ m, np.eye(3), atol=1e-5) or np.linalg.det(m) <= 0.0:
        raise ValueError("rotation matrix is not a proper orthonormal rotation")
    trace = float(np.trace(m))
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    # Isaac Sim motion-generation APIs use [w, x, y, z].  Passing [x, y, z, w]
    # here turns the identity pose into a 180-degree rotation and can make IK
    # return a completely different arm configuration.
    quaternion = np.asarray([w, x, y, z], dtype=np.float64)
    return quaternion / np.linalg.norm(quaternion)


def interpolate_pose(start: Pose, target: Pose, alpha: float) -> Pose:
    """Interpolate an absolute replay target without changing its frame.

    LIBERO pose replay is still absolute and is still solved by Lula.  This
    helper only prevents a large recorded pose jump from being sent as one
    instantaneous joint target to Isaac's position controller.
    """
    alpha = float(np.clip(alpha, 0.0, 1.0))
    start_position = np.asarray(start.position, dtype=np.float64).reshape(3)
    target_position = np.asarray(target.position, dtype=np.float64).reshape(3)
    blended_rotation = (
        (1.0 - alpha) * np.asarray(start.rotation, dtype=np.float64).reshape(3, 3)
        + alpha * np.asarray(target.rotation, dtype=np.float64).reshape(3, 3)
    )
    u, _, vh = np.linalg.svd(blended_rotation)
    rotation = u @ vh
    if np.linalg.det(rotation) < 0.0:
        u[:, -1] *= -1.0
        rotation = u @ vh
    return Pose(
        position=(1.0 - alpha) * start_position + alpha * target_position,
        rotation=rotation,
    )


class IsaacFrankaBridge:
    """Isaac/USD pose access, Lula IK, and Franka articulation commands."""

    def __init__(self, scene: Any, args: argparse.Namespace):
        from isaacsim.core.utils.types import ArticulationAction
        from pxr import Usd, UsdGeom

        self.scene = scene
        self.args = args
        self.Usd = Usd
        self.UsdGeom = UsdGeom
        self.ArticulationAction = ArticulationAction
        self.robot = scene.robot
        self.stage = scene.stage
        if self.robot is None or self.stage is None:
            raise RuntimeError("scene must be built before creating IsaacFrankaBridge")

        # Scene-height calibration belongs in the environment loader. The
        # calibrated environment moves the imported fixed scene and movable
        # objects to the LIBERO support height, so the recorded LIBERO EEF
        # trajectory can be passed to Lula IK without an artificial Z shift.
        configured_offset = (
            scene.config.get("libero_reference", {})
            .get("libero_to_isaac_world_offset_m")
        )
        if args.libero_world_offset_m is not None:
            world_offset = np.asarray(args.libero_world_offset_m, dtype=np.float64)
            offset_source = "command_line"
        elif configured_offset is not None:
            world_offset = np.asarray(configured_offset, dtype=np.float64)
            offset_source = "yaml"
        else:
            # Identity is intentional. A nonzero hard-coded EEF offset makes
            # the gripper hover above the bowl. If another scene needs a
            # translation, configure it explicitly or calibrate the scene.
            world_offset = np.zeros(3, dtype=np.float64)
            offset_source = "identity"
        if world_offset.shape != (3,) or not np.all(np.isfinite(world_offset)):
            raise ValueError(
                "libero_to_isaac_world_offset_m must contain three finite values"
            )
        self.libero_world_offset = world_offset.copy()
        LOGGER.info(
            "[World Calibration] LIBERO->Isaac translation=%s m source=%s "
            "(absolute libero_eef_pose replay only)",
            np.round(self.libero_world_offset, 6).tolist(),
            offset_source,
        )

        LOGGER.info(
            "[Replay Target Alignment] measured target-bowl settle pose is "
            "diagnostic-only; recorded LIBERO EEF targets are unchanged"
        )

        self.ee_prim_path = self._resolve_ee_prim_path(args.ee_prim_path)
        self.kinematics = self._create_lula_solver()
        LOGGER.info(
            "EE control pose source: ArticulationKinematicsSolver frame=%s",
            args.ee_frame,
        )
        self._configure_robot_base()
        self._configure_franka_command_layout()
        self._apply_ik_seed(args.ik_seed)
        # Keep the measured fixed transform between the visible USD hand and
        # Lula's control frame.  LIBERO's robot0_eef pose is represented by
        # the visible Panda hand in the default contract, so this transform
        # must be composed into every absolute replay target.
        self._right_from_hand = self._calibrate_hand_to_lula_transform()
        self.libero_eef_frame = str(
            args.libero_eef_frame
            or scene.config.get("robot", {}).get("libero_eef_frame", "right_gripper")
        )
        if self.libero_eef_frame not in {"panda_hand", "right_gripper"}:
            raise ValueError(
                "robot.libero_eef_frame must be 'panda_hand' or 'right_gripper', "
                f"got {self.libero_eef_frame!r}"
            )
        # LIBERO and the Isaac USD use the same world translation axes here,
        # but their tool-frame bases can differ by a fixed local rotation.
        self._libero_to_right_rotation = np.eye(3, dtype=np.float64)
        self._libero_right_rotation_calibrated = False
        self._libero_to_hand_rotation = np.eye(3, dtype=np.float64)
        self._libero_hand_rotation_calibrated = False
        self._ik_mapping_logged = False
        self._last_successful_ik_rotation: np.ndarray | None = None
        self.last_gripper = 1.0
        if self.libero_eef_frame == "right_gripper":
            LOGGER.info(
                "[Frame Contract] libero_eef=right_gripper -> %s; "
                "no hand-to-tool translation is applied",
                args.ee_frame,
            )
        else:
            LOGGER.warning(
                "[Frame Contract] libero_eef=panda_hand -> %s; applying "
                "hand_to_lula_translation=%s. Use right_gripper for official "
                "LIBERO robot0_eef_pos/gripper0_grip_site recordings.",
                args.ee_frame,
                np.round(self._right_from_hand[:3, 3], 6).tolist(),
            )

        self.adapter = IsaacAdapter(
            get_ee_pose_fn=self.get_current_ee_pose,
            solve_ik_fn=self.solve_ik,
            apply_joint_command_fn=self.apply_joint_command,
            set_gripper_fn=self.set_gripper,
            rotation_delta_is_body_frame=args.rotation_frame == "body",
            ee_frame_name=args.ee_frame,
            max_translation_step_m=args.max_translation_step_m,
            max_rotation_step_rad=args.max_rotation_step_rad,
            max_episode_translation_m=args.max_episode_translation_m,
            workspace_bounds=args.workspace_bounds,
        )

    @staticmethod
    def _pose_matrix(position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
        matrix[:3, 3] = np.asarray(position, dtype=np.float64).reshape(3)
        return matrix

    @staticmethod
    def _matrix_pose(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        matrix = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
        return matrix[:3, 3].copy(), matrix[:3, :3].copy()

    def _calibrate_hand_to_lula_transform(self) -> np.ndarray:
        """Compute T_right_gripper_from_panda_hand in the world frame."""
        hand_position, hand_rotation = self._world_pose_from_prim(self.ee_prim_path)
        right_position, right_rotation = self.kinematics.compute_end_effector_pose()
        world_from_hand = self._pose_matrix(hand_position, hand_rotation)
        world_from_right = self._pose_matrix(right_position, right_rotation)
        right_from_hand = np.linalg.inv(world_from_hand) @ world_from_right
        offset_position, offset_rotation = self._matrix_pose(right_from_hand)
        LOGGER.info(
            "[EE Frame Diagnostic] visible_pose=panda_hand; lula_pose=%s; "
            "right_from_hand_translation=%s",
            self.args.ee_frame,
            np.round(offset_position, 6).tolist(),
        )
        LOGGER.info(
            "[EE Frame Diagnostic] right_from_hand_rotation=%s; "
            "LIBERO EEF targets will be transformed to lula_pose",
            np.round(offset_rotation, 6).tolist(),
        )
        return right_from_hand

    def _calibrate_libero_eef_rotation(self, libero_rotation: np.ndarray) -> None:
        """Calibrate the selected LIBERO EEF basis as a fixed local rotation.

        The position transform is handled separately by
        ``_libero_target_pose_to_right``.  Keeping this rotation as a local
        right-multiplication preserves the LIBERO world axes and avoids the
        old behavior that silently calibrated the raw LIBERO pose directly to
        Lula's current pose while dropping the hand-to-tool translation.
        """
        libero_rotation = np.asarray(libero_rotation, dtype=np.float64).reshape(3, 3)
        if self.libero_eef_frame == "right_gripper":
            _, current_rotation = self.kinematics.compute_end_effector_pose()
            offset = libero_rotation.T @ np.asarray(current_rotation, dtype=np.float64)
        else:
            _, current_rotation = self._world_pose_from_prim(self.ee_prim_path)
            offset = libero_rotation.T @ np.asarray(current_rotation, dtype=np.float64)
        # Project numerical noise back onto SO(3) and reject reflections.
        u, _, vh = np.linalg.svd(offset)
        offset = u @ vh
        if np.linalg.det(offset) < 0.0:
            u[:, -1] *= -1.0
            offset = u @ vh
        if self.libero_eef_frame == "right_gripper":
            self._libero_to_right_rotation = offset
            self._libero_right_rotation_calibrated = True
        else:
            self._libero_to_hand_rotation = offset
            self._libero_hand_rotation_calibrated = True
        LOGGER.info(
            "[EEF Frame Calibration] LIBERO->%s local basis rotation=%s",
            self.libero_eef_frame,
            np.round(offset, 6).tolist(),
        )

    def _libero_target_pose_to_right(
        self,
        position: np.ndarray,
        rotation: np.ndarray,
        *,
        apply_world_offset: bool = True,
    ) -> Pose:
        """Convert a recorded LIBERO EEF pose into Lula right_gripper pose.

        Official LIBERO contract:

            robot0_eef_pos == gripper0_grip_site == Lula right_gripper

        Therefore, in ``right_gripper`` mode the recorded position already
        names Lula's control frame and no 10 cm panda_hand-to-tool translation
        is applied. ``panda_hand`` mode is retained only for recordings that
        explicitly stored the visible Panda hand link instead.
        """
        position = np.asarray(position, dtype=np.float64).reshape(3)
        rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
        # This conversion is used for absolute LIBERO EEF-pose replay and for
        # the optional online initial-pose alignment. Do not apply this
        # calibration to OpenVLA delta actions; those are handled by
        # IsaacAdapter.step(). The online alignment must also preserve the
        # recorded native-LIBERO observation pose, so its caller can disable
        # the replay-only offset explicitly.
        if apply_world_offset:
            position = position + self.libero_world_offset
        if self.libero_eef_frame == "right_gripper":
            if not self._libero_right_rotation_calibrated:
                LOGGER.warning(
                    "[EEF Frame Calibration] no LIBERO right_gripper reference supplied; "
                    "using identity local rotation"
                )
            return Pose(
                position=position,
                rotation=rotation @ self._libero_to_right_rotation,
            )

        if not self._libero_hand_rotation_calibrated:
            LOGGER.warning(
                "[EEF Frame Calibration] no LIBERO panda_hand reference supplied; "
                "using identity local rotation"
            )
        hand_rotation = rotation @ self._libero_to_hand_rotation
        return compose_pose(
            Pose(position=position, rotation=hand_rotation),
            Pose(
                position=self._right_from_hand[:3, 3],
                rotation=self._right_from_hand[:3, :3],
            ),
        )

    def _configure_franka_command_layout(self) -> None:
        """Configure the standard 9-DOF Franka command layout.

        Isaac Sim 6.0.1's ``isaacsim.core.api`` articulation wrapper used by
        this scene does not expose ``get_joint_names()``.  The imported
        ``FrankaPanda/franka.usd`` articulation has nine DOFs: seven arm
        joints followed by two finger joints.  The arm mapping itself is not
        guessed here: ``ArticulationKinematicsSolver`` returns an
        ``ArticulationAction`` that already contains the robot-side mapping.
        """
        positions = self.robot.get_joint_positions()
        if positions is None:
            raise RuntimeError("Franka joint positions are unavailable")
        positions = np.asarray(positions, dtype=np.float64).reshape(-1)
        if positions.size < 9:
            raise RuntimeError(
                "Expected the standard 9-DOF Franka articulation "
                f"(7 arm + 2 fingers), got {positions.size} DOFs"
            )

        self.robot_joint_count = int(positions.size)
        self.finger_indices = [7, 8]
        LOGGER.info(
            "[Joints] articulation DOFs=%d; IK mapping source=ArticulationKinematicsSolver; "
            "finger indices=%s",
            self.robot_joint_count,
            self.finger_indices,
        )

    def _apply_ik_seed(self, seed_name: str) -> None:
        """Select the LIBERO-compatible IK branch before solving.

        ArticulationKinematicsSolver uses the current articulation joint state
        as its IK warm start.  The previous Isaac YAML pose reached a similar
        EE position through a different elbow configuration, which made the
        arm look inverted even when the Cartesian error was small.
        """
        if seed_name == "current":
            LOGGER.info("[IK Seed] keeping current Isaac joint configuration")
            return

        # LIBERO's OnTheGroundPanda.init_qpos from the official LIBERO robot
        # definition.  The two finger joints are intentionally left unchanged.
        libero_seed = np.asarray(
            [0.0, -0.161037389, 0.0, -2.44459747, 0.0, 2.22675220, np.pi / 4.0],
            dtype=np.float64,
        )
        setter = getattr(self.robot, "set_joint_positions", None)
        if not callable(setter):
            raise RuntimeError(
                "Isaac articulation does not expose set_joint_positions; "
                "cannot select the LIBERO IK branch safely"
            )
        setter(libero_seed, joint_indices=np.arange(7, dtype=np.int32))
        self.scene.world.step(render=True)
        LOGGER.info(
            "[IK Seed] LIBERO Panda default arm joints applied=%s",
            np.round(libero_seed, 6).tolist(),
        )

    def _resolve_ee_prim_path(self, requested: str) -> str:
        candidates = [requested]
        root = str(getattr(self.scene, "robot_root_path", "/World/Franka"))
        if requested.startswith("/World/Franka/"):
            candidates.extend(
                [
                    root + "/panda_hand",
                    root + "/panda_link8",
                    root + "/right_gripper",
                ]
            )
        for path in candidates:
            if self.stage.GetPrimAtPath(path).IsValid():
                LOGGER.info("EE prim: %s", path)
                return path
        raise RuntimeError(
            "EE prim was not found. Tried: " + ", ".join(candidates) +
            ". Inspect the imported Franka USD prim tree and pass --ee-prim-path."
        )

    def _create_lula_solver(self):
        from isaacsim.robot_motion.motion_generation import (
            ArticulationKinematicsSolver,
            LulaKinematicsSolver,
        )

        # This is the supported Isaac Sim Franka configuration.  The fallback
        # keeps the runner usable on installations where the convenience loader
        # is not exported by the extension.
        try:
            from isaacsim.robot_motion.motion_generation import interface_config_loader

            config = interface_config_loader.load_supported_lula_kinematics_solver_config("Franka")
            lula = LulaKinematicsSolver(**config)
        except Exception:
            from isaacsim.core.utils.extensions import get_extension_path_from_name

            extension = get_extension_path_from_name("isaacsim.robot_motion.motion_generation")
            config_dir = Path(extension) / "motion_policy_configs" / "franka"
            lula = LulaKinematicsSolver(
                robot_description_path=str(config_dir / "rmpflow" / "robot_descriptor.yaml"),
                urdf_path=str(config_dir / "lula_franka_gen.urdf"),
            )
        self.lula = lula
        LOGGER.info("Lula IK ready: ee_frame=%s", self.args.ee_frame)
        return ArticulationKinematicsSolver(self.robot, lula, self.args.ee_frame)

    def _world_pose_from_prim(self, path: str) -> tuple[np.ndarray, np.ndarray]:
        prim = self.stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise RuntimeError(f"invalid USD prim: {path}")
        transform = self.UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
            self.Usd.TimeCode.Default()
        )
        position = np.asarray(transform.ExtractTranslation(), dtype=np.float64).reshape(3)
        rotation = np.asarray(transform.ExtractRotationMatrix(), dtype=np.float64).reshape(3, 3)
        return position, rotation

    def _configure_robot_base(self) -> None:
        self._sync_lula_base_pose()

    def _sync_lula_base_pose(self) -> None:
        """Synchronize Lula's world/base transform with the USD robot root."""
        root_path = str(getattr(self.scene, "robot_root_path", "/World/Franka"))
        position, rotation = self._world_pose_from_prim(root_path)
        self.lula.set_robot_base_pose(position, matrix_to_quat_wxyz(rotation))
        if not getattr(self, "_lula_base_logged", False):
            LOGGER.info("Lula base pose: position=%s", np.round(position, 5).tolist())
            self._lula_base_logged = True

    def align_initial_ee(
        self,
        position: np.ndarray,
        quaternion_wxyz: np.ndarray,
        gripper_qpos: np.ndarray | None = None,
        settle_steps: int = 30,
        position_tolerance_m: float = 0.005,
        rotation_tolerance_deg: float = 2.0,
        apply_world_offset: bool = False,
    ) -> Pose:
        """Move Lula's right_gripper to the first LIBERO EEF pose.

        This is a setup/calibration move. It is not counted as a policy
        action. The recorded LIBERO pose is first converted into the Lula
        ``right_gripper`` frame, including the fixed hand-to-tool translation.
        The replay-only world offset is disabled by default so online policy
        observations start at the same recorded LIBERO pose.
        """
        position = np.asarray(position, dtype=np.float64).reshape(3)
        quaternion_wxyz = np.asarray(quaternion_wxyz, dtype=np.float64).reshape(4)
        q_norm = float(np.linalg.norm(quaternion_wxyz))
        if q_norm <= 1e-12:
            raise ValueError("initial alignment quaternion has zero norm")
        quaternion_wxyz = quaternion_wxyz / q_norm

        libero_target_rotation = quat_wxyz_to_matrix(quaternion_wxyz)
        # Calibrate once from the actual first LIBERO pose before solving.
        if not self._libero_hand_rotation_calibrated and not self._libero_right_rotation_calibrated:
            self._calibrate_libero_eef_rotation(libero_target_rotation)
        target_pose = self._libero_target_pose_to_right(
            position,
            libero_target_rotation,
            apply_world_offset=apply_world_offset,
        )
        target_position = target_pose.position
        target_rotation = target_pose.rotation
        # Initial alignment is an arm-pose calibration, not a gripper action.
        # Do not let the first recorded LIBERO gripper sample overwrite the
        # startup state here: in several logs that sample is already closed,
        # which made the robot visibly start closed before replay began.
        self.last_gripper = 1.0
        if gripper_qpos is not None:
            gripper_qpos = np.asarray(gripper_qpos, dtype=np.float64).reshape(-1)
            LOGGER.info(
                "[Initial EE Alignment] ignoring replay gripper_qpos=%s; "
                "alignment keeps fingers OPEN",
                np.round(gripper_qpos[:2], 6).tolist(),
            )

        # A single position-target command is not a reliable Cartesian
        # alignment in Isaac Sim.  The articulation controller may still be
        # settling, and Lula's current-state seed can change after the first
        # command.  Re-solve from the measured state while holding the same
        # Cartesian target.  This also prevents a stale joint solution from
        # leaving panda_hand several millimetres away from the LIBERO pose.
        max_steps = max(1, int(settle_steps))
        check_period = 10
        achieved = self.get_current_ee_pose()
        position_error = float("inf")
        rotation_error = float("inf")
        iterations = max(1, int(np.ceil(max_steps / check_period)))
        for iteration in range(iterations):
            action = self.solve_ik(target_position, target_rotation)
            if action is None:
                raise RuntimeError(
                    "Lula could not solve the first LIBERO EEF pose: "
                    f"position={np.round(position, 6).tolist()} "
                    f"quaternion_wxyz={np.round(quaternion_wxyz, 6).tolist()}"
                )
            self.apply_joint_command(action)
            for _ in range(min(check_period, max_steps - iteration * check_period)):
                self.scene.world.step(render=True)

            achieved = self.get_current_ee_pose()
            position_error = float(np.linalg.norm(achieved.position - target_position))
            rotation_error_matrix = target_rotation.T @ achieved.rotation
            rotation_trace = float(np.trace(rotation_error_matrix))
            rotation_error = float(
                np.arccos(np.clip((rotation_trace - 1.0) * 0.5, -1.0, 1.0))
            )
            if (
                position_error <= float(position_tolerance_m)
                and np.degrees(rotation_error) <= float(rotation_tolerance_deg)
            ):
                break
        LOGGER.info(
            "[Initial EE Alignment] libero_position=%s right_gripper_target=%s "
            "libero_target_quat_wxyz=%s isaac_right_target_quat_wxyz=%s "
            "world_offset_applied=%s",
            np.round(position, 6).tolist(),
            np.round(target_position, 6).tolist(),
            np.round(quaternion_wxyz, 6).tolist(),
            np.round(matrix_to_quat_wxyz(target_rotation), 6).tolist(),
            bool(apply_world_offset),
        )
        LOGGER.info(
            "[Initial EE Alignment] achieved_position=%s position_error=%.6f m rotation_error=%.4f deg",
            np.round(achieved.position, 6).tolist(),
            position_error,
            np.degrees(rotation_error),
        )
        right_position, _ = self.kinematics.compute_end_effector_pose()
        LOGGER.info(
            "[Initial EE Alignment] achieved_right_gripper=%s",
            np.round(right_position, 6).tolist(),
        )
        if position_error > float(position_tolerance_m) or np.degrees(rotation_error) > float(rotation_tolerance_deg):
            raise RuntimeError(
                "Initial EE alignment rejected: "
                f"position_error={position_error:.6f} m (limit {float(position_tolerance_m):.6f}), "
                f"rotation_error={np.degrees(rotation_error):.4f} deg "
                f"(limit {float(rotation_tolerance_deg):.4f})"
            )
        return achieved

    def get_current_ee_pose(self) -> Pose:
        # The adapter's canonical control frame is Lula's right_gripper.
        # panda_hand remains a visible USD prim for diagnostics, but it must
        # not be used as the action/IK pose source.
        self._sync_lula_base_pose()
        position, rotation = self.kinematics.compute_end_effector_pose()
        return Pose(
            np.asarray(position, dtype=np.float64).reshape(3),
            np.asarray(rotation, dtype=np.float64).reshape(3, 3),
        )

    def convert_libero_eef_pose(
        self, position: np.ndarray, quaternion_wxyz: np.ndarray
    ) -> Pose:
        """Convert one recorded LIBERO EEF pose into Lula right_gripper coordinates."""
        position = np.asarray(position, dtype=np.float64).reshape(3)
        quaternion_wxyz = np.asarray(quaternion_wxyz, dtype=np.float64).reshape(4)
        libero_rotation = quat_wxyz_to_matrix(quaternion_wxyz)
        if not self._libero_hand_rotation_calibrated and not self._libero_right_rotation_calibrated:
            self._calibrate_libero_eef_rotation(libero_rotation)
        return self._libero_target_pose_to_right(
            position,
            libero_rotation,
            apply_world_offset=True,
        )

    def execute_pose_target(self, target_pose: Pose, gripper: float) -> Any:
        """Solve and apply an absolute right_gripper target pose.

        This path is intentionally separate from ``IsaacAdapter.step``.  It
        is used only for LIBERO pose replay, where the recorded EEF pose is
        the reference trajectory and must not be re-integrated as a fresh
        0.05-m normalized action on every Isaac frame.
        """
        arm_action = self.solve_ik(target_pose.position, target_pose.rotation)
        self.set_gripper(gripper)
        self.apply_joint_command(arm_action)
        return arm_action

    def settle_pose_target(
        self,
        target_pose: Pose,
        *,
        position_tolerance_m: float,
        rotation_tolerance_deg: float,
        settle_steps: int,
    ) -> tuple[Pose, float, float]:
        """Drive to an absolute target while keeping the fingers open.

        This is used at a close transition for either replay or online
        execution. The target is already supplied by the action/EEF adapter;
        this method does not inspect, move, attach, or otherwise modify any
        scene object. The extra steps let Isaac's joint controller catch up to
        the same Lula target before the close command is applied.
        """
        self.set_gripper(1.0)
        achieved = self.get_current_ee_pose()
        position_error = float("inf")
        rotation_error = float("inf")
        for _ in range(max(0, int(settle_steps))):
            self.execute_pose_target(target_pose, 1.0)
            self.scene.world.step(render=True)
            achieved = self.get_current_ee_pose()
            position_error = float(np.linalg.norm(achieved.position - target_pose.position))
            relative_rotation = target_pose.rotation.T @ achieved.rotation
            rotation_trace = float(np.trace(relative_rotation))
            rotation_error = float(
                np.arccos(np.clip((rotation_trace - 1.0) * 0.5, -1.0, 1.0))
            )
            if (
                position_error <= float(position_tolerance_m)
                and np.degrees(rotation_error) <= float(rotation_tolerance_deg)
            ):
                break
        LOGGER.info(
            "[Close Approach] target=%s achieved=%s position_error=%.5f m "
            "rotation_error=%.3f deg steps=%d",
            np.round(target_pose.position, 6).tolist(),
            np.round(achieved.position, 6).tolist(),
            position_error,
            np.degrees(rotation_error),
            max(0, int(settle_steps)),
        )
        if (
            position_error > float(position_tolerance_m)
            or np.degrees(rotation_error) > float(rotation_tolerance_deg)
        ):
            raise RuntimeError(
                "close approach did not reach the action target: "
                f"position_error={position_error:.5f} m, "
                f"rotation_error={np.degrees(rotation_error):.3f} deg"
            )
        return achieved, position_error, np.degrees(rotation_error)

    def solve_ik(self, target_position: np.ndarray, target_rotation: np.ndarray) -> Any:
        # target_position/target_rotation are already expressed for Lula's
        # right_gripper frame.  Do not apply the panda_hand-to-gripper offset
        # a second time here.
        self._sync_lula_base_pose()
        target_position = np.asarray(target_position, dtype=np.float64).reshape(3)
        target_rotation = np.asarray(target_rotation, dtype=np.float64).reshape(3, 3)
        target_quaternion = matrix_to_quat_wxyz(target_rotation)
        action, success = self.kinematics.compute_inverse_kinematics(
            target_position,
            target_quaternion,
        )
        used_rotation = target_rotation.copy()
        if (
            not bool(success)
            and getattr(self.args, "ik_orientation_fallback", "current") == "current"
        ):
            # A failed orientation does not necessarily mean that the
            # position is outside the Franka workspace. Retry the same
            # Cartesian position with the current and last successful tool
            # orientations. This preserves the recorded position while
            # avoiding a discontinuous orientation-only IK failure at Tasks
            # 4, 6, and 8.
            fallback_rotations: list[tuple[str, np.ndarray]] = []
            _, current_rotation = self.kinematics.compute_end_effector_pose()
            fallback_rotations.append(
                (
                    "current",
                    np.asarray(current_rotation, dtype=np.float64).reshape(3, 3),
                )
            )
            if self._last_successful_ik_rotation is not None:
                fallback_rotations.append(
                    ("last_successful", self._last_successful_ik_rotation.copy())
                )
            for label, fallback_rotation in fallback_rotations:
                if np.allclose(fallback_rotation, target_rotation, atol=1e-7):
                    continue
                fallback_quaternion = matrix_to_quat_wxyz(fallback_rotation)
                fallback_action, fallback_success = (
                    self.kinematics.compute_inverse_kinematics(
                        target_position,
                        fallback_quaternion,
                    )
                )
                if bool(fallback_success):
                    LOGGER.warning(
                        "[IK Recovery] target orientation rejected; solved same "
                        "position with %s right_gripper orientation",
                        label,
                    )
                    action, success = fallback_action, fallback_success
                    used_rotation = fallback_rotation.copy()
                    break
        if not bool(success):
            try:
                current_position, _ = self.kinematics.compute_end_effector_pose()
                current_joints = self._current_joint_positions()
                LOGGER.error(
                    "[IK Failure] target_position=%s current_right_gripper=%s "
                    "current_joints=%s orientation_fallback=%s",
                    np.round(target_position, 6).tolist(),
                    np.round(np.asarray(current_position, dtype=np.float64), 6).tolist(),
                    np.round(current_joints, 6).tolist(),
                    getattr(self.args, "ik_orientation_fallback", "current"),
                )
            except Exception as diagnostic_error:
                LOGGER.error("[IK Failure] diagnostics unavailable: %s", diagnostic_error)
            raise IKFailure(
                "Lula IK did not find a solution for target="
                f"{np.round(target_position, 6).tolist()}"
            )
        self._last_successful_ik_rotation = used_rotation.copy()
        positions = getattr(action, "joint_positions", None)
        if positions is None:
            raise RuntimeError("Lula returned an action without joint_positions")
        positions = np.asarray(positions, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(positions)):
            raise RuntimeError("Lula returned non-finite joint positions")

        # IMPORTANT: do not convert this to a bare numpy array.  The
        # ArticulationKinematicsSolver result may contain joint_indices in
        # robot articulation order.  Isaac's controller can consume this
        # action directly, while rebuilding it as [0..6] can swap joints and
        # produce an apparently erratic Franka posture.
        LOGGER.debug(
            "[IK] positions=%s indices=%s",
            np.round(positions, 5).tolist(),
            getattr(action, "joint_indices", None),
        )
        if not self._ik_mapping_logged:
            LOGGER.info(
                "[IK] ArticulationAction mapping: positions=%d joint_indices=%s",
                positions.size,
                getattr(action, "joint_indices", None),
            )
            self._ik_mapping_logged = True
        return action

    def _current_joint_positions(self) -> np.ndarray:
        positions = self.robot.get_joint_positions()
        if positions is None:
            raise RuntimeError("Franka joint positions are unavailable")
        positions = np.asarray(positions, dtype=np.float64).reshape(-1)
        expected = self.robot_joint_count
        if positions.size < expected:
            raise RuntimeError(
                f"Expected at least {expected} Franka joints, got {positions.size}"
            )
        return positions[:expected].copy()

    def _apply_full_joint_positions(self, joints: np.ndarray) -> None:
        joints = np.asarray(joints, dtype=np.float64).reshape(-1)
        expected = self.robot_joint_count
        if joints.size != expected:
            raise ValueError(
                f"Expected {expected} joint targets for the Franka articulation, "
                f"received {joints.size}"
            )
        self.robot.get_articulation_controller().apply_action(
            self.ArticulationAction(joint_positions=joints.astype(np.float32))
        )

    def apply_joint_command(self, arm_action: Any) -> None:
        """Apply Lula's mapped arm action and the current gripper target.

        ``ArticulationKinematicsSolver`` owns the Lula-to-USD joint mapping.
        This method only appends or updates the two finger indices; it never
        reorders the arm values.
        """
        if not hasattr(arm_action, "joint_positions"):
            raise TypeError(
                "IK must return Isaac ArticulationAction with joint_positions; "
                "a bare array would lose the solver joint mapping"
            )

        arm_positions = np.asarray(arm_action.joint_positions, dtype=np.float64).reshape(-1)
        if arm_positions.size < 7:
            raise ValueError(
                "Lula IK returned fewer than seven arm targets: "
                f"{arm_positions.size}"
            )
        width = (
            float(self.args.open_finger_width_m)
            if self.last_gripper > 0.0
            else float(self.args.close_finger_width_m)
        )
        raw_indices = getattr(arm_action, "joint_indices", None)
        if raw_indices is None:
            if arm_positions.size == self.robot_joint_count:
                full = arm_positions.copy()
                for finger_index in self.finger_indices:
                    full[finger_index] = width
                command = self.ArticulationAction(
                    joint_positions=full.astype(np.float32)
                )
            elif arm_positions.size == 7:
                # Fallback only for wrappers that omit indices.  This is the
                # standard Franka USD layout, not a Lula-order conversion.
                indices = list(range(7)) + list(self.finger_indices)
                positions = arm_positions.tolist() + [width, width]
                command = self.ArticulationAction(
                    joint_positions=np.asarray(positions, dtype=np.float32),
                    joint_indices=np.asarray(indices, dtype=np.int32),
                )
            else:
                raise ValueError(
                    "IK action without joint_indices must contain either "
                    f"7 or {self.robot_joint_count} positions, got {arm_positions.size}"
                )
        else:
            indices = np.asarray(raw_indices, dtype=np.int32).reshape(-1)
            if indices.size != arm_positions.size:
                raise ValueError(
                    "IK ArticulationAction has mismatched joint_indices and "
                    f"joint_positions ({indices.size} vs {arm_positions.size})"
                )
            if np.any(indices < 0) or np.any(indices >= self.robot_joint_count):
                raise ValueError(
                    "IK ArticulationAction contains out-of-range robot joint indices: "
                    f"{indices.tolist()}"
                )
            if len(set(indices.tolist())) != indices.size:
                raise ValueError(
                    "IK ArticulationAction contains duplicate robot joint indices: "
                    f"{indices.tolist()}"
                )

            merged_indices = indices.tolist()
            merged_positions = arm_positions.tolist()
            for finger_index in self.finger_indices:
                if finger_index in merged_indices:
                    merged_positions[merged_indices.index(finger_index)] = width
                else:
                    merged_indices.append(finger_index)
                    merged_positions.append(width)
            command = self.ArticulationAction(
                joint_positions=np.asarray(merged_positions, dtype=np.float32),
                joint_indices=np.asarray(merged_indices, dtype=np.int32),
            )

        self.robot.get_articulation_controller().apply_action(command)

    def hold_current_pose(self, gripper: float | None = None) -> Pose:
        """Hold the current joint pose without inventing a Cartesian action."""

        if gripper is not None:
            self.set_gripper(gripper)
        joints = self._current_joint_positions()
        width = (
            float(self.args.open_finger_width_m)
            if self.last_gripper > 0.0
            else float(self.args.close_finger_width_m)
        )
        joints[self.finger_indices] = width
        self._apply_full_joint_positions(joints)
        return self.get_current_ee_pose()

    def set_gripper(self, gripper: float) -> None:
        """Store gripper state; arm+gripper are applied together below."""
        self.last_gripper = 1.0 if float(gripper) >= 0.0 else -1.0

    def command_gripper_state(self, gripper: float, settle_steps: int = 30) -> None:
        """Command only the two fingers while preserving the current arm pose.

        This is deliberately separate from Lula IK.  Lula converts the VLA /
        LIBERO Cartesian arm target into the seven arm joints; the Franka
        fingers are a scalar open/close command and must not be inferred from
        the arm alignment pose.  Using the current full articulation state
        also avoids sending a second stale Cartesian target at startup.
        """
        self.set_gripper(gripper)
        width = (
            float(self.args.open_finger_width_m)
            if self.last_gripper > 0.0
            else float(self.args.close_finger_width_m)
        )
        # Use an explicitly indexed finger-only action.  A full 9-DOF action
        # can be accepted by the controller while its finger targets are
        # still overwritten by the USD/scene startup targets.  The indexed
        # command targets exactly panda_finger_joint1/2 and leaves the arm
        # target untouched.
        finger_action = self.ArticulationAction(
            joint_positions=np.asarray([width, width], dtype=np.float32),
            joint_indices=np.asarray(self.finger_indices, dtype=np.int32),
        )
        controller = self.robot.get_articulation_controller()
        for _ in range(max(1, int(settle_steps))):
            controller.apply_action(finger_action)
            self.scene.world.step(render=True)
        measured = self._current_joint_positions()
        measured_fingers = np.asarray(measured[self.finger_indices], dtype=np.float64)
        if self.last_gripper > 0.0 and float(np.mean(measured_fingers)) < 0.5 * width:
            raise RuntimeError(
                "startup open-gripper command was not applied: "
                f"requested_width={width:.6f}, "
                f"measured_fingers={np.round(measured_fingers, 6).tolist()}"
            )
        LOGGER.info(
            "[Startup Gripper] requested=%s width=%.4f measured_fingers=%s",
            "OPEN" if self.last_gripper > 0.0 else "CLOSED",
            width,
            np.round(measured_fingers, 6).tolist(),
        )


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    env_module = None
    scene = None
    preview = None
    recorder = None
    try:
        env_module = load_environment_module(args.env_script, args.config, args.task_id)
        if args.pure_vla_baseline:
            if not hasattr(env_module, "apply_camera_profile"):
                raise RuntimeError(
                    "the environment script does not support native baseline "
                    "camera selection; copy the updated libero_spatial_env_isaac601.py first"
                )
            selected_profile = env_module.apply_camera_profile(
                env_module.CONFIG,
                "libero_agentview",
            )
            env_module.validate_runtime_config(env_module.CONFIG)
            LOGGER.info(
                "[Baseline] pure OpenVLA mode: camera profile forced to %s; "
                "runtime replay and action overrides are disabled",
                selected_profile,
            )
        elif args.camera_profile is not None:
            if not hasattr(env_module, "apply_camera_profile"):
                raise RuntimeError(
                    "the environment script does not support --camera-profile; "
                    "copy the updated libero_spatial_env_isaac601.py first"
                )
            selected_profile = env_module.apply_camera_profile(
                env_module.CONFIG,
                args.camera_profile,
            )
            env_module.validate_runtime_config(env_module.CONFIG)
            LOGGER.info("[Camera] command-line profile selected: %s", selected_profile)
        if args.pose_json_path is not None:
            env_module.CONFIG["pose_json_path"] = str(args.pose_json_path)
            LOGGER.info("[Pose JSON] command-line path selected: %s", args.pose_json_path)
        # The environment viewer's hold controller must not fight the VLA
        # articulation commands.  This changes only runtime hold behavior;
        # all YAML object/camera/task settings remain authoritative.
        env_module.CONFIG["robot"]["hold_position"] = False
        if args.disable_image_flip:
            env_module.CONFIG.setdefault("camera", {})["flip_horizontal"] = False
            LOGGER.warning("[Camera] horizontal flip disabled by command line")
        if args.disable_camera_asset_rebase:
            calibration = env_module.CONFIG.setdefault("camera", {}).setdefault(
                "asset_relative_calibration", {}
            )
            calibration["enabled"] = False
            LOGGER.warning(
                "[Camera Calibration] table-asset translation rebase disabled by command line"
            )
        effective_camera_profile = str(
            env_module.CONFIG.get("camera", {}).get("profile", "unknown")
        )
        if effective_camera_profile == "libero_agentview":
            LOGGER.info(
                "[OpenVLA Observation] success-first native LIBERO agentview "
                "is active; policy crop is disabled"
            )
        elif args.mock_action is None and args.action_replay is None:
            LOGGER.warning(
                "[OpenVLA Observation] non-native profile=%s is an observation "
                "ablation; success-first profile is libero_agentview",
                effective_camera_profile,
            )
        LOGGER.info(
            "[Robot] hold_position=%s",
            bool(env_module.CONFIG["robot"].get("hold_position", True)),
        )
        scene = env_module.LiberoSpatialScene(env_module.CONFIG, args.task_id)
        scene.build()
        camera_metadata: dict[str, Any] = {}
        camera_metadata_fn = getattr(scene, "get_camera_metadata", None)
        if callable(camera_metadata_fn):
            camera_metadata = camera_metadata_fn()
            LOGGER.info(
                "[Camera Contract] profile=%s position=%s orientation_wxyz=%s "
                "resolution=%s fov=%sx%s flip_horizontal=%s rotate_180=%s "
                "frame_index=%s calibration=%s",
                camera_metadata.get("profile"),
                np.round(camera_metadata.get("position_m", []), 6).tolist(),
                np.round(camera_metadata.get("orientation_wxyz", []), 6).tolist(),
                camera_metadata.get("resolution"),
                camera_metadata.get("horizontal_fov_deg"),
                camera_metadata.get("vertical_fov_deg"),
                camera_metadata.get("flip_horizontal"),
                camera_metadata.get("rotate_180"),
                camera_metadata.get("frame_index"),
                camera_metadata.get("asset_relative_calibration", {}).get("status"),
            )
        bridge = IsaacFrankaBridge(scene, args)
        if not args.no_startup_gripper_open:
            # Always establish a known open state before loading/alignment of
            # the replay.  This prevents a closed first NPZ sample or a USD
            # default from appearing as the episode's initial state.
            bridge.command_gripper_state(1.0, args.startup_open_steps)
        else:
            LOGGER.warning(
                "[Startup Gripper] opening disabled; initial finger state is "
                "taken from the USD/controller state"
            )
        native_asset_only = bool(scene.config.get("asset_native_only", True))
        if args.scale_aware_grasp and native_asset_only:
            LOGGER.warning(
                "[Scale Grasp] disabled: asset_native_only=true; "
                "the runner will not apply a geometry-based object correction"
            )
        scale_grasp = (
            ScaleAwareGraspCompensator(scene, args)
            if args.scale_aware_grasp and not native_asset_only
            else None
        )
        if scale_grasp is not None:
            LOGGER.info(
                "[Scale Grasp] enabled; correction is applied only during the "
                "close window for %d policy frames",
                int(args.grasp_correction_steps),
            )
        instruction = args.instruction or str(scene.task_cfg["instruction"])

        if args.capture_dir is not None:
            recorder = EpisodeRecorder(
                args.capture_dir,
                env_module.CONFIG.get("camera", {}),
                args.task_id,
                instruction,
                args.episode_id,
                args.capture_every_n_steps,
                camera_metadata,
            )
            recorder.metadata["seed"] = int(args.seed)
            LOGGER.info(
                "[Capture] directory=%s every_n_steps=%d; raw RGB and exact "
                "server-returned OpenVLA RGB will be saved",
                recorder.root,
                int(args.capture_every_n_steps),
            )

        if not args.no_cv_display:
            preview = OpenCVPreview(env_module.CONFIG.get("camera", {}), args)
        LOGGER.info(
            "[Action] LIBERO scale: translation=%.4f m, rotation=%.4f rad",
            float(args.translation_scale_m),
            float(args.rotation_scale_rad),
        )
        LOGGER.info(
            "[Simulation] physics steps per action=%d",
            max(1, int(args.sim_steps_per_action)),
        )
        LOGGER.info(
            "[Safety] max episode EE translation=%s; workspace bounds=%s; "
            "IK policy=%s; recovery_limit=%s; online_close_policy=%s; "
            "online_close_retries=%d",
            "disabled" if args.max_episode_translation_m is None else f"{float(args.max_episode_translation_m):.3f} m",
            None if args.workspace_bounds is None else np.round(args.workspace_bounds, 4).tolist(),
            args.ik_failure_policy,
            "unlimited" if args.ik_failure_policy == "observe" else int(args.ik_recovery_max_consecutive_failures),
            args.online_close_failure_policy,
            int(args.online_close_failure_retries),
        )

        client = None
        replay_actions = None
        replay_invert_gripper = False
        replay_eef_positions = None
        replay_eef_quaternions = None
        if args.action_replay is not None:
            replay_actions, _ = load_replay_actions(
                args.action_replay,
                args.replay_action_field,
            )
            # Isaac's internal contract is +1=open / -1=close. Official
            # OpenVLA LIBERO actions use -1=open / +1=close after the
            # documented invert_gripper_action() call. Convert once at this
            # boundary without modifying the recorded action stream.
            replay_invert_gripper = args.replay_action_field == "libero_actions"
            if args.invert_replay_gripper:
                replay_invert_gripper = not replay_invert_gripper
            LOGGER.info(
                "[Replay] gripper convention: field=%s; LIBERO->Isaac inversion=%s",
                args.replay_action_field,
                replay_invert_gripper,
            )
            if args.replay_reference == "libero_eef_pose":
                replay_eef_positions, replay_eef_quaternions = load_replay_eef_poses(
                    args.action_replay,
                    args.libero_eef_quat_order,
                )
                if replay_eef_positions.shape[0] < replay_actions.shape[0]:
                    LOGGER.warning(
                        "[Replay] EEF pose trajectory has %d frames but action stream "
                        "has %d; replay will stop at the shorter trajectory",
                        replay_eef_positions.shape[0],
                        replay_actions.shape[0],
                    )
                LOGGER.info(
                    "[Replay] reference=libero_eef_pose; absolute EEF targets will "
                    "be converted to right_gripper and solved by Lula"
                )
        elif args.mock_action is None:
            client = OpenVLAClient(
                args.server_url,
                args.request_timeout_s,
                policy_crop=env_module.CONFIG.get("camera", {}).get("policy_crop"),
            )
            health = client.health()
            LOGGER.info("OpenVLA health: %s", health)
            if not bool(health.get("returns_processed_rgb")):
                raise RuntimeError(
                    "the OpenVLA server does not expose the processed RGB preview; "
                    "restart the updated openvla_server.py"
                )
            if client.policy_crop is not None and not bool(
                health.get("supports_policy_crop")
            ):
                raise RuntimeError(
                    "the OpenVLA server does not support policy_crop for the "
                    "D405/LIBERO observation; restart the updated openvla_server.py"
                )
        if replay_actions is not None:
            LOGGER.info("[Replay] OpenVLA HTTP requests disabled")
        if args.align_initial_ee:
            initial_ee_reference = (
                args.action_replay
                if args.action_replay is not None
                else args.online_initial_ee_replay
            )
            if initial_ee_reference is None:
                raise ValueError(
                    "initial EE alignment requires an action replay or an "
                    "online initial EE reference"
                )
            initial_position, initial_quaternion, initial_gripper = load_replay_initial_ee(
                initial_ee_reference,
                args.libero_eef_quat_order,
            )
            # The configured world offset is a correction for absolute
            # libero_eef_pose replay only. Online OpenVLA must begin at the
            # exact pose represented by the recorded native-LIBERO image;
            # otherwise the visible hand is displaced before action 0.
            apply_alignment_world_offset = (
                args.action_replay is not None
                and args.replay_reference == "libero_eef_pose"
            )
            LOGGER.info(
                "[Initial EE Alignment] replay_world_offset=%s",
                bool(apply_alignment_world_offset),
            )
            aligned_pose = bridge.align_initial_ee(
                initial_position,
                initial_quaternion,
                initial_gripper,
                args.initial_align_steps,
                args.initial_align_position_tolerance_m,
                args.initial_align_rotation_tolerance_deg,
                apply_world_offset=apply_alignment_world_offset,
            )
            bridge.adapter.reset_episode_reference(aligned_pose)
            if not args.no_startup_gripper_open:
                # Alignment is arm-only; make the intended startup state
                # explicit once more after the last alignment command.
                bridge.command_gripper_state(1.0, args.startup_open_steps)
            LOGGER.info(
                "[Initial EE Alignment] complete; source=%s; aligned pose is "
                "excluded from policy actions; online OpenVLA inference=%s",
                str(initial_ee_reference),
                "enabled" if client is not None else "disabled",
            )
        if replay_actions is not None and args.pre_replay_open_steps > 0:
            # LIBERO's first recorded action is applied after its reset
            # observation.  In this runner action 0 used to be applied as
            # soon as alignment finished, so a first close action made the
            # gripper appear closed in the first visible frame even though
            # the startup-open command had succeeded.  Keep the fingers open
            # for a short pre-roll while preserving the exact replay action
            # stream; action 0 still closes when replay actually begins.
            LOGGER.info(
                "[Replay] holding gripper OPEN for %d physics steps before action 0",
                int(args.pre_replay_open_steps),
            )
            bridge.command_gripper_state(1.0, args.pre_replay_open_steps)
        LOGGER.info("[READY] task=%d instruction=%s", args.task_id, instruction)
        LOGGER.info(
            "action frame: %s -> isaac_world; rotation-frame=%s; "
            "frame rotation is explicit and calibrated",
            args.action_frame,
            args.rotation_frame,
        )

        # The current LIBERO Spatial Isaac scene uses the same calibrated
        # world axes as LIBERO.  Keep that identity explicit instead of
        # silently pretending that the action already came from Isaac.
        frame_rotation = np.eye(3, dtype=np.float64)
        if args.frame_rotation is not None:
            frame_rotation = np.asarray(args.frame_rotation, dtype=np.float64).reshape(3, 3)
        LOGGER.info(
            "[Action Frame] source=%s target=isaac_world rotation=%s",
            args.action_frame,
            np.round(frame_rotation, 6).tolist(),
        )

        previous_gripper: float | None = None
        first_action_logged = False
        last_action_time = time.monotonic()
        stop_requested = False
        replay_target_positions: list[np.ndarray] = []
        replay_target_rotations: list[np.ndarray] = []
        replay_canonical_actions: list[np.ndarray] = []
        executed_policy_steps = 0
        processed_policy_steps = 0
        total_ik_failures = 0
        consecutive_ik_failures = 0
        online_close_failures = 0
        task_success_achieved = False
        task_success_step: int | None = None
        task_success_metrics: dict[str, Any] = {}
        grasp_correction_until = -1
        grasp_back_direction = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
        previous_target_position: np.ndarray | None = None
        previous_target_pose: Pose | None = None
        execution_mode = (
            "replay"
            if replay_actions is not None
            else ("mock" if args.mock_action is not None else "online")
        )
        LOGGER.info("[Execution Mode] %s", execution_mode)
        if recorder is not None:
            recorder.metadata["execution_mode"] = execution_mode
        for step in range(max(0, int(args.steps))):
            if not env_module.simulation_app.is_running():
                break
            scene.world.step(render=True)
            rgb, depth = scene.get_images()
            if rgb is None:
                raise RuntimeError("camera returned no RGB frame")
            if recorder is not None:
                recorder.capture_raw(rgb, depth, step)
            if step % max(1, int(args.camera_geometry_log_every)) == 0:
                camera_metadata_fn = getattr(scene, "get_camera_metadata", None)
                if callable(camera_metadata_fn):
                    camera_metadata = camera_metadata_fn()
                    LOGGER.info(
                        "[Camera Frame] policy_step=%d frame_index=%s rgb_shape=%s "
                        "depth_shape=%s camera_position=%s flip=%s rotate_180=%s",
                        step,
                        camera_metadata.get("frame_index"),
                        tuple(np.asarray(rgb).shape),
                        None if depth is None else tuple(np.asarray(depth).shape),
                        np.round(camera_metadata.get("position_m", []), 6).tolist(),
                        camera_metadata.get("flip_horizontal"),
                        camera_metadata.get("rotate_180"),
                    )
            processed_policy_steps += 1
            if preview is not None and step % max(1, int(args.display_every_n_steps)) == 0:
                if not preview.show(rgb, depth):
                    stop_requested = True
                    break
            if replay_actions is not None:
                if step >= replay_actions.shape[0]:
                    LOGGER.info("[Replay] action sequence exhausted at step %d", step)
                    break
                raw_action = replay_actions[step].copy()
            elif args.mock_action is not None:
                raw_action = np.asarray(args.mock_action, dtype=np.float64)
            else:
                raw_action, policy_rgb = client.predict(rgb, instruction)  # type: ignore[union-attr]
                if recorder is not None:
                    recorder.capture_policy(policy_rgb, step)
                if (
                    preview is not None
                    and step % max(1, int(args.display_every_n_steps)) == 0
                    and not preview.show_policy(policy_rgb)
                ):
                    stop_requested = True
                    break
            if not first_action_logged:
                LOGGER.info(
                    "[Diagnostics] first raw action=%s; camera RGB was sent to server; "
                    "OpenVLA RGB preview is the server-preprocessed image",
                    np.round(raw_action, 5).tolist(),
                )
                if abs(float(raw_action[2])) < 0.05:
                    LOGGER.warning(
                        "[Diagnostics] first dz is near zero (%.5f); if this persists, "
                        "the issue is model input/domain calibration rather than IK",
                        float(raw_action[2]),
                    )
                first_action_logged = True
            action = canonicalize_action(
                raw_action,
                source_frame=args.action_frame,
                target_frame="isaac_world",
                frame_rotation=frame_rotation,
                gripper_mode=args.gripper_mode,
                gripper_previous=previous_gripper,
                translation_scale=float(args.translation_scale_m),
                rotation_scale=float(args.rotation_scale_rad),
                invert_gripper_output=replay_invert_gripper,
            )
            close_transition = action.gripper < 0.0 and (
                previous_gripper is None or previous_gripper > 0.0
            )
            LOGGER.info(
                "[step %04d candidate] raw=%s delta_m=%s rot_rad=%s grip=%+.0f",
                step,
                np.round(raw_action, 5).tolist(),
                np.round(action.position_delta, 5).tolist(),
                np.round(action.rotation_delta, 5).tolist(),
                action.gripper,
            )
            corrected_target_pose: Pose | None = None
            online_close_recovered = False
            try:
                if replay_eef_positions is not None and replay_eef_quaternions is not None:
                    if step >= replay_eef_positions.shape[0]:
                        LOGGER.info("[Replay] EEF pose sequence exhausted at step %d", step)
                        break
                    target_pose = bridge.convert_libero_eef_pose(
                        replay_eef_positions[step],
                        replay_eef_quaternions[step],
                    )
                    if close_transition and scale_grasp is not None:
                        grasp_back_direction = scale_grasp.back_direction(
                            target_pose, previous_target_position
                        )
                        grasp_correction_until = step + int(args.grasp_correction_steps) - 1
                        LOGGER.info(
                            "[Scale Grasp] close transition at step=%d; correction held "
                            "through step=%d; back_direction=%s",
                            step,
                            grasp_correction_until,
                            np.round(grasp_back_direction, 5).tolist(),
                        )
                    correction_active = (
                        scale_grasp is not None and step <= grasp_correction_until
                    )
                    if correction_active:
                        target_pose = scale_grasp.apply(target_pose, grasp_back_direction)
                    # During a close transition, keep the fingers open while
                    # the arm catches up.  The actual close is issued only
                    # after the absolute LIBERO target has been reached.
                    bridge.set_gripper(1.0 if close_transition else action.gripper)
                else:
                    # A close signal is a request to grasp the object, not a
                    # request to close the fingers before the Cartesian target
                    # has physically been reached. Keep the arm delta exactly
                    # as predicted, but send an open gripper for this first
                    # IK/application pass. The actual close is issued below
                    # after the generic approach settle.
                    online_close_transition = close_transition
                    adapter_action = action
                    if online_close_transition:
                        adapter_action = CanonicalAction(
                            position_delta=np.asarray(
                                action.position_delta, dtype=np.float64
                            ).copy(),
                            rotation_delta=np.asarray(
                                action.rotation_delta, dtype=np.float64
                            ).copy(),
                            gripper=1.0,
                            frame=action.frame,
                        )
                        LOGGER.info(
                            "[Online Close Approach] step=%d; keeping gripper OPEN "
                            "until the predicted target settles",
                            step,
                        )
                    result = bridge.adapter.step(adapter_action)
                    if close_transition and scale_grasp is not None:
                        grasp_back_direction = scale_grasp.back_direction(
                            result.target_pose, previous_target_position
                        )
                        grasp_correction_until = step + int(args.grasp_correction_steps) - 1
                        LOGGER.info(
                            "[Scale Grasp] close transition at step=%d; correction held "
                            "through step=%d; back_direction=%s",
                            step,
                            grasp_correction_until,
                            np.round(grasp_back_direction, 5).tolist(),
                        )
                    correction_active = (
                        scale_grasp is not None and step <= grasp_correction_until
                    )
                    if correction_active:
                        corrected_target_pose = scale_grasp.apply(
                            result.target_pose, grasp_back_direction
                        )
                        bridge.execute_pose_target(
                            corrected_target_pose,
                            1.0 if online_close_transition else action.gripper,
                        )
            except (WorkspaceSafetyStop, IKFailure) as error:
                total_ik_failures += int(isinstance(error, IKFailure))
                can_observe_failure = (
                    args.ik_failure_policy in {"hold", "observe"}
                    and replay_actions is None
                    and isinstance(error, (IKFailure, WorkspaceSafetyStop))
                )
                if can_observe_failure:
                    consecutive_ik_failures += 1
                    recovery_allowed = (
                        args.ik_failure_policy == "observe"
                        or consecutive_ik_failures
                        <= int(args.ik_recovery_max_consecutive_failures)
                    )
                    if recovery_allowed:
                        hold_gripper = 1.0 if previous_gripper is None else previous_gripper
                        held_pose = bridge.hold_current_pose(hold_gripper)
                        LOGGER.warning(
                            "[IK Recovery] holding current valid pose after failed "
                            "online action; policy=%s consecutive=%d/%s held_position=%s",
                            args.ik_failure_policy,
                            consecutive_ik_failures,
                            "unlimited"
                            if args.ik_failure_policy == "observe"
                            else int(args.ik_recovery_max_consecutive_failures),
                            np.round(held_pose.position, 6).tolist(),
                        )
                        for _ in range(max(1, int(args.sim_steps_per_action))):
                            if not env_module.simulation_app.is_running():
                                stop_requested = True
                                break
                            scene.world.step(render=True)
                        if not stop_requested and preview is not None:
                            rgb_hold, depth_hold = scene.get_images()
                            if rgb_hold is not None and not preview.show(rgb_hold, depth_hold):
                                stop_requested = True
                        if stop_requested:
                            break
                        continue
                if args.ik_failure_policy == "raise" and isinstance(error, IKFailure):
                    raise
                LOGGER.error("[SAFE STOP] %s", error)
                stop_requested = True
                break
            consecutive_ik_failures = 0
            # A recovered close failure leaves the fingers open. Preserve that
            # state so the next close signal is treated as a new transition
            # after the fresh RGB observation.
            if online_close_recovered:
                previous_gripper = 1.0
            else:
                previous_gripper = action.gripper
                if action.gripper > 0.0:
                    online_close_failures = 0
            if replay_actions is not None:
                if replay_eef_positions is not None and replay_eef_quaternions is not None:
                    replay_target_positions.append(target_pose.position.copy())
                    replay_target_rotations.append(target_pose.rotation.copy())
                else:
                    logged_result_pose = corrected_target_pose or result.target_pose
                    replay_target_positions.append(logged_result_pose.position.copy())
                    replay_target_rotations.append(logged_result_pose.rotation.copy())
                replay_canonical_actions.append(action.as_array().copy())
            logged_target = (
                target_pose
                if replay_eef_positions is not None and replay_eef_quaternions is not None
                else (corrected_target_pose or result.target_pose)
            )
            previous_target_position = logged_target.position.copy()
            LOGGER.info(
                "[step %04d] raw=%s delta_m=%s rot_rad=%s grip=%+.0f target=%s",
                step,
                np.round(raw_action, 5).tolist(),
                np.round(action.position_delta, 5).tolist(),
                np.round(action.rotation_delta, 5).tolist(),
                action.gripper,
                np.round(logged_target.position, 5).tolist(),
            )

            for sim_step in range(max(1, int(args.sim_steps_per_action))):
                if not env_module.simulation_app.is_running():
                    stop_requested = True
                    break
                if replay_eef_positions is not None and replay_eef_quaternions is not None:
                    # Absolute LIBERO poses are interpolated across the
                    # existing physics steps and each intermediate pose is
                    # still converted through Lula IK.  This removes the
                    # controller-lag artifact without changing the recorded
                    # action or EEF trajectory.
                    if previous_target_pose is None:
                        interpolation_start = bridge.get_current_ee_pose()
                    else:
                        interpolation_start = previous_target_pose
                    # The first target has already been aligned before replay;
                    # for later targets the previous pose is the start.  Use
                    # the current target for the final substep.
                    interpolation_target = target_pose
                    alpha = float(sim_step + 1) / float(
                        max(1, int(args.sim_steps_per_action))
                    )
                    interpolated_pose = interpolate_pose(
                        interpolation_start,
                        interpolation_target,
                        alpha,
                    )
                    bridge.execute_pose_target(
                        interpolated_pose,
                        1.0 if close_transition else action.gripper,
                    )
                scene.world.step(render=True)
                # Keep the RGB/depth preview for LIBERO-vs-Isaac aspect-ratio
                # and camera-output verification, but refresh it once after
                # the policy action's physics substeps instead of once per
                # substep.  The pre-action preview above remains the frame
                # used by the policy/diagnostic path.
                if (
                    preview is not None
                    and sim_step == max(1, int(args.sim_steps_per_action)) - 1
                    and step % max(1, int(args.display_every_n_steps)) == 0
                ):
                    rgb_step, depth_step = scene.get_images()
                    if rgb_step is not None and not preview.show(rgb_step, depth_step):
                        stop_requested = True
                        break

            if (
                not stop_requested
                and close_transition
                and replay_eef_positions is not None
                and replay_eef_quaternions is not None
            ):
                bridge.settle_pose_target(
                    target_pose,
                    position_tolerance_m=float(args.target_position_tolerance_m),
                    rotation_tolerance_deg=float(args.target_rotation_tolerance_deg),
                    settle_steps=int(args.close_approach_settle_steps),
                )
                bridge.command_gripper_state(
                    -1.0,
                    settle_steps=int(args.gripper_settle_steps),
                )
            elif (
                not stop_requested
                and close_transition
                and replay_eef_positions is None
                and replay_eef_quaternions is None
            ):
                # Online OpenVLA normally sends a relative action target and
                # the adapter applies it once. Let the controller catch up to
                # that same target while the fingers remain open, then issue a
                # separate close command. This is deliberately object-agnostic
                # and never replaces the policy target with a bowl coordinate.
                online_target = corrected_target_pose or result.target_pose
                try:
                    _, approach_position_error, approach_rotation_error = (
                        bridge.settle_pose_target(
                            online_target,
                            position_tolerance_m=float(args.target_position_tolerance_m),
                            rotation_tolerance_deg=float(args.target_rotation_tolerance_deg),
                            settle_steps=int(args.close_approach_settle_steps),
                        )
                    )
                    bridge.command_gripper_state(
                        -1.0,
                        settle_steps=int(args.gripper_settle_steps),
                    )
                    LOGGER.info(
                        "[Online Gripper] CLOSE applied after approach; "
                        "position_error=%.5f m rotation_error=%.3f deg",
                        approach_position_error,
                        approach_rotation_error,
                    )
                except (WorkspaceSafetyStop, IKFailure, RuntimeError) as error:
                    # Never close if the generic action target itself could not
                    # be reached. Leave the fingers open and either stop with a
                    # useful diagnostic or request a fresh policy observation;
                    # neither path presents a misleading grasp.
                    LOGGER.error(
                        "[Online Close Approach] target was not reached; "
                        "leaving gripper OPEN and stopping safely: %s",
                        error,
                    )
                    try:
                        bridge.command_gripper_state(
                            1.0,
                            settle_steps=max(1, min(int(args.gripper_settle_steps), 10)),
                        )
                    except Exception as open_error:
                        LOGGER.error(
                            "[Online Close Approach] could not reassert OPEN state: %s",
                            open_error,
                        )
                    if (
                        args.online_close_failure_policy == "continue"
                        and online_close_failures < int(args.online_close_failure_retries)
                    ):
                        online_close_failures += 1
                        online_close_recovered = True
                        LOGGER.warning(
                            "[Online Close Approach] continuing with a fresh policy "
                            "observation; retry=%d/%d; gripper remains OPEN",
                            online_close_failures,
                            int(args.online_close_failure_retries),
                        )
                    else:
                        stop_requested = True
            if close_transition:
                log_grasp_diagnostic(scene, bridge, step, "after_close_motion")

            if stop_requested:
                break
            executed_policy_steps += 1

            # A placement is not terminal until the policy has also opened and
            # lifted the gripper clear of the bowl.  The check is read-only;
            # no scripted retreat is injected into the Franka trajectory.
            candidate_success, candidate_metrics = confirm_scene_task_success(
                scene,
                env_module.simulation_app,
                bridge,
                env_module,
                step=step,
                samples=int(args.task_success_confirmation_samples),
                physics_steps=int(args.task_success_confirmation_physics_steps),
            )
            if candidate_success:
                task_success_achieved = True
                task_success_step = int(step)
                task_success_metrics = candidate_metrics
                break

            if replay_eef_positions is not None and replay_eef_quaternions is not None:
                # Update only after this action's interpolation has finished;
                # otherwise the current target would be used as both the
                # interpolation start and end and no smoothing would occur.
                previous_target_pose = Pose(
                    position=logged_target.position.copy(),
                    rotation=logged_target.rotation.copy(),
                )

            if args.mock_action is not None:
                # A fixed test action should not repeatedly move the arm.
                break
            if args.action_period_s is not None:
                period = float(args.action_period_s)
                if period <= 0.0:
                    raise ValueError("--action-period-s must be positive or omitted")
                elapsed = time.monotonic() - last_action_time
                remaining = period - elapsed
                if remaining > 0.0:
                    time.sleep(remaining)
                last_action_time = time.monotonic()
        if args.replay_output is not None:
            if replay_actions is None:
                raise ValueError("--replay-output requires --action-replay")
            output = args.replay_output.expanduser().resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                output,
                target_positions=np.asarray(replay_target_positions, dtype=np.float64),
                target_rotations=np.asarray(replay_target_rotations, dtype=np.float64),
                canonical_actions=np.asarray(replay_canonical_actions, dtype=np.float64),
                task_id=np.asarray(args.task_id, dtype=np.int64),
            )
            LOGGER.info("[Replay] saved Isaac replay diagnostics: %s", output)

        if not task_success_achieved:
            # This final read is also required on a controlled stop.  It uses
            # the same placement + release + retreat gate as early stopping.
            task_success_metrics = evaluate_scene_task_success(
                scene,
                bridge,
                env_module,
            )
        task_success = bool(task_success_achieved or task_success_metrics.get("success", False))

        completed_steps = (
            len(replay_target_positions)
            if replay_actions is not None
            else executed_policy_steps
        )
        if task_success:
            if task_success_achieved:
                termination_reason = "task_success_early"
            elif stop_requested:
                termination_reason = "task_success_before_safe_stop"
            else:
                termination_reason = "task_success_at_end"
            result_payload = {
                "status": "success",
                "task_success": True,
                "task_success_metrics": task_success_metrics,
                "task_id": int(args.task_id),
                "seed": int(args.seed),
                "execution_mode": execution_mode,
                "processed_steps": int(processed_policy_steps),
                "applied_steps": int(completed_steps),
                "ik_failures": int(total_ik_failures),
                "requested_steps": int(args.steps),
                "success_step": task_success_step,
                "termination_reason": termination_reason,
                "exit_code": 0,
            }
            if recorder is not None:
                recorder.finalize(result_payload)
            LOGGER.info(
                "[RESULT] %s succeeded; task=%d processed_steps=%d applied_steps=%d "
                "ik_failures=%d requested_steps=%d termination=%s",
                execution_mode,
                args.task_id,
                processed_policy_steps,
                completed_steps,
                total_ik_failures,
                int(args.steps),
                termination_reason,
            )
            LOGGER.info(
                "[SUCCESS] task=%d reason=%s",
                args.task_id,
                task_success_metrics.get("reason", "task evaluator passed"),
            )
            return 0

        if stop_requested:
            result_payload = {
                "status": "stopped",
                "task_success": False,
                "task_success_metrics": task_success_metrics,
                "task_id": int(args.task_id),
                "seed": int(args.seed),
                "execution_mode": execution_mode,
                "processed_steps": int(processed_policy_steps),
                "applied_steps": int(completed_steps),
                "ik_failures": int(total_ik_failures),
                "requested_steps": int(args.steps),
                "termination_reason": "stopped_before_requested_horizon",
                "exit_code": 2,
            }
            if recorder is not None:
                recorder.finalize(result_payload)
            LOGGER.error(
                "[RESULT] %s stopped before exhausting the requested episode; "
                "task=%d processed_steps=%d applied_steps=%d ik_failures=%d requested_steps=%d",
                execution_mode,
                args.task_id,
                processed_policy_steps,
                completed_steps,
                total_ik_failures,
                int(args.steps),
            )
            LOGGER.error(
                "[FAILURE] task=%d status=stopped reason=episode did not complete",
                args.task_id,
            )
            return 2
        result_status = "success" if bool(task_success) else "failure"
        result_payload = {
            "status": result_status,
            "task_success": bool(task_success),
            "task_success_metrics": task_success_metrics,
            "task_id": int(args.task_id),
            "seed": int(args.seed),
            "execution_mode": execution_mode,
            "processed_steps": int(processed_policy_steps),
            "applied_steps": int(completed_steps),
            "ik_failures": int(total_ik_failures),
            "requested_steps": int(args.steps),
            "success_step": task_success_step,
            "termination_reason": (
                "task_success_at_end"
                if bool(task_success)
                else (
                    "requested_horizon_exhausted"
                    if int(completed_steps) >= int(args.steps)
                    else "loop_completed_before_requested_horizon"
                )
            ),
            "exit_code": 0,
        }
        if recorder is not None:
            recorder.finalize(result_payload)
        LOGGER.info(
            "[RESULT] %s loop completed; task=%d processed_steps=%d applied_steps=%d "
            "ik_failures=%d requested_steps=%d",
            execution_mode,
            args.task_id,
            processed_policy_steps,
            completed_steps,
            total_ik_failures,
            int(args.steps),
        )
        if task_success:
            LOGGER.info(
                "[SUCCESS] task=%d reason=%s",
                args.task_id,
                task_success_metrics.get("reason", "task evaluator passed"),
            )
        else:
            LOGGER.warning(
                "[FAILURE] task=%d reason=%s",
                args.task_id,
                task_success_metrics.get("reason", "task evaluator failed"),
            )
        return 0
    except Exception as error:
        if recorder is not None:
            try:
                recorder.finalize(
                    {
                        "status": "error",
                        "task_success": False,
                        "task_id": int(args.task_id),
                        "seed": int(args.seed),
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "termination_reason": "runtime_exception",
                        "exit_code": 1,
                    }
                )
            except Exception:
                LOGGER.exception("[Capture] could not finalize episode capture")
        LOGGER.exception("OpenVLA-to-Isaac bridge failed")
        return 1
    finally:
        if preview is not None:
            preview.close()
        if recorder is not None:
            recorder.close()
        if scene is not None:
            scene.close()
        if env_module is not None:
            env_module.simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
