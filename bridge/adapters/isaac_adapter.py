"""Isaac Sim execution adapter for a canonical OpenVLA action."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .action_contract import CanonicalAction


class WorkspaceSafetyStop(RuntimeError):
    """Raised when an integrated target leaves the configured safe workspace."""


class IKFailure(RuntimeError):
    """Raised with the failed Cartesian target attached to the message."""


@dataclass
class Pose:
    """Cartesian pose expressed in one world/base frame."""

    position: np.ndarray
    rotation: np.ndarray  # 3x3 rotation matrix

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position, dtype=np.float64).reshape(3)
        self.rotation = np.asarray(self.rotation, dtype=np.float64).reshape(3, 3)


def compose_pose(parent: Pose, child: Pose) -> Pose:
    """Compose ``parent * child`` for world-from-frame poses.

    ``child.position`` is expressed in the parent frame.  This small helper
    is used for the fixed ``panda_hand -> right_gripper`` transform so that
    replayed LIBERO EEF poses are not accidentally assigned to the wrong
    physical point on the Franka.
    """
    return Pose(
        position=parent.position + parent.rotation @ child.position,
        rotation=parent.rotation @ child.rotation,
    )


@dataclass
class IsaacStepResult:
    """Trace information for one action cycle."""

    target_pose: Pose
    joint_positions: Any
    gripper: float


def rotvec_to_matrix(rotation_vector: np.ndarray) -> np.ndarray:
    """Convert an axis-angle rotation vector to a 3x3 matrix."""
    vector = np.asarray(rotation_vector, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(vector))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    axis = vector / theta
    x, y, z = axis
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(theta) * skew + (1.0 - np.cos(theta)) * (skew @ skew)


class IsaacAdapter:
    """Integrate EE deltas, solve IK, and apply Isaac articulation commands.

    Isaac-specific APIs are injected as callbacks.  The runner supplies a
    Lula IK callback and an ``ArticulationAction`` callback, which keeps this
    module independent of an Isaac Sim installation and easy to unit-test.
    """

    def __init__(
        self,
        *,
        get_ee_pose_fn: Callable[[], Any],
        solve_ik_fn: Callable[[np.ndarray, np.ndarray], Any],
        apply_joint_command_fn: Callable[[Any], None],
        set_gripper_fn: Callable[[float], None] | None = None,
        rotation_delta_is_body_frame: bool = False,
        ee_frame_name: str = "right_gripper",
        max_translation_step_m: float | None = None,
        max_rotation_step_rad: float | None = None,
        max_episode_translation_m: float | None = None,
        workspace_bounds: np.ndarray | None = None,
    ) -> None:
        self._get_ee_pose_fn = get_ee_pose_fn
        self._solve_ik_fn = solve_ik_fn
        self._apply_joint_command_fn = apply_joint_command_fn
        self._set_gripper_fn = set_gripper_fn
        self.rotation_delta_is_body_frame = bool(rotation_delta_is_body_frame)
        self.ee_frame_name = str(ee_frame_name)
        if not self.ee_frame_name:
            raise ValueError("ee_frame_name must not be empty")
        self.max_translation_step_m = max_translation_step_m
        self.max_rotation_step_rad = max_rotation_step_rad
        self.max_episode_translation_m = max_episode_translation_m
        self._episode_start_position: np.ndarray | None = None
        if max_episode_translation_m is not None and float(max_episode_translation_m) <= 0.0:
            raise ValueError("max_episode_translation_m must be positive or None")
        if workspace_bounds is None:
            self.workspace_bounds = None
        else:
            bounds = np.asarray(workspace_bounds, dtype=np.float64).reshape(3, 2)
            if not np.all(np.isfinite(bounds)) or np.any(bounds[:, 0] >= bounds[:, 1]):
                raise ValueError("workspace_bounds must contain finite [min,max] pairs")
            self.workspace_bounds = bounds

    def get_current_ee_pose(self) -> Pose:
        """Read the current EE pose from the injected Isaac callback."""
        raw = self._get_ee_pose_fn()
        if isinstance(raw, Pose):
            return raw
        if isinstance(raw, dict):
            position = raw["position"]
            rotation = raw.get("rotation", raw.get("orientation"))
            reported_frame = raw.get("frame")
            if reported_frame is not None and str(reported_frame) != self.ee_frame_name:
                raise ValueError(
                    "EE pose callback returned the wrong control frame: "
                    f"{reported_frame!r}; expected {self.ee_frame_name!r}"
                )
        else:
            position, rotation = raw

        position = np.asarray(position, dtype=np.float64).reshape(3)
        rotation = np.asarray(rotation, dtype=np.float64)
        if rotation.shape == (4,):
            # Isaac Sim pose APIs use the WXYZ quaternion convention.
            rotation = quat_wxyz_to_matrix(rotation)
        if rotation.shape != (3, 3):
            raise ValueError(f"EE rotation must be (3,3) or quaternion (4,), got {rotation.shape}")
        return Pose(position=position, rotation=rotation)

    def reset_episode_reference(self, pose: Pose | None = None) -> None:
        """Reset the integrated-action reference after an initial-pose alignment.

        The alignment motion is a setup operation, not a LIBERO policy action.
        Keeping it out of the episode displacement reference prevents the
        calibration move from being counted as part of the replay trajectory.
        """
        if pose is None:
            self._episode_start_position = None
        else:
            self._episode_start_position = np.asarray(
                pose.position, dtype=np.float64
            ).reshape(3).copy()

    def _limit_translation(self, delta: np.ndarray) -> np.ndarray:
        if self.max_translation_step_m is None:
            return delta
        limit = float(self.max_translation_step_m)
        if limit <= 0.0:
            raise ValueError("max_translation_step_m must be positive or None")
        norm = float(np.linalg.norm(delta))
        return delta * min(1.0, limit / norm) if norm > limit else delta

    def _limit_rotation(self, delta: np.ndarray) -> np.ndarray:
        if self.max_rotation_step_rad is None:
            return delta
        limit = float(self.max_rotation_step_rad)
        if limit <= 0.0:
            raise ValueError("max_rotation_step_rad must be positive or None")
        norm = float(np.linalg.norm(delta))
        return delta * min(1.0, limit / norm) if norm > limit else delta

    def compute_target_pose(self, action: CanonicalAction) -> Pose:
        """Integrate one EE delta in the canonical Lula EE frame."""
        current = self.get_current_ee_pose()
        if self._episode_start_position is None:
            self._episode_start_position = current.position.copy()
        position_delta = self._limit_translation(np.asarray(action.position_delta, dtype=np.float64))
        rotation_delta = self._limit_rotation(np.asarray(action.rotation_delta, dtype=np.float64))
        target_position = current.position + position_delta
        if self.max_episode_translation_m is not None:
            episode_delta = float(np.linalg.norm(target_position - self._episode_start_position))
            if episode_delta > float(self.max_episode_translation_m):
                raise WorkspaceSafetyStop(
                    "integrated EE target exceeded max episode translation: "
                    f"{episode_delta:.4f} m > {float(self.max_episode_translation_m):.4f} m; "
                    f"target={np.round(target_position, 5).tolist()}"
                )
        if self.workspace_bounds is not None:
            outside = (target_position < self.workspace_bounds[:, 0]) | (
                target_position > self.workspace_bounds[:, 1]
            )
            if np.any(outside):
                raise WorkspaceSafetyStop(
                    "integrated EE target left workspace bounds: "
                    f"target={np.round(target_position, 5).tolist()} "
                    f"bounds={np.round(self.workspace_bounds, 5).tolist()}"
                )
        delta_rotation = rotvec_to_matrix(rotation_delta)
        if self.rotation_delta_is_body_frame:
            target_rotation = current.rotation @ delta_rotation
        else:
            target_rotation = delta_rotation @ current.rotation
        return Pose(position=target_position, rotation=target_rotation)

    def solve_ik(self, target_pose: Pose) -> Any:
        """Solve a target pose and preserve Isaac's ArticulationAction mapping."""
        try:
            result = self._solve_ik_fn(target_pose.position, target_pose.rotation)
        except Exception as error:
            raise IKFailure(
                "IK failed for target="
                f"{np.round(target_pose.position, 5).tolist()}"
            ) from error
        success = True
        if isinstance(result, tuple) and len(result) == 2:
            result, success = result
        if not bool(success):
            raise IKFailure(
                "Isaac IK solver reported failure for target="
                f"{np.round(target_pose.position, 5).tolist()}"
            )
        positions = getattr(result, "joint_positions", result)
        positions = np.asarray(positions, dtype=np.float64).reshape(-1)
        if positions.size < 7:
            raise ValueError(f"Expected at least 7 arm joints from IK, received {positions.size}")
        # Do not convert an Isaac ArticulationAction into a bare array here.
        # Its joint_indices field is the mapping produced by
        # ArticulationKinematicsSolver and must be preserved.
        return result

    def apply_joint_command(self, joint_positions: Any, gripper: float | None = None) -> None:
        """Send one arm command without allowing a gripper update to overwrite it.

        The Isaac runner stores the requested gripper state and includes it in
        the same 9-DOF articulation command as the seven arm joints.  The
        gripper callback must therefore run first and only update state; it
        must not call ``ArticulationController.apply_action`` itself.
        """
        if gripper is not None and self._set_gripper_fn is not None:
            self._set_gripper_fn(float(gripper))
        if hasattr(joint_positions, "joint_positions"):
            command = joint_positions
        else:
            command = np.asarray(joint_positions, dtype=np.float64).reshape(-1)
        self._apply_joint_command_fn(command)

    def step(self, action: CanonicalAction) -> IsaacStepResult:
        """Execute one action cycle and return trace data."""
        target_pose = self.compute_target_pose(action)
        joint_positions = self.solve_ik(target_pose)
        self.apply_joint_command(joint_positions, action.gripper)
        return IsaacStepResult(target_pose, joint_positions, float(action.gripper))


def quat_wxyz_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    """Convert an Isaac Sim WXYZ quaternion to a 3x3 rotation matrix."""
    w, x, y, z = np.asarray(quaternion, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm([w, x, y, z]))
    if norm < 1e-12:
        raise ValueError("Quaternion norm is zero")
    w, x, y, z = np.asarray([w, x, y, z]) / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


# Backward-compatible name for callers that imported the old helper.  The
# bridge itself uses the explicit WXYZ name above so the convention is visible.
quat_xyzw_to_matrix = quat_wxyz_to_matrix
