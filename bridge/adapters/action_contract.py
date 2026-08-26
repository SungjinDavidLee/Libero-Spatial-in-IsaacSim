"""OpenVLA 7-D action contract used by Isaac Sim and real Franka.

The LIBERO-finetuned OpenVLA checkpoint returns the native LIBERO OSC_POSE
controller action after ``predict_action(..., unnorm_key="libero_spatial")``::

    [dx, dy, dz, drx, dry, drz, gripper]

The first six values are controller-normalized values, not metres/radians.
LIBERO/robosuite maps the first three values to +/-0.05 m and the next three
values to +/-0.5 rad.  This module performs that conversion once, before the
Isaac or real-robot adapter consumes the action.

This module does not guess a camera/base axis permutation.  If the policy and
Isaac world are not already calibrated to the same frame, pass an explicit
3x3 rotation with ``frame_rotation``.

The LIBERO EEF pose is a Cartesian pose, not a 7-D action.  Its fixed
``panda_hand -> right_gripper`` tool transform is therefore handled by the
Isaac bridge after this action contract, immediately before Lula IK.  This
module only decodes/scales the six action values and gripper state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


# Native LIBERO OSC_POSE controller ranges.  Keep these as explicit constants
# so the Isaac and real-Franka adapters can share the same action contract.
LIBERO_OSC_POSE_TRANSLATION_SCALE_M = np.asarray([0.05, 0.05, 0.05], dtype=np.float64)
LIBERO_OSC_POSE_ROTATION_SCALE_RAD = np.asarray([0.5, 0.5, 0.5], dtype=np.float64)


@dataclass(frozen=True)
class CanonicalAction:
    """A validated, named OpenVLA action in one declared frame."""

    position_delta: np.ndarray
    rotation_delta: np.ndarray
    gripper: float
    frame: str = "isaac_world"

    def __post_init__(self) -> None:
        position = np.asarray(self.position_delta, dtype=np.float64).reshape(-1)
        rotation = np.asarray(self.rotation_delta, dtype=np.float64).reshape(-1)
        if position.size != 3 or rotation.size != 3:
            raise ValueError("CanonicalAction position and rotation must each have 3 values")
        if not np.all(np.isfinite(position)) or not np.all(np.isfinite(rotation)):
            raise ValueError("CanonicalAction contains a non-finite value")
        if float(self.gripper) not in (-1.0, 1.0):
            raise ValueError("CanonicalAction gripper must be +1 (open) or -1 (close)")

    def as_array(self) -> np.ndarray:
        """Return ``[dx,dy,dz,drx,dry,drz,gripper]`` as float32."""
        return np.concatenate(
            [
                np.asarray(self.position_delta, dtype=np.float32).reshape(3),
                np.asarray(self.rotation_delta, dtype=np.float32).reshape(3),
                np.asarray([self.gripper], dtype=np.float32),
            ]
        )


def _to_numpy(action: Any) -> np.ndarray:
    """Convert a list, NumPy array, Torch tensor, or named mapping to 1-D."""
    if isinstance(action, Mapping):
        if "action" in action:
            action = action["action"]
        else:
            # OpenVLA wrappers sometimes return its named fields instead of a
            # flat seven-element vector.
            field_sets = (
                ("world_vector", "rotation_delta", "open_gripper"),
                ("world_vector", "rotation_delta", "gripper"),
            )
            for keys in field_sets:
                if all(key in action for key in keys):
                    action = np.concatenate(
                        [
                            _to_numpy(action[keys[0]]).reshape(-1),
                            _to_numpy(action[keys[1]]).reshape(-1),
                            _to_numpy(action[keys[2]]).reshape(-1),
                        ]
                    )
                    break
            else:
                raise ValueError(
                    "Action mapping must contain 'action' or the OpenVLA named fields"
                )

    if hasattr(action, "detach"):
        action = action.detach().cpu().numpy()
    return np.asarray(action, dtype=np.float64).reshape(-1)


def decode_openvla_action(action: Any) -> dict[str, np.ndarray | float]:
    """Decode a flat or named OpenVLA action into its seven components."""
    values = _to_numpy(action)
    if values.size != 7:
        raise ValueError(f"Expected a 7D OpenVLA action, received shape {values.shape}")
    if not np.all(np.isfinite(values)):
        raise ValueError("OpenVLA action contains NaN or infinity")
    return {
        "world_vector": values[0:3].copy(),
        "rotation_delta": values[3:6].copy(),
        "open_gripper": float(values[6]),
    }


def _expand_scale(scale: float | Sequence[float], name: str) -> np.ndarray:
    """Return a finite, positive three-axis scale vector."""
    values = np.asarray(scale, dtype=np.float64).reshape(-1)
    if values.size == 1:
        values = np.repeat(values, 3)
    if values.size != 3:
        raise ValueError(f"{name} must be a scalar or a 3-element sequence")
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError(f"{name} must contain finite positive values")
    return values


def convert_gripper(
    value: Any,
    *,
    mode: str = "auto",
    open_threshold: float = 0.70,
    close_threshold: float = 0.30,
    previous: float | None = None,
) -> float:
    """Convert a policy gripper value to ``+1=open`` or ``-1=close``.

    Modes:
      ``signed``: negative closes, zero or positive opens.
      ``unit_interval``: values >= ``open_threshold`` open and values <=
      ``close_threshold`` close.  Values in between hold the previous state.
      ``auto``: use ``unit_interval`` for values in [0,1], otherwise signed.
    """
    scalar = float(_to_numpy(value)[0])
    mode = str(mode).lower()
    if mode == "auto":
        mode = "unit_interval" if 0.0 <= scalar <= 1.0 else "signed"

    if mode == "signed":
        return 1.0 if scalar >= 0.0 else -1.0
    if mode == "unit_interval":
        if scalar >= float(open_threshold):
            return 1.0
        if scalar <= float(close_threshold):
            return -1.0
        if previous is not None:
            return 1.0 if float(previous) >= 0.0 else -1.0
        return 1.0 if scalar >= 0.5 else -1.0
    if mode == "binary":
        return 1.0 if scalar > 0.5 else -1.0
    raise ValueError("gripper mode must be one of: auto, signed, unit_interval, binary")


def canonicalize_action(
    action: Any,
    *,
    source_frame: str = "libero_world",
    target_frame: str = "isaac_world",
    frame_rotation: np.ndarray | Sequence[Sequence[float]] | None = None,
    gripper_mode: str = "auto",
    gripper_previous: float | None = None,
    open_threshold: float = 0.70,
    close_threshold: float = 0.30,
    translation_scale: float | Sequence[float] = LIBERO_OSC_POSE_TRANSLATION_SCALE_M,
    rotation_scale: float | Sequence[float] = LIBERO_OSC_POSE_ROTATION_SCALE_RAD,
    invert_gripper_output: bool = False,
) -> CanonicalAction:
    """Create the common action consumed by Isaac and real-robot adapters.

    ``translation_scale`` and ``rotation_scale`` convert native LIBERO
    controller units to metres and radians.  Pass ``1.0`` for either value
    only when the caller already supplies metric SI units.

    ``frame_rotation`` is the calibrated rotation that maps the policy action
    frame into the target frame.  Identity is used when it is omitted and the
    frame names must then match.  No axis swap is inferred automatically.
    """
    decoded = decode_openvla_action(action)
    position = np.asarray(decoded["world_vector"], dtype=np.float64) * _expand_scale(
        translation_scale, "translation_scale"
    )
    rotation = np.asarray(decoded["rotation_delta"], dtype=np.float64) * _expand_scale(
        rotation_scale, "rotation_scale"
    )

    if frame_rotation is None:
        if source_frame != target_frame:
            raise ValueError(
                "source_frame and target_frame differ; supply the calibrated "
                "3x3 frame_rotation instead of guessing axis directions"
            )
    else:
        frame_rotation = np.asarray(frame_rotation, dtype=np.float64)
        if frame_rotation.shape != (3, 3):
            raise ValueError(f"frame_rotation must have shape (3,3), got {frame_rotation.shape}")
        if not np.allclose(frame_rotation.T @ frame_rotation, np.eye(3), atol=1e-5):
            raise ValueError("frame_rotation must be an orthonormal rotation matrix")
        if np.linalg.det(frame_rotation) < 0.0:
            raise ValueError("frame_rotation must have determinant +1")
        position = frame_rotation @ position
        rotation = frame_rotation @ rotation

    gripper = convert_gripper(
        decoded["open_gripper"],
        mode=gripper_mode,
        open_threshold=open_threshold,
        close_threshold=close_threshold,
        previous=gripper_previous,
    )
    if invert_gripper_output:
        gripper = -gripper

    return CanonicalAction(
        position_delta=position,
        rotation_delta=rotation,
        gripper=gripper,
        frame=target_frame,
    )
