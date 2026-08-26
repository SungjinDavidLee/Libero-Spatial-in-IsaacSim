# Action and observation contract

## Observation contract

| Field | Value |
|---|---|
| Policy camera | `libero_agentview` |
| Isaac prim | `/World/agentview` |
| Camera position | `[0.658613, 0.0, 1.610350]` m |
| Camera orientation | `[0.638018, 0.304850, 0.304850, 0.638018]` WXYZ |
| Raw RGB shape | `(480, 640, 3)` |
| Raw depth shape | `(480, 640)` |
| Horizontal/vertical FOV | `87° / 58°` |
| Horizontal flip | image-only `true` |
| Image rotation | `false` |

The horizontal flip is an image convention correction. It does not change the
camera pose, intrinsics, or physics frame.

## Server preprocessing contract

```text
Isaac raw RGB 640×480
  → HTTP /predict
  → square center crop
  → effective crop_area = 0.35
  → 224×224 processor input
  → OpenVLA inference
```

The server health contract for the benchmark is:

```json
{
  "center_crop": true,
  "square_crop": true,
  "crop_area": 0.35,
  "image_size": 224,
  "preprocess_owner": "server_only",
  "returns_processed_rgb": true
}
```

Only RGB and the original LIBERO instruction are sent to OpenVLA in this
benchmark. Depth is captured for diagnostics and comparison, not used as an
additional policy input.

## Action contract

The policy action has seven components:

```text
[Δx, Δy, Δz, Δrx, Δry, Δrz, gripper]
```

| Component | Runner interpretation |
|---|---|
| `Δx, Δy, Δz` | normalized translation delta, scale `0.05 m` |
| `Δrx, Δry, Δrz` | normalized rotation delta, scale `0.5 rad` |
| `gripper` | boundary-normalized gripper command |
| Arm target | target EE pose in the configured action frame |
| Arm solver | Lula `ArticulationKinematicsSolver` |
| Arm output | seven Franka arm joint targets |

## Gripper convention

At the server boundary, the recorded LIBERO/OpenVLA convention is:

```text
0 = close
1 = open
```

The internal Isaac signed convention is:

```text
+1 = open
-1 = close
```

The adapter performs the convention conversion once at the boundary. A close
transition may then trigger a finger-only close command after the policy target
has been approached. This timing path is not a bowl-specific success shortcut.

## Coordinate and solver contract

```text
LIBERO action frame
  → canonical action
  → configured world/action-frame conversion
  → EE target pose
  → Lula IK with current joint state as seed
  → Isaac articulation action
```

Initialization may directly set the known Franka joint pose so the Isaac scene
starts in the intended LIBERO-equivalent configuration. That reset operation
is separate from policy-time arm control.

## Contract diagnostics

Each run should record:

- raw RGB shape and frame count;
- OpenVLA preview frame count;
- depth frame count;
- action dimension and gripper convention;
- base, EE prim, Lula EE frame, and action frame;
- IK failure count and selected failure policy;
- server health response and startup crop value.
