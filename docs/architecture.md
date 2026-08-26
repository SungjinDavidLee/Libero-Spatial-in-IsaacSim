# System architecture

This document describes the OpenVLA–LIBERO Spatial–Isaac Sim bridge used for
the benchmark. The policy receives RGB and the original LIBERO instruction;
the runner converts the policy action into Isaac Sim control commands.

## End-to-end architecture

```mermaid
flowchart TD
    A[LIBERO task and pose JSON] --> B[Isaac Sim scene and agentview RGB]
    B --> C[OpenVLA HTTP server]
    C --> D[Runner action contract and Lula IK]
    D --> E[Franka articulation and placement evaluator]
    E --> F[Logs, JSON, RGB, depth, and videos]
```

## Runtime interaction

```mermaid
sequenceDiagram
    participant Sim as Isaac Sim
    participant Run as Runner
    participant VLA as OpenVLA server
    participant IK as Lula IK
    participant Eval as Evaluator

    Sim->>Run: RGB observation and state
    Run->>VLA: RGB + original instruction
    VLA-->>Run: 7D policy action and processed RGB preview
    Run->>IK: target EE pose in action frame
    IK-->>Run: Franka arm joint target
    Run->>Sim: arm articulation action and finger command
    Sim-->>Eval: object, support, gripper, and EE state
    Eval-->>Run: success or failure / termination reason
```

## Control paths

### Normal policy arm path

```text
OpenVLA 7D action
  → action canonicalization
  → LIBERO/Isaac frame conversion
  → target EE pose
  → Lula ArticulationKinematicsSolver
  → 7 Franka arm joint command
```

The runner preserves the articulation action indices returned by the Lula
solver. The arm is not moved to a bowl coordinate by the evaluator.

### Explicit direct-joint paths

The following direct paths are intentional and should be documented rather
than mistaken for policy teleportation:

1. Apply the configured initial Franka joint pose during reset.
2. Establish the initial gripper-open state using finger-only commands.
3. Hold or recover the last safe target according to the selected IK-failure policy.
4. Apply a finger-only close command after a close transition.

The default close-approach controller keeps the latest policy target active for
the configured settle window before applying the finger close. This is a
generic timing/controller augmentation; it contains no task-specific bowl
coordinate.

## Evaluation and artifacts

The evaluator is downstream of the simulator. It reads the actual bowl pose,
plate support relationship, footprint, gripper release, and post-release
clearance. The runner records the result together with raw RGB, server RGB,
depth preview, logs, and episode metadata.

## File responsibilities

| Component | Responsibility |
|---|---|
| `libero_spatial_environment.yaml` | Scene, assets, Franka reset pose, camera, material, and task settings |
| `libero_spatial_env_isaac601.py` | Isaac Sim stage, objects, camera frames, physics, and evaluator metrics |
| `run_openvla_isaac_bridge.py` | Observation, server request, action conversion, IK execution, capture, and result JSON |
| `adapters/` | Adapter boundary between canonical actions and Isaac commands |
| `contracts/` | Observation/action/frame/gripper contract definitions |
| `openvla_server.py` | OpenVLA model, HTTP endpoints, and server-side image preprocessing |
| `libero_spatial_task_poses.json` | LIBERO initial object and EEF pose source |

## Non-goals

The benchmark does not claim to run a separate external DINOv2 or
SigLIP–DINOv2 scene-graph detector. The documented policy input is RGB plus
the original instruction, and the depth stream is diagnostic for this run.
