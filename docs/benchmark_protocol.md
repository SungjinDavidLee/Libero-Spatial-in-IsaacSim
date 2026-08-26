# Benchmark protocol

## Purpose

Measure how the OpenVLA LIBERO-Spatial checkpoint behaves after its actions are
executed by a Franka in Isaac Sim 6.0.1 under a fixed bridge, camera, scene, and
evaluator.

## Fixed experiment

| Variable | Fixed value |
|---|---|
| Tasks | LIBERO Spatial 0–9 |
| Episodes per task | 50 |
| Total episodes | 500 |
| Seed | 7 |
| Maximum policy steps | 220 |
| Instruction | original LIBERO instruction |
| Camera | one `libero_agentview` RGB camera |
| OpenVLA checkpoint | `openvla/openvla-7b-finetuned-libero-spatial` |
| Unnormalization key | `libero_spatial` |
| Server crop | effective `0.35`, square center crop |
| Server output | `224×224` |
| Evaluator | strict placement, release, stability, and clearance checks |

For a fair model comparison, keep the task, scene, camera, action contract,
executor, evaluator, seed, and recording format fixed. Change only the model or
checkpoint.

## Input policy

- Use RGB plus the original instruction.
- Do not add a scene graph or relationship prompt to the policy input.
- Record depth for diagnostics, but do not count it as a policy input unless a
  separate depth-assisted ablation is explicitly labeled.

## Per-episode procedure

```mermaid
flowchart TD
    A[Reset scene and Franka] --> B[Capture agentview RGB]
    B --> C[Send RGB and instruction to OpenVLA]
    C --> D[Convert 7D action through Lula IK]
    D --> E[Execute and evaluate actual object state]
    E --> F[Save result, logs, and media]
```

Each episode records the seed, task, instruction, initial state, per-step
observations/actions when enabled, final pose metrics, termination reason, and
video/log artifacts.

## Reported metrics

- success count and success rate;
- 95% binomial confidence interval;
- failure and runtime-error count;
- timeout count as a failure subtype;
- IK-failure episode count;
- mean applied steps;
- final XY error and vertical gap;
- release and post-release clearance status.

## Interpretation rules

Do not add Timeout to Failure a second time. Do not interpret
`return_code=0` as task success. Do not compare this Isaac Sim result with an
older result that used a different evaluator or preprocessing contract.
