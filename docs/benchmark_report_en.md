# OpenVLA–LIBERO Spatial–Isaac Sim benchmark report

> Reporting basis: 2026-08-26  
> Benchmark: `OpenVLA-LIBERO-Spatial-IsaacSim`  
> Scope: LIBERO Spatial Tasks 0–9, 50 episodes per task

한국어 보고서는 [`benchmark_report_ko.md`](benchmark_report_ko.md)에서 확인할 수 있다.

## Visual summary

![Task success rate](../figures/task-success-rate.svg)

![Episode outcome composition](../figures/failure-breakdown-by-task.svg)

![Task diagnostic heatmap](../figures/task-metric-heatmap.svg)

![XY error versus success](../figures/xy-error-vs-success.svg)

![Camera input comparison](../figures/camera-contract-comparison.png)

The figures are generated from the latest `benchmark_report.json` and
`summary.json`. The camera figure is a visual comparison of the supplied
screenshots; calibrated frame measurements are required for geometric claims.

## 1. Executive summary

The current configuration completed all 500 episodes with **43 successes, 457
failures, and 0 runtime errors**.

| Item | Result |
|---|---:|
| Tasks | 10 (0–9) |
| Episodes per task | 50 |
| Total episodes | 500 |
| Successes | 43 |
| Failures | 457 |
| Runtime errors | 0 |
| Overall success rate | **8.6%** |
| Overall 95% CI | 6.4–11.4% |
| Mean applied policy steps | 80.8 |
| Fixed seed | 7 |
| Maximum policy steps | 220 |

Task 6 had the highest success rate at **44.0%**. Tasks 4, 5, and 7 had no
successful episodes.

The low result is not explained by server crashes or failed video capture. All
500 episodes produced result records. The dominant recorded failure was that
the target bowl did not reach a valid plate footprint and support height.

## 2. Task-level results

`Timeout` is a subtype of `Failure`. Therefore, `Success + Failure = 50` for
each task; Timeout must not be added to Failure a second time.

| Task | Target relation | Episodes | Success | Failure | Error | Timeout | Success rate | 95% CI | Mean applied steps |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | between plate and ramekin | 50 | 6 | 44 | 0 | 5 | 12.0% | 5.6–23.8% | 71.3 |
| 1 | next to ramekin | 50 | 2 | 48 | 0 | 3 | 4.0% | 1.1–13.5% | 121.4 |
| 2 | table center | 50 | 2 | 48 | 0 | 13 | 4.0% | 1.1–13.5% | 100.0 |
| 3 | on cookie box | 50 | 5 | 45 | 0 | 4 | 10.0% | 4.3–21.4% | 82.7 |
| 4 | inside top drawer | 50 | 0 | 50 | 0 | 1 | 0.0% | 0.0–7.1% | 19.4 |
| 5 | on ramekin | 50 | 0 | 50 | 0 | 1 | 0.0% | 0.0–7.1% | 116.5 |
| 6 | next to cookie box | 50 | 22 | 28 | 0 | 0 | **44.0%** | 31.2–57.7% | **35.4** |
| 7 | on stove | 50 | 0 | 50 | 0 | 2 | 0.0% | 0.0–7.1% | 73.2 |
| 8 | next to plate | 50 | 4 | 46 | 0 | 13 | 8.0% | 3.2–18.8% | 131.9 |
| 9 | on wooden cabinet | 50 | 2 | 48 | 0 | 2 | 4.0% | 1.1–13.5% | 56.2 |
| **Total** | — | **500** | **43** | **457** | **0** | **44** | **8.6%** | **6.4–11.4%** | **80.8** |

## 3. Failure and termination analysis

The final failure reasons for the 457 failed episodes were:

| Final reason | Count | Share of failures |
|---|---:|---:|
| Bowl footprint is not on the plate and support height is not met | 418 | 91.5% |
| Bowl is lifted from or below the plate support band | 29 | 6.3% |
| Bowl footprint is outside the plate tolerance | 10 | 2.2% |
| **Total failures** | **457** | **100%** |

Termination reasons were:

| Termination reason | Count | Meaning |
|---|---:|---|
| `task_success_early` | 43 | Strict success condition confirmed |
| `stopped_before_requested_horizon` | 413 | IK failure or safety stop before 220 steps |
| `horizon_timeout` | 44 | 220 steps reached without success |

### IK relationship

- 311/500 episodes (62.2%) contain one IK failure.
- Every episode with an IK failure is a failed episode in this run.
- None of the 43 successful episodes contains an IK failure.
- The default `ik_failure_policy=stop` can terminate an episode after one failed
  target solve.

This is a strong association, not proof that IK is the only root cause. A policy
target that is misaligned or unreachable can cause both the IK failure and the
placement failure.

## 4. Strict success criterion

Lifting the bowl is not sufficient. Success requires the bowl to be placed on
the plate, released, and cleared by the gripper.

The evaluator confirms:

- bowl footprint inside the plate tolerance;
- bowl at the plate support height;
- stable physical support;
- gripper release and open state;
- gripper clearance of at least `0.04 m` above the bowl;
- post-release bowl stability.

The representative success reason is:

```text
target bowl is resting on the plate and gripper is released and clear
```

The successful ZIP results report `footprint_ok`, `support_height_ok`,
`motion_stable_ok`, `supported_ok`, `placement_success`,
`post_release_stability_ok`, `release_required`, `gripper_open_ok`,
`gripper_clear_ok`, and `gripper_release_ok` as true.

## 5. Representative successful episodes

The following supplied ZIP files are representative examples, not the complete
set of 43 successes.

| Task | ZIP | Episode | Success step | Processed steps |
|---:|---|---|---:|---:|
| 0 | `episode_019task00.zip` | `episode_019` | 36 | 37 |
| 1 | `episode_027task01.zip` | `episode_027` | 49 | 50 |
| 2 | `episode_047task02.zip` | `episode_047` | 66 | 67 |
| 3 | `episode_027task03.zip` | `episode_027` | 96 | 97 |
| 6 | `episode_041task06.zip` | `episode_041` | 43 | 44 |
| 8 | `episode_044task08.zip` | `episode_044` | 87 | 88 |
| 9 | `episode_005task09.zip` | `episode_005` | 125 | 126 |

Tasks 4, 5, and 7 have no success ZIP because the benchmark produced no
successful episode for those tasks.

## 6. Observed task pattern

The supplied video observations suggest that distant, elevated, or occluded
targets are harder. The aggregate results are consistent with that hypothesis:

- Task 4, inside the top drawer: 0% success and mean applied steps 19.4.
- Task 7, on the stove: 0% success, mean XY error 0.336 m, mean vertical gap
  0.132 m.
- Task 9, on the wooden cabinet: 4% success, mean XY error 0.465 m, mean
  vertical gap 0.193 m.
- Task 6, next to the cookie box: 44% success, mean XY error 0.094 m, and the
  shortest mean applied trajectory at 35.4 steps.

This is an observed task-level pattern, not an isolated causal measurement of
camera projection. Camera geometry, RGB perception, asset geometry, contact
physics, action scaling, and IK reachability still need separate ablations.

## 7. System architecture

```mermaid
flowchart TD
    A[LIBERO task and pose JSON] --> B[Isaac Sim scene and agentview RGB]
    B --> C[OpenVLA HTTP server]
    C --> D[Runner action contract and Lula IK]
    D --> E[Franka articulation and placement evaluator]
    E --> F[Logs, JSON, RGB, depth, and videos]
```

### Episode control state

```mermaid
stateDiagram-v2
    [*] --> Reset
    Reset --> Observe
    Observe --> ServerInference
    ServerInference --> CanonicalizeAction
    CanonicalizeAction --> LulaIK
    LulaIK --> Execute
    Execute --> EvaluatePlacement
    EvaluatePlacement --> Success: plate placement + release + 4cm clear
    EvaluatePlacement --> Observe: continue
    LulaIK --> Failure: IK failure and stop policy
    Success --> [*]
    Failure --> [*]
```

### Episode artifact lineage

```mermaid
flowchart TD
    A[Task 0–9] --> B[Episode]
    B --> C[raw_rgb.mp4]
    B --> D[openvla_rgb.mp4]
    B --> E[depth_preview.mp4]
    B --> F[episode.log]
    B --> G[episode_result.json]
```

## 8. Camera and server contract

### Isaac Sim camera

| Item | Configuration |
|---|---|
| Profile | `libero_agentview` |
| Prim | `/World/agentview` |
| Position | `[0.658613, 0.0, 1.610350]` m |
| Orientation | `[0.638018, 0.304850, 0.304850, 0.638018]` WXYZ |
| Resolution | `640×480` |
| FOV | `87°×58°` |
| `flip_horizontal` | `true` |
| `rotate_180` | `false` |
| Table calibration | `already_aligned`, approximately zero delta |

The horizontal flip is an image-convention correction. It does not physically
flip the camera pose, intrinsics, or physics frame.

### RGB and depth

- RGB is sent to the OpenVLA server.
- Depth is recorded for `depth_preview.mp4` and diagnostics.
- Depth is not used as an additional OpenVLA input in this benchmark.
- No independent external DINOv2 or SigLIP–DINOv2 scene-graph execution is
  evidenced by the supplied runner/server logs.

### Effective server settings

| Item | Value |
|---|---|
| Model | `openvla/openvla-7b-finetuned-libero-spatial` |
| Unnormalization key | `libero_spatial` |
| Device / dtype | `cuda` / `bfloat16` |
| Address | `127.0.0.1:8000` |
| Center crop | `true` |
| Square crop | `true` |
| **Effective crop area** | **0.35** |
| Image size | `224×224` |
| Linear zoom | `1.6903085` |
| Preprocess owner | `server_only` |
| Processed RGB returned | `true` |

One benchmark metadata field still reports `0.55`; the same-run health/startup
logs report the effective value `0.35`. Reproduction and comparisons must use
the effective server value.

## 9. Control-path transparency

Normal arm movement follows:

```text
OpenVLA 7D action
  → canonical action
  → LIBERO/Isaac frame conversion
  → target EE pose
  → Lula ArticulationKinematicsSolver
  → seven Franka arm joint targets
```

Direct paths remain only for intentional controller behavior:

1. Apply the configured initial Franka joint pose at reset.
2. Establish the initial gripper-open state.
3. Hold or recover the last safe target after an IK failure, according to policy.
4. Apply a finger-only close command after a close transition.

The default close-approach timing keeps the latest policy target active for its
settle window before applying the finger close. It is a generic controller
augmentation, not a bowl-coordinate teleport or forced-success mechanism.

## 10. Contact and physics notes

The logs report:

```text
static_friction=5.000 | dynamic_friction=5.000 | restitution=0.000
```

However, native finger collision prims were not exposed and fallback bindings
were used. Stove/cabinet assets also produced invalid-inertia or negative-mass
PhysX warnings. These warnings limit the physical interpretation of elevated
and support-object tasks.

## 11. Reproduction

See [`reproducibility.md`](reproducibility.md) for path-portable server and
single-episode commands. The intended local variables are:

```bash
export ISAACSIM_ROOT=/path/to/isaacsim
export LIBERO_ROOT=/path/to/LIBERO
export BRIDGE_ROOT=${ISAACSIM_ROOT}/IsaacSimplerEnv/openvla_isaac_bridge
```

The benchmark output root used for the reported run was:

```text
${LIBERO_ROOT}/experiments/benchmark_task0_9_50_direct_close
```

## 12. Limitations and next steps

1. All episodes use seed 7; multi-seed generalization is not measured.
2. Crop metadata and effective server crop must be recorded separately.
3. The benchmark is RGB-only for policy input; depth-assisted estimation is a
   separate ablation.
4. The 43 successful episodes are represented by only seven supplied ZIPs.
5. IK stop/hold/observe policies, crop values, close approach, and native finger
   collision geometry should be ablated independently.

## Evidence files

```text
benchmark_report.json
summary.json
benchmark_task0_9_50_direct_close.log
episode_result00-1.json ... episode_result09-2.json
episode_019task00.zip
episode_027task01.zip
episode_047task02.zip
episode_027task03.zip
episode_041task06.zip
episode_044task08.zip
episode_005task09.zip
openvla_server_same_run_20260826.log
openvla_health_same_benchmark.json
```
