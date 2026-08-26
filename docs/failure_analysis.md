# Failure analysis

## Overall result

The current Isaac Sim benchmark contains 500 episodes: 43 successes, 457
failures, and no runtime errors.

![Task success rate](../figures/task-success-rate.svg)

![Failure breakdown](../figures/failure-breakdown-by-task.svg)

## Failure categories

| Final category | Count | Share of all episodes |
|---|---:|---:|
| Placement/support condition not met | 418 | 83.6% |
| Bowl lifted or below support band | 29 | 5.8% |
| Footprint outside plate tolerance | 10 | 2.0% |
| Successful placement and release | 43 | 8.6% |
| **Total** | **500** | **100%** |

The 44 `horizon_timeout` episodes are a termination subtype of failure, not an
additional category to add to the table above.

## IK relationship

- 311/500 episodes (62.2%) contain an IK failure.
- Every episode with an IK failure is a failed episode in this run.
- No successful episode contains an IK failure.
- The default `ik_failure_policy=stop` can turn one failed target solve into an
  early episode stop.

This is a strong association, but it is not by itself proof that IK is the only
root cause. An unreachable or poorly aligned policy target can cause both the
IK failure and the placement failure.

![Task diagnostic heatmap](../figures/task-metric-heatmap.svg)

![XY error versus success](../figures/xy-error-vs-success.svg)

## Task-level pattern

| Task | Success | IK-failure episodes | Mean XY error (m) | Mean vertical gap (m) | Mean applied steps |
|---:|---:|---:|---:|---:|---:|
| 0 | 6/50 (12%) | 37 | 0.129 | -0.005 | 71 |
| 1 | 2/50 (4%) | 37 | 0.245 | +0.010 | 121 |
| 2 | 2/50 (4%) | 27 | 0.161 | +0.042 | 100 |
| 3 | 5/50 (10%) | 37 | 0.163 | +0.041 | 83 |
| 4 | 0/50 (0%) | 14 | 0.342 | +0.142 | 19 |
| 5 | 0/50 (0%) | 47 | 0.289 | +0.000 | 117 |
| 6 | 22/50 (44%) | 16 | 0.094 | +0.007 | 35 |
| 7 | 0/50 (0%) | 42 | 0.336 | +0.132 | 73 |
| 8 | 4/50 (8%) | 27 | 0.164 | +0.005 | 132 |
| 9 | 2/50 (4%) | 27 | 0.465 | +0.193 | 56 |

The pattern is consistent with the working hypothesis that distant, elevated,
or occluded target configurations are harder. The benchmark does not isolate
camera geometry, policy behavior, asset collision geometry, and IK reachability
as independent causal variables, so this should be presented as an observed
pattern rather than a causal conclusion.

## Physical and visual limitations

- OpenVLA receives RGB; depth is recorded for diagnostics only.
- The effective server crop is `0.35`, while one benchmark metadata field still
  says `0.55`.
- Gripper friction is logged as `5.0/5.0`, but native finger collision geometry
  was not exposed and a fallback binding was used.
- Some stove/cabinet assets produced invalid inertia or negative-mass PhysX
  warnings.

## Recommended ablations

1. Compare `ik_failure_policy=stop` with a diagnostic hold/observe policy.
2. Compare the effective crop values under the same seed and server process.
3. Compare RGB-only and depth-assisted target estimation separately.
4. Compare close-approach enabled and disabled with identical actions.
5. Verify native finger collision prims before interpreting friction results.
