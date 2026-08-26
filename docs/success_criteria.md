# Success criteria

## Definition

An episode is successful only when the bowl has been placed on the plate and
the gripper has released and cleared the bowl. Lifting the bowl alone is not a
success.

The effective success condition is the conjunction of the following checks:

```text
footprint_ok
∧ support_height_ok
∧ motion_stable_ok
∧ supported_ok
∧ placement_success
∧ post_release_stability_ok
∧ release_required
∧ gripper_open_ok
∧ gripper_clear_ok
∧ gripper_release_ok
```

The required gripper clearance is `0.04 m` above the placed bowl after release.

## Result fields

| Field | Meaning |
|---|---|
| `task_success` | Final boolean task result |
| `success_step` | Policy step at which the confirmed success was reached |
| `termination_reason` | Why the episode ended |
| `footprint_ok` | Bowl footprint is inside the plate tolerance |
| `support_height_ok` | Bowl height lies in the plate support band |
| `supported_ok` | Plate supports the bowl |
| `placement_success` | Combined placement condition |
| `gripper_release_ok` | Gripper released the bowl |
| `gripper_clear_ok` | Gripper cleared the bowl |
| `post_release_stability_ok` | Bowl remains stable after release |
| `gripper_clearance_required_m` | Required clearance, `0.04` m |

## Early termination

When the strict condition is confirmed for the configured number of samples and
physics steps, the evaluator returns:

```text
termination_reason = task_success_early
```

The representative success reason is:

```text
target bowl is resting on the plate and gripper is released and clear
```

## Failure interpretation

The following are not success:

- the gripper closes without a valid bowl grasp;
- the bowl is lifted but remains above the plate;
- the bowl touches the plate but its footprint is outside tolerance;
- the bowl is placed but the gripper is still holding it;
- the bowl is released but the gripper does not clear it by 4 cm;
- the bowl falls or moves out of the support band after release.

## Process result versus task result

`return_code=0` means the runner exited normally. It does not imply that the
task succeeded. Always inspect `task_success`, `termination_reason`, and the
placement fields in `episode_result.json`.
