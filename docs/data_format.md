# Data format

## Repository result layout

```text
results/
└── seed_7/
    ├── benchmark_report.json
    ├── summary.json
    ├── task_summary.csv
    └── episodes/
        └── task_00/
            └── episode_000/
                ├── episode_result.json
                ├── episode.log
                ├── raw_rgb.mp4
                ├── openvla_rgb.mp4
                └── depth_preview.mp4
```

## `episode_result.json`

The result object should preserve at least these fields:

```json
{
  "status": "success",
  "task_success": true,
  "success_step": 36,
  "termination_reason": "task_success_early",
  "processed_steps": 37,
  "applied_steps": 37,
  "ik_failures": 0,
  "xy_error_m": 0.01456,
  "vertical_gap_m": -0.00584,
  "footprint_ok": true,
  "support_height_ok": true,
  "placement_success": true,
  "post_release_stability_ok": true,
  "gripper_release_ok": true,
  "gripper_clear_ok": true,
  "gripper_clearance_required_m": 0.04
}
```

Failed episodes use the same schema with `task_success=false` and a diagnostic
`reason`. A normal runner exit code is stored separately as `return_code`.

## `summary.json`

The summary contains benchmark metadata and one row per episode:

```json
{
  "benchmark_label": "OpenVLA-LIBERO-Spatial-IsaacSim",
  "episodes_per_task": 50,
  "tasks": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
  "total_rows": 500,
  "seed": 7,
  "steps": 220,
  "server_url": "http://127.0.0.1:8000",
  "server_center_crop_area": 0.55,
  "rows": []
}
```

The `server_center_crop_area` field above is retained as recorded metadata. The
same-run server health/startup evidence shows that the effective crop was
`0.35`; both values must be reported separately in a final experiment record.

## Media meaning

| File | Meaning |
|---|---|
| `raw_rgb.mp4` | RGB captured from the Isaac Sim camera before server preprocessing |
| `openvla_rgb.mp4` | RGB preview returned after server preprocessing |
| `depth_preview.mp4` | Depth diagnostic preview; not an OpenVLA input in this run |
| `episode.log` | Runner, server contract, IK, physics, and termination diagnostics |

## Publication guidance

Keep aggregate JSON, per-task CSV, representative result JSON files, and a
small set of representative videos in the public repository. Store the full
500-episode media dump in a release or external archive, and document its
checksum and location.
