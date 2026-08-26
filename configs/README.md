# Configuration files

`libero_spatial_task_poses.json` is required by the Isaac Sim bridge runner.
The assembly script copies it from `${LIBERO_ROOT}/libero_spatial_task_poses.json`
into this directory.

Do not hard-code a machine-specific absolute path in the runner. Supply the
pose-file path through the command-line argument documented in
`docs/reproducibility.md`.
