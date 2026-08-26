# Reproducibility

## Benchmark record

| Parameter | Value |
|---|---|
| Simulator | Isaac Sim 6.0.1 |
| Policy checkpoint | `openvla/openvla-7b-finetuned-libero-spatial` |
| Unnormalization key | `libero_spatial` |
| Tasks | 0–9 |
| Episodes per task | 50 |
| Total episodes | 500 |
| Seed | 7 |
| Maximum policy steps | 220 |
| Camera | one `libero_agentview` RGB camera |
| Server crop | `center_crop=True`, `square_crop=True`, effective `0.35` |
| Server output | `224×224` |
| RGB policy input | yes |
| Depth policy input | no; diagnostic recording only |

The benchmark summary contains a historical/requested crop metadata value of
`0.55`, but the same-run server health and startup logs report the effective
value `0.35`. Reproduction must use the effective server value.

## Configure local paths

Use environment variables instead of committing machine-specific paths:

```bash
export ISAACSIM_ROOT=/path/to/isaacsim
export LIBERO_ROOT=/path/to/LIBERO
export BRIDGE_ROOT=${ISAACSIM_ROOT}/IsaacSimplerEnv/openvla_isaac_bridge
```

The pose file expected by the runner is:

```text
${LIBERO_ROOT}/libero_spatial_task_poses.json
```

The bridge runner filename used in this repository is:

```text
${BRIDGE_ROOT}/run_openvla_isaac_bridge.py
```

If the local checkout still has the previous filename, rename it once before
assembling the repository:

```bash
mv ${BRIDGE_ROOT}/run_openvla_isaac_scale_compensated_v10.py \
   ${BRIDGE_ROOT}/run_openvla_isaac_bridge.py
```

## Start the OpenVLA server

```bash
cd ${BRIDGE_ROOT}
mkdir -p ${LIBERO_ROOT}/experiments/logs
set -o pipefail

python openvla_server.py \
  --model openvla/openvla-7b-finetuned-libero-spatial \
  --unnorm-key libero_spatial \
  --host 127.0.0.1 \
  --port 8000 \
  --device cuda \
  --dtype bfloat16 \
  --center-crop \
  --square-crop \
  --center-crop-area 0.35 \
  2>&1 | tee ${LIBERO_ROOT}/experiments/logs/openvla_server.log

echo "server_exit_code=${PIPESTATUS[0]}"
```

Verify that the server used the intended process and crop:

```bash
ps -eo pid,lstart,args \
  | grep -E '[o]penvla_server(_libero_zoom_crop)?\.py|[p]ython.*8000' \
  | tee ${LIBERO_ROOT}/experiments/logs/openvla_server_process.log

curl -fsS --max-time 5 http://127.0.0.1:8000/health \
  | tee ${LIBERO_ROOT}/experiments/logs/openvla_health.json \
  | jq '{ok, center_crop, square_crop, crop_area, image_size,
         linear_zoom, preprocess_owner, returns_processed_rgb,
         supports_policy_crop}'
```

Expected effective values include `ok=true`, `crop_area=0.35`,
`image_size=224`, and `preprocess_owner="server_only"`.

## Run one Isaac Sim episode

```bash
${ISAACSIM_ROOT}/python.sh \
  ${BRIDGE_ROOT}/run_openvla_isaac_bridge.py \
  --env-script ${BRIDGE_ROOT}/libero_spatial_env_isaac601.py \
  --config ${BRIDGE_ROOT}/libero_spatial_environment.yaml \
  --pose-json-path ${LIBERO_ROOT}/libero_spatial_task_poses.json \
  --task-id 0 \
  --seed 7 \
  --server-url http://127.0.0.1:8000 \
  --steps 220 \
  --capture-dir ${LIBERO_ROOT}/experiments/reproduction/task_00/episode_000 \
  --episode-id episode_000 \
  --capture-every-n-steps 1 \
  --sim-steps-per-action 10 \
  --task-success-confirmation-samples 3 \
  --task-success-confirmation-physics-steps 10 \
  2>&1 | tee ${LIBERO_ROOT}/experiments/logs/task0_reproduction.log

echo "runner_exit_code=${PIPESTATUS[0]}"
```

## Expected episode artifacts

```text
${LIBERO_ROOT}/experiments/reproduction/task_00/episode_000/
├── episode_result.json
├── episode.log
├── raw_rgb.mp4
├── openvla_rgb.mp4
└── depth_preview.mp4
```

The process return code and the task result are different fields. A normal
process exit (`return_code=0`) does not imply `task_success=true`.

## Assemble the GitHub repository

From the extracted package directory, run the included collector:

```bash
bash scripts/assemble_github_repo.sh \
  /path/to/Libero-OpenVLA-Benchmark-in-IsaacSim
```

The collector creates the destination directories with `mkdir -p` and copies
the required bridge/configuration files with `cp`. It also copies available
aggregate results and server health/startup evidence. Full episode videos,
NPZ files, model weights, credentials, and unlicensed vendor USD assets are
not copied automatically.

## Package and hardware note

The original experiment used a CUDA-capable GPU and the Isaac Sim Python
launcher. Do not commit model weights, credentials, or large USD assets. Keep
their acquisition instructions and checksums in a separate manifest when the
full project repository is published.
