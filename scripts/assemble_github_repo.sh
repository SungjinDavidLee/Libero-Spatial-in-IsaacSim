#!/usr/bin/env bash
set -euo pipefail

# Assemble a runnable/documented GitHub tree from the local Isaac Sim/LIBERO
# installation. The script copies source/configuration/evidence files only;
# it does not copy model weights or the complete benchmark media tree.

PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

ISAACSIM_ROOT="${ISAACSIM_ROOT:-/home/user/isaacsim}"
LIBERO_ROOT="${LIBERO_ROOT:-/home/user/LIBERO}"
BRIDGE_ROOT="${BRIDGE_ROOT:-${ISAACSIM_ROOT}/IsaacSimplerEnv/openvla_isaac_bridge}"
ASSET_ROOT="${ASSET_ROOT:-${ISAACSIM_ROOT}/IsaacSimplerEnv/assets}"
BENCHMARK_ROOT="${BENCHMARK_ROOT:-${LIBERO_ROOT}/experiments/benchmark_task0_9_50_direct_close}"
LOG_ROOT="${LOG_ROOT:-${LIBERO_ROOT}/experiments/logs}"
DEST_ROOT="${1:-${PWD}/Libero-OpenVLA-Benchmark-in-IsaacSim}"

mkdir -p \
  "${DEST_ROOT}/bridge/adapters" \
  "${DEST_ROOT}/bridge/contracts" \
  "${DEST_ROOT}/configs" \
  "${DEST_ROOT}/docs" \
  "${DEST_ROOT}/figures" \
  "${DEST_ROOT}/data/source_screenshots" \
  "${DEST_ROOT}/results/server" \
  "${DEST_ROOT}/results/selected_episodes" \
  "${DEST_ROOT}/scripts" \
  "${DEST_ROOT}/assets"

copy_required() {
  local source_path="$1"
  local destination_path="$2"
  if [[ ! -f "${source_path}" ]]; then
    printf 'ERROR: required file not found: %s\n' "${source_path}" >&2
    exit 1
  fi
  cp "${source_path}" "${destination_path}"
}

copy_optional() {
  local source_path="$1"
  local destination_path="$2"
  if [[ -f "${source_path}" ]]; then
    cp "${source_path}" "${destination_path}"
    printf 'copied: %s\n' "${source_path}"
  fi
}

copy_tree_optional() {
  local source_dir="$1"
  local destination_dir="$2"
  if [[ -d "${source_dir}" ]]; then
    cp -a "${source_dir}/." "${destination_dir}/"
    printf 'copied directory: %s\n' "${source_dir}"
  fi
}

# Copy the documentation package already present in the extracted ZIP.
copy_required "${PACKAGE_ROOT}/README.md" "${DEST_ROOT}/README.md"
copy_optional "${PACKAGE_ROOT}/.gitignore" "${DEST_ROOT}/.gitignore"
copy_tree_optional "${PACKAGE_ROOT}/docs" "${DEST_ROOT}/docs"
copy_tree_optional "${PACKAGE_ROOT}/figures" "${DEST_ROOT}/figures"
copy_tree_optional "${PACKAGE_ROOT}/data" "${DEST_ROOT}/data"
copy_tree_optional "${PACKAGE_ROOT}/configs" "${DEST_ROOT}/configs"
copy_tree_optional "${PACKAGE_ROOT}/assets" "${DEST_ROOT}/assets"
copy_tree_optional "${PACKAGE_ROOT}/scripts" "${DEST_ROOT}/scripts"

# Core bridge files. The source machine should use the new runner filename.
copy_required "${BRIDGE_ROOT}/libero_spatial_environment.yaml" \
  "${DEST_ROOT}/bridge/libero_spatial_environment.yaml"
copy_required "${BRIDGE_ROOT}/libero_spatial_env_isaac601.py" \
  "${DEST_ROOT}/bridge/libero_spatial_env_isaac601.py"
copy_required "${BRIDGE_ROOT}/run_openvla_isaac_bridge.py" \
  "${DEST_ROOT}/bridge/run_openvla_isaac_bridge.py"
copy_required "${BRIDGE_ROOT}/openvla_server.py" \
  "${DEST_ROOT}/bridge/openvla_server.py"

# Adapter/contract files may be stored as directories or as named Python files
# directly below the bridge root.
copy_tree_optional "${BRIDGE_ROOT}/adapters" "${DEST_ROOT}/bridge/adapters"
copy_tree_optional "${BRIDGE_ROOT}/contracts" "${DEST_ROOT}/bridge/contracts"
for source_path in "${BRIDGE_ROOT}"/*adapter*.py "${BRIDGE_ROOT}"/*contract*.py; do
  if [[ -f "${source_path}" ]]; then
    case "${source_path}" in
      *adapter*) cp "${source_path}" "${DEST_ROOT}/bridge/adapters/" ;;
      *contract*) cp "${source_path}" "${DEST_ROOT}/bridge/contracts/" ;;
    esac
  fi
done

# Pose data required by the runner.
copy_required "${LIBERO_ROOT}/libero_spatial_task_poses.json" \
  "${DEST_ROOT}/configs/libero_spatial_task_poses.json"

# Include the custom fixed scene only when it exists. Vendor/large USD assets
# remain external and are documented in assets/README.md.
copy_optional "${ASSET_ROOT}/fixed_objects.usd" \
  "${DEST_ROOT}/assets/fixed_objects.usd"

# Aggregate benchmark data is already in the package; copy it into results and
# overwrite it with the local run's aggregate files when those files exist.
copy_required "${PACKAGE_ROOT}/data/benchmark_report.json" \
  "${DEST_ROOT}/results/benchmark_report.json"
copy_required "${PACKAGE_ROOT}/data/summary.json" \
  "${DEST_ROOT}/results/summary.json"
copy_optional "${BENCHMARK_ROOT}/benchmark_report.json" \
  "${DEST_ROOT}/results/benchmark_report.json"
copy_optional "${BENCHMARK_ROOT}/summary.json" \
  "${DEST_ROOT}/results/summary.json"
copy_optional "${LIBERO_ROOT}/experiments/benchmark_report.json" \
  "${DEST_ROOT}/results/benchmark_report.json"
copy_optional "${LIBERO_ROOT}/experiments/summary.json" \
  "${DEST_ROOT}/results/summary.json"

# Copy health/startup/process evidence, but not every episode log.
for source_path in \
  "${LOG_ROOT}"/openvla_server*.log \
  "${LOG_ROOT}"/openvla_health*.json \
  "${LOG_ROOT}"/openvla_server_process*.log; do
  if [[ -f "${source_path}" ]]; then
    cp "${source_path}" "${DEST_ROOT}/results/server/"
  fi
done

cat <<EOF
Repository assembled at:
  ${DEST_ROOT}

Included:
  - bridge source, adapter/contract files, pose JSON
  - documentation, figures, aggregate benchmark data
  - available fixed_objects.usd and server health/startup evidence

Not copied:
  - model weights and credentials
  - the complete raw benchmark media tree
  - vendor/large USD assets without an explicit redistribution license
EOF
