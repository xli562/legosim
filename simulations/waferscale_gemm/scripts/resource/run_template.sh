#!/usr/bin/env bash

# This is the template for run.sh

# Build and run the GEMM 2-D mesh simulation inside the `chiplet` container.
# Run from the host; prints the fresh run directory it creates.
set -eo pipefail

docker exec -u $(id -u):$(id -g) chiplet bash -c '
set -eo pipefail
cd /workspace/sim
source scripts/setup_env.sh
run_dir=<RUN_DIR>

make -C "<SIMULATION_ROOT>" \
    RUN_DIR="$run_dir" \
    <WORKLOAD_TYPE>

mkdir -p "$run_dir/cfg"
mkdir -p "$run_dir/src"
mkdir -p "$run_dir/bin"
chmod 755 "$run_dir"

printf "Output directory: %s\n" "$run_dir"
cd "$run_dir"
ulimit -Sn 65536
/workspace/sim/dependencies/interchiplet/bin/interchiplet \
    <SIM_CONFIG_YAML_PATH> \
    -w <MESH_WIDTH> \
    -H <MESH_HEIGHT> \
    -f <FLITS_PER_PACKAGE> \
    2>&1 | tee coordinator.log
printf "Done. See %s/coordinator.log\n" "$run_dir"
'
