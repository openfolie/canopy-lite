#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 || ( "$1" != cpu && "$1" != vulkan ) ]]; then
  echo "usage: run-series.sh cpu|vulkan BIN_DIRECTORY VERIFIED_MODEL" >&2
  exit 2
fi

series="$1"
bin_directory="$2"
model_file="$3"
output_dir="$(cd "$(dirname "$0")" && pwd)"
run_pair() {
  local label="$1" executable="$2" backend="$3" mask="$4" cache="$5" trial="$6"
  python3 "$output_dir/run-baseline.py" "$bin_directory/$executable" "$model_file" \
    "$backend" "$cache" "$mask" --first-trial "$trial" --workload prefill --workload decode \
    >> "$output_dir/$label.jsonl"
}

if [[ "$series" == cpu ]]; then
  cpu_reference() {
    run_pair cpu-p-warm inference-probe-cpu cpu 0,2 warm "$1"
  }
  cpu_comparator() {
    run_pair llama-p-warm llama-probe cpu 0,2 warm "$1"
  }
  for trial in 1 2 3 4 5; do
    if (( trial % 2 )); then
      cpu_reference "$trial"
      cpu_comparator "$trial"
    else
      cpu_comparator "$trial"
      cpu_reference "$trial"
    fi
    run_pair cpu-e-warm inference-probe-cpu cpu 4,8 warm "$trial"
    run_pair cpu-mixed-warm inference-probe-cpu cpu 0,2,4,5,6,7,8,9,10,11 warm "$trial"
    run_pair cpu-all-warm inference-probe-cpu cpu 0,1,2,3,4,5,6,7,8,9,10,11 warm "$trial"
  done
  for trial in 1 2 3; do
    run_pair cpu-p-cold inference-probe-cpu cpu 0,2 cold "$trial"
  done
  python3 "$output_dir/run-baseline.py" "$bin_directory/inference-probe-cpu" "$model_file" \
    cpu warm 0,2 --trials 5 --workload text > "$output_dir/cpu-text.jsonl"
else
  export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/intel_icd.json
  for trial in 1 2 3 4 5; do
    run_pair vulkan-warm inference-probe-vulkan vulkan 0,2 warm "$trial"
  done
  for trial in 1 2 3; do
    run_pair vulkan-cold inference-probe-vulkan vulkan 0,2 cold "$trial"
  done
  python3 "$output_dir/run-baseline.py" "$bin_directory/inference-probe-vulkan" "$model_file" \
    vulkan warm 0,2 --trials 5 --workload text > "$output_dir/vulkan-text.jsonl"
  python3 "$output_dir/run-baseline.py" "$bin_directory/inference-probe-vulkan" "$model_file" \
    vulkan warm 0,2 --telemetry --workload decode > "$output_dir/vulkan-diagnostic.jsonl"
fi
