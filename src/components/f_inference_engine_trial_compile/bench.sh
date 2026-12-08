#!/usr/bin/env bash
# Measure HEF throughput, latency and on-chip power on every Hailo-8 of this host with hailortcli
# benchmark, as in section 3 of the README: batch 1, 15 s per mode, each card alone, then all cards as
# one VDevice. Run setup_board.sh first.
#
# Usage:
#   src/components/f_inference_engine_trial_compile/bench.sh <hef> [<hef> ...]
#
# A HEF named fastvit_sa12.hef is labelled by its directory (fastvit_sa12_perf_check/fastvit_sa12.hef
# -> fastvit_sa12_perf_check), any other by its file name. Results go to artifacts/f/bench/:
# <label>_<pci id>.csv and .log per card, <label>_all.log for all cards (hailortcli does not write
# csv for more than one device). Any failure stops the script.
set -euo pipefail

fail() { echo "FATAL: $*" >&2; exit 1; }
trap 'echo "FATAL: bench.sh failed at line $LINENO" >&2' ERR

(( $# > 0 )) || fail "usage: $0 <hef> [<hef> ...]"
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
cli="$repo/artifacts/f/hailort-4.24.0/bin/hailortcli"
out_dir="$repo/artifacts/f/bench"
[[ -x "$cli" ]] || fail "missing $cli; run setup_board.sh hailort"
mkdir -p "$out_dir"

mapfile -t devices < <("$cli" scan | awk '/Device:/ {print $NF}')
(( ${#devices[@]} > 0 )) || fail "hailortcli scan found no device"
echo "devices: ${devices[*]}"

for hef in "$@"; do
  [[ -f "$hef" ]] || fail "missing HEF: $hef"
  name=$(basename "$hef" .hef)
  if [[ "$name" == fastvit_sa12 ]]; then
    label=$(basename "$(dirname "$(realpath "$hef")")")
  else
    label="$name"
  fi
  for device in "${devices[@]}"; do
    tag="${label}_${device//[:.]/_}"
    # -s takes several values, so the HEF positional must come before it.
    "$cli" benchmark "$hef" -s "$device" -t 15 --batch-size 1 --csv "$out_dir/$tag.csv" | tee "$out_dir/$tag.log"
  done
  if (( ${#devices[@]} > 1 )); then
    "$cli" benchmark "$hef" --device-count "${#devices[@]}" -t 15 --batch-size 1 | tee "$out_dir/${label}_all.log"
  fi
done
