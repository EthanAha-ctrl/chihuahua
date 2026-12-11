#!/usr/bin/env bash
# Trial compile of one configuration of the token-grid encoder (export_onnx.py) for the Hailo-8: export the ONNX,
# quantize at optimization level 0 with 64 calibration images, compile with --performance. Runs on the DFC
# host in the environment of component f. Any failed step stops the script.
#
# Usage:
#   src/components/p_regnetx_integer_replica/trial_encoder.sh <label> [export_onnx.py options]
#   e.g. trial_encoder.sh regnet
#        trial_encoder.sh regnet_zoo_6ch --in-channels 6 \
#            --pretrained artifacts/p/regnetx_1.6gf.onnx
#        trial_encoder.sh regnet_zoo_6ch_proj640 --in-channels 6 --project 640 \n#            --pretrained artifacts/p/regnetx_1.6gf.onnx
# A relative --pretrained path is taken from the repository root. With --in-channels 6 every calibration sample is
# one image repeated as both frames.
#
# Output: artifacts/p/encoder_<label>/ with export.log, optimize.log, compile.log, the HARs and, when the
# compile succeeds, encoder.hef. An existing quantized HAR is reused.
set -euo pipefail

fail() { echo "FATAL: $*" >&2; exit 1; }

(( $# >= 1 )) || fail "usage: $0 <label> [export_onnx.py options]"
label=$1; shift
side=384
channels=3
args=("$@")

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
f="$repo/src/components/f_inference_engine_trial_compile"
python="$f/.venv/bin/python"
out="$repo/artifacts/p/encoder_$label"
calib="$repo/artifacts/imagenette2-320"
[[ -x "$python" ]] || fail "missing $python"
[[ -d "$calib" ]] || fail "missing $calib; run download.sh --with-imagenette"
for (( i = 0; i < ${#args[@]}; i++ )); do
  case "${args[i]}" in
    --input-side) side=${args[i+1]} ;;
    --in-channels) channels=${args[i+1]} ;;
    --pretrained) [[ "${args[i+1]}" == /* ]] || args[i+1]="$repo/${args[i+1]}" ;;
  esac
done
(( channels % 3 == 0 )) || fail "--in-channels $channels is not a multiple of 3"
mkdir -p "$out"
cd "$here"

common=(--onnx "$out/encoder.onnx" --alls "$out/encoder.trial.alls" --calib-dir "$calib"
        --calib-count 64 --input-side "$side" --frames "$(( channels / 3 ))" --name encoder --out-dir "$out")
if [[ ! -f "$out/encoder.quantized.har" ]]; then
  "$python" export_onnx.py --input-side "$side" "${args[@]}" --out "$out/encoder.onnx" > "$out/export.log" 2>&1 \
    || fail "export failed, see $out/export.log"
  "$python" "$f/trial_compile.py" "${common[@]}" --to-stage optimize > "$out/optimize.log" 2>&1 \
    || fail "parse or optimize failed, see $out/optimize.log"
fi
"$python" "$f/trial_compile.py" "${common[@]}" --from-stage compile --performance > "$out/compile.log" 2>&1 \
  || fail "compile failed, see $out/compile.log"
echo "compiled: $out/encoder.hef"
