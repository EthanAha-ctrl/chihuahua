#!/usr/bin/env bash
# Trial compile of one token-grid encoder configuration (export_onnx.py --model) for the Hailo-8: export the ONNX with random weights,
# quantize at optimization level 0 with 64 calibration images, compile with --performance. Runs on the DFC
# host in the environment of component f. Any failed step stops the script.
#
# Usage:
#   src/components/p_fastvit_sa12_integer_replica/trial_encoder.sh <label> [export_onnx.py options]
#   e.g. trial_encoder.sh s12 --model fastvit_s12
#        trial_encoder.sh regnet --model regnetx_1.6gf
#
# Output: artifacts/p/encoder_<label>/ with export.log, optimize.log, compile.log, the HARs and, when the
# compile succeeds, encoder.hef. An existing quantized HAR is reused.
set -euo pipefail

fail() { echo "FATAL: $*" >&2; exit 1; }

(( $# >= 1 )) || fail "usage: $0 <label> [export_onnx.py options]"
label=$1; shift
side=384
args=("$@")
for (( i = 0; i < ${#args[@]}; i++ )); do
  if [[ "${args[i]}" == --input-side ]]; then side=${args[i+1]}; fi
done

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
f="$repo/src/components/f_inference_engine_trial_compile"
python="$f/.venv/bin/python"
out="$repo/artifacts/p/encoder_$label"
calib="$repo/artifacts/imagenette2-320"
[[ -x "$python" ]] || fail "missing $python"
[[ -d "$calib" ]] || fail "missing $calib; run download.sh --with-imagenette"
mkdir -p "$out"
cd "$here"

common=(--onnx "$out/encoder.onnx" --alls "$out/encoder.trial.alls" --calib-dir "$calib"
        --calib-count 64 --input-side "$side" --name encoder --out-dir "$out")
if [[ ! -f "$out/encoder.quantized.har" ]]; then
  "$python" export_onnx.py --input-side "$side" "$@" --out "$out/encoder.onnx" > "$out/export.log" 2>&1 \
    || fail "export failed, see $out/export.log"
  "$python" "$f/trial_compile.py" "${common[@]}" --to-stage optimize > "$out/optimize.log" 2>&1 \
    || fail "parse or optimize failed, see $out/optimize.log"
fi
"$python" "$f/trial_compile.py" "${common[@]}" --from-stage compile --performance > "$out/compile.log" 2>&1 \
  || fail "compile failed, see $out/compile.log"
echo "compiled: $out/encoder.hef"
