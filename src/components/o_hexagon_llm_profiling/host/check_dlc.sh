#!/bin/sh
# Path 6 diagnostic: run a DLC with qnn-net-run for the first calibration sample and compare
# with the float ONNX graph. BACKEND=htp (x86 HTP emulator, default) or cpu. DEBUG=1 dumps
# every intermediate tensor and reports the first diverging one (compare_intermediates.py);
# otherwise only the logits are compared (compare_logits.py).
# Usage: [BACKEND=htp|cpu] [DEBUG=1] check_dlc.sh DLC WORK_DIR FLOAT_ONNX
set -eu
DLC=$1
WORK=$2
ONNX=$3
BIN=$QAIRT_SDK_ROOT/bin/x86_64-linux-clang
LIB=$QAIRT_SDK_ROOT/lib/x86_64-linux-clang
case "${BACKEND:-htp}" in
    htp) BACKEND_LIB=$LIB/libQnnHtp.so ;;
    cpu) BACKEND_LIB=$LIB/libQnnCpu.so ;;
    *) echo "FATAL unknown BACKEND ${BACKEND}" >&2; exit 2 ;;
esac
# The calibration files are float32 for every input (input_ids too), which is what
# qnn-net-run expects without native input files.
head -1 "$WORK/input_list.txt" > "$WORK/one.txt"
rm -rf "$WORK/net_run"
EXTRA=""
[ "${DEBUG:-0}" = 1 ] && EXTRA="--debug"
# shellcheck disable=SC2086
"$BIN/qnn-net-run" --backend "$BACKEND_LIB" --model "$LIB/libQnnModelDlc.so" --dlc_path "$DLC" \
    --input_list "$WORK/one.txt" --output_dir "$WORK/net_run" $EXTRA
if [ "${DEBUG:-0}" = 1 ]; then
    /work/venv-host/bin/python /work/component-o/host/compare_intermediates.py "$ONNX" "$WORK/one.txt" "$WORK/net_run"
else
    /work/venv-host/bin/python /work/component-o/host/compare_logits.py "$ONNX" "$WORK/one.txt" "$WORK/net_run"
fi
