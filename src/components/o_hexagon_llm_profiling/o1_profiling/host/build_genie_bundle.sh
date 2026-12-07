#!/bin/sh
# Path 6: QAIRT-native quantization of the float graphs and one context binary holding both
# graphs (AR-128 prefill, AR-1 decode) for Genie on HTP v68. Runs inside the host container.
#
# Importing the path 7 QDQ graphs directly stalls qairt-converter (no progress after graph
# loading in ~50 CPU-minutes), whereas the float graph converts in ~2 minutes. Hence: convert
# the float graph with the KV cache pinned to 8 bit by overrides (ranges shared with path 7),
# then let qairt-quantizer calibrate the rest at 16-bit activations and 8-bit per-channel
# weights on the shared calibration samples.
#
# Graph names follow a working v68 Genie bundle: ar{N}_cl{CL}_1_of_1. The converter names
# the graph after its output file, so the float DLC already carries the final name. v68 has no weight
# sharing, so each graph keeps its own copy of the weights.
# Usage: build_genie_bundle.sh ONNX_DIR QDQ_DIR CALIB_DIR OUT_DIR CL SOC_MODEL
set -eu
ONNX=$1
QDQ=$2
CALIB=$3
OUT=$4
CL=$5
SOC=$6
BIN=$QAIRT_SDK_ROOT/bin/x86_64-linux-clang
LIB=$QAIRT_SDK_ROOT/lib/x86_64-linux-clang
mkdir -p "$OUT"
DLCS=""
for AR in 128 1; do
    G=ar${AR}_cl${CL}_1_of_1
    W=$OUT/work_ar$AR
    mkdir -p "$W"
    (cd /work/component-o/host && /work/venv-host/bin/python qairt_inputs.py \
        "$ONNX/smollm2_135m_ar${AR}_cl${CL}.onnx" "$CALIB/ar${AR}_cl${CL}_seed0.npz" "$W" --samples 24 \
        --qdq "$QDQ/smollm2_135m_ar128_cl${CL}.qdq.onnx" "$QDQ/smollm2_135m_ar1_cl${CL}.qdq.onnx")
    (
        # QAIRT tools environment (Python 3.12, NumPy 1.26.4 and onnx 1.16.1 as tested by the SDK).
        export VIRTUAL_ENV=/work/venv-qairt PATH=/work/venv-qairt/bin:$PATH PYTHONPATH=$QAIRT_SDK_ROOT/lib/python
        python -c "import numpy, onnx; assert numpy.__version__ == '1.26.4'; assert onnx.__version__ == '1.16.1'"
        "$BIN/qairt-converter" --input_network "$ONNX/smollm2_135m_ar${AR}_cl${CL}.onnx" \
            --quantization_overrides "$W/kv8_overrides.json" --output_path "$W/$G.dlc"
        "$BIN/qairt-quantizer" --input_dlc "$W/$G.dlc" --input_list "$W/input_list.txt" \
            --act_bitwidth 16 --weights_bitwidth 8 --bias_bitwidth 32 --use_per_channel_quantization \
            --target_backend HTP --output_dlc "$OUT/$G.dlc" --dump_encoding_json
    )
    DLCS="$DLCS${DLCS:+,}$OUT/$G.dlc"
done
cat > "$OUT/htp_backend_ext_config.json" <<EOF
{
  "graphs": [{"graph_names": ["ar128_cl${CL}_1_of_1", "ar1_cl${CL}_1_of_1"], "vtcm_mb": 0, "O": 3}],
  "devices": [{"soc_model": $SOC, "dsp_arch": "v68"}]
}
EOF
cat > "$OUT/context_config.json" <<EOF
{"backend_extensions": {"shared_library_path": "$LIB/libQnnHtpNetRunExtensions.so", "config_file_path": "$OUT/htp_backend_ext_config.json"}}
EOF
"$BIN/qnn-context-binary-generator" --backend "$LIB/libQnnHtp.so" --model "$LIB/libQnnModelDlc.so" \
    --dlc_path "$DLCS" --config_file "$OUT/context_config.json" \
    --binary_file "smollm2_135m_cl${CL}" --output_dir "$OUT"
"$BIN/qnn-context-binary-utility" --context_binary "$OUT/smollm2_135m_cl${CL}.bin" --json_file "$OUT/smollm2_135m_cl${CL}.json"
