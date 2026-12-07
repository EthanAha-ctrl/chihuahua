#!/bin/sh
# Run a command with the privately unpacked QAIRT 2.49 runtime against the cDSP (HTP v68).
# Reuses the mount namespace of the October 2026 FastRPC experiments: a shadow /usr/lib that
# adds /usr/lib/dsp, where the FastRPC user library looks for fastrpc_shell_unsigned_3.
# Usage: npu-run.sh [EXTRA_LD_DIR=...] command args...
set -eu
BASE=/home/ubuntu
Q=$BASE/component-o/qairt-2.49/usr
OCT=$BASE/hexagon-v68-matrix-test-20261022-01
RPC=$OCT/runtime/usr/lib/aarch64-linux-gnu
NS=$OCT/namespace-01
FW=/usr/share/qcom/qcm6490/Thundercomm/RB3gen2/dsp/cdsp
SKEL=$Q/share/qcom/qcm6490/Thundercomm/RB3gen2/dsp/cdsp
for p in "$Q/lib/libQnnHtp.so" "$RPC/libcdsprpc.so" "$NS/mapped-usr-lib/dsp/fastrpc_shell_unsigned_3" "$SKEL/libQnnHtpV68Skel.so"; do
    [ -e "$p" ] || { echo "FATAL missing $p" >&2; exit 2; }
done
EXTRA=${EXTRA_LD_DIR:-}
SKEL_FIRST=${EXTRA_ADSP_DIR:+$EXTRA_ADSP_DIR;}
MOUNT='set -eu; mount --bind "$1" "$2"; mount --bind "$3" "$1"; shift 3; exec "$@"'
exec sudo -n unshare --mount --propagation private /bin/sh -c "$MOUNT" namespace-runner \
    /usr/lib "$NS/original-usr-lib" "$NS/mapped-usr-lib" \
    env "LD_LIBRARY_PATH=${EXTRA:+$EXTRA:}$Q/lib:$RPC" \
        "ADSP_LIBRARY_PATH=${SKEL_FIRST}$SKEL;$FW" \
        "DSP_LIBRARY_PATH=$FW;${SKEL_FIRST}$SKEL" \
        "PATH=$Q/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    "$@"
