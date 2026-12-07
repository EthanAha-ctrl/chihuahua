#!/bin/sh
# Run a command inside the component-o host container on llm-server.
# The work tree /mnt/s8t/inference-engine/qualcomm-qnn is mounted at /work; uv caches,
# uv-managed Python and both virtual environments live there so that they persist.
# Usage: in-container.sh [-d NAME] command args...
set -eu
W=/mnt/s8t/inference-engine/qualcomm-qnn
QAIRT=/work/sdk/qairt/2.49.0.260730
DETACH=""
if [ "${1:-}" = "-d" ]; then DETACH="-d --name $2"; shift 2; else DETACH="--rm"; fi
# shellcheck disable=SC2086
exec podman run $DETACH --security-opt label=disable \
    -v "$W:/work" -w /work \
    -e UV_CACHE_DIR=/work/cache/uv \
    -e UV_PYTHON_INSTALL_DIR=/work/cache/python \
    -e PIP_CACHE_DIR=/work/cache/pip \
    -e HF_HOME=/work/cache/huggingface \
    -e QNN_SDK_ROOT=$QAIRT \
    -e QAIRT_SDK_ROOT=$QAIRT \
    -e LD_LIBRARY_PATH=$QAIRT/lib/x86_64-linux-clang \
    component-o-host:1 "$@"
