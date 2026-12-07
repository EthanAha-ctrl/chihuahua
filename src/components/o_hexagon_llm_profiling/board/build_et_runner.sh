#!/bin/sh
# Native build of the ExecuTorch runtime with the QNN backend and of qnn_llama_runner on the
# board (aarch64 Ubuntu, gcc). The upstream scripts cover only Android and OE cross builds;
# the CMake flags below are those of build.sh's linux-embedded branch without the toolchain.
# Usage: build_et_runner.sh EXECUTORCH_DIR QNN_SDK_ROOT PYTHON
set -eu
ET=$1
QNN=$2
PY=$3
JOBS=$(nproc)
[ -f "$QNN/include/QNN/QnnInterface.h" ] || { echo "FATAL no QNN headers under $QNN/include/QNN" >&2; exit 2; }
cd "$ET"
cmake -S . -B build-native -G "Unix Makefiles" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=build-native \
    -DPYTHON_EXECUTABLE="$PY" \
    -DQNN_SDK_ROOT="$QNN" \
    -DEXECUTORCH_BUILD_QNN=ON \
    -DEXECUTORCH_BUILD_DEVTOOLS=OFF \
    -DEXECUTORCH_BUILD_EXTENSION_LLM=ON \
    -DEXECUTORCH_BUILD_EXTENSION_LLM_RUNNER=ON \
    -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON \
    -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON \
    -DEXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR=ON \
    -DEXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP=ON \
    -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON \
    -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=ON \
    -DEXECUTORCH_ENABLE_LOGGING=ON
cmake --build build-native -j "$JOBS" --target install
cmake -S examples/qualcomm -B build-native/examples/qualcomm \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$PWD/build-native;$PWD/build-native/third-party/gflags" \
    -DPYTHON_EXECUTABLE="$PY" \
    -DQNN_SDK_ROOT="$QNN" \
    -DSUPPORT_REGEX_LOOKAHEAD=ON \
    -DBUILD_TESTING=OFF \
    -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=ON
cmake --build build-native/examples/qualcomm -j "$JOBS" --target qnn_llama_runner
find build-native -name qnn_llama_runner -type f -perm -u+x
