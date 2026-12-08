#!/usr/bin/env bash
# Prepare a Linux x86-64 host with Hailo-8 PCIe modules for running HEFs: build HailoRT 4.24.0 from the
# reference/hailort submodule, then install the hailo_pci driver (DKMS), its firmware and udev rule
# from the reference/hailort-drivers submodule, and load the driver.
#
# Usage, from anywhere inside the repository:
#   ./download.sh --with-hailo8-firmware        # once, from the repository root
#   src/components/f_inference_engine_trial_compile/setup_board.sh [all|hailort|driver|verify]
#
#   hailort  configure, build and install HailoRT into artifacts/f/hailort-4.24.0 (no root)
#   driver   install driver, firmware and udev rule, reload hailo_pci (runs sudo; asks for the password)
#   verify   list the devices and identify their firmware with hailortcli
#   all      hailort, driver, verify (default)
#
# Any failed step stops the script; nothing is skipped or substituted.
set -euo pipefail

fail() { echo "FATAL: $*" >&2; exit 1; }
trap 'echo "FATAL: setup_board.sh failed at line $LINENO" >&2' ERR

repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
hailort_src="$repo/reference/hailort"
drivers_src="$repo/reference/hailort-drivers"
build_dir="$repo/artifacts/f/hailort-build"
install_dir="$repo/artifacts/f/hailort-4.24.0"
firmware="$repo/artifacts/hailo8_fw.4.24.0.bin"
firmware_md5=e8dc953946a5bf47ca8554e78f25bb11

require_commands() {
  local name
  for name in "$@"; do command -v "$name" >/dev/null || fail "missing command: $name"; done
}

require_submodule() {
  local path="$1" tag="$2" described
  [[ -e "$repo/$path/.git" ]] || fail "submodule $path is not initialised; run: git submodule update --init $path"
  described=$(git -C "$repo/$path" describe --tags --exact-match HEAD 2>/dev/null) \
    || fail "submodule $path is not at a tagged commit; expected $tag"
  [[ "$described" == "$tag" ]] || fail "submodule $path is at $described, expected $tag"
}

build_hailort() {
  require_commands cmake make g++ git
  require_submodule reference/hailort v4.24.0
  # The bundled protobuf installs into lib64 on Fedora while HailoRT looks for lib/cmake/protobuf;
  # a lib -> lib64 link, made before the protobuf build, lets the configure step find it.
  local protobuf_install="$hailort_src/hailort/external/protobuf-install"
  mkdir -p "$protobuf_install"
  if [[ ! -e "$protobuf_install/lib" ]]; then
    ln -s lib64 "$protobuf_install/lib"
  fi
  # CMake 4 rejects cmake_minimum_required below 3.5 in the bundled CLI11; CMAKE_INSTALL_LIBDIR=lib
  # matches the ../lib RPATH of hailortcli.
  cmake -S "$hailort_src" -B "$build_dir" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$install_dir" \
    -DCMAKE_INSTALL_LIBDIR=lib \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5
  cmake --build "$build_dir" --parallel "$(nproc)"
  cmake --install "$build_dir"
  "$install_dir/bin/hailortcli" --version
}

install_driver() {
  require_commands sudo make dkms modprobe udevadm md5sum
  require_submodule reference/hailort-drivers v4.24.0
  require_submodule reference/hailort v4.24.0
  [[ -d "/lib/modules/$(uname -r)/build" ]] || fail "kernel headers for $(uname -r) are not installed (kernel-devel)"
  [[ -f "$firmware" ]] || fail "missing firmware $firmware; run: ./download.sh --with-hailo8-firmware"
  [[ "$(md5sum < "$firmware" | cut -d' ' -f1)" == "$firmware_md5" ]] || fail "firmware MD5 mismatch: $firmware"

  # install_dkms copies common/include from the hailort monorepo layout (../../../../common/include);
  # in the standalone driver repository it lives in the hailort submodule. The Makefile uses $(PWD),
  # so it is run from its own directory.
  (cd "$drivers_src/linux/pcie" &&
    sudo make install_dkms COMMON_INCLUDE_DIRECTORY="$hailort_src/common/include")
  # The driver loads hailo/hailo8_fw.bin at probe time, so the firmware is put in place before the
  # module is (re)loaded.
  sudo install -D -m 0644 "$firmware" /lib/firmware/hailo/hailo8_fw.bin
  sudo install -m 0644 "$drivers_src/linux/pcie/51-hailo-udev.rules" /etc/udev/rules.d/51-hailo-udev.rules
  sudo udevadm control --reload-rules
  if lsmod | grep -q '^hailo_pci '; then
    sudo modprobe -r hailo_pci
  fi
  sudo modprobe hailo_pci
  sudo udevadm settle
  compgen -G "/dev/hailo*" >/dev/null || fail "no /dev/hailo* after loading hailo_pci; see: sudo dmesg | grep -i hailo"
  ls -l /dev/hailo*
}

verify() {
  local cli="$install_dir/bin/hailortcli"
  [[ -x "$cli" ]] || fail "missing $cli; run: $0 hailort"
  "$cli" scan
  local device
  for device in $("$cli" scan | awk '/Device:/ {print $NF}'); do
    "$cli" fw-control identify -s "$device"
  done
}

case "${1:-all}" in
  hailort) build_hailort ;;
  driver) install_driver ;;
  verify) verify ;;
  all) build_hailort; install_driver; verify ;;
  *) fail "unknown step: $1 (expected all, hailort, driver or verify)" ;;
esac
