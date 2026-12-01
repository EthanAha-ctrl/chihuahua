#!/usr/bin/env bash
# Linux counterpart of build_native.zsh: the same HIDAPI and libusb source archives, by the same
# checksums, built for this machine, plus the .NET SDK the project is built with.
set -Eeuo pipefail
trap 'printf "FATAL: native dependency build failed at line %s\n" "$LINENO" >&2' ERR
fail() { printf 'FATAL: %s\n' "$*" >&2; exit 1; }
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || fail 'this script targets Linux x86_64; on macOS run ./build_native.zsh'
for tool in curl tar gcc make sha256sum sha512sum; do
  command -v "$tool" >/dev/null || fail "missing command: $tool"
done
# The hidraw backend of HIDAPI and libusb's device discovery are both written against libudev.
[[ -f /usr/include/libudev.h ]] || fail 'libudev.h not found; install it once with: sudo dnf install systemd-devel'

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
native="$root/.tools/omega-native"
dotnet_root="$root/.tools/dotnet"
mkdir -p "$native"

fetch() {
  local filename="$1" url="$2" algorithm="$3" checksum="$4"
  if [[ ! -f "$native/$filename" ]]; then
    curl -fL --retry 2 "$url" -o "$native/$filename.partial"
    mv "$native/$filename.partial" "$native/$filename"
  fi
  printf '%s  %s\n' "$checksum" "$native/$filename" | "${algorithm}sum" -c - >/dev/null \
    || fail "$filename: checksum mismatch; remove the corrupt archive explicitly"
}

fetch hidapi-0.15.0.tar.gz https://github.com/libusb/hidapi/archive/refs/tags/hidapi-0.15.0.tar.gz \
  sha256 5d84dec684c27b97b921d2f3b73218cb773cf4ea915caee317ac8fc73cef8136
fetch libusb-1.0.29.tar.bz2 https://github.com/libusb/libusb/releases/download/v1.0.29/libusb-1.0.29.tar.bz2 \
  sha256 5977fc950f8d1395ccea9bd48c06b3f808fd3c2c961b44b0c2e6e29fc3a70a85
# The SDK version the project was verified with on macOS; global.json holds both platforms to it.
dotnet_sdk=9.0.101
fetch "dotnet-sdk-$dotnet_sdk-linux-x64.tar.gz" \
  "https://builds.dotnet.microsoft.com/dotnet/Sdk/$dotnet_sdk/dotnet-sdk-$dotnet_sdk-linux-x64.tar.gz" \
  sha512 91b37efd64242e5f1f3c2025d183eb34e17f3a9271c5602f29ddf794845eee103723ef955ed869788ebf5a731e8ddc69328799c92c64cb118e1328d259a6ad01

rm -rf "$native/hidapi-hidapi-0.15.0" "$native/libusb-1.0.29"
tar -xzf "$native/hidapi-0.15.0.tar.gz" -C "$native"
gcc -O2 -shared -fPIC -I"$native/hidapi-hidapi-0.15.0/hidapi" \
  "$native/hidapi-hidapi-0.15.0/linux/hid.c" -ludev -o "$native/libhidapi.so"

tar -xjf "$native/libusb-1.0.29.tar.bz2" -C "$native"
(
  cd "$native/libusb-1.0.29"
  ./configure --disable-static --enable-shared --quiet
  make --silent -j"$(nproc)"
)
built="$(find "$native/libusb-1.0.29/libusb/.libs" -maxdepth 1 -type f -name 'libusb-1.0.so.*')"
[[ -f "$built" ]] || fail 'libusb build produced no shared library'
cp "$built" "$native/libusb-1.0.so"

rm -rf "$dotnet_root"
mkdir -p "$dotnet_root"
tar -xzf "$native/dotnet-sdk-$dotnet_sdk-linux-x64.tar.gz" -C "$dotnet_root"
[[ "$("$dotnet_root/dotnet" --version)" == "$dotnet_sdk" ]] || fail '.NET SDK version check failed'

printf 'Built HIDAPI 0.15.0 (hidraw) and libusb 1.0.29; installed .NET SDK %s in %s.\n' "$dotnet_sdk" "$dotnet_root"
printf 'Next: %s/dotnet restore --locked-mode && %s/dotnet build --no-restore\n' "$dotnet_root" "$dotnet_root"
