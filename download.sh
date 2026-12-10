#!/usr/bin/env bash
# Runs under the bash 3.2 that ships with macOS as well as under bash on Linux; the few commands that
# differ between the two systems are chosen by `uname -s` below.
set -euo pipefail

# Sources:
# https://github.com/sebastianstarke/AI4Animation/tree/master/AI4Animation/SIGGRAPH_2018
# https://github.com/sebastianstarke/AI4Animation/blob/master/AI4Animation/SIGGRAPH_2018/TensorFlow/data/Link.txt

fail() {
  printf 'FATAL: %s\n' "$*" >&2
  exit 1
}

say() {
  printf '%s\n' "$*"
}

include_training=0
include_hailo_fastvit=0
include_hailo_regnetx=0
include_hailo8_firmware=0
include_imagenette=0
for argument in "$@"; do
  case "$argument" in
    --with-mann-training) include_training=1 ;;
    --with-hailo-fastvit-sa12) include_hailo_fastvit=1 ;;
    --with-hailo-regnetx-1.6gf) include_hailo_regnetx=1 ;;
    --with-hailo8-firmware) include_hailo8_firmware=1 ;;
    --with-imagenette) include_imagenette=1 ;;
    -h|--help)
      say "用法: ./download.sh [--with-mann-training] [--with-hailo-fastvit-sa12] [--with-hailo-regnetx-1.6gf] [--with-hailo8-firmware] [--with-imagenette]"
      say "支持 macOS 与 Linux。先应用 AI4AnimationPy 的 NumPy 2 兼容补丁；已应用时跳过，冲突时停止。"
      say "默认: 下载狗动捕 MotionCapture.zip（33.4 MB）到仓库 artifacts/。"
      say "--with-mann-training: 同时下载 MANN Input.txt 和 Output.txt（额外约 1.76 GB）。"
      say "--with-hailo-fastvit-sa12: 同时下载 Hailo Model Zoo 的 fastvit_sa12 预训练权重（42.9 MB，解压出 artifacts/f/fastvit_sa12.onnx）和 Hailo-8 预编译 HEF（10.8 MB）。"
      say "--with-hailo-regnetx-1.6gf: 同时下载 Hailo Model Zoo 的 regnetx_1.6gf 预训练权重（34.4 MB，解压出 artifacts/p/regnetx_1.6gf.onnx）。"
      say "--with-hailo8-firmware: 同时下载 Hailo-8 固件 4.24.0（156 KB，校验 MD5）。"
      say "--with-imagenette: 同时下载 Imagenette2-320（341.7 MB，解压到 artifacts/imagenette2-320/）。"
      say "已有文件通过大小、MD5 或压缩包完整性检查后跳过；下载或检查失败立即停止。"
      exit 0
      ;;
    *) fail "未知参数: $argument；使用 --help 查看用法。" ;;
  esac
done

# The only commands whose names or options differ between macOS and Linux.
case "$(uname -s)" in
  Darwin)
    md5_of() { md5 -q -- "$1"; }
    md5_command=md5
    ;;
  Linux)
    md5_of() { local sum; sum=$(md5sum -- "$1") && printf '%s\n' "${sum%% *}"; }
    md5_command=md5sum
    ;;
  *) fail "不支持的系统: $(uname -s)（仅支持 macOS 与 Linux）" ;;
esac

for required_command in git curl unzip wc mktemp mv rm; do
  command -v "$required_command" >/dev/null || fail "缺少命令: $required_command"
done

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
destination_dir="${script_dir}/artifacts"
[[ -d "$destination_dir" ]] || fail "下载目录不存在: $destination_dir"
base_url="https://starke-consult.de/AI4Animation/SIGGRAPH_2018"
partial_file=""

cleanup() {
  if [[ -n "$partial_file" && -f "$partial_file" ]]; then
    rm -f -- "$partial_file"
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'printf "FATAL: download.sh 执行失败。\n" >&2' ERR

apply_ai4animationpy_patch() {
  local source_dir="${script_dir}/reference/ai4animationpy"
  local patch_file="${script_dir}/src/components/d_motion_annotation_and_ik/d1_prepare_dataset/ai4animationpy_numpy2.patch"
  local forward_error reverse_error

  [[ -s "$patch_file" ]] || fail "补丁不存在或为空: $patch_file"
  if [[ ! -e "${source_dir}/.git" ]]; then
    say "初始化 AI4AnimationPy submodule。"
    git -C "$script_dir" submodule update --init -- reference/ai4animationpy \
      || fail "AI4AnimationPy submodule 初始化失败。"
  fi
  [[ -f "${source_dir}/setup.py" ]] || fail "AI4AnimationPy setup.py 不存在: $source_dir"

  if forward_error=$(git -C "$source_dir" apply --check "$patch_file" 2>&1); then
    git -C "$source_dir" apply "$patch_file" || fail "AI4AnimationPy 补丁应用失败。"
    say "已应用 AI4AnimationPy 补丁: $patch_file"
  elif reverse_error=$(git -C "$source_dir" apply --reverse --check "$patch_file" 2>&1); then
    say "AI4AnimationPy 补丁已应用，跳过: $patch_file"
  else
    printf '%s\n' "$forward_error" "$reverse_error" >&2
    fail "AI4AnimationPy 补丁与当前内容冲突；未修改源码，请检查 $source_dir。"
  fi
}

file_bytes() {
  local bytes
  bytes=$(wc -c < "$1") || fail "无法读取: $1"
  printf '%s\n' "$((bytes))"  # macOS wc pads the count with spaces
}

validate_file() {
  local candidate_file="$1"
  local expected_bytes="$2"
  local remote_name="$3"
  local expected_md5="${4:-}"
  local actual_bytes actual_md5
  actual_bytes=$(file_bytes "$candidate_file")
  (( actual_bytes == expected_bytes )) || fail "文件大小不符: $candidate_file（期望 $expected_bytes 字节，实际 $actual_bytes 字节）"
  case "$remote_name" in
    *.zip) unzip -tq "$candidate_file" || fail "ZIP 完整性检查失败: $candidate_file" ;;
    *.tgz) tar -tzf "$candidate_file" >/dev/null || fail "tar.gz 完整性检查失败: $candidate_file" ;;
  esac
  if [[ -n "$expected_md5" ]]; then
    actual_md5=$(md5_of "$candidate_file") || fail "MD5 计算失败: $candidate_file"
    [[ "$actual_md5" == "$expected_md5" ]] || fail "MD5 不符: $candidate_file（期望 $expected_md5，实际 $actual_md5）"
  fi
}

download_file() {
  download_url "${base_url}/$1" "MANN-$1" "$2"
}

download_url() {
  local source_url="$1"
  local target_name="$2"
  local expected_bytes="$3"
  local expected_md5="${4:-}"
  local remote_name="${source_url##*/}"
  local target_file="${destination_dir}/${target_name}"

  if [[ -e "$target_file" ]]; then
    [[ -f "$target_file" && ! -L "$target_file" ]] || fail "目标不是普通文件: $target_file"
    validate_file "$target_file" "$expected_bytes" "$remote_name" "$expected_md5"
    say "已存在且检查通过，跳过: $target_file"
    return
  fi

  partial_file=$(mktemp "${target_file}.part.XXXXXX")
  say "下载: $source_url"
  if ! curl --fail --location --show-error --proto '=https' \
      --connect-timeout 20 --output "$partial_file" "$source_url"; then
    fail "下载失败: $source_url"
  fi
  validate_file "$partial_file" "$expected_bytes" "$remote_name" "$expected_md5"
  mv -- "$partial_file" "$target_file"
  partial_file=""
  say "已保存: $target_file"
}

# Author-server Content-Length values verified on 2026-11-09.
apply_ai4animationpy_patch
download_file MotionCapture.zip 33422409
if (( include_training )); then
  download_file Input.txt 999715040
  download_file Output.txt 762272294
fi

# Hailo Model Zoo v2.20.0, public S3 bucket; Content-Length values verified on 2026-12-06.
# Sources:
# https://github.com/hailo-ai/hailo_model_zoo/blob/v2.20.0/hailo_model_zoo/cfg/networks/fastvit_sa12.yaml
# https://github.com/hailo-ai/hailo_model_zoo/blob/v2.20.0/docs/public_models/HAILO8/HAILO8_classification.rst
if (( include_hailo_fastvit )); then
  hailo_s3="https://hailo-model-zoo.s3.eu-west-2.amazonaws.com"
  download_url "${hailo_s3}/Classification/fastvit_sa12/pretrained/2023-08-21/fastvit_sa12.zip" \
    HAILO-fastvit_sa12-pretrained.zip 42871966
  download_url "${hailo_s3}/ModelZoo/Compiled/v2.20.0/hailo8/fastvit_sa12.hef" \
    HAILO-fastvit_sa12-hailo8-v2.20.0.hef 10811016

  # Component f reads the ONNX model at artifacts/f/fastvit_sa12.onnx.
  onnx_file="${destination_dir}/f/fastvit_sa12.onnx"
  onnx_bytes=46217192
  if [[ -e "$onnx_file" ]]; then
    [[ -f "$onnx_file" && ! -L "$onnx_file" ]] || fail "目标不是普通文件: $onnx_file"
    (( $(file_bytes "$onnx_file") == onnx_bytes )) || fail "文件大小不符: $onnx_file（期望 $onnx_bytes 字节）"
    say "已存在且检查通过，跳过: $onnx_file"
  else
    mkdir -p -- "${onnx_file%/*}"
    partial_file=$(mktemp "${onnx_file}.part.XXXXXX")
    unzip -p "${destination_dir}/HAILO-fastvit_sa12-pretrained.zip" fastvit_sa12.onnx > "$partial_file" \
      || fail "解压失败: fastvit_sa12.onnx"
    (( $(file_bytes "$partial_file") == onnx_bytes )) || fail "解压所得 fastvit_sa12.onnx 大小不符（期望 $onnx_bytes 字节）"
    mv -- "$partial_file" "$onnx_file"
    partial_file=""
    say "已解压: $onnx_file"
  fi
fi

# Hailo Model Zoo v2.20.0, public S3 bucket; Content-Length verified on 2026-12-10.
# Source:
# https://github.com/hailo-ai/hailo_model_zoo/blob/v2.20.0/hailo_model_zoo/cfg/networks/regnetx_1.6gf.yaml
if (( include_hailo_regnetx )); then
  download_url "https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/Classification/regnetx_1.6gf/pretrained/2021-07-11/regnetx_1.6gf.zip" \
    HAILO-regnetx_1.6gf-pretrained.zip 34388323

  # Component p reads the ONNX model at artifacts/p/regnetx_1.6gf.onnx.
  onnx_file="${destination_dir}/p/regnetx_1.6gf.onnx"
  onnx_bytes=36984026
  if [[ -e "$onnx_file" ]]; then
    [[ -f "$onnx_file" && ! -L "$onnx_file" ]] || fail "目标不是普通文件: $onnx_file"
    (( $(file_bytes "$onnx_file") == onnx_bytes )) || fail "文件大小不符: $onnx_file（期望 $onnx_bytes 字节）"
    say "已存在且检查通过，跳过: $onnx_file"
  else
    mkdir -p -- "${onnx_file%/*}"
    partial_file=$(mktemp "${onnx_file}.part.XXXXXX")
    unzip -p "${destination_dir}/HAILO-regnetx_1.6gf-pretrained.zip" RegNetX-1.6GF_dds_8gpu.onnx > "$partial_file" \
      || fail "解压失败: RegNetX-1.6GF_dds_8gpu.onnx"
    (( $(file_bytes "$partial_file") == onnx_bytes )) || fail "解压所得 RegNetX-1.6GF_dds_8gpu.onnx 大小不符（期望 $onnx_bytes 字节）"
    mv -- "$partial_file" "$onnx_file"
    partial_file=""
    say "已解压: $onnx_file"
  fi
fi

# Hailo-8 firmware for the hailo_pci driver, as fetched by download_firmware.sh of
# reference/hailort-drivers v4.24.0; Content-Length and ETag (MD5) verified on 2026-12-08.
if (( include_hailo8_firmware )); then
  command -v "$md5_command" >/dev/null || fail "缺少命令: $md5_command"
  download_url "https://hailo-hailort.s3.eu-west-2.amazonaws.com/Hailo8/4.24.0/FW/hailo8_fw.4.24.0.bin" \
    hailo8_fw.4.24.0.bin 156080 e8dc953946a5bf47ca8554e78f25bb11
fi

# Imagenette2-320 (fast.ai), the calibration and evaluation images of component f; its val split
# holds ILSVRC2012 validation images. Content-Length verified on 2026-12-08.
check_imagenette() {
  local count
  count=$(find "$1/train" -type f -name '*.JPEG' | wc -l)
  (( count == 9469 )) || fail "Imagenette train 图像数不符: $1/train（期望 9469，实际 $((count))）"
  count=$(find "$1/val" -type f -name '*.JPEG' | wc -l)
  (( count == 3925 )) || fail "Imagenette val 图像数不符: $1/val（期望 3925，实际 $((count))）"
}

if (( include_imagenette )); then
  command -v tar >/dev/null || fail "缺少命令: tar"
  imagenette_dir="${destination_dir}/imagenette2-320"
  if [[ -e "$imagenette_dir" ]]; then
    check_imagenette "$imagenette_dir"
    say "已存在且检查通过，跳过: $imagenette_dir"
  else
    download_url "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz" imagenette2-320.tgz 341663724
    extract_dir=$(mktemp -d "${destination_dir}/imagenette2-320.part.XXXXXX")
    tar -xzf "${destination_dir}/imagenette2-320.tgz" -C "$extract_dir" || fail "解压失败: imagenette2-320.tgz"
    check_imagenette "${extract_dir}/imagenette2-320"
    mv -- "${extract_dir}/imagenette2-320" "$imagenette_dir"
    rmdir -- "$extract_dir"
    say "已解压: $imagenette_dir"
  fi
fi
