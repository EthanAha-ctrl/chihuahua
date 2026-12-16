#!/usr/bin/env bash
# Convert the videos of one dataset to the form pretrain_data.py reads: 768 x 768 (the short side scaled to 768,
# then the centre cropped), the frame rate of the source, H.264 with a closed GOP of 12 frames and no B-frames so
# that a clip anywhere in the file decodes after at most 11 frames, no audio. Decoding, scaling and encoding run on
# the GPU (NVDEC, scale_cuda, NVENC); this needs an ffmpeg with the native H.264 decoder, on Fedora the ffmpeg of
# RPM Fusion and not ffmpeg-free.
#
#   prepare_clips.sh <source directory> <data root> <dataset name> [eval every N-th file, default 8] [jobs, default 4]
#                    [group, default file]
#
# Writes <data root>/<dataset name>/<file>.mp4 and index.csv with one line per video: file,split,fps,frames.
# The files are taken in sorted order; every N-th one goes to the eval split. A video already converted is kept.
# With group `prefix` the unit of the split is the part of the file name before its first underscore, and every
# N-th such prefix goes to the eval split with all of its files: for datasets that cut one recording into several
# files (LAVIB: <recording>_shot<s>_<temporal>_<vertical>_<horizontal>), so that no recording is on both sides.
# A source that ends in damaged packets is converted up to the damage; frames in index.csv is what was written.
# Stops at the first failure.
set -euo pipefail

if [ $# -lt 3 ]; then
    echo "usage: $0 <source directory> <data root> <dataset name> [eval every N-th file] [jobs]" >&2
    exit 2
fi
source_dir=$1
out_dir=$2/$3
every=${4:-8}
jobs=${5:-4}
group=${6:-file}
if [ "$group" != file ] && [ "$group" != prefix ]; then
    echo "group is file or prefix, not $group" >&2
    exit 2
fi
mkdir -p "$out_dir"

mapfile -t videos < <(find "$source_dir" -maxdepth 1 -type f \( -iname '*.mp4' -o -iname '*.mkv' -o -iname '*.webm' \) | sort)
if [ ${#videos[@]} -eq 0 ]; then
    echo "no video in $source_dir" >&2
    exit 1
fi

frame_rate() {  # the frame rate of the first video stream as a fraction, e.g. 60000/1001
    ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate -of default=nw=1:nk=1 "$1" | head -n 1
}

convert() {
    local video=$1 out=$2 rate
    [ -f "$out.ok" ] && return 0
    rate=$(frame_rate "$video")
    ffmpeg -hide_banner -loglevel error -y -hwaccel cuda -hwaccel_output_format cuda -i "$video" -an \
        -vf "scale_cuda=768:768:force_original_aspect_ratio=increase:interp_algo=bicubic,hwdownload,format=nv12,crop=768:768,hwupload_cuda" \
        -r "$rate" -c:v h264_nvenc -preset p5 -rc constqp -qp 20 -g 12 -bf 0 -strict_gop 1 "$out" || { echo "ffmpeg failed on $video" >&2; return 1; }
    touch "$out.ok"
    echo "converted $(basename "$out")"
}
probe() {  # one line per converted video: file,frame rate as a fraction,frames written
    echo "$(basename "$1"),$(ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=r_frame_rate,nb_read_packets -of csv=p=0 "$1" | head -n 1)"
}
export -f convert frame_rate probe

for video in "${videos[@]}"; do
    printf '%s\0%s\0' "$video" "$out_dir/$(basename "${video%.*}").mp4"
done | xargs -0 -n 2 -P "$jobs" bash -c 'convert "$0" "$1"'

index=$out_dir/index.csv
echo "file,split,fps,frames" > "$index.tmp"
n=0
units=0
declare -A unit_number probed
while IFS=, read -r name rate frames; do  # the converted file carries the frame rate of its source (-r above)
    probed[$name]=$rate,$frames
done < <(for video in "${videos[@]}"; do printf '%s\0' "$out_dir/$(basename "${video%.*}").mp4"; done | xargs -0 -n 1 -P "$jobs" bash -c 'probe "$0"')
for video in "${videos[@]}"; do
    n=$((n + 1))
    name=$(basename "${video%.*}").mp4
    unit=$name
    if [ "$group" = prefix ]; then unit=${name%%_*}; fi
    if [ -z "${unit_number[$unit]:-}" ]; then units=$((units + 1)); unit_number[$unit]=$units; fi
    frames=${probed[$name]:-}
    frames=${frames#*,}
    if ! [[ $frames =~ ^[0-9]+$ ]]; then echo "no frame count for $name" >&2; exit 1; fi
    fps=$(echo "${probed[$name]%,*}" | awk -F/ '{ printf "%.6f", $1 / ($2 ? $2 : 1) }')
    split=train
    if [ $((unit_number[$unit] % every)) -eq 0 ]; then split=eval; fi
    echo "$name,$split,$fps,$frames" >> "$index.tmp"
done
mv "$index.tmp" "$index"
echo "$n videos indexed in $index"
