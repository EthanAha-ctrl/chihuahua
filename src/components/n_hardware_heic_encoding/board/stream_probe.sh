#!/usr/bin/env bash
# Short hardware HEVC encodes on the msm_vidc encoder, one per control configuration, followed by a
# scan of parameter-set placement, picture types and slice counts (README section 3.2).
#
# Usage: bash stream_probe.sh OUT_DIR
#
# Writes OUT_DIR/streams/NAME.265, OUT_DIR/logs/NAME.log, OUT_DIR/configs.tsv, OUT_DIR/env.txt,
# OUT_DIR/summary.json and OUT_DIR/summary.md. Any failed encode stops the script with a non-zero
# exit status.
set -euo pipefail

if [ $# -ne 1 ]; then
    echo "usage: bash stream_probe.sh OUT_DIR" >&2
    exit 2
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$1"
FRAMES=12
SIZE=1536
FPS=60

for tool in gst-launch-1.0 gst-inspect-1.0 python3; do
    command -v "$tool" >/dev/null || { echo "error: $tool not found" >&2; exit 1; }
done
gst-inspect-1.0 v4l2h265enc >/dev/null || { echo "error: GStreamer element v4l2h265enc not available" >&2; exit 1; }

rm -rf "$OUT"
mkdir -p "$OUT/streams" "$OUT/logs"

{
    echo "date: $(date -Iseconds)"
    echo "host: $(hostname)"
    echo "kernel: $(uname -r)"
    echo "model: $(tr -d '\0' < /proc/device-tree/model)"
    echo "iris_vpu srcversion: $(modinfo -F srcversion iris_vpu 2>/dev/null || echo unknown)"
    echo "gstreamer: $(gst-launch-1.0 --version | head -1)"
    inspect="$(gst-inspect-1.0 v4l2h265enc)"
    echo "v4l2h265enc device: $(printf '%s\n' "$inspect" | awk '/^  device +:/ {f = 1} f && /Default:/ {print $NF; f = 0}')"
    for fw in /lib/firmware/qcom/vpu/*; do
        echo "firmware file: $(basename "$fw") -> $(basename "$(readlink -f "$fw")") $(stat -L -c %s "$fw") B"
    done
} > "$OUT/env.txt"

# name, prepend, gop, bitrate_mode, constant_quality; '-' leaves the driver default.
CONFIGS="A	0	-	-	-
B	0	4	-	-
C	1	4	-	-
D	0	1	-	-
E	1	1	-	-
F	1	1	2	90
G	1	0	-	-
H	1	0	2	90"
printf '%s\n' "$CONFIGS" > "$OUT/configs.tsv"

while IFS=$'\t' read -r name prepend gop mode quality; do
    ctl="controls,prepend_sps_and_pps_to_idr=$prepend"
    [ "$gop" != "-" ] && ctl="$ctl,video_gop_size=$gop"
    [ "$mode" != "-" ] && ctl="$ctl,video_bitrate_mode=$mode"
    [ "$quality" != "-" ] && ctl="$ctl,constant_quality=$quality"
    if ! timeout 60 gst-launch-1.0 -q \
        videotestsrc num-buffers=$FRAMES pattern=smpte \
        ! "video/x-raw,format=NV12,width=$SIZE,height=$SIZE,framerate=$FPS/1" \
        ! v4l2h265enc extra-controls="$ctl" \
        ! video/x-h265,stream-format=byte-stream,alignment=au \
        ! filesink location="$OUT/streams/$name.265" > "$OUT/logs/$name.log" 2>&1; then
        echo "error: encode $name failed ($ctl); log follows" >&2
        cat "$OUT/logs/$name.log" >&2
        exit 1
    fi
    if [ ! -s "$OUT/streams/$name.265" ]; then
        echo "error: encode $name produced an empty stream ($ctl)" >&2
        exit 1
    fi
    echo "encoded $name: $ctl, $(stat -c %s "$OUT/streams/$name.265") B"
done < "$OUT/configs.tsv"

python3 -I "$HERE/scan_hevc.py" "$OUT/configs.tsv" "$OUT/streams" "$OUT/summary.json" "$OUT/summary.md"
