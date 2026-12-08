"""Scan HEVC byte-stream files for parameter-set placement, picture types and slice counts.

Usage: python3 scan_hevc.py CONFIGS_TSV STREAM_DIR OUT_JSON OUT_MD

CONFIGS_TSV has one line per configuration: name, prepend, gop, bitrate_mode, constant_quality
(tab separated, `-` for an unset value). For every configuration NAME the stream STREAM_DIR/NAME.265
is read. Only the standard library is used, so the script runs on the board as is.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

VPS, SPS, PPS = 32, 33, 34
IDR_TYPES = (19, 20)  # IDR_W_RADL, IDR_N_LP
IRAP_FIRST, IRAP_LAST = 16, 23
SLICE_TYPES = {0: "B", 1: "P", 2: "I"}
BITRATE_MODES = {"0": "VBR", "1": "CBR", "2": "CQ", "3": "MBR"}


class BitReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def u(self, n: int) -> int:
        value = 0
        for _ in range(n):
            byte = self.data[self.pos >> 3]
            value = (value << 1) | ((byte >> (7 - (self.pos & 7))) & 1)
            self.pos += 1
        return value

    def ue(self) -> int:
        zeros = 0
        while self.u(1) == 0:
            zeros += 1
        return (1 << zeros) - 1 + self.u(zeros)


def rbsp(payload: bytes) -> bytes:
    """Remove emulation prevention bytes (00 00 03 -> 00 00)."""
    out = bytearray()
    zeros = 0
    for byte in payload:
        if zeros >= 2 and byte == 3:
            zeros = 0
            continue
        out.append(byte)
        zeros = zeros + 1 if byte == 0 else 0
    return bytes(out)


def split_nals(data: bytes) -> list[bytes]:
    starts = []
    i = 0
    while True:
        j = data.find(b"\x00\x00\x01", i)
        if j < 0:
            break
        starts.append(j + 3)
        i = j + 3
    nals = []
    for k, start in enumerate(starts):
        end = starts[k + 1] - 3 if k + 1 < len(starts) else len(data)
        # A four-byte start code leaves one zero byte at the end of the previous NAL.
        nal = data[start:end]
        if k + 1 < len(starts) and nal.endswith(b"\x00"):
            nal = nal[:-1]
        nals.append(nal)
    return nals


def scan(path: Path) -> dict:
    data = path.read_bytes()
    extra_slice_header_bits = None
    pending_param_sets: list[int] = []
    pictures: list[dict] = []
    for nal in split_nals(data):
        nal_type = (nal[0] >> 1) & 0x3F
        if nal_type in (VPS, SPS, PPS):
            pending_param_sets.append(nal_type)
            if nal_type == PPS:
                r = BitReader(rbsp(nal[2:]))
                r.ue()  # pps_pic_parameter_set_id
                r.ue()  # pps_seq_parameter_set_id
                r.u(1)  # dependent_slice_segments_enabled_flag
                r.u(1)  # output_flag_present_flag
                extra_slice_header_bits = r.u(3)
            continue
        if nal_type >= 32:
            continue
        r = BitReader(rbsp(nal[2:]))
        first_slice = r.u(1)
        if IRAP_FIRST <= nal_type <= IRAP_LAST:
            r.u(1)  # no_output_of_prior_pics_flag
        r.ue()  # slice_pic_parameter_set_id
        if first_slice:
            if extra_slice_header_bits is None:
                raise ValueError(f"{path}: slice before any PPS")
            r.u(extra_slice_header_bits)
            slice_type = r.ue()
            pictures.append(
                {
                    "idr": nal_type in IDR_TYPES,
                    "nal_type": nal_type,
                    "slice_type": SLICE_TYPES.get(slice_type, str(slice_type)),
                    "slices": 1,
                    "param_sets": pending_param_sets,
                }
            )
            pending_param_sets = []
        else:
            if not pictures:
                raise ValueError(f"{path}: continuation slice before the first picture")
            pictures[-1]["slices"] += 1
    return {"bytes": len(data), "pictures": pictures}


def param_set_placement(pictures: list[dict]) -> str:
    full = [p["param_sets"] == [VPS, SPS, PPS] for p in pictures]
    partial = [bool(p["param_sets"]) and not f for p, f in zip(pictures, full)]
    if any(partial):
        return "不完整：" + " ".join(str(i) for i, x in enumerate(partial) if x)
    idr = [p["idr"] for p in pictures]
    if full[0] and not any(full[1:]):
        return "仅码流开头"
    if full == idr:
        return "每个 IDR 前"
    return "第 " + " ".join(str(i) for i, x in enumerate(full) if x) + " 帧前"


def picture_sequence(pictures: list[dict]) -> str:
    if all(p["idr"] and p["slice_type"] == "I" for p in pictures):
        return f"{len(pictures)} 个 IDR"
    return " ".join("I" if p["idr"] else p["slice_type"] for p in pictures)


def main() -> None:
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    configs_tsv, stream_dir, out_json, out_md = (Path(a) for a in sys.argv[1:])
    rows = []
    for line in configs_tsv.read_text().splitlines():
        if not line.strip():
            continue
        name, prepend, gop, mode, quality = line.split("\t")
        result = scan(stream_dir / f"{name}.265")
        pictures = result["pictures"]
        rows.append(
            {
                "name": name,
                "prepend_sps_and_pps_to_idr": prepend,
                "video_gop_size": gop,
                "video_bitrate_mode": mode,
                "constant_quality": quality,
                "bytes": result["bytes"],
                "pictures": len(pictures),
                "slices_per_picture": sorted({p["slices"] for p in pictures}),
                "param_set_placement": param_set_placement(pictures),
                "picture_sequence": picture_sequence(pictures),
                "detail": pictures,
            }
        )
    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n")

    lines = [
        "| 配置 | Prepend SPS and PPS to IDR | Video GOP Size | 码率模式 | 参数集出现位置 | 帧型序列 | 每帧 slice 数 | 码流字节数 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        mode = BITRATE_MODES.get(row["video_bitrate_mode"], "VBR（默认）")
        if row["video_bitrate_mode"] == "2":
            mode += f"，`Constant Quality` = {row['constant_quality']}"
        gop = row["video_gop_size"] if row["video_gop_size"] != "-" else "59（默认）"
        slices = "、".join(str(s) for s in row["slices_per_picture"])
        size = f"{row['bytes']:,}".replace(",", " ")
        lines.append(
            f"| {row['name']} | {row['prepend_sps_and_pps_to_idr']} | {gop} | {mode} | "
            f"{row['param_set_placement']} | {row['picture_sequence']} | {slices} | {size} |"
        )
    out_md.write_text("\n".join(lines) + "\n")
    print(out_md.read_text(), end="")


if __name__ == "__main__":
    main()
