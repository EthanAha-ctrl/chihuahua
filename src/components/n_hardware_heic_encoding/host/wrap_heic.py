"""Wrap the first picture of an HEVC byte-stream file into a single-image HEIC file, without re-encoding.

Usage (from the repository root):

    uv run --no-project python src/components/n_hardware_heic_encoding/host/wrap_heic.py STREAM_OR_DIR [...]

The script runs on the PC, not on the board. An argument that is a directory stands for every .265
file in it. For every STREAM.265 a STREAM.heic is written next to it. The coded data are copied bit for bit: the
VPS, SPS and PPS go into the `hvcC` item property and the slice NAL units of the first access unit go
into `mdat`, each with a four-byte length prefix. The file follows ISO/IEC 23008-12 with brand `heic`
and one `hvc1` item. Only the Python standard library is used. A stream without VPS, SPS, PPS or an
IRAP first picture stops the script with an error.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

VPS, SPS, PPS = 32, 33, 34
IRAP_FIRST, IRAP_LAST = 16, 23


class BitReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def u(self, n: int) -> int:
        value = 0
        for _ in range(n):
            value = (value << 1) | ((self.data[self.pos >> 3] >> (7 - (self.pos & 7))) & 1)
            self.pos += 1
        return value

    def ue(self) -> int:
        zeros = 0
        while self.u(1) == 0:
            zeros += 1
        return (1 << zeros) - 1 + self.u(zeros)


def rbsp(payload: bytes) -> bytes:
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
        # A NAL unit ends with a non-zero byte; zeros before the next start code are padding.
        nals.append(data[start:end].rstrip(b"\x00"))
    return nals


def parse_sps(nal: bytes) -> dict:
    data = rbsp(nal[2:])
    r = BitReader(data)
    r.u(4)
    max_sub_layers_minus1 = r.u(3)
    temporal_id_nesting = r.u(1)
    profile_tier_level = data[1:13]  # general profile, compatibility, constraint flags, level
    r.u(96)
    if max_sub_layers_minus1 > 0:
        profile_present, level_present = [], []
        for _ in range(max_sub_layers_minus1):
            profile_present.append(r.u(1))
            level_present.append(r.u(1))
        for _ in range(max_sub_layers_minus1, 8):
            r.u(2)
        for i in range(max_sub_layers_minus1):
            if profile_present[i]:
                r.u(88)
            if level_present[i]:
                r.u(8)
    r.ue()  # sps_seq_parameter_set_id
    chroma_format_idc = r.ue()
    if chroma_format_idc == 3:
        r.u(1)
    width = r.ue()
    height = r.ue()
    if r.u(1):  # conformance_window_flag
        sub_w = 2 if chroma_format_idc in (1, 2) else 1
        sub_h = 2 if chroma_format_idc == 1 else 1
        left, right, top, bottom = (r.ue() for _ in range(4))
        width -= sub_w * (left + right)
        height -= sub_h * (top + bottom)
    bit_depth_luma_minus8 = r.ue()
    bit_depth_chroma_minus8 = r.ue()
    return {
        "width": width,
        "height": height,
        "chroma_format_idc": chroma_format_idc,
        "bit_depth_luma_minus8": bit_depth_luma_minus8,
        "bit_depth_chroma_minus8": bit_depth_chroma_minus8,
        "profile_tier_level": profile_tier_level,
        "num_temporal_layers": max_sub_layers_minus1 + 1,
        "temporal_id_nesting": temporal_id_nesting,
    }


def box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), kind) + payload


def full_box(kind: bytes, version: int, flags: int, payload: bytes) -> bytes:
    return box(kind, struct.pack(">I", (version << 24) | flags) + payload)


def hvcc(sps: dict, param_sets: dict[int, bytes]) -> bytes:
    ptl = sps["profile_tier_level"]
    record = bytearray()
    record += b"\x01"  # configurationVersion
    record += ptl[0:1]  # general_profile_space, general_tier_flag, general_profile_idc
    record += ptl[1:5]  # general_profile_compatibility_flags
    record += ptl[5:11]  # general_constraint_indicator_flags
    record += ptl[11:12]  # general_level_idc
    record += struct.pack(">H", 0xF000)  # min_spatial_segmentation_idc = 0
    record += bytes([0xFC])  # parallelismType = 0 (unknown)
    record += bytes([0xFC | sps["chroma_format_idc"]])
    record += bytes([0xF8 | sps["bit_depth_luma_minus8"]])
    record += bytes([0xF8 | sps["bit_depth_chroma_minus8"]])
    record += struct.pack(">H", 0)  # avgFrameRate
    record += bytes([(sps["num_temporal_layers"] << 3) | (sps["temporal_id_nesting"] << 2) | 3])  # four-byte NAL lengths
    record += bytes([3])  # numOfArrays
    for nal_type in (VPS, SPS, PPS):
        nal = param_sets[nal_type]
        record += bytes([0x80 | nal_type]) + struct.pack(">HH", 1, len(nal)) + nal
    return box(b"hvcC", bytes(record))


def wrap(stream: Path) -> Path:
    param_sets: dict[int, bytes] = {}
    slices: list[bytes] = []
    for nal in split_nals(stream.read_bytes()):
        nal_type = (nal[0] >> 1) & 0x3F
        if nal_type in (VPS, SPS, PPS):
            if slices:
                break
            param_sets[nal_type] = nal
        elif nal_type < 32:
            first_slice_segment_in_pic = nal[2] >> 7
            if first_slice_segment_in_pic and slices:
                break
            if not slices and not IRAP_FIRST <= nal_type <= IRAP_LAST:
                raise ValueError(f"{stream}: first picture has NAL type {nal_type}, not an IRAP picture")
            slices.append(nal)
    missing = [name for name, t in (("VPS", VPS), ("SPS", SPS), ("PPS", PPS)) if t not in param_sets]
    if missing or not slices:
        raise ValueError(f"{stream}: missing {', '.join(missing) or 'slice data'} before the end of the first picture")

    sps = parse_sps(param_sets[SPS])
    item_data = b"".join(struct.pack(">I", len(nal)) + nal for nal in slices)

    ftyp = box(b"ftyp", b"heic" + struct.pack(">I", 0) + b"mif1" + b"heic")
    hdlr = full_box(b"hdlr", 0, 0, struct.pack(">I4s12x", 0, b"pict") + b"\x00")
    pitm = full_box(b"pitm", 0, 0, struct.pack(">H", 1))
    infe = full_box(b"infe", 2, 0, struct.pack(">HH4s", 1, 0, b"hvc1") + b"\x00")
    iinf = full_box(b"iinf", 0, 0, struct.pack(">H", 1) + infe)
    ispe = full_box(b"ispe", 0, 0, struct.pack(">II", sps["width"], sps["height"]))
    ipco = box(b"ipco", hvcc(sps, param_sets) + ispe)
    ipma = full_box(b"ipma", 0, 0, struct.pack(">IHB", 1, 1, 2) + bytes([0x80 | 1, 2]))
    iprp = box(b"iprp", ipco + ipma)

    def meta(extent_offset: int) -> bytes:
        iloc = full_box(
            b"iloc", 0, 0,
            bytes([0x44, 0x00]) + struct.pack(">HHHHII", 1, 1, 0, 1, extent_offset, len(item_data)),
        )
        return full_box(b"meta", 0, 0, hdlr + pitm + iloc + iinf + iprp)

    extent_offset = len(ftyp) + len(meta(0)) + 8  # item data start after the mdat header
    out = stream.with_suffix(".heic")
    out.write_bytes(ftyp + meta(extent_offset) + box(b"mdat", item_data))
    print(f"{out}: {sps['width']}x{sps['height']}, {len(slices)} slice NAL units, {len(item_data)} B coded, {out.stat().st_size} B file")
    return out


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for arg in sys.argv[1:]:
        path = Path(arg)
        if path.is_dir():
            streams = sorted(path.glob("*.265"))
            if not streams:
                sys.exit(f"error: no .265 file in {path}")
        else:
            streams = [path]
        for stream in streams:
            wrap(stream)


if __name__ == "__main__":
    main()
