"""Read the compiler estimate of a HEF, or compare two HEFs field by field.

A HEF is a fixed header (magic, version, protobuf size and a version-specific part), the ProtoHEFHef
protobuf, then the CCW blob that carries the weights and per-layer configuration. This script parses
the header as HailoRT 4.24.0 does (hailort/libhailort/src/hef/hef_internal.hpp) and the protobuf with
the schema shipped in the DFC.

Run inside the DFC environment of this directory (source .venv/bin/activate):

    python inspect_hef.py info ../../../artifacts/f/fastvit_sa12_perf_check/fastvit_sa12.hef
    python inspect_hef.py compare <a.hef> <b.hef>

`info` prints, per network group, the context count and `bottleneck_fps`, the compiler estimate of
single-device throughput. `compare` reports whether the CCW blobs are byte-identical and which
top-level protobuf fields differ.
"""

from __future__ import annotations

import argparse
import struct
from dataclasses import dataclass
from pathlib import Path

HEF_MAGIC = 0x01484546
COMMON_SIZE = 12  # magic, version, protobuf size: three big-endian uint32
# Size of the packed version-specific part of hef__header_t, by header version.
DISTINCT_SIZE = {0: 4 + 16, 1: 4 + 8 + 4, 2: 8 + 8 + 8 + 8, 3: 8 + 8 + 4 + 8 + 8 + 8}


@dataclass
class Hef:
    version: int
    proto: object
    ccws: bytes


def load(path: Path) -> Hef:
    from hailo_sdk_client.allocator import hef_pb2  # imported late: the import itself takes seconds

    data = path.read_bytes()
    magic, version, proto_size = struct.unpack(">III", data[:COMMON_SIZE])
    if magic != HEF_MAGIC:
        raise SystemExit(f"{path}: magic 0x{magic:08x}, expected 0x{HEF_MAGIC:08x}")
    if version not in DISTINCT_SIZE:
        raise SystemExit(f"{path}: unknown HEF header version {version}")
    start = COMMON_SIZE + DISTINCT_SIZE[version]
    proto = hef_pb2.ProtoHEFHef()
    proto.ParseFromString(data[start:start + proto_size])
    if not proto.network_groups:
        raise SystemExit(f"{path}: the protobuf holds no network group")
    return Hef(version, proto, data[start + proto_size:])


def info(path: Path) -> None:
    hef = load(path)
    print(f"{path}: header v{hef.version}, SDK {hef.proto.header.sdk_version}, CCW blob {len(hef.ccws)} bytes")
    for group in hef.proto.network_groups:
        metadata = group.network_group_metadata
        print(f"  {metadata.network_group_name}: {len(group.contexts)} context(s), "
              f"bottleneck_fps {metadata.bottleneck_fps:.1f}")


def compare(path_a: Path, path_b: Path) -> None:
    a, b = load(path_a), load(path_b)
    print(f"CCW blob: {len(a.ccws)} vs {len(b.ccws)} bytes, identical: {a.ccws == b.ccws}")
    differing = [field.name for field in a.proto.DESCRIPTOR.fields
                 if getattr(a.proto, field.name) != getattr(b.proto, field.name)]
    print(f"protobuf fields that differ: {', '.join(differing) if differing else 'none'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("info").add_argument("hef", type=Path)
    compare_parser = commands.add_parser("compare")
    compare_parser.add_argument("hef_a", type=Path)
    compare_parser.add_argument("hef_b", type=Path)
    args = parser.parse_args()
    if args.command == "info":
        info(args.hef)
    else:
        compare(args.hef_a, args.hef_b)


if __name__ == "__main__":
    main()
