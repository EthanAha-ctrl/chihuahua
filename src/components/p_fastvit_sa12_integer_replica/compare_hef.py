"""Compare two HEF files compiled from quantized HARs that should hold the same integers.

A HEF is a 44-byte header, a protobuf (ProtoHEFHef) and a trailing data block that holds the weights. The script
reports whether the data blocks are byte-identical, which top-level protobuf fields differ, and, inside the opaque
`mapping` field, which field paths differ. `--control` names a third HEF compiled from the same HAR as the first one;
field paths that also differ between those two vary from one compile run to the next.

Exit status 1 when the data blocks differ or a protobuf field other than `header` and `mapping` differs.

    python compare_hef.py reference.hef candidate.hef --control recompiled_reference.hef
"""
import argparse
import difflib
import struct
from collections import Counter
from pathlib import Path

from hailo_sdk_client.allocator import hef_pb2

HEADER_BYTES = 44


def load(path: Path):
    data = path.read_bytes()
    _, _, proto_size = struct.unpack(">III", data[:12])
    hef = hef_pb2.ProtoHEFHef()
    hef.ParseFromString(data[HEADER_BYTES:HEADER_BYTES + proto_size])
    return hef, data[HEADER_BYTES + proto_size:]


def _varint(buffer: bytes, index: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        byte = buffer[index]
        index += 1
        result |= (byte & 127) << shift
        shift += 7
        if byte < 128:
            return result, index


def decode_raw(buffer: bytes, path: str, out: list[str], depth: int = 0) -> bool:
    """Schema-less protobuf decoding to lines of `path = value`. Returns False when the bytes are not a message."""
    index, fields = 0, []
    try:
        while index < len(buffer):
            key, index = _varint(buffer, index)
            number, wire = key >> 3, key & 7
            if number == 0:
                return False
            if wire == 0:
                value, index = _varint(buffer, index)
                fields.append((number, f"varint {value}"))
            elif wire in (1, 5):
                width = 8 if wire == 1 else 4
                if index + width > len(buffer):
                    return False
                fields.append((number, f"fixed{8 * width} {buffer[index:index + width].hex()}"))
                index += width
            elif wire == 2:
                size, index = _varint(buffer, index)
                if index + size > len(buffer):
                    return False
                fields.append((number, buffer[index:index + size]))
                index += size
            else:
                return False
    except IndexError:
        return False
    for number, value in fields:
        child = f"{path}.{number}"
        if isinstance(value, bytes):
            nested: list[str] = []
            if len(value) > 1 and depth < 12 and decode_raw(value, child, nested, depth + 1):
                out.extend(nested)
            else:
                out.append(f"{child} = bytes[{len(value)}] {value[:48]!r}")
        else:
            out.append(f"{child} = {value}")
    return True


def mapping_lines(hef) -> list[str]:
    lines: list[str] = []
    if not decode_raw(hef.mapping, "mapping", lines):
        raise ValueError("the mapping field is not a protobuf message")
    return lines


def differing_paths(a: list[str], b: list[str]) -> dict[str, dict]:
    """Field paths whose lines differ. `reordered` marks paths whose removed and added values are the same multiset."""
    removed, added = {}, {}
    for line in difflib.unified_diff(a, b, lineterm="", n=0):
        if line.startswith(("+++", "---", "@@")):
            continue
        path, value = line[1:].split(" = ", 1)
        (removed if line[0] == "-" else added).setdefault(path, Counter())[value] += 1
    paths = {}
    for path in sorted(set(removed) | set(added)):
        r, a_ = removed.get(path, Counter()), added.get(path, Counter())
        paths[path] = {"lines": sum(r.values()) + sum(a_.values()), "reordered": r == a_}
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--control", type=Path, help="a second compile of the HAR behind the reference HEF")
    args = parser.parse_args()

    (ref, ref_data), (cand, cand_data) = load(args.reference), load(args.candidate)
    data_equal = ref_data == cand_data
    print(f"[compare_hef] data block: {len(ref_data)} and {len(cand_data)} bytes, "
          f"{'identical' if data_equal else 'DIFFERENT'}")
    fields = [f.name for f in ref.DESCRIPTOR.fields if getattr(ref, f.name) != getattr(cand, f.name)]
    print(f"[compare_hef] protobuf fields that differ: {fields}")
    unexpected = [name for name in fields if name not in ("header", "mapping")]

    ref_lines = mapping_lines(ref)
    paths = differing_paths(ref_lines, mapping_lines(cand))
    control_paths = None
    if args.control is not None:
        control, control_data = load(args.control)
        if control_data != ref_data:
            raise SystemExit("[compare_hef] the control HEF does not share the data block of the reference")
        control_paths = differing_paths(ref_lines, mapping_lines(control))
    only_candidate = []
    for path, info in paths.items():
        note = "same values in another order" if info["reordered"] else "values differ"
        if control_paths is not None:
            in_control = path in control_paths
            note += "; also differs in the control" if in_control else "; NOT in the control"
            if not in_control:
                only_candidate.append(path)
        print(f"  {path}: {info['lines']} lines, {note}")
    if control_paths is not None:
        print(f"[compare_hef] mapping paths that differ only for the candidate: {only_candidate}")

    failed = not data_equal or bool(unexpected) or bool(only_candidate)
    print(f"[compare_hef] {'FAIL' if failed else 'PASS'}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
