#!/usr/bin/env python3
"""Convert a Windows .ico file into a standard Win32 .res binary resource file (RT_ICON + RT_GROUP_ICON) for lld-link."""
from __future__ import annotations

import struct
import sys
from pathlib import Path


def align4(data: bytes) -> bytes:
    rem = len(data) % 4
    return data + (b"\x00" * (4 - rem) if rem else b"")


def make_res_entry(type_id: int, name_id: int, data: bytes, lang_id: int = 0x0409) -> bytes:
    # Standard 32-byte RES header when both Type and Name are numeric ordinals (0xFFFF, id):
    # DataSize(4) + HeaderSize(4) + TypeOrd(4) + NameOrd(4) + DataVersion(4) + MemoryFlags(2) + LanguageId(2) + Version(4) + Characteristics(4) = 32 bytes.
    type_ord = struct.pack("<HH", 0xFFFF, type_id)
    name_ord = struct.pack("<HH", 0xFFFF, name_id)
    hdr_rest = struct.pack(
        "<IHHII",
        0,        # DataVersion (4)
        0x0030,   # MemoryFlags: MOVEABLE | PURE (2)
        lang_id,  # LanguageId (2)
        0,        # Version (4)
        0,        # Characteristics (4)
    )
    assert len(hdr_rest) == 16
    hdr_size = 8 + len(type_ord) + len(name_ord) + len(hdr_rest)
    assert hdr_size == 32
    header = struct.pack("<II", len(data), hdr_size) + type_ord + name_ord + hdr_rest
    return header + align4(data)


def ico_to_res(ico_path: Path, res_path: Path) -> None:
    raw = ico_path.read_bytes()
    if len(raw) < 6:
        raise ValueError(f"ICO file too short: {ico_path}")
    reserved, ico_type, count = struct.unpack_from("<HHH", raw, 0)
    if reserved != 0 or ico_type != 1 or count < 1:
        raise ValueError(f"Invalid ICO header in {ico_path}")

    # Mandatory empty 32-byte prelude record in 32-bit .res format
    out = bytearray(
        struct.pack("<IIHHHHIIII", 0, 32, 0xFFFF, 0, 0xFFFF, 0, 0, 0, 0, 0)
    )

    grp_dir = bytearray(struct.pack("<HHH", 0, 1, count))
    for i in range(count):
        off = 6 + i * 16
        if off + 16 > len(raw):
            raise ValueError(f"Truncated ICO directory entry {i} in {ico_path}")
        w, h, color_cnt, rsv, planes, bpp, bytes_in_res, img_off = struct.unpack_from(
            "<BBBBHHII", raw, off
        )
        icon_id = i + 1
        img_bytes = raw[img_off : img_off + bytes_in_res]
        if len(img_bytes) != bytes_in_res:
            raise ValueError(f"Truncated ICO image payload {i} in {ico_path}")
        # RT_ICON = 3
        out.extend(make_res_entry(3, icon_id, img_bytes))
        # GRPICONDIRENTRY (14 bytes: same as ICONDIRENTRY except last 2 bytes = nID)
        grp_dir.extend(
            struct.pack("<BBBBHHIH", w, h, color_cnt, rsv, planes or 1, bpp or 32, bytes_in_res, icon_id)
        )

    # RT_GROUP_ICON = 14 (resource ID 1 = main executable icon in Windows Explorer)
    out.extend(make_res_entry(14, 1, bytes(grp_dir)))
    res_path.write_bytes(bytes(out))


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(f"Usage: {argv[0]} <input.ico> <output.res>", file=sys.stderr)
        return 2
    ico_path = Path(argv[1])
    res_path = Path(argv[2])
    if not ico_path.is_file():
        print(f"ERROR: input ICO not found: {ico_path}", file=sys.stderr)
        return 1
    ico_to_res(ico_path, res_path)
    print(f"Built Win32 .res -> {res_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
