from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    ap.add_argument("--var", default="g_model")
    args = ap.parse_args()

    data = Path(args.inp).read_bytes()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    for i in range(0, len(data), 12):
        chunk = data[i:i+12]
        lines.append(", ".join(f"0x{b:02X}" for b in chunk))

    txt = (
        "#pragma once\n"
        "#include <cstddef>\n"
        "#include <cstdint>\n\n"
        f"alignas(16) static const unsigned char {args.var}[] = {{\n"
        "  " + ",\n  ".join(lines) + "\n"
        "};\n\n"
        f"static const size_t {args.var}_len = {len(data)};\n"
    )

    out.write_text(txt, encoding="utf-8")
    print(f"Wrote {out} ({len(data)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
