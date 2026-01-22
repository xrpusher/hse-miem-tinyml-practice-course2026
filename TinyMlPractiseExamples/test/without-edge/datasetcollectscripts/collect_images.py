from __future__ import annotations

import argparse
import time
from pathlib import Path

import requests
from tqdm import tqdm


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="Напр. http://192.168.43.50/capture")
    ap.add_argument("--label", required=True, help="bottle/mug/unknown")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--delay", type=float, default=0.2)
    ap.add_argument("--timeout", type=float, default=5.0)
    args = ap.parse_args()

    out_dir = Path(args.out) / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

    s = requests.Session()

    for i in tqdm(range(args.count), desc=f"Saving {args.label}"):
        r = s.get(args.url, timeout=args.timeout)
        r.raise_for_status()
        fn = out_dir / f"{int(time.time()*1000)}_{i:05d}.jpg"
        fn.write_bytes(r.content)
        time.sleep(args.delay)

    print(f"Saved: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
