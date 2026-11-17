"""Fetch ETTh1 from a pinned upstream revision and record data provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

from tka.data import file_hash, read_frame

REVISION = "1d16c8f4f943005d613b5bc962e9eeb06058cf07"
URL = f"https://raw.githubusercontent.com/zhouhaoyi/ETDataset/{REVISION}/ETT-small/ETTh1.csv"
EXPECTED_SHA256 = "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/ETTh1.csv"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}; choose a new --output")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=120) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != EXPECTED_SHA256:
        raise ValueError("Downloaded data digest differs from the verified ETTh1 file.")
    temporary = args.output.with_suffix(".download")
    temporary.write_bytes(payload)
    try:
        frame, _ = read_frame(temporary)
        if len(frame) != 17420:
            raise ValueError(f"Expected 17420 rows, got {len(frame)}")
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
    metadata = {"url": URL, "revision": REVISION, "rows": len(frame),
                "sha256": file_hash(args.output)}
    args.output.with_suffix(".source.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
