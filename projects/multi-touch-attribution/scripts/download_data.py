"""Fetch the public touchpoint log into data/raw/.

    python -I scripts/download_data.py

The file is about 45 MB and is not committed; see data/README.md for the terms
you should check before redistributing it.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

URL = ("https://raw.githubusercontent.com/MatCyt/Markov-Chain/231850c7832403b6369ff77f9625faa361daaee2/"
       "sample_datasets/campaign_data.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/raw/campaign_data.csv"))
    p.add_argument("--url", default=URL)
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        print(f"{args.out} already exists ({args.out.stat().st_size:,} bytes)")
        return

    print(f"downloading {args.url}")
    urllib.request.urlretrieve(args.url, args.out)
    print(f"wrote {args.out} ({args.out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
