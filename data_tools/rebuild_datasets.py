"""Rebuild both speech datasets from local raw inputs, including every derived WAV."""

import argparse
from pathlib import Path

import pyarrow.parquet as pq

from data_tools import build_l2arctic, build_speechocean762


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=build_l2arctic.DEFAULT_SPLITS, help="L2-ARCTIC speaker split JSON")
    args = parser.parse_args()

    print("Rebuilding L2-ARCTIC from raw", flush=True)
    build_l2arctic.build(splits=args.splits, force_audio=True)
    print("Rebuilding Speechocean762 from raw", flush=True)
    build_speechocean762.build(force_audio=True)

    l2 = pq.read_schema(build_l2arctic.PROCESSED / "l2arctic_manifest.parquet")
    speech = pq.read_schema(build_speechocean762.PROCESSED / "speechocean762_manifest.parquet")
    if not l2.equals(speech):
        raise ValueError("The rebuilt manifests have different schemas")
    print("Rebuilt both datasets from raw and verified their shared schema.")


if __name__ == "__main__":
    main()
