#!/usr/bin/env python
"""Build G1/G2 monthly shards and horizon manifests."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build G1/G2 ERA5 graph-weather shards.")
    parser.add_argument("--config", default="configs/data/g1_g2_shards.yaml")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--split", action="append", default=None, help="Split to process; repeat as needed.")
    parser.add_argument("--dry-run", action="store_true", help="Validate artifacts and raw-data roots only.")
    parser.add_argument("--manifests-only", action="store_true", help="Build manifests from existing shard metadata.")
    parser.add_argument("--skip-manifests", action="store_true", help="Do not rebuild manifests after shards.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    src = project_root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))

    from meteomesh.preprocessing.g2_shards import (
        build_all_g2_shards_from_config,
        build_g2_manifests_from_config,
        dry_run_g2_shard_config,
        load_g2_shard_config,
    )

    config = load_g2_shard_config(args.config, project_root=project_root)
    if args.dry_run:
        dry_run_g2_shard_config(config)
        return
    if args.manifests_only:
        build_g2_manifests_from_config(config, splits=args.split)
        return

    build_all_g2_shards_from_config(config, splits=args.split)
    if not args.skip_manifests:
        build_g2_manifests_from_config(config, splits=args.split)


if __name__ == "__main__":
    main()
