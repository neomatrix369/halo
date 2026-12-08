"""Verify that Halo reads the frozen train and dev rows and no held-out rows."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from halo.data.sources.loading import load_datasets_auto

from .build_hf_release import RELEASE_MANIFEST, stage_training_data
from .convert import convert_records, read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("canonical", type=Path)
    parser.add_argument("release", type=Path)
    parser.add_argument("--release-manifest-sha256", required=True)
    args = parser.parse_args()
    parquet = args.release / "data"
    with TemporaryDirectory(prefix="halo-sft-dry-run-") as work:
        staged = Path(work) / "staged"
        stage_training_data(
            parquet / "train.parquet",
            parquet / "dev.parquet",
            staged,
            manifest=args.release / RELEASE_MANIFEST,
            manifest_sha256=args.release_manifest_sha256,
        )
        ds, preprocessed = load_datasets_auto(
            str(staged), test_size=None, dataset_ratio=None, conversation_field="messages"
        )
        assert not preprocessed
        assert set(ds) == {"train", "test"}
        for split, source in (("train", "train"), ("test", "dev")):
            expected = convert_records(read_jsonl(args.canonical / f"{source}.jsonl"))
            assert list(ds[split]) == expected, f"{split} ids or messages differ from {source}.jsonl"
        held_out_ids = {
            row["id"] for name in ("final_eval", "regression") for row in read_jsonl(args.canonical / f"{name}.jsonl")
        }
        staged_ids = set(ds["train"]["id"]) | set(ds["test"]["id"])
        assert staged_ids.isdisjoint(held_out_ids), "Held-out IDs leaked into staged train/test"
        sys.stdout.write(
            f"DRY RUN PASSED: train={len(ds['train'])}, test=dev={len(ds['test'])}; "
            f"{len(held_out_ids)} final_eval/regression IDs absent\n"
        )


if __name__ == "__main__":
    main()
