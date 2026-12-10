"""Train one Halo SFT/LoRA candidate using the frozen train split."""

import argparse
import json
import re
import subprocess
from pathlib import Path

import yaml
from datasets import Dataset

from ..halo_sft.build_hf_release import load_pilot_hub_splits
from ..halo_sft.convert import convert_records
from ..splits.freeze_splits import get_rows, get_sha256
from .tracking import training_tracking


def load_frozen_train(manifest_path: Path, manifest_sha256: str) -> tuple[Dataset, dict]:
    """Load only train from a hash-pinned canonical release on the Volume."""
    if get_sha256(manifest_path) != manifest_sha256:
        raise ValueError("Mounted training manifest SHA-256 mismatch")
    manifest = json.loads(manifest_path.read_bytes())
    spec = manifest["splits"]["train"]
    if spec["file"] != "train.jsonl":
        raise ValueError("The training split must point to train.jsonl")
    rows = get_rows(manifest_path.with_name("train.jsonl"), expected_sha256=spec["sha256"])
    converted = convert_records(rows)
    if len(rows) != spec["count"] or len(converted) != len(rows) or not converted:
        raise ValueError("Mounted training split row count or eligibility mismatch")
    return Dataset.from_list(converted), {
        "version": manifest["version"],
        "manifest_sha256": manifest_sha256,
        "splits": {"train": {"rows": len(rows), "sha256": spec["sha256"]}},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--training-manifest-sha256", default="")
    args = parser.parse_args()
    manifest_sha256 = args.training_manifest_sha256
    if manifest_sha256 and not re.fullmatch(r"[0-9a-f]{64}", manifest_sha256):
        parser.error("--training-manifest-sha256 must be a lowercase SHA-256 digest")

    staged = args.destination / "dataset"
    if staged.exists():
        raise FileExistsError(staged)
    if manifest_sha256:
        manifest_path = args.destination.parents[1] / "datasets" / manifest_sha256 / "manifest.json"
        dataset, evidence = load_frozen_train(manifest_path, manifest_sha256)
    else:
        splits, evidence = load_pilot_hub_splits(("train",))
        dataset = splits["train"]
    dataset.save_to_disk(str(staged))
    (args.destination / "training-data.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")

    config = yaml.safe_load(args.recipe.read_text(encoding="utf-8"))
    schedules = {"v0.4": (15, 6), "v0.4.1": (15, 6), "v0.4.2": (19, 8), "v0.4.3": (15, 6), "v0.4.4": (30, 6)}
    version = evidence.get("version")
    if version in schedules:
        expected_rows, updates = schedules[version]
        if len(dataset) != expected_rows:
            raise ValueError(f"The {version} schedule expects {expected_rows} verified training rows")
        config.update(max_steps=updates, save_steps=updates)
        if version == "v0.4.4":
            config["dataloader_drop_last"] = False
    config.update(
        dataset=str(staged),
        output_dir=str(args.destination / "training"),
    )
    tracking, env = training_tracking(args.destination)
    config.update(tracking)
    config_path = args.destination / "pilot.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    subprocess.run(["halo", "launch", "sft", str(config_path), "-n", "1"], cwd="/workspace", check=True, env=env)


if __name__ == "__main__":
    main()
