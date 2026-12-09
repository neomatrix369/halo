"""Train one four-update Halo SFT/LoRA candidate using the frozen train split."""

import argparse
import json
import subprocess
from pathlib import Path

import yaml
from datasets import DatasetDict

from ..halo_sft.build_hf_release import load_pilot_hub_splits
from .tracking import training_tracking


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()

    staged = args.destination / "dataset"
    if staged.exists():
        raise FileExistsError(staged)
    splits, evidence = load_pilot_hub_splits(("train", "dev"))
    DatasetDict({"train": splits["train"], "test": splits["dev"]}).save_to_disk(str(staged))
    (args.destination / "training-data.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")

    config = yaml.safe_load(args.recipe.read_text(encoding="utf-8"))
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
