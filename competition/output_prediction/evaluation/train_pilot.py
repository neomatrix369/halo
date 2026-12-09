"""Train one four-update Halo SFT/LoRA candidate using the frozen train split."""

import argparse
import subprocess
from pathlib import Path

import yaml
from datasets import Dataset, DatasetDict

from ..halo_sft.convert import convert_records
from .score import load_splits
from .tracking import training_tracking


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()

    splits = load_splits()
    staged = args.destination / "dataset"
    if staged.exists():
        raise FileExistsError(staged)
    DatasetDict(
        {
            "train": Dataset.from_list(convert_records(splits["train"])),
            "test": Dataset.from_list(convert_records(splits["dev"])),
        }
    ).save_to_disk(str(staged))

    config = yaml.safe_load(args.recipe.read_text(encoding="utf-8"))
    config.update(
        dataset=str(staged),
        output_dir=str(args.destination / "training"),
        per_device_train_batch_size=3,
        gradient_accumulation_steps=2,
        num_train_epochs=2.0,
        warmup_steps=0,
        max_steps=4,
        eval_strategy="no",
        save_steps=4,
        save_total_limit=1,
        dataloader_num_workers=0,
    )
    tracking, env = training_tracking(args.destination)
    config.update(tracking)
    config_path = args.destination / "pilot.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    subprocess.run(["halo", "launch", "sft", str(config_path), "-n", "1"], cwd="/workspace", check=True, env=env)


if __name__ == "__main__":
    main()
