"""Keep the measured pilot recipe connected to the training entry point."""

import json
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from datasets import Dataset, load_from_disk

from competition.output_prediction.evaluation import train_pilot

ROOT = Path(__file__).resolve().parents[3]


def test_submission_uses_measured_pilot_recipe():
    finetune = yaml.safe_load((ROOT / "competition/submission.yaml").read_text(encoding="utf-8"))["finetune"]
    recipe = yaml.safe_load((ROOT / finetune["recipe"]).read_text(encoding="utf-8"))

    assert shlex.split(finetune["command"])[-2] == finetune["recipe"]
    assert recipe["max_steps"] == recipe["save_steps"] == 4
    assert recipe["per_device_train_batch_size"] == 3
    assert recipe["warmup_steps"] == 0
    assert recipe["eval_strategy"] == "no"


def test_train_pilot_passes_recipe_settings_through(tmp_path, monkeypatch):
    finetune = yaml.safe_load((ROOT / "competition/submission.yaml").read_text(encoding="utf-8"))["finetune"]
    recipe = yaml.safe_load((ROOT / finetune["recipe"]).read_text(encoding="utf-8"))
    recipe["per_device_train_batch_size"] = 2
    source = tmp_path / "recipe.yaml"
    source.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    destination = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["train_pilot", str(source), str(destination)])
    monkeypatch.setenv("WANDB_MODE", "disabled")

    evidence = {"revision": "a" * 40}
    load = Mock(return_value=({"train": Dataset.from_dict({"id": ["train"]})}, evidence))
    monkeypatch.setattr(train_pilot, "load_pilot_hub_splits", load)
    run = Mock()
    monkeypatch.setattr(train_pilot, "subprocess", SimpleNamespace(run=run))
    train_pilot.main()

    load.assert_called_once_with(("train",))
    staged = load_from_disk(str(destination / "dataset"))
    assert isinstance(staged, Dataset)
    assert list(staged["id"]) == ["train"]
    assert json.loads((destination / "training-data.json").read_text(encoding="utf-8")) == evidence
    run.assert_called_once()
    command = run.call_args.args[0]
    resolved = yaml.safe_load(Path(command[3]).read_text(encoding="utf-8"))
    assert resolved == recipe | {
        "dataset": str(destination / "dataset"),
        "output_dir": str(destination / "training"),
        "report_to": "none",
    }


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
