"""Modal launchers request only the credentials needed for the selected run."""

import importlib
from unittest.mock import Mock, call

import pytest


@pytest.fixture
def modal():
    return pytest.importorskip("modal")


@pytest.mark.parametrize("mode", ["online", "offline", "disabled"])
def test_pilot_selects_tracking_secret(modal, monkeypatch, mode):
    pilot = importlib.import_module("competition.output_prediction.evaluation.modal_pilot")
    run = Mock()
    run.remote.return_value = "/mnt/halo/evaluations/test-run"
    run.with_options.return_value = run
    secret = Mock(return_value="wandb-secret-handle")
    monkeypatch.setattr(pilot, "run_pilot", run)
    monkeypatch.setattr(modal.Secret, "from_name", secret)

    pilot.main(run_id="test-run", wandb_mode=mode)

    if mode == "online":
        secret.assert_called_once_with("halo-env", required_keys=["WANDB_API_KEY"])
        run.with_options.assert_called_once_with(secrets=["wandb-secret-handle"])
    else:
        secret.assert_not_called()
        run.with_options.assert_not_called()
    run.remote.assert_called_once_with("test-run", False, "", False, {"WANDB_MODE": mode})


@pytest.mark.parametrize(
    ("recipe", "mode", "names"),
    [
        ("ministral3", "online", ["halo-env", "huggingface-secret"]),
        ("ministral3", "offline", ["huggingface-secret"]),
        ("ministral3", "disabled", ["huggingface-secret"]),
        ("qwen3", "online", ["halo-env"]),
        ("qwen3", "disabled", []),
    ],
)
def test_sft_smoke_selects_secrets_for_recipe_and_mode(modal, monkeypatch, recipe, mode, names):
    smoke = importlib.import_module("scripts.profiling.modal_sft_smoke")
    train = Mock()
    train.remote.return_value = "/mnt/halo/checkpoints/test-run/training/checkpoint-2"
    train.with_options.return_value = train
    generate = Mock()
    secret = Mock(side_effect=names)
    keys = {"halo-env": "WANDB_API_KEY", "huggingface-secret": "HF_TOKEN"}
    monkeypatch.setattr(smoke, "train", train)
    monkeypatch.setattr(smoke, "generate", generate)
    monkeypatch.setattr(modal.Secret, "from_name", secret)

    smoke.main(recipe=recipe, run_id="test-run", wandb_mode=mode)

    assert secret.call_args_list == [call(name, required_keys=[keys[name]]) for name in names]
    if names:
        train.with_options.assert_called_once_with(secrets=names)
    else:
        train.with_options.assert_not_called()
    train.remote.assert_called_once_with(recipe, "test-run", False, {"WANDB_MODE": mode})
    generate.remote.assert_called_once_with(recipe, train.remote.return_value)
