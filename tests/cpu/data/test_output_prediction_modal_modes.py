"""Modal launchers separate GPU credentials from post-run tracking."""

import importlib
from unittest.mock import Mock

import pytest

HALO_ENVIRONMENT = "white-circle-halo-hackathon"


@pytest.fixture
def modal(monkeypatch):
    monkeypatch.setenv("MODAL_ENVIRONMENT", HALO_ENVIRONMENT)
    return pytest.importorskip("modal")


@pytest.mark.parametrize("mode", ["online", "offline", "disabled"])
@pytest.mark.parametrize("use_scoped_token", [False, True])
def test_pilot_syncs_committed_run(modal, monkeypatch, mode, use_scoped_token):
    pilot = importlib.import_module("competition.output_prediction.evaluation.modal_pilot")
    run = Mock()
    run.remote.return_value = "/mnt/halo/evaluations/test-run"
    run.with_options.return_value = run
    named_secret = Mock(side_effect=lambda name, **kwargs: name)
    scoped_secret = Mock(return_value="scoped-dataset-secret")
    monkeypatch.setattr(pilot, "run_pilot", run)
    sync = Mock(return_value={"status": "synced"})
    monkeypatch.setattr(pilot.modal_tracking, "sync_saved_run", sync)
    monkeypatch.setattr(modal.Secret, "from_name", named_secret)
    monkeypatch.setattr(modal.Secret, "from_local_environ", scoped_secret)
    monkeypatch.delenv("HALO_HF_DATASET_READ_TOKEN", raising=False)
    if use_scoped_token:
        monkeypatch.setenv("HALO_HF_DATASET_READ_TOKEN", "fake")

    pilot.main(run_id="test-run", wandb_mode=mode)

    if use_scoped_token:
        scoped_secret.assert_called_once_with(["HALO_HF_DATASET_READ_TOKEN"])
        named_secret.assert_not_called()
        run.with_options.assert_called_once_with(secrets=["scoped-dataset-secret"])
    else:
        scoped_secret.assert_not_called()
        named_secret.assert_called_once_with(
            "huggingface-secret", environment_name=HALO_ENVIRONMENT, required_keys=["HF_TOKEN"]
        )
        run.with_options.assert_called_once_with(secrets=["huggingface-secret"])
    run.remote.assert_called_once_with("test-run", False, "", False, "")
    sync.assert_called_once_with("test-run", {"mode": mode})


@pytest.mark.parametrize("recipe", ["ministral3", "qwen3"])
def test_sft_smoke_syncs_online_by_default(modal, monkeypatch, recipe):
    smoke = importlib.import_module("scripts.profiling.modal_sft_smoke")
    train = Mock()
    train.remote.return_value = "/mnt/halo/checkpoints/test-run/training/checkpoint-2"
    train.with_options.return_value = train
    generate = Mock()
    secret = Mock(return_value="huggingface-secret")
    sync = Mock(return_value={"status": "synced"})
    monkeypatch.setattr(smoke.modal_tracking, "sync_saved_run", sync)
    monkeypatch.setattr(smoke, "train", train)
    monkeypatch.setattr(smoke, "generate", generate)
    monkeypatch.setattr(modal.Secret, "from_name", secret)

    smoke.main(recipe=recipe, run_id="test-run")

    if recipe == "ministral3":
        secret.assert_called_once_with(
            "huggingface-secret", environment_name=HALO_ENVIRONMENT, required_keys=["HF_TOKEN"]
        )
        train.with_options.assert_called_once_with(secrets=["huggingface-secret"])
    else:
        secret.assert_not_called()
        train.with_options.assert_not_called()
    train.remote.assert_called_once_with(recipe, "test-run", False)
    sync.assert_called_once_with("test-run", {"mode": "online"}, root="checkpoints")
    generate.remote.assert_called_once_with(recipe, train.remote.return_value)
