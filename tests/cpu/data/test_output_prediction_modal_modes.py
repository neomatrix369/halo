"""Modal launchers request only the credentials needed for the selected run."""

import importlib
from unittest.mock import Mock, call

import pytest

HALO_ENVIRONMENT = "white-circle-halo-hackathon"


@pytest.fixture
def modal(monkeypatch):
    monkeypatch.setenv("MODAL_ENVIRONMENT", HALO_ENVIRONMENT)
    return pytest.importorskip("modal")


@pytest.mark.parametrize("mode", ["online", "offline", "disabled"])
@pytest.mark.parametrize("use_scoped_token", [False, True])
def test_pilot_selects_dataset_and_tracking_secrets(modal, monkeypatch, mode, use_scoped_token):
    pilot = importlib.import_module("competition.output_prediction.evaluation.modal_pilot")
    run = Mock()
    run.remote.return_value = "/mnt/halo/evaluations/test-run"
    run.with_options.return_value = run
    named_secret = Mock(side_effect=lambda name, **kwargs: name)
    scoped_secret = Mock(return_value="scoped-dataset-secret")
    monkeypatch.setattr(pilot, "run_pilot", run)
    monkeypatch.setattr(modal.Secret, "from_name", named_secret)
    monkeypatch.setattr(modal.Secret, "from_local_environ", scoped_secret)
    monkeypatch.delenv("HALO_HF_DATASET_READ_TOKEN", raising=False)
    if use_scoped_token:
        monkeypatch.setenv("HALO_HF_DATASET_READ_TOKEN", "fake")

    pilot.main(run_id="test-run", wandb_mode=mode)

    calls = (
        [call("halo-env", environment_name=HALO_ENVIRONMENT, required_keys=["WANDB_API_KEY"])]
        if mode == "online"
        else []
    )
    attached = ["halo-env"] if mode == "online" else []
    if use_scoped_token:
        scoped_secret.assert_called_once_with(["HALO_HF_DATASET_READ_TOKEN"])
        attached.append("scoped-dataset-secret")
    else:
        scoped_secret.assert_not_called()
        calls.append(call("huggingface-secret", environment_name=HALO_ENVIRONMENT, required_keys=["HF_TOKEN"]))
        attached.append("huggingface-secret")
    assert named_secret.call_args_list == calls
    run.with_options.assert_called_once_with(secrets=attached)
    run.remote.assert_called_once_with("test-run", False, "", False, {"WANDB_MODE": mode}, "")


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

    assert secret.call_args_list == [
        call(name, environment_name=HALO_ENVIRONMENT, required_keys=[keys[name]]) for name in names
    ]
    if names:
        train.with_options.assert_called_once_with(secrets=names)
    else:
        train.with_options.assert_not_called()
    train.remote.assert_called_once_with(recipe, "test-run", False, {"WANDB_MODE": mode})
    generate.remote.assert_called_once_with(recipe, train.remote.return_value)
