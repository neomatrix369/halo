"""Verify committed W&B receipts using saved evidence and a simulated outage."""

import json
import sys
from hashlib import sha256
from unittest.mock import Mock

import pytest


@pytest.fixture
def tracking(tmp_path, monkeypatch):
    pytest.importorskip("modal")
    from competition.output_prediction.evaluation import modal_tracking  # noqa: PLC0415

    monkeypatch.setattr(modal_tracking, "MOUNT", tmp_path)
    monkeypatch.setattr(modal_tracking, "volume", Mock())
    return modal_tracking


def test_retry_updates_failure_receipt_without_touching_saved_evidence(tracking, monkeypatch):
    directory = tracking.evidence_path("training-1", "evaluations")
    directory.mkdir(parents=True)
    state = directory / "trainer_state.json"
    raw = json.dumps({"global_step": 1, "log_history": [{"step": 1, "loss": 0.25, "prompt": "private"}]})
    state.write_text(raw, encoding="utf-8")
    publish = Mock(
        side_effect=[
            ConnectionError("tracking outage"),
            {"status": "synced", "run_id": tracking.tracking_id(directory), "url": "https://wandb.ai/test"},
        ]
    )
    monkeypatch.setattr(tracking, "publish", publish)
    options = tracking.tracking_options("online")
    with pytest.raises(RuntimeError, match="W&B sync failed"):
        tracking.require_sync(tracking.send.local(directory.name, "evaluations", options))
    receipt = directory / tracking.RECEIPT
    failed = json.loads(receipt.read_bytes())
    assert (failed["mode"], failed["status"], failed["error_type"]) == ("online", "failed", "ConnectionError")
    assert failed["recorded_at"]

    tracking.require_sync(tracking.send.local(directory.name, "evaluations", options))
    synced = json.loads(receipt.read_bytes())
    assert synced["status"] == "synced"
    assert synced["run_id"] == failed["run_id"]
    assert state.read_text(encoding="utf-8") == raw
    assert tracking.volume.commit.call_count == 2
    assert tracking.metric_payload(directory) == (
        [{"train/global_step": 1, "train/loss": 0.25}],
        {"train/global_step": 1},
        {},
    )


def test_publish_reuses_verified_run_and_rejects_conflicting_payload(tracking, monkeypatch):
    directory = tracking.evidence_path("training-1", "evaluations")
    directory.mkdir(parents=True)
    state = directory / "trainer_state.json"
    state.write_text('{"global_step": 1, "log_history": [{"step": 1, "loss": 0.25}]}', encoding="utf-8")
    history, summary, config = tracking.metric_payload(directory)
    checksum = sha256(json.dumps((history, summary, config), sort_keys=True).encode()).hexdigest()
    existing = Mock(
        state="finished", url="https://wandb.ai/test", summary={**summary, "halo_metrics_sha256": checksum}
    )
    existing.scan_history.return_value = history
    api = Mock(default_entity="test")
    api.run.return_value = existing
    wandb = Mock()
    wandb.Api.return_value = api
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    monkeypatch.setattr(tracking, "private_project", Mock())
    options = tracking.tracking_options("online")

    receipt = tracking.publish(directory, options)
    assert receipt["status"] == "synced"
    assert receipt["run_id"] == tracking.tracking_id(directory)
    assert receipt["payload_sha256"] == checksum

    state.write_text('{"global_step": 1, "log_history": [{"step": 1, "loss": 0.5}]}', encoding="utf-8")
    with pytest.raises(ValueError, match="Saved metrics differ"):
        tracking.publish(directory, options)
    wandb.init.assert_not_called()


def test_retry_rejects_a_final_evaluation_even_with_an_unrelated_id(tracking):
    with pytest.raises(ValueError, match="Sealed evaluations"):
        tracking.evidence_path("sealed-final-eval", "evaluations")
    directory = tracking.evidence_path("test-run", "evaluations")
    directory.mkdir(parents=True)
    (directory / "lock.json").write_text('{"split":"final_eval"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Sealed evaluations"):
        tracking.metric_payload(directory)
