"""Run pinned diagnostics, retention, or a sealed evaluation on the competition H100."""

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from competition.modal_environment import (
    ENVIRONMENT,
    HF_SECRET,
    HOPPER_IMAGE,
    VOLUME,
    require_competition_environment,
)
from competition.output_prediction.evaluation.evaluate import CHECKPOINT_FILES, verify_local_adapter
from competition.output_prediction.evaluation.processes import DeadlineExceededBeforeStart, run_command
from competition.output_prediction.evaluation.score import get_sha256, load_splits

MOUNT = Path("/mnt/halo")
REMOTE = Path("/root/halo-frozen")
PACKAGE = Path("competition/output_prediction")
EVALUATOR = "competition.output_prediction.evaluation.evaluate"
ADAPTER = "neomatrix369/white-circle-halo-hackathon"
ADAPTER_REVISION = "0be8c9ce49a6032efa32c68eec59ad0455f1a2c2"
ADAPTER_SHA256 = {
    "adapter_config.json": "0e6b9c2ba1a5e1d4129d16a9b993e3133cf9908344fb6d946a13a59c789d9eb8",
    "adapter_model.safetensors": "51560e15ef11f78909c07fcbdc253787923c50e2967f28229b7ec23ebaffa876",
}
FINAL_MANIFEST = "09b954ef822789fb4a54ec8d7951cfe99d1cb10e34585393d99d60334596cafd"
FINAL_RUN_ID = "ministral-v03-sealed-final-once"
V041_FINAL_RUN_ID = "ministral-v041-sealed-final-once"
FINAL_PROTOCOLS = {
    FINAL_RUN_ID: (FINAL_MANIFEST, {"repo": ADAPTER, "revision": ADAPTER_REVISION}),
    V041_FINAL_RUN_ID: (
        "7c41e925006c9581411aaa6c700b694419453f634c1ad9c428807d342bbca662",
        {
            "path": "evaluations/ministral-sft-v041-seed42-20261210/training/checkpoint-6",
            "sha256": {
                "adapter_config.json": "0e6b9c2ba1a5e1d4129d16a9b993e3133cf9908344fb6d946a13a59c789d9eb8",
                "adapter_model.safetensors": "c319572abd5425c549150c8efadecfe6a0c34d6422fae5f7062f7fa78c7b5f7b",
            },
        },
    ),
}
SOURCES = (
    Path("competition/modal_environment.py"),
    *(
        PACKAGE / relative
        for relative in (
            "audit/audit_source.py",
            "evaluation/evaluate.py",
            "evaluation/inference.json",
            "evaluation/modal_frozen_eval.py",
            "evaluation/processes.py",
            "evaluation/score.py",
            "evaluation/tracking.py",
            "halo_sft/convert.py",
            "splits/freeze_splits.py",
        )
    ),
)

app = modal.App("halo-frozen-output-eval")
image = (
    modal.Image.from_registry(HOPPER_IMAGE)
    .entrypoint([])
    .env(
        {
            "HF_HOME": str(MOUNT / "hf"),
            "PYTHONPATH": str(REMOTE),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        }
    )
)
if modal.is_local():
    from competition.output_prediction.evaluation import modal_tracking

    ROOT = Path(__file__).resolve().parents[3]
    app.include(modal_tracking.app)
    for source in SOURCES:
        image = image.add_local_file(ROOT / source, str(REMOTE / source))
volume = modal.Volume.from_name(VOLUME, environment_name=ENVIRONMENT, version=2)


def check_protocol(split, manifest_sha256, adapter, run_id, count):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", run_id):
        raise ValueError("Invalid evaluation run ID")
    if adapter:
        if "path" in adapter:
            if (
                not re.fullmatch(
                    r"evaluations/[a-z0-9][a-z0-9-]{0,63}/training/checkpoint-[1-9][0-9]*",
                    adapter["path"],
                )
                or set(adapter["sha256"]) != set(CHECKPOINT_FILES)
                or any(not re.fullmatch(r"[a-f0-9]{64}", digest) for digest in adapter["sha256"].values())
            ):
                raise ValueError("Use a Volume training checkpoint with pinned adapter file hashes")
        elif adapter["repo"] != ADAPTER or not re.fullmatch(r"[a-f0-9]{40}", adapter["revision"]):
            raise ValueError("Use the private adapter repo and a full revision SHA")
    if split == "final_eval":
        if count != 6 or FINAL_PROTOCOLS.get(run_id) != (manifest_sha256, adapter):
            raise ValueError("Final scoring requires a pinned manifest, locked adapter, fixed run ID, and six rows")
    elif split not in {"retention", "diagnostic"} or run_id in FINAL_PROTOCOLS or count < 12:
        raise ValueError("Invalid evaluation split, run ID, or row count")


def check_final_freeze(lock, frozen):
    if not frozen or frozen.get("run") != lock or frozen.get("retention", {}).get("passed") is not True:
        raise ValueError("A matching final lock and passing retention evidence are required")
    if lock["run_id"] == V041_FINAL_RUN_ID and frozen.get("selection", {}).get("promotion_passed") is not True:
        raise ValueError("The v0.4.1 checkpoint must pass the promotion gate")


def verify_offline_model_cache(settings):
    from huggingface_hub import hf_hub_download  # noqa: PLC0415 — worker-only dependency

    model = settings["model"]
    tokenizer = settings["tokenizer"]
    for name, metadata in tokenizer["files"].items():
        path = hf_hub_download(model, name, revision=tokenizer["revision"], local_files_only=True)
        if get_sha256(Path(path)) != metadata["sha256"]:
            raise ValueError(f"{name}: cached tokenizer SHA-256 mismatch")
    hf_hub_download(model, "tokenizer_config.json", revision=tokenizer["revision"], local_files_only=True)
    revision = settings["model_revision"]
    hf_hub_download(model, "config.json", revision=revision, local_files_only=True)
    index = hf_hub_download(model, "model.safetensors.index.json", revision=revision, local_files_only=True)
    shards = set(json.loads(Path(index).read_bytes())["weight_map"].values())
    if not shards:
        raise ValueError("Cached model index has no weight shards")
    for name in sorted(shards):
        hf_hub_download(model, name, revision=revision, local_files_only=True)


@app.function(
    image=image,
    gpu="H100!",
    cpu=4,
    memory=32768,
    secrets=[modal.Secret.from_name(HF_SECRET, environment_name=ENVIRONMENT)],
    volumes={str(MOUNT): volume},
    timeout=600,
    retries=0,
    max_containers=1,
    scaledown_window=2,
)
def run_frozen(run_id: str, split: str, lock: dict, manifest_bytes: bytes, rows_bytes: bytes) -> dict:
    deadline = time.monotonic() + 545
    if lock["run_id"] != run_id or lock["split"] != split:
        raise ValueError("Run ID and split must match the run lock")
    if lock["image"] != HOPPER_IMAGE or lock["seeds"] != ([17] if split == "final_eval" else [17, 29, 43]):
        raise ValueError("Image and seeds must match the frozen evaluation settings")
    if split == "final_eval":
        check_final_freeze(
            {key: value for key, value in lock.items() if key != "final_freeze"}, lock.get("final_freeze")
        )
    if {str(path): get_sha256(REMOTE / path) for path in SOURCES} != lock["source_sha256"]:
        raise ValueError("Worker source differs from the run lock")
    with TemporaryDirectory() as temporary:
        directory = Path(temporary)
        manifest = directory / "manifest.json"
        manifest.write_bytes(manifest_bytes)
        if get_sha256(manifest) != lock["manifest_sha256"]:
            raise ValueError("Worker manifest differs from the run lock")
        entry = json.loads(manifest_bytes)["splits"][split]
        if Path(entry["file"]).name != entry["file"] or hashlib.sha256(rows_bytes).hexdigest() != lock["rows_sha256"]:
            raise ValueError("Worker split differs from the run lock")
        (directory / entry["file"]).write_bytes(rows_bytes)
        rows = load_splits((split,), manifest=manifest, manifest_sha256=lock["manifest_sha256"])[split]
        adapter = lock["adapter"]
        check_protocol(split, lock["manifest_sha256"], adapter, run_id, len(rows))
        if len(rows) != lock["row_count"] or len({row["id"] for row in rows}) != len(rows):
            raise ValueError("Unexpected number of distinct split IDs")

        destination = MOUNT / "evaluations" / run_id
        collision = f"Run ID {run_id!r} is already reserved at {destination}"
        if split != "final_eval":
            collision += ". Use a fresh run ID."
        if destination.exists():
            raise FileExistsError(collision)

        settings = json.loads((REMOTE / PACKAGE / "evaluation/inference.json").read_bytes())
        if run_id == V041_FINAL_RUN_ID:
            verify_offline_model_cache(settings)

        checkpoint = hashes = None
        if adapter:
            if "path" in adapter:
                checkpoint = MOUNT / adapter["path"]
                hashes = verify_local_adapter(checkpoint, settings)
                if hashes != adapter["sha256"]:
                    raise ValueError("Volume adapter differs from the run lock")
            else:
                checkpoint = directory / "adapter"
                run_command(
                    [
                        sys.executable,
                        "-m",
                        EVALUATOR,
                        "--adapter",
                        adapter["repo"],
                        "--adapter-revision",
                        adapter["revision"],
                        "--stage-adapter-to",
                        str(checkpoint),
                    ],
                    deadline,
                    120,
                    cwd=REMOTE,
                )
                hashes = verify_local_adapter(checkpoint, settings)
                if adapter["revision"] == ADAPTER_REVISION and hashes != ADAPTER_SHA256:
                    raise ValueError("Hub adapter differs from the published checkpoint hashes")
        if deadline - time.monotonic() < 60:
            raise TimeoutError("Frozen evaluation has less than one minute remaining after preflight")
        try:
            destination.mkdir(parents=True, exist_ok=False)
        except FileExistsError as error:
            raise FileExistsError(collision) from error
        (destination / "lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
        (destination / "manifest.json").write_bytes(manifest_bytes)
        if split != "final_eval":
            (destination / entry["file"]).write_bytes(rows_bytes)
        volume.commit()

        command = [
            sys.executable,
            "-m",
            EVALUATOR,
            "--split",
            split,
            "--dataset-manifest",
            str(manifest),
            "--dataset-manifest-sha256",
            lock["manifest_sha256"],
            "--predictions-dir",
            str(destination / "predictions"),
        ]
        if checkpoint:
            command.extend(["--adapter-path", str(checkpoint)])
        if split == "final_eval":
            command.extend(["--seed", "17"])
        env = {**os.environ, "HF_HUB_OFFLINE": "1"} if run_id == V041_FINAL_RUN_ID else None
        pending = destination / "report.partial.json"
        worker_log = destination / "worker.log"
        started = time.monotonic()
        keep_reservation = True
        try:
            if deadline - time.monotonic() < 1:
                raise DeadlineExceededBeforeStart(command, 0)
            with (
                pending.open("w", encoding="utf-8") as output,
                worker_log.open("w", encoding="utf-8") as log,
            ):
                run_command(
                    command,
                    deadline,
                    545,
                    cwd=REMOTE,
                    env=env,
                    stdout=output,
                    stderr=log,
                )
            report = json.loads(pending.read_text(encoding="utf-8"))
            if report["adapter_sha256"] != hashes:
                raise ValueError("Evaluator adapter hashes differ from the verified checkpoint")
            if adapter and "repo" in adapter:
                report.update(adapter=adapter["repo"], adapter_revision=adapter["revision"])
                pending.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            pending.rename(destination / "report.json")
        except DeadlineExceededBeforeStart as error:
            for path in (destination / "lock.json", destination / "manifest.json", pending, worker_log):
                path.unlink(missing_ok=True)
            if split != "final_eval":
                (destination / entry["file"]).unlink(missing_ok=True)
            destination.rmdir()
            keep_reservation = False
            raise TimeoutError("Run reservation timed out before starting the evaluator") from error
        finally:
            if keep_reservation:
                (destination / "timing.json").write_text(
                    json.dumps({"evaluation_seconds": time.monotonic() - started}) + "\n",
                    encoding="utf-8",
                )
            volume.commit()
    return {"destination": str(destination), "mean_accuracy": report["mean_accuracy"]}


@app.local_entrypoint()
def main(
    run_id: str,
    split: str,
    manifest: str,
    manifest_sha256: str,
    candidate: bool = False,
    final_lock: str = "",
    adapter_revision: str = "",
    checkpoint: str = "",
    checkpoint_report: str = "",
    wandb_mode: str = "online",
    wandb_project: str = "",
    wandb_entity: str = "",
):
    require_competition_environment(modal.config.config.get("environment"))
    options = modal_tracking.tracking_options(wandb_mode, wandb_project, wandb_entity)
    manifest_path = Path(manifest)
    rows = load_splits((split,), manifest=manifest_path, manifest_sha256=manifest_sha256)[split]
    revision = adapter_revision or (ADAPTER_REVISION if candidate else "")
    adapter = {"repo": ADAPTER, "revision": revision} if revision else None
    if checkpoint or checkpoint_report:
        if revision or not checkpoint or not checkpoint_report:
            raise ValueError("Pass both checkpoint and checkpoint-report, with no Hub adapter")
        report = json.loads(Path(checkpoint_report).read_bytes())
        if not report["adapter"].endswith(f"/{checkpoint}"):
            raise ValueError("Checkpoint path differs from the training evaluation report")
        adapter = {"path": checkpoint, "sha256": report["adapter_sha256"]}
    check_protocol(split, manifest_sha256, adapter, run_id, len(rows))
    raw_manifest = manifest_path.read_bytes()
    entry = json.loads(raw_manifest)["splits"][split]
    raw_rows = (manifest_path.parent / entry["file"]).read_bytes()
    lock = {
        "run_id": run_id,
        "split": split,
        "manifest_sha256": manifest_sha256,
        "rows_sha256": entry["sha256"],
        "row_count": len(rows),
        "image": HOPPER_IMAGE,
        "seeds": [17] if split == "final_eval" else [17, 29, 43],
        "adapter": adapter,
        "source_sha256": {str(path): get_sha256(ROOT / path) for path in SOURCES},
    }
    if split == "final_eval":
        if not final_lock:
            raise ValueError("A frozen final protocol and passing retention evidence are required")
        frozen = json.loads(Path(final_lock).read_text(encoding="utf-8"))
        check_final_freeze(lock, frozen)
        lock["final_freeze"] = frozen
    result = run_frozen.remote(run_id, split, lock, raw_manifest, raw_rows)
    sys.stdout.write(json.dumps(result) + "\n")
    if split != "final_eval":
        modal_tracking.require_sync(modal_tracking.sync_saved_run(run_id, options))
