"""Send aggregate metrics from committed Halo run evidence to W&B on CPU."""

import io
import json
import math
import os
import re
import sys
import time
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from competition.modal_environment import (
    ENVIRONMENT,
    HOPPER_IMAGE,
    TRACKING_SECRET,
    VOLUME,
    require_competition_environment,
)
from competition.output_prediction.evaluation.tracking import (
    MODES,
    PROJECT,
    evaluation_metrics,
    has_final_scores,
    saved_training_metrics,
)

MOUNT = Path("/mnt/halo")
RECEIPT = "wandb-receipt.json"
REPORTS = ("report.json", "adapter.json", "baseline.json")
app = modal.App("halo-run-tracking")
volume = modal.Volume.from_name(VOLUME, environment_name=ENVIRONMENT, version=2)
image = modal.Image.from_registry(HOPPER_IMAGE).entrypoint([])
if modal.is_local():
    root = Path(__file__).resolve().parents[3]
    image = image.env({"PYTHONPATH": "/root/halo-tracking"})
    for path in (
        "competition/modal_environment.py",
        "competition/output_prediction/evaluation/tracking.py",
    ):
        image = image.add_local_file(root / path, f"/root/halo-tracking/{path}")


def tracking_options(mode: str, project: str = "", entity: str = "") -> dict[str, str]:
    if mode not in MODES:
        raise ValueError("--wandb-mode must be online, offline, or disabled")
    return {key: value for key, value in {"mode": mode, "project": project, "entity": entity}.items() if value}


def metric_payload(directory: Path) -> tuple[list[dict], dict, dict]:
    lock_path = directory / "lock.json"
    if lock_path.is_file() and json.loads(lock_path.read_bytes()).get("split") == "final_eval":
        raise ValueError("Sealed evaluations are excluded from W&B tracking")
    reports = {name: json.loads((directory / name).read_bytes()) for name in REPORTS if (directory / name).is_file()}
    if any(has_final_scores(report) for report in reports.values()):
        raise ValueError("Sealed evaluations are excluded from W&B tracking")
    history, summary = saved_training_metrics(directory)
    config = {}
    timing_file = directory / "timing.json"
    if timing_file.is_file():
        timings = json.loads(timing_file.read_text(encoding="utf-8"))
        summary.update(
            {
                f"timing/{key}": value
                for key, value in timings.items()
                if key.endswith("_seconds") and type(value) in (int, float)
            }
        )
    data_file = directory / "training-data.json"
    if data_file.is_file():
        data = json.loads(data_file.read_text(encoding="utf-8"))
        config.update(
            {
                "dataset_version": data.get("version"),
                "training_manifest_sha256": data.get("manifest_sha256"),
            }
        )
    for name, report in reports.items():
        if name == "adapter.json" and "report.json" in reports:
            continue
        metrics = evaluation_metrics(report)
        if not metrics:
            continue
        if name == "baseline.json":
            metrics = {f"eval/baseline/{key.removeprefix('eval/')}": value for key, value in metrics.items()}
        summary.update(metrics)
        for key in ("base_revision", "adapter_revision", "adapter_sha256"):
            if report.get(key):
                config[key] = report[key]
        if isinstance(report.get("dataset"), dict):
            config["evaluation_manifest_sha256"] = report["dataset"].get("manifest_sha256")
    return history, summary, config


def private_project(api, entity, project):
    from wandb_gql import gql  # noqa: PLC0415

    query = gql(
        """query ProjectVisibility($entity: String!, $name: String!) {
            project(entityName: $entity, name: $name) { access }
        }"""
    )
    target = api.client.execute(query, variable_values={"entity": entity, "name": project})["project"]
    if not target or target.get("access") not in {
        "ENTITY_READ",
        "PRIVATE",
        "RESTRICTED",
    }:
        raise ValueError("W&B tracking requires an existing non-public project")


def matches_saved_metrics(run, checksum: str, history: list[dict], metrics: dict) -> bool:
    summary = dict(run.summary)
    if run.state != "finished" or summary.get("halo_metrics_sha256") != checksum:
        return False
    if any(
        type(summary.get(key)) not in (int, float)
        or not math.isclose(summary[key], expected, rel_tol=1e-10, abs_tol=1e-12)
        for key, expected in metrics.items()
    ):
        return False
    if not history:
        return True
    logged = {row["train/global_step"]: row for row in run.scan_history() if "train/global_step" in row}
    return len(logged) == len(history) and all(
        type(logged.get(row["train/global_step"], {}).get(key)) in (int, float)
        and math.isclose(
            logged[row["train/global_step"]][key],
            expected,
            rel_tol=1e-10,
            abs_tol=1e-12,
        )
        for row in history
        for key, expected in row.items()
    )


def tracking_id(directory: Path) -> str:
    return sha256(f"{ENVIRONMENT}/{directory.relative_to(MOUNT)}".encode()).hexdigest()[:24]


def publish(directory: Path, options: dict) -> dict:
    import wandb  # noqa: PLC0415

    history, metrics, config = metric_payload(directory)
    pending = history
    if not history and not metrics:
        raise ValueError("No saved aggregate metrics in the run directory")
    mode = options["mode"]
    project = options.get("project") or os.getenv("WANDB_PROJECT") or PROJECT
    entity = options.get("entity") or os.getenv("WANDB_ENTITY")
    run_id = tracking_id(directory)
    checksum = sha256(json.dumps((history, metrics, config), sort_keys=True, allow_nan=False).encode()).hexdigest()
    path = f"{entity}/{project}/{run_id}"
    if mode == "online":
        api = wandb.Api(timeout=15)
        entity = entity or api.default_entity
        path = f"{entity}/{project}/{run_id}"
        private_project(api, entity, project)
        try:
            previous = api.run(path)
        except wandb.errors.CommError:
            previous = None
        if previous is not None:
            marker = dict(previous.summary).get("halo_metrics_sha256") or previous.config.get("halo_metrics_sha256")
            if marker and marker != checksum:
                raise ValueError("Saved metrics differ from the existing W&B run")
            if matches_saved_metrics(previous, checksum, history, metrics):
                return {
                    "status": "synced",
                    "run_id": run_id,
                    "url": previous.url,
                    "payload_sha256": checksum,
                }
            # A transfer interrupted after W&B received some history. The original
            # trainer step lets us skip points already stored for this same payload.
            logged_steps = {row["train/global_step"] for row in previous.scan_history(keys=["train/global_step"])}
            pending = [row for row in history if row["train/global_step"] not in logged_steps]
    offline_directory = directory / "wandb-offline" if mode == "offline" else None
    if offline_directory:
        offline_directory.mkdir(exist_ok=True)
    with (
        TemporaryDirectory() as temporary,
        wandb.init(
            project=project,
            entity=entity,
            id=run_id,
            name=directory.name,
            group=directory.name,
            job_type="halo-experiment",
            config={
                **config,
                "halo_metrics_sha256": checksum,
                "modal_environment": ENVIRONMENT,
            },
            mode=mode,
            resume="allow" if mode == "online" else None,
            dir=str(offline_directory or temporary),
            settings=wandb.Settings(save_code=False, disable_git=True, console="off", quiet=True),
        ) as run,
    ):
        run.define_metric("train/global_step")
        run.define_metric("train/*", step_metric="train/global_step")
        for entry in pending:
            run.log(entry)
        run.summary.update({**metrics, "halo_metrics_sha256": checksum})
    if mode == "offline":
        return {"status": "offline", "run_id": run_id}
    # The run can be visible before W&B makes its summary and history available.
    for pause in (0, 1, 2, 4, 8, 15, 20, 25, 30):
        if pause:
            time.sleep(pause)
        api.flush()
        try:
            verified = api.run(path)
        except wandb.errors.CommError:
            continue
        if matches_saved_metrics(verified, checksum, history, metrics):
            return {
                "status": "synced",
                "run_id": run_id,
                "url": verified.url,
                "payload_sha256": checksum,
            }
    raise RuntimeError("W&B has not confirmed the saved metrics")


def evidence_path(run_id: str, root: str) -> Path:
    if root not in {"evaluations", "checkpoints"} or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}", run_id):
        raise ValueError("Expected a Halo run ID in evaluations or checkpoints")
    if "final" in re.split(r"[-_]", run_id.lower()):
        raise ValueError("Sealed evaluations are excluded from W&B tracking")
    return MOUNT / root / run_id


def receipt_bytes(options: dict, result: dict) -> bytes:
    return (
        json.dumps(
            {
                "mode": options["mode"],
                "recorded_at": datetime.now(UTC).isoformat(),
                **result,
            },
            indent=2,
        )
        + "\n"
    ).encode()


@app.function(
    image=image,
    cpu=1,
    memory=2048,
    volumes={str(MOUNT): volume},
    timeout=240,
    scaledown_window=2,
)
def send(run_id: str, root: str, options: dict) -> dict:
    destination = evidence_path(run_id, root)
    if not destination.is_dir():
        raise FileNotFoundError("Saved Halo run does not exist on the Volume")
    try:
        result = publish(destination, options) if options["mode"] != "disabled" else {"status": "disabled"}
    except Exception as error:
        result = {"status": "failed", "error_type": type(error).__name__, "run_id": tracking_id(destination)}
    (destination / RECEIPT).write_bytes(receipt_bytes(options, result))
    volume.commit()
    return result


def sync_saved_run(run_id: str, options: dict, root: str = "evaluations") -> dict:
    """Return a receipt even when Modal cannot start the tracking worker."""
    destination = evidence_path(run_id, root)
    try:
        secrets = (
            [
                modal.Secret.from_name(
                    TRACKING_SECRET,
                    environment_name=ENVIRONMENT,
                    required_keys=["WANDB_API_KEY"],
                )
            ]
            if options["mode"] == "online"
            else []
        )
        result = send.with_options(secrets=secrets).remote(run_id, root, options)
    except Exception as error:
        result = {"status": "failed", "error_type": type(error).__name__, "run_id": tracking_id(destination)}
        try:
            next(iter(volume.listdir(str(destination.relative_to(MOUNT)))))
            with volume.batch_upload(force=True) as upload:
                upload.put_file(
                    io.BytesIO(receipt_bytes(options, result)),
                    str(destination.relative_to(MOUNT) / RECEIPT),
                )
        except Exception as receipt_error:
            result["receipt_error_type"] = type(receipt_error).__name__
    sys.stderr.write("W&B " + json.dumps({"modal_run_id": run_id, **result}) + "\n")
    sys.stderr.flush()
    return result


def require_sync(result: dict) -> None:
    if result["status"] == "failed":
        raise RuntimeError("W&B sync failed. Saved Modal evidence can be synced with modal_tracking.py.")


@app.local_entrypoint()
def main(
    run_id: str,
    root: str = "evaluations",
    wandb_mode: str = "online",
    project: str = "",
    entity: str = "",
):
    require_competition_environment(modal.config.config.get("environment"))
    require_sync(sync_saved_run(run_id, tracking_options(wandb_mode, project, entity), root))
