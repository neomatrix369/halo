"""Run the frozen Halo output-prediction baseline or train and score one pilot on Modal."""

import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from competition.modal_environment import (
    ENVIRONMENT,
    HF_SECRET,
    HOPPER_IMAGE,
    TRACKING_SECRET,
    VOLUME,
    require_competition_environment,
)
from competition.output_prediction.evaluation.processes import run_command

PACKAGE = "competition/output_prediction"
EVALUATION = "competition.output_prediction.evaluation"
PILOT_RECIPE = "halo_sft/sft_lora_four_update_h100.yaml"
REMOTE = Path("/root/halo-pilot")
MOUNT = Path(os.environ.get("HALO_MODAL_MOUNT", "/mnt/halo"))
# Reserve 30 seconds of the Modal function's 600-second cap for cleanup and Volume commits.
WORK_BUDGET_SECONDS = 570
TRACKING_TIMEOUT_SECONDS = 15

app = modal.App("halo-output-pilot")
image = (
    modal.Image.from_registry(HOPPER_IMAGE)
    .entrypoint([])
    .env(
        {
            "HF_HOME": str(MOUNT / "hf"),
            "HF_DATASETS_CACHE": str(MOUNT / "hf/datasets"),
            "HALO_DATA_ROOT": str(MOUNT),
            "HALO_MODAL_MOUNT": str(MOUNT),
            "PYTHONPATH": str(REMOTE),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        }
    )
)
if modal.is_local():
    require_competition_environment(modal.config.config.get("environment"))
    root = Path(__file__).resolve().parents[3]
    settings = Path("competition/modal_environment.py")
    image = image.add_local_file(root / settings, str(REMOTE / settings))
    for relative in (
        "audit/audit_source.py",
        "evaluation/evaluate.py",
        "evaluation/inference.json",
        "evaluation/processes.py",
        "evaluation/score.py",
        "evaluation/test_score.py",
        "evaluation/tracking.py",
        "evaluation/train_pilot.py",
        "evaluation/verify_halo_prompt_parity.py",
        "halo_sft/build_hf_release.py",
        "halo_sft/convert.py",
        PILOT_RECIPE,
        "splits/freeze_splits.py",
    ):
        path = Path(PACKAGE) / relative
        image = image.add_local_file(root / path, str(REMOTE / path))
    split_path = Path(PACKAGE) / "splits/v0.1"
    image = image.add_local_dir(root / split_path, str(REMOTE / split_path))

volume = modal.Volume.from_name(VOLUME, environment_name=ENVIRONMENT, version=2)


def reject_invalid_run_mode(train: bool, adapter_path: str, final: bool, training_manifest_sha256: str = "") -> None:
    if training_manifest_sha256 and (not train or not re.fullmatch(r"[0-9a-f]{64}", training_manifest_sha256)):
        raise ValueError("--training-manifest-sha256 requires --train and a lowercase SHA-256 digest")
    if train and (adapter_path or final):
        raise ValueError("Training scores development and regression for its new checkpoint")
    if final and not adapter_path:
        raise ValueError("Pass the selected private checkpoint with --adapter-path for final evaluation")
    if adapter_path:
        checkpoint = Path(adapter_path)
        if not checkpoint.is_relative_to(MOUNT) or ".." in checkpoint.parts:
            raise ValueError(f"Pass a checkpoint on the Volume at {MOUNT}")


@app.function(
    image=image,
    gpu="H100!",
    cpu=4,
    memory=32768,
    volumes={str(MOUNT): volume},
    timeout=600,
    scaledown_window=2,
)
def run_pilot(
    run_id: str,
    train: bool,
    adapter_path: str,
    final: bool,
    tracking: dict[str, str],
    training_manifest_sha256: str = "",
) -> str:
    reject_invalid_run_mode(train, adapter_path, final, training_manifest_sha256)
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", run_id):
        raise ValueError("Run ID must be 1–64 lowercase letters, digits or hyphens and start with a letter or digit")
    deadline = time.monotonic() + WORK_BUDGET_SECONDS
    if adapter_path:
        from competition.output_prediction.evaluation.evaluate import verify_local_adapter  # noqa: PLC0415

        checkpoint = Path(adapter_path).resolve(strict=True)
        if not checkpoint.is_relative_to(MOUNT.resolve()):
            raise ValueError(f"Pass a checkpoint on the Volume at {MOUNT}")
        settings = json.loads((REMOTE / PACKAGE / "evaluation/inference.json").read_text(encoding="utf-8"))
        verify_local_adapter(checkpoint, settings)
        adapter_path = str(checkpoint)
    if shutil.disk_usage(MOUNT).free < 25 * 1024**3:
        raise RuntimeError(f"Less than 25 GiB free at {MOUNT}")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.free,driver_version", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    ).strip()
    if len(gpu.splitlines()) != 1 or int(gpu.split(",")[1].strip()) < 60_000:
        raise RuntimeError(f"Expected one GPU with at least 60,000 MiB free; got {gpu}")

    destination = MOUNT / "evaluations" / run_id
    destination.mkdir(parents=True, exist_ok=False)
    run_env = {**os.environ, **tracking, "WANDB_RUN_GROUP": run_id, "WANDB_DIR": str(destination)}
    start = time.monotonic()
    try:
        with (destination / "checks.log").open("w", encoding="utf-8") as checks:
            audit = [sys.executable, "-m", f"{EVALUATION}.score"]
            if not final:
                audit.append("--development-audit")
            parity = [
                sys.executable,
                "-m",
                f"{EVALUATION}.verify_halo_prompt_parity",
                "--recipe",
                str(REMOTE / PACKAGE / PILOT_RECIPE),
            ]
            if final:
                parity.append("--include-final")
            for command in (audit, [sys.executable, "-m", "unittest", f"{EVALUATION}.test_score"], parity):
                run_command(command, deadline, 120, cwd=REMOTE, stdout=checks, stderr=subprocess.STDOUT)
            if training_manifest_sha256:
                manifest = MOUNT / "datasets" / training_manifest_sha256 / "manifest.json"
                run_command(
                    [
                        *parity,
                        "--training-manifest",
                        str(manifest),
                        "--training-manifest-sha256",
                        training_manifest_sha256,
                    ],
                    deadline,
                    120,
                    cwd=REMOTE,
                    stdout=checks,
                    stderr=subprocess.STDOUT,
                )
        parity_seconds = time.monotonic() - start
        sys.stdout.write(f"Scorer and Halo prompt parity passed in {parity_seconds:.2f} seconds on {gpu}\n")
        sys.stdout.flush()
        evaluation = [
            sys.executable,
            "-m",
            f"{EVALUATION}.evaluate",
            "--hub-dataset",
            "--split",
            "final_eval" if final else "dev",
            "--split",
            "regression",
        ]
        if train:
            adapter_path = str(train_candidate(destination, run_env, deadline, training_manifest_sha256))
        evaluation_started = time.monotonic()
        scores, elapsed = {}, {}
        with TemporaryDirectory(prefix="halo-hub-") as hub_cache:
            evaluation.extend(["--hub-cache-dir", hub_cache])
            if final or not adapter_path:
                scores["base"], elapsed["baseline"] = evaluate(evaluation, destination, "baseline", run_env, deadline)
            if adapter_path:
                if final:
                    evaluation.append("--hub-cache-only")
                scores["adapter"], elapsed["adapter"] = evaluate(
                    [*evaluation, "--adapter-path", adapter_path], destination, "adapter", run_env, deadline
                )
        timing = {
            "checks_seconds": parity_seconds,
            "training_and_save_seconds": evaluation_started - start - parity_seconds if train else None,
            "evaluation_seconds": time.monotonic() - evaluation_started,
            "run_seconds": time.monotonic() - start,
            "gpu": gpu,
        }
        (destination / "timing.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(json.dumps({"mean_accuracy": scores, **timing}) + "\n")
    finally:
        volume.commit()
    if tracking["WANDB_MODE"] != "disabled":
        track_evaluations(destination, elapsed, run_env, deadline)
    return str(destination)


def evaluate(
    command: list[str], destination: Path, kind: str, env: dict[str, str], deadline: float
) -> tuple[dict[str, float], float]:
    started = time.monotonic()
    command = [*command, "--predictions-dir", str(destination / f"{kind}-predictions")]
    pending = destination / f"{kind}.partial.json"
    with (
        pending.open("w", encoding="utf-8") as output,
        (destination / f"{kind}.log").open("w", encoding="utf-8") as log,
    ):
        run_command(command, deadline, 230, cwd=REMOTE, stdout=output, stderr=log, env=env)
    accuracy = json.loads(pending.read_text(encoding="utf-8"))["mean_accuracy"]
    pending.rename(destination / f"{kind}.json")
    return accuracy, time.monotonic() - started


def track_evaluations(destination: Path, elapsed: dict[str, float], env: dict[str, str], deadline: float) -> None:
    for kind, seconds in elapsed.items():
        report = destination / f"{kind}.json"
        command = [sys.executable, "-m", f"{EVALUATION}.tracking", str(report), str(seconds)]
        try:
            with (destination / f"{kind}-tracking.log").open("w", encoding="utf-8") as log:
                try:
                    run_command(
                        command,
                        deadline,
                        TRACKING_TIMEOUT_SECONDS,
                        cwd=REMOTE,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=env,
                    )
                except (OSError, subprocess.SubprocessError) as exc:
                    message = f"W&B tracking for {kind} failed ({type(exc).__name__}). Scores are saved.\n"
                    sys.stderr.write(message)
                    log.write(message)
        except OSError as exc:
            sys.stderr.write(f"Could not write W&B log for {kind} ({type(exc).__name__}). Scores are saved.\n")
    try:
        volume.commit()
    except Exception as exc:
        sys.stderr.write(f"Could not commit W&B tracking files ({type(exc).__name__}). Scores are saved.\n")


def train_candidate(
    destination: Path, env: dict[str, str], deadline: float, training_manifest_sha256: str = ""
) -> Path:
    import yaml  # noqa: PLC0415

    recipe = REMOTE / PACKAGE / PILOT_RECIPE
    command = [sys.executable, "-m", f"{EVALUATION}.train_pilot", str(recipe), str(destination)]
    if training_manifest_sha256:
        command.extend(["--training-manifest-sha256", training_manifest_sha256])
    with (destination / "training.log").open("w", encoding="utf-8") as log:
        run_command(command, deadline, 270, cwd=REMOTE, stdout=log, stderr=subprocess.STDOUT, env=env)
    resolved = yaml.safe_load((destination / "pilot.yaml").read_text(encoding="utf-8"))
    steps = resolved["max_steps"]
    checkpoint = destination / "training" / f"checkpoint-{steps}"
    for name in ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json"):
        if (checkpoint / name).stat().st_size == 0:
            raise ValueError(f"Empty checkpoint file: {name}")
    state = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
    evidence = json.loads((destination / "training-data.json").read_text(encoding="utf-8"))
    if evidence.get("version") == "v0.4.4":
        # Six updates finish after the first full epoch with 30 rows.
        epochs_complete = state["epoch"] >= 1
    else:
        epochs_complete = state["epoch"] == resolved["num_train_epochs"]
    if state["global_step"] != steps or not epochs_complete:
        raise ValueError("Pilot checkpoint did not complete the configured updates and epochs")
    volume.commit()
    return checkpoint


@app.local_entrypoint()
def main(
    run_id: str,
    train: bool = False,
    adapter_path: str = "",
    final: bool = False,
    wandb_mode: str = "online",
    wandb_project: str = "",
    wandb_entity: str = "",
    training_manifest_sha256: str = "",
    publish_existing: bool = False,
    skip_publish: bool = False,
):
    if skip_publish and (not train or publish_existing):
        raise ValueError("--skip-publish requires --train")
    reject_invalid_run_mode(train, adapter_path, final, training_manifest_sha256)
    if publish_existing:
        if train or adapter_path or final:
            raise ValueError("--publish-existing cannot be combined with training or evaluation")
        publish_adapter(run_id)
        return
    if wandb_mode not in ("online", "offline", "disabled"):
        raise ValueError("--wandb-mode must be online, offline, or disabled")
    if train and not skip_publish:
        from competition.output_prediction.evaluation.publish_adapter import prepare_model_repo  # noqa: PLC0415

        prepare_model_repo()
    tracking = {"WANDB_MODE": wandb_mode}
    if wandb_project:
        tracking["WANDB_PROJECT"] = wandb_project
    if wandb_entity:
        tracking["WANDB_ENTITY"] = wandb_entity
    secrets = []
    if wandb_mode == "online":
        secrets.append(
            modal.Secret.from_name(TRACKING_SECRET, environment_name=ENVIRONMENT, required_keys=["WANDB_API_KEY"])
        )
    # Modal applies secrets in order. The dataset secret takes precedence over halo-env's HF_TOKEN.
    if os.environ.get("HALO_HF_DATASET_READ_TOKEN"):
        secrets.append(modal.Secret.from_local_environ(["HALO_HF_DATASET_READ_TOKEN"]))
    else:
        secrets.append(modal.Secret.from_name(HF_SECRET, environment_name=ENVIRONMENT, required_keys=["HF_TOKEN"]))
    pilot = run_pilot.with_options(secrets=secrets)
    sys.stdout.write(pilot.remote(run_id, train, adapter_path, final, tracking, training_manifest_sha256) + "\n")
    if train and not skip_publish:
        publish_adapter(run_id)


def publish_adapter(run_id: str) -> None:
    from competition.output_prediction.evaluation.publish_adapter import publish_saved_run  # noqa: PLC0415

    receipt = json.dumps(publish_saved_run(volume, run_id)) + "\n"
    with volume.batch_upload(force=True) as upload:
        upload.put_file(io.BytesIO(receipt.encode("utf-8")), f"/evaluations/{run_id}/hub-model.json")
    sys.stdout.write(receipt)
