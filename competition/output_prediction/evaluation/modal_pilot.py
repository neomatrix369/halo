"""Run the frozen Halo output-prediction baseline or train and score one pilot on Modal."""

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

PACKAGE = "competition/output_prediction"
EVALUATION = "competition.output_prediction.evaluation"
REMOTE = Path("/root/halo-pilot")
MOUNT = Path("/mnt/halo")
IMAGE = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"

app = modal.App("halo-output-pilot")
image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .env(
        {
            "HF_HOME": str(MOUNT / "hf"),
            "HF_DATASETS_CACHE": str(MOUNT / "hf/datasets"),
            "HALO_DATA_ROOT": str(MOUNT),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        }
    )
)
if modal.is_local():
    root = Path(__file__).resolve().parents[3]
    for relative in (
        "audit/audit_source.py",
        "evaluation/evaluate.py",
        "evaluation/inference.json",
        "evaluation/score.py",
        "evaluation/test_score.py",
        "evaluation/tracking.py",
        "evaluation/train_pilot.py",
        "evaluation/verify_halo_prompt_parity.py",
        "halo_sft/convert.py",
        "halo_sft/sft_lora_single_h100.yaml",
        "splits/freeze_splits.py",
    ):
        path = Path(PACKAGE) / relative
        image = image.add_local_file(root / path, str(REMOTE / path))
    split_path = Path(PACKAGE) / "splits/v0.1"
    image = image.add_local_dir(root / split_path, str(REMOTE / split_path))

volume = modal.Volume.from_name("halo-runs", version=2)


@app.function(
    image=image,
    gpu="H100!",
    cpu=4,
    memory=32768,
    volumes={str(MOUNT): volume},
    secrets=[modal.Secret.from_name("halo-env", required_keys=["WANDB_API_KEY"])],
    timeout=600,
    scaledown_window=2,
)
def run_pilot(run_id: str, train: bool, adapter_path: str, final: bool, tracking: dict[str, str]) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", run_id):
        raise ValueError("Run ID must be 1–64 lowercase letters, digits or hyphens and start with a letter or digit")
    if shutil.disk_usage(MOUNT).free < 25 * 1024**3:
        raise RuntimeError(f"Less than 25 GiB free at {MOUNT}")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.free,driver_version", "--format=csv,noheader,nounits"], text=True
    ).strip()
    if len(gpu.splitlines()) != 1 or int(gpu.split(",")[1].strip()) < 60_000:
        raise RuntimeError(f"Expected one GPU with at least 60,000 MiB free; got {gpu}")

    destination = MOUNT / "evaluations" / run_id
    destination.mkdir(parents=True, exist_ok=False)
    run_env = {**os.environ, **tracking, "WANDB_RUN_GROUP": run_id, "WANDB_DIR": str(destination)}
    start = time.monotonic()
    try:
        with (destination / "checks.log").open("w", encoding="utf-8") as checks:
            for command in (
                [sys.executable, "-m", f"{EVALUATION}.score"],
                [sys.executable, "-m", "unittest", f"{EVALUATION}.test_score"],
                [sys.executable, "-m", f"{EVALUATION}.verify_halo_prompt_parity"],
            ):
                subprocess.run(command, cwd=REMOTE, check=True, stdout=checks, stderr=subprocess.STDOUT, timeout=120)
        parity_seconds = time.monotonic() - start
        sys.stdout.write(f"Scorer and Halo prompt parity passed in {parity_seconds:.2f} seconds on {gpu}\n")
        sys.stdout.flush()
        evaluation = [
            sys.executable,
            "-m",
            f"{EVALUATION}.evaluate",
            "--split",
            "final_eval" if final else "dev",
            "--split",
            "regression",
        ]
        if tracking["WANDB_MODE"] != "disabled":
            evaluation.append("--wandb")
        if train:
            adapter_path = str(train_candidate(destination, run_env))
        evaluation_started = time.monotonic()
        scores = {}
        if final or not adapter_path:
            scores["base"] = evaluate(evaluation, destination, "baseline", run_env)
        if adapter_path:
            scores["adapter"] = evaluate(
                [*evaluation, "--adapter-path", adapter_path], destination, "adapter", run_env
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
    return str(destination)


def evaluate(command: list[str], destination: Path, kind: str, env: dict[str, str]) -> dict[str, float]:
    command = [*command, "--predictions-dir", str(destination / f"{kind}-predictions")]
    pending = destination / f"{kind}.partial.json"
    with (
        pending.open("w", encoding="utf-8") as output,
        (destination / f"{kind}.log").open("w", encoding="utf-8") as log,
    ):
        subprocess.run(command, cwd=REMOTE, check=True, stdout=output, stderr=log, timeout=230, env=env)
    report = json.loads(pending.read_text(encoding="utf-8"))
    pending.rename(destination / f"{kind}.json")
    return report["mean_accuracy"]


def train_candidate(destination: Path, env: dict[str, str]) -> Path:
    recipe = REMOTE / PACKAGE / "halo_sft" / "sft_lora_single_h100.yaml"
    command = [sys.executable, "-m", f"{EVALUATION}.train_pilot", str(recipe), str(destination)]
    with (destination / "training.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, cwd=REMOTE, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=270, env=env)
    checkpoint = destination / "training" / "checkpoint-4"
    for name in ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json"):
        if (checkpoint / name).stat().st_size == 0:
            raise ValueError(f"Empty checkpoint file: {name}")
    state = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
    if state["global_step"] != 4 or state["epoch"] != 2.0:
        raise ValueError("Pilot checkpoint did not complete four updates over two epochs")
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
):
    if train and (adapter_path or final):
        raise ValueError("Training scores development and regression for its new checkpoint")
    if final and not adapter_path:
        raise ValueError("Pass the selected private checkpoint with --adapter-path for final evaluation")
    if adapter_path and not Path(adapter_path).is_relative_to(MOUNT):
        raise ValueError(f"Pass a checkpoint on the Volume at {MOUNT}")
    if wandb_mode not in ("online", "offline", "disabled"):
        raise ValueError("--wandb-mode must be online, offline, or disabled")
    tracking = {"WANDB_MODE": wandb_mode}
    if wandb_project:
        tracking["WANDB_PROJECT"] = wandb_project
    if wandb_entity:
        tracking["WANDB_ENTITY"] = wandb_entity
    sys.stdout.write(run_pilot.remote(run_id, train, adapter_path, final, tracking) + "\n")
