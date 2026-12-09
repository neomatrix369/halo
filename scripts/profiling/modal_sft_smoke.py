"""Run a bounded SFT check, commit the LoRA checkpoint, then generate in a fresh Modal container.

Set MODAL_ENVIRONMENT and MODAL_IMAGE_BUILDER_VERSION as described in the Modal guide and run:

    modal run --env "$MODAL_ENVIRONMENT" scripts/profiling/modal_sft_smoke.py --recipe ministral3

Use --recipe qwen3 for Qwen3, or add --keep-draft-settings to run the Ministral draft unchanged.
"""

import json
import re
import shlex
import shutil
import subprocess
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryFile
from uuid import uuid4

import modal

from competition.modal_environment import (
    ENVIRONMENT,
    HF_SECRET,
    HOPPER_IMAGE,
    TRACKING_SECRET,
    VOLUME,
    require_competition_environment,
)

MOUNT = Path("/mnt/halo")
WORKSPACE = Path("/workspace")
INPUTS = Path("/root/halo-sft-smoke")
PILOT = "competition/output_prediction/halo_sft"
RECIPES = {
    "qwen3": (
        WORKSPACE / "examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml",
        "cdbee75f17c01a7cc42f958dc650907174af0554",
    ),
    "ministral3": (INPUTS / "sft_lora_single_h100.yaml", "fb3313d27dd71163eb24636a1845883489b542f2"),
}
PROMPT = "What is 2 plus 2? Answer in one sentence."
STEPS = 2

app = modal.App("halo-sft-checkpoint-smoke")
image = (
    modal.Image.from_registry(HOPPER_IMAGE)
    .entrypoint([])
    .env(
        {
            "HF_HOME": str(MOUNT / "hf"),
            "HF_DATASETS_CACHE": str(MOUNT / "hf/datasets"),
            "TMPDIR": str(MOUNT / "tmp"),
            "HALO_DATA_ROOT": str(MOUNT),
            "PYTHONPATH": f"{INPUTS}:{WORKSPACE}",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)
if modal.is_local():
    require_competition_environment(modal.config.config.get("environment"))
    root = Path(__file__).resolve().parents[2]
    settings = Path("competition/modal_environment.py")
    image = image.add_local_file(root / settings, str(INPUTS / settings))
    source_dir = root / PILOT
    evaluation = Path("competition/output_prediction/evaluation")
    image = (
        image.add_local_file(source_dir / "sft_lora_single_h100.yaml", str(INPUTS / "sft_lora_single_h100.yaml"))
        .add_local_file(source_dir / "build_hf_release.py", str(INPUTS / PILOT / "build_hf_release.py"))
        .add_local_file(source_dir / "convert.py", str(INPUTS / PILOT / "convert.py"))
    )
    for name in ("processes.py", "tracking.py"):
        path = evaluation / name
        image = image.add_local_file(root / path, str(INPUTS / path))
volume = modal.Volume.from_name(VOLUME, environment_name=ENVIRONMENT, version=2)
resources = {
    "image": image,
    "gpu": "H100",
    "cpu": 4.0,
    "memory": 32768,
    "volumes": {str(MOUNT): volume},
    "scaledown_window": 2,
}


def report(event: str, **fields: object) -> None:
    print(json.dumps({"event": event, "epoch_s": time.time(), **fields}), flush=True)


def verify_gpu() -> None:
    for folder in ("hf/datasets", "tmp", "checkpoints"):
        (MOUNT / folder).mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(MOUNT).free
    if free_bytes < 25 * 1024**3:
        raise RuntimeError(f"Less than 25 GiB available at {MOUNT}: {free_bytes} bytes")
    query = ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader"]
    gpu = subprocess.check_output(query, text=True).strip()
    if len(gpu.splitlines()) != 1 or int(gpu.split(",")[2].split()[0]) < 60_000:
        raise RuntimeError(f"Expected one GPU with at least 60,000 MiB free; got {gpu}")
    packages = ("halo", "torch", "transformers", "peft", "trl", "accelerate", "datasets", "huggingface_hub")
    report("preflight", gpu=gpu, disk_free_bytes=free_bytes, packages={p: version(p) for p in packages})
    subprocess.run(["free", "-m"], check=True)


def stage_data(recipe: str, destination: Path) -> None:
    from datasets import Dataset, load_dataset  # noqa: PLC0415
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    if recipe == "qwen3":
        rows = load_dataset(
            "HuggingFaceH4/ultrachat_200k",
            split="train_sft",
            revision="8049631c405ae6576f93f445c6b8166f76f5505a",
            streaming=True,
        )
        Dataset.from_list(list(rows.take(32))).save_to_disk(str(destination))
    else:
        from competition.output_prediction.halo_sft.build_hf_release import (  # noqa: PLC0415
            RELEASE_MANIFEST,
            stage_training_data,
        )

        files = [
            Path(
                hf_hub_download(
                    "neomatrix369/white-circle-halo-hackathon",
                    name,
                    repo_type="dataset",
                    revision="4f17a719e8bc51fb6c12cbae84ec1610e834f594",
                )
            )
            for name in ("data/train.parquet", "data/dev.parquet", RELEASE_MANIFEST)
        ]
        train, dev, manifest = files
        stage_training_data(
            train,
            dev,
            destination,
            manifest=manifest,
            manifest_sha256="cf900ce277ba7ab86a80c84a942d775cb50b70128c830dd8d71a0820dbfcc047",
        )


@app.function(**resources, timeout=600)
def train(recipe: str, run_id: str, keep_draft_settings: bool, tracking: dict[str, str]) -> str:
    report("train_enter")
    import yaml  # noqa: PLC0415

    from competition.output_prediction.evaluation.processes import run_command  # noqa: PLC0415
    from competition.output_prediction.evaluation.tracking import training_tracking  # noqa: PLC0415

    deadline = time.monotonic() + 570  # Reserve 30 seconds for the monitor and Volume commit.
    verify_gpu()
    run = MOUNT / "checkpoints" / run_id
    run.mkdir(exist_ok=False)
    data = run / "dataset"
    output = run / "training"
    start = time.monotonic()
    stage_data(recipe, data)
    report("data_staged", seconds=time.monotonic() - start)
    source, revision = RECIPES[recipe]
    config = yaml.safe_load(source.read_text())
    config.update(dataset=str(data), output_dir=str(output))
    if keep_draft_settings:
        if config["model_revision"] != revision:
            raise ValueError("Draft model revision does not match the reload revision")
    else:
        config.update(
            model_revision=revision,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=1,
            max_steps=STEPS,
            max_length=1024,
            warmup_steps=0,
            seed=42,
            packing=False,
            eval_strategy="no",
            save_strategy="steps",
            save_steps=STEPS,
            save_total_limit=1,
            save_only_model=True,
            dataloader_num_workers=0,
        )
    tracking_config, env = training_tracking(run, overrides={**tracking, "WANDB_RUN_GROUP": run_id})
    config.update(tracking_config)
    config_path = run / "smoke.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    command = ["halo", "launch", "sft", str(config_path), "-n", "1"]
    report("launch", command=shlex.join(command), config=config)
    start = time.monotonic()
    if keep_draft_settings:
        query = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "--loop-ms=200"]
        with TemporaryFile(mode="w+t") as samples, subprocess.Popen(query, stdout=samples) as monitor:
            try:
                run_command(command, deadline, 510, cwd=WORKSPACE, env=env)
            finally:
                monitor.terminate()
                monitor.wait(timeout=5)
                samples.seek(0)
                readings = [int(line) for line in samples if line.strip().isdecimal()]
        if not readings:
            raise RuntimeError("GPU monitor returned no memory samples")
        report("gpu_memory_sampled", peak_used_mib=max(readings), samples=len(readings), interval_ms=200)
    else:
        run_command(command, deadline, 510, cwd=WORKSPACE, env=env)
    report("launch_complete", seconds=time.monotonic() - start)
    checkpoints = sorted(output.glob("checkpoint-*"), key=lambda path: int(path.name.removeprefix("checkpoint-")))
    if not checkpoints:
        raise RuntimeError("Trainer exited without saving a checkpoint")
    checkpoint = checkpoints[-1]
    for name in ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json"):
        if (checkpoint / name).stat().st_size == 0:
            raise RuntimeError(f"Empty checkpoint file: {checkpoint / name}")
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    expected_steps = state["max_steps"] if keep_draft_settings else STEPS
    if state["global_step"] != expected_steps or checkpoint.name != f"checkpoint-{expected_steps}":
        raise RuntimeError(f"Expected final checkpoint at step {expected_steps}, got {checkpoint}")
    report("trainer_state", **{key: state[key] for key in ("global_step", "max_steps", "epoch", "log_history")})
    start = time.monotonic()
    volume.commit()
    report("checkpoint_committed", checkpoint=str(checkpoint), seconds=time.monotonic() - start)
    return str(checkpoint)


@app.function(**resources, timeout=240)
def generate(recipe: str, checkpoint: str) -> None:
    report("reload_enter")
    import torch  # noqa: PLC0415
    from peft import PeftConfig, PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

    from halo.model_loading.finalization import finalize_loaded_model  # noqa: PLC0415

    verify_gpu()
    volume.reload()
    start = time.monotonic()
    adapter = PeftConfig.from_pretrained(checkpoint)
    _, revision = RECIPES[recipe]
    model_class = AutoModelForImageTextToText if recipe == "ministral3" else AutoModelForCausalLM
    base = model_class.from_pretrained(
        adapter.base_model_name_or_path, revision=revision, dtype=torch.bfloat16, device_map={"": 0}
    )
    finalize_loaded_model(base)
    report("base_loaded", model=adapter.base_model_name_or_path, revision=revision, seconds=time.monotonic() - start)
    start = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = PeftModel.from_pretrained(base, checkpoint).eval()
    report(
        "adapter_loaded",
        checkpoint=checkpoint,
        active_adapters=model.active_adapters,
        seconds=time.monotonic() - start,
    )
    inputs = tokenizer.apply_chat_template(
        [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": PROMPT}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to("cuda")
    start = time.monotonic()
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=32, do_sample=False)
    answer = tokenizer.decode(output[0, inputs["input_ids"].shape[-1] :], skip_special_tokens=True).strip()
    if not answer:
        raise RuntimeError("The reloaded adapter produced no text")
    report("generated", prompt=PROMPT, answer=answer, seconds=time.monotonic() - start)


@app.local_entrypoint()
def main(
    recipe: str,
    run_id: str = "",
    keep_draft_settings: bool = False,
    wandb_mode: str = "online",
    wandb_project: str = "",
    wandb_entity: str = "",
) -> None:
    if recipe not in RECIPES:
        raise ValueError(f"Choose a recipe from {', '.join(RECIPES)}")
    if keep_draft_settings and recipe != "ministral3":
        raise ValueError("--keep-draft-settings requires the ministral3 recipe")
    run_id = run_id or f"smoke-{recipe}-{uuid4().hex[:12]}"
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]+", run_id):
        raise ValueError("Run ID must contain only letters, digits, underscores and hyphens")
    start = time.monotonic()
    report("train_submit", run_id=run_id, recipe=recipe, image=HOPPER_IMAGE)
    if wandb_mode not in ("online", "offline", "disabled"):
        raise ValueError("--wandb-mode must be online, offline, or disabled")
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
    if recipe == "ministral3":
        secrets.append(modal.Secret.from_name(HF_SECRET, environment_name=ENVIRONMENT, required_keys=["HF_TOKEN"]))
    training = train.with_options(secrets=secrets) if secrets else train
    checkpoint = training.remote(recipe, run_id, keep_draft_settings, tracking)
    report("reload_submit", checkpoint=checkpoint)
    generate.remote(recipe, checkpoint)
    report("smoke_passed", run_id=run_id, seconds=time.monotonic() - start)
