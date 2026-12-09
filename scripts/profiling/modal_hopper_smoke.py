"""One-GPU Modal smoke test of the pinned Halo Hopper image; it does not train.

Checks that an H100 (Modal may serve an H200) runs a bf16 matmul, that ``halo`` imports, that
``halo launch`` resolves the Ministral 3 8B SFT example (``--dry_run``), that the ``huggingface-secret``
reaches the container and that the ``halo-runs`` Volume v2 persists a write. It also reports the
image's package versions for the run ledger. Set MODAL_ENVIRONMENT as described in the Modal
guide before running:

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --env "$MODAL_ENVIRONMENT" \
        scripts/profiling/modal_hopper_smoke.py
"""

from pathlib import Path

import modal

from competition.modal_environment import (
    ENVIRONMENT,
    HF_SECRET,
    HOPPER_IMAGE,
    VOLUME,
    require_competition_environment,
)

app = modal.App("halo-hopper-smoke")
image = (
    modal.Image.from_registry(HOPPER_IMAGE)
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "PYTHONPATH": "/workspace",
        }
    )
)
if modal.is_local():
    require_competition_environment(modal.config.config.get("environment"))
    settings = Path("competition/modal_environment.py")
    root = Path(__file__).resolve().parents[2]
    image = image.add_local_file(root / settings, str(Path("/root") / settings))

volume = modal.Volume.from_name(VOLUME, environment_name=ENVIRONMENT, version=2)


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name(HF_SECRET, environment_name=ENVIRONMENT, required_keys=["HF_TOKEN"])],
    timeout=600,
)
def smoke() -> dict[str, object]:
    """Run the GPU, import, secret and Volume checks inside the Halo image."""
    import os  # noqa: PLC0415 — runs inside the Halo image only
    import subprocess  # noqa: PLC0415
    import time  # noqa: PLC0415
    from importlib.metadata import version  # noqa: PLC0415
    from uuid import uuid4  # noqa: PLC0415

    import torch  # noqa: PLC0415

    import halo  # noqa: PLC0415

    if not os.getenv("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN is missing from huggingface-secret")

    for subdir in ("hf", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    start = time.time()
    (x @ x).sum().item()
    torch.cuda.synchronize()
    matmul_s = round(time.time() - start, 4)

    launch = subprocess.run(
        [
            "halo",
            "launch",
            "sft",
            "examples/sft/ministral3/ministral3-8b-ultrachat-full.yaml",
            "--dry_run",
            "--output_dir=/mnt/halo/checkpoints/smoke-dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd="/workspace",
    ).stdout.strip()
    packages = {
        name: version(name)
        for name in (
            "halo",
            "torch",
            "transformers",
            "peft",
            "trl",
            "accelerate",
            "datasets",
            "flash_attn",
            "flash_attn_3",
        )
    }

    probe = Path("/mnt/halo/smoke") / f"{uuid4().hex}.txt"
    probe.parent.mkdir(exist_ok=True)
    probe.write_text(f"{gpu}\n{time.ctime()}\n")
    volume.commit()
    return {
        "gpu": gpu,
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "halo": str(getattr(halo, "__version__", "importable")),
        "packages": packages,
        "halo_launch_dry_run": launch,
        "matmul_s": matmul_s,
        "hf_token_present": True,
        "volume_write": "ok",
        "volume_probe": str(probe),
    }


@app.local_entrypoint()
def main() -> None:
    """Print the smoke result."""
    print(smoke.remote())  # noqa: T201
