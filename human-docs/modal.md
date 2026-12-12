# Running Halo on Modal

You can run Halo on Modal's `B200`, `H200` and `H100` GPUs, from one GPU up to
a multi-node RDMA cluster. The jobs use Halo's prebuilt images from Amazon ECR
Public and keep their files on Modal Volumes v2, so you need no local GPU and
no image build.

## Halo competition environment

Run competition jobs in [`neomatrix369/white-circle-halo-hackathon`](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon).
The environment contains the `halo-runs` Volume v2 at `/mnt/halo` and the `huggingface-secret`
and `halo-env` Secrets. Authenticate to the `neomatrix369` workspace, then pass
`--env "$MODAL_ENVIRONMENT"` (`-e` is its short form) when targeting the competition environment. All three
competition launchers share their resource settings in [the Modal configuration module](../competition/modal_environment.py).

```bash
export MODAL_ENVIRONMENT=white-circle-halo-hackathon
export MODAL_IMAGE_BUILDER_VERSION=2025.06
APP_ID=ap-10Km6LnYldWagzjDXrjflJ
modal app list --env "$MODAL_ENVIRONMENT"
modal app logs --env "$MODAL_ENVIRONMENT" "$APP_ID"
modal secret list --env "$MODAL_ENVIRONMENT"
modal volume ls --env "$MODAL_ENVIRONMENT" halo-runs /
modal shell --env "$MODAL_ENVIRONMENT" scripts/profiling/modal_hopper_smoke.py::smoke
```

The launchers check the selected environment before submitting a job. Replace `APP_ID` with the ID
printed by `modal run` to read a different job’s logs. For the December 8
and early December 9, 2026 runs, use the `main` environment and the app IDs in the
[cutover record](../competition/modal-main-history.md#inspect-an-earlier-run).

## Post-run cost check

Run this after every Modal app stops, including failures, retries, CPU checks, reproductions, and
support jobs. Set the app's exact environment and UTC billing window; `END` is exclusive. Sum every
resource row matching both the app ID and environment. If no row appears, record the cost as pending
and recheck later; do not infer `$0`.

**Category:** Maintenance. **Purpose:** reconcile a stopped app's exact resource charges to its
Modal app ID and environment.

```bash
MODAL_ENVIRONMENT=white-circle-halo-hackathon # use main for earlier apps
APP_ID=ap-...
START=2026-12-01
END=2026-12-13

modal billing report --start "$START" --end "$END" --resolution d --show-resources --json |
  python3.12 -c '
import json
import sys
from decimal import Decimal

app_id, environment = sys.argv[1:3]
rows = [
    row for row in json.load(sys.stdin)
    if row["object_id"] == app_id and row["environment"] == environment
]
if not rows:
    print(f"{environment}/{app_id}: no billing row; keep pending and retry later")
    raise SystemExit(2)
resources = {}
for row in rows:
    resource = row["resource"]
    resources[resource] = resources.get(resource, Decimal("0")) + Decimal(str(row["cost"]))
total = sum(resources.values(), Decimal("0"))
print(f"{environment}/{app_id}: ${total:.8f}")
for resource, cost in sorted(resources.items()):
    print(f"  {resource}: ${cost:.8f}")
' "$APP_ID" "$MODAL_ENVIRONMENT"
```

Record the exact amount beside the app ID and environment in the [run ledger](../agent-docs/PROGRESS.md).
Also record the run ID, outcome, runtime/GPU, seed, config, and required training/evaluation metrics.
W&B receipts validate aggregate metrics; they do not replace Modal billing. See the
[itemized cost reconciliation](../agent-docs/data/modal-cost-reconciliation-2026-12-12.md)
for the current snapshot.

## Competition smoke tests

Run these from the repository root after setting `MODAL_ENVIRONMENT` and
`MODAL_IMAGE_BUILDER_VERSION` above. Start with the Hopper probe before using a GPU for training or scoring.

1. Check the Hopper runtime, CUDA, the mounted Volume and `HF_TOKEN` injection.

   ```bash
   modal run --env "$MODAL_ENVIRONMENT" scripts/profiling/modal_hopper_smoke.py
   ```

   Look for `hf_token_present: True` and `volume_write: ok`. To check the file from a separate
   process, copy the path printed as `volume_probe`, omit the `/mnt/halo` mount prefix, then
   run `modal volume ls --env "$MODAL_ENVIRONMENT" halo-runs "$PROBE_PATH"` with `PROBE_PATH` set to that path.

2. Run two SFT steps on the verified private dataset and test that a fresh container can load
   the saved LoRA checkpoint and generate an answer. The launcher generates a unique run ID.

   ```bash
   modal run --env "$MODAL_ENVIRONMENT" scripts/profiling/modal_sft_smoke.py \
     --recipe ministral3
   ```

   Look for `checkpoint-2` under `/mnt/halo/checkpoints/` followed by the `generated` event.

3. Replay the migrated Ministral adapter on the development and regression splits. Unset the
   per-run token override for this command to exercise `huggingface-secret`.

   ```bash
   ADAPTER_PATH=/mnt/halo/evaluations/ministral-pilot-v01-20261209/training/checkpoint-4
   RUN_ID="modal-adapter-smoke-$(date -u +%Y%m%d-%H%M%S)-$$"
   env -u HALO_HF_DATASET_READ_TOKEN modal run --env "$MODAL_ENVIRONMENT" \
     competition/output_prediction/evaluation/modal_pilot.py \
     --run-id "$RUN_ID" --adapter-path "$ADAPTER_PATH"
   ```

   Look for successful scorer and prompt parity checks. The saved `adapter.json` should reproduce
   4/6 development and 3/8 regression for seeds 17, 29, and 43. See the [run ledger](../agent-docs/PROGRESS.md#four-update-candidate-on-2026-12-09)
   for the original adapter hashes and run link. Both candidate and SFT smoke launches write
   `wandb-receipt.json` after syncing the saved results. See [W&B maintenance and retry commands](../competition/output_prediction/evaluation/README.md#weights--biases).

For regular candidate training, the [pilot launcher](../competition/output_prediction/evaluation/README.md#publish-trained-versions)
uses `--train` to save the run on Modal and publish the paired dataset and adapter to the private Hub.
Use `--train --skip-publish` during candidate selection, then `--publish-existing` with the original
run ID to publish the selected checkpoint or recover an interrupted upload. Publication requires local
Hub write access. [Frozen diagnostics and retention](../competition/output_prediction/evaluation/README.md#score-frozen-diagnostics-and-retention)

## Prerequisites for an independent setup

Use this setup for the example apps below. The three competition launchers require
`white-circle-halo-hackathon` for app placement and resource lookup.

1. Install Modal and authenticate:

   ```bash
   uv tool install modal
   # or: pip install -U modal
   modal setup
   ```

2. Set `MODAL_ENVIRONMENT` to your own Modal environment name. Create a `halo-runs` Volume v2
   there and use that environment's
   [Secrets page](https://modal.com/docs/guide/secrets) to add `huggingface-secret` with `HF_TOKEN`
   and, for W&B, `halo-env` with `WANDB_API_KEY`.

   ```bash
   modal volume create --env "$MODAL_ENVIRONMENT" --version=2 halo-runs
   ```

## Modal GPUs and Halo images

Pin a release tag such as `1.3.0` so Modal caches the 45 GB image once and
later runs start in seconds. The tags Halo publishes are listed in
[Installation](installation.md#2-get-the-image).

| Modal `gpu=` | Architecture and memory | Halo image |
| --- | --- | --- |
| `"B200"` / `"B200:8"` | Datacenter Blackwell SM100 (180 GB / GPU) | `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` |
| `"H200"` / `"H200:8"` | Hopper SM90 (141 GB / GPU) | `public.ecr.aws/whitecircle/halo:hopper-1.3.0` |
| `"H100"` / `"H100:8"` | Hopper SM90 (80 GB / GPU) | `public.ecr.aws/whitecircle/halo:hopper-1.3.0` |

Use Modal Image Builder `2025.06` or newer, or set
`MODAL_IMAGE_BUILDER_VERSION=2025.06`, so Modal keeps its runtime apart from
Halo's Python packages. On the legacy Image Builder, add
`.run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")`
to restore the versions Halo needs.

## SFT on one B200 with whitehalo

Inside a Halo image, `whitehalo` runs Halo directly instead of through Docker,
so you can launch a shipped example or an `InlineConfig` from Python. How it
tells it is inside a Halo container is on [whitehalo](whitehalo.md); if it
tries to reach a Docker daemon, add `"HALO_IN_CONTAINER": "1"` to the
image's `env`.

Save `train_halo_modal.py`:

```python
from pathlib import Path

import modal

app = modal.App("halo-sft-b200")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    # The typing_extensions and aiohttp pins matter only on the legacy Image Builder.
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'"
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", version=2)


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_sft(hub_model_id: str | None = None) -> int:
    import os
    import whitehalo as wh

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    overrides = [
        wh.override("output_dir", "/mnt/halo/checkpoints/qwen3-4b-lora"),
        wh.override("report_to", "none"),
    ]
    if hub_model_id:
        overrides.extend(
            [
                wh.override("push_to_hub", True),
                wh.override("hub_model_id", hub_model_id),
            ]
        )

    result = wh.sft(
        wh.example("examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"),
        overrides=overrides,
    )
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def main(hub_model_id: str = "") -> None:
    rc = train_sft.remote(hub_model_id=hub_model_id or None)
    if rc != 0:
        raise SystemExit(rc)
```

Run it from your machine:

```bash
modal run --env "$MODAL_ENVIRONMENT" train_halo_modal.py --hub-model-id <YOUR_USER>/qwen3-4b-ultrachat-lora
```

This job, like every job on this page, runs the Halo 1.3.0 that the image
holds at `/workspace`, not your checkout, so changes you made to Halo do not
reach it. `halo launch` and `whitehalo launch` run that copy even when you
start them from another directory.

## Your own dataset with InlineConfig

`dataset` cannot be set on the command line
([Overriding on the command line](configuration.md#overriding-on-the-command-line)),
so `wh.InlineConfig` writes your settings to a YAML file and launches from it:

```python
@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_custom() -> int:
    import os
    import whitehalo as wh

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    cfg = wh.InlineConfig(
        model_name_or_path="Qwen/Qwen3-4B-Instruct-2507",
        output_dir=Path("/mnt/halo/checkpoints/qwen3-4b-custom"),
        dataset=("HuggingFaceH4/ultrachat_200k@train_sft[:2000]",),
        extra=(
            wh.ConfigEntry(key="conversation_field", value="messages"),
            wh.ConfigEntry(key="assistant_message_template", value="<|im_start|>assistant\n"),
            wh.ConfigEntry(key="use_peft", value=True),
            wh.ConfigEntry(key="lora_r", value=64),
            wh.ConfigEntry(key="lora_alpha", value=128),
            wh.ConfigEntry(key="per_device_train_batch_size", value=4),
            wh.ConfigEntry(key="gradient_accumulation_steps", value=4),
            wh.ConfigEntry(key="max_steps", value=50),
            wh.ConfigEntry(key="max_length", value=4096),
            wh.ConfigEntry(key="packing", value=True),
            wh.ConfigEntry(key="save_strategy", value="steps"),
            wh.ConfigEntry(key="save_steps", value=50),
            wh.ConfigEntry(key="save_only_model", value=True),
            wh.ConfigEntry(key="report_to", value="none"),
        ),
    )

    result = wh.sft(cfg)
    volume.commit()
    return result.returncode
```

Run this function by name:

```bash
modal run --env "$MODAL_ENVIRONMENT" train_halo_modal.py::train_custom
```

`whitehalo launch` and `halo launch` also work from a `subprocess` call inside
a Modal function.

## Eight GPUs on one node

Request eight GPUs and pass `nproc=8`, and `whitehalo` starts
`torchrun --nproc_per_node=8`. To log to Weights & Biases, attach
`modal.Secret.from_name("halo-env", required_keys=["WANDB_API_KEY"])` and drop the `report_to` override:

```python
@app.function(
    image=image,
    gpu="B200:8",  # or "H200:8" with public.ecr.aws/whitecircle/halo:hopper-1.3.0
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=12 * 3600,
)
def train_8gpu() -> int:
    import os
    import whitehalo as wh

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    result = wh.sft(
        wh.example("examples/sft/qwen3/qwen3-4b-ultrachat.yaml"),
        nproc=8,
        overrides=[
            wh.override("output_dir", "/mnt/halo/checkpoints/qwen3-4b-8gpu"),
            wh.override("report_to", "none"),
        ],
    )
    volume.commit()
    return result.returncode
```

Run it with:

```bash
modal run --env "$MODAL_ENVIRONMENT" train_halo_modal.py::train_8gpu
```

## Multi-node training

For two or more nodes, such as two nodes of eight GPUs over RDMA, use Modal's
clustered functions and start one `torchrun` per node. `halo launch` and
`whitehalo launch` are single-node and refuse `--nnodes` and `--master_addr`.

A Modal container sees another container's writes to a Volume only after a
commit and a reload, so the Volume is not a live shared filesystem. Set
`DIST_SHARED_FILESYSTEM=0`, keep `HF_HOME` and `TMPDIR` on the node's local
disk, and give each node its own output directory on the Volume
([Clusters and multi-node](clusters.md#storage)):

```python
import subprocess
import modal.experimental


@app.function(
    image=image,
    gpu="B200:8",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    env={
        "DIST_SHARED_FILESYSTEM": "0",
        "HF_HOME": "/tmp/halo/hf",
        "HF_DATASETS_CACHE": "/tmp/halo/hf/datasets",
        "TMPDIR": "/tmp/halo/tmp",
        "HALO_DATA_ROOT": "/tmp/halo",
    },
    timeout=24 * 3600,
)
@modal.experimental.clustered(size=2, rdma=True)
def train_multinode() -> None:
    import os

    cluster = modal.experimental.get_cluster_info()
    master_addr = cluster.container_ips[0]
    node_out = Path(f"/mnt/halo/checkpoints/gptoss-20b-ep/node-{cluster.rank}")
    for directory in (Path("/tmp/halo/hf/datasets"), Path("/tmp/halo/tmp"), node_out):
        directory.mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    subprocess.run(
        [
            "torchrun",
            f"--nnodes={len(cluster.container_ips)}",
            f"--node_rank={cluster.rank}",
            "--nproc_per_node=8",
            f"--master_addr={master_addr}",
            "--master_port=29500",
            "scripts/training/sft.py",
            "examples/sft/gptoss/gptoss-20b-multinode-ep.yaml",
            f"--output_dir={node_out}",
            "--report_to=none",
        ],
        check=True,
    )
    volume.commit()
```

Run it with the command below. To log to W&B, add
`modal.Secret.from_name("halo-env", required_keys=["WANDB_API_KEY"])` and drop `--report_to=none`.

```bash
modal run --env "$MODAL_ENVIRONMENT" train_halo_modal.py::train_multinode
```

## Online and environmental GRPO

These methods need a rollout server beside the trainer, in its own container
from the vLLM or SGLang image, and this page has no Modal recipe for one. Run
them on your own machine. Hugging Face Jobs has a recipe for online GRPO that
starts the server and the trainer as two jobs
([Online GRPO in a network group](huggingface-jobs.md#online-grpo-in-a-network-group)).

## Checkpoints on the Volume

List and download them with:

```bash
modal volume ls --env "$MODAL_ENVIRONMENT" halo-runs /checkpoints
modal volume get --env "$MODAL_ENVIRONMENT" halo-runs /checkpoints/qwen3-4b-lora ./local-qwen3-4b-lora
```

## Volume and image settings

- Create the Volume with `version=2`. Halo checkpoints and Hub caches hold
  many files and large `.safetensors` shards, and Volumes v2 avoid v1's
  file-count limits and commit faster.
- Call `volume.commit()` before the function returns. Other containers see
  writes to `/mnt/halo` only after the commit.
- `.entrypoint([])` clears the image's NGC entrypoint script,
  `/opt/nvidia/nvidia_entrypoint.sh`, which Modal does not need.

See also [Installation](installation.md), [whitehalo](whitehalo.md),
[Clusters and multi-node](clusters.md) and [Checkpoints](checkpoints.md).
