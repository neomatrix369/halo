# Modal SFT smoke runs — 2026-12-08 UTC

Both runs completed two SFT steps, committed `checkpoint-2` to the `halo-runs` Volume v2, and loaded the pinned base, saved LoRA adapter and saved tokenizer in a different GPU container. Both generated nonempty text. The Qwen run checks the image and launcher only. The Ministral run tests the output-prediction pilot recipe at batch size 1 and a 1,024-token cap, not the draft's full schedule, peak memory or task quality.

## Runtime and artifacts

One H100 requested and served for every training and reload stage: NVIDIA H100 80GB HBM3, 81,559 MiB total, 81,089 MiB free at preflight, driver 620.70.06. Each stage requested 4 vCPU and 32 GiB RAM. Image: `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, Modal Image Builder `2025.06`, Modal client `1.6.4`. The launcher uses the image's Halo, not the local checkout's Halo source. Both training runs selected FlashAttention 3.

Image packages: Halo 1.3.0, PyTorch 2.11.0+cu130, Transformers 5.24.1, PEFT 0.22.0, TRL 1.14.2, Accelerate 1.11.0, Datasets 5.0.1, Hugging Face Hub 1.33.0.

| Run | Data | Checkpoint on `halo-runs`, relative to the mount | Generated text |
|---|---|---|---|
| [Generic Qwen3 4B](https://modal.com/apps/neomatrix369/main/ap-Gb2iLQdxiBSb2RkcvS9BPW) | First 32 rows of UltraChat 200K `train_sft`, revision `8049631c405ae6576f93f445c6b8166f76f5505a` | `checkpoints/smoke-qwen3-20261208-c/training/checkpoint-2` | “2 plus 2 is 4.” |
| [Ministral 3 8B](https://modal.com/apps/neomatrix369/main/ap-yRuZW2rjefzw1yTiRpm1Dh) | Private output-prediction v0.1, revision `4f17a719e8bc51fb6c12cbae84ec1610e834f594`; verified train (12 rows) and dev (6 rows), no final-eval or regression data staged | `checkpoints/smoke-ministral3-20261208-a/training/checkpoint-2` | “The sum of 2 plus 2 is **4**.” |

Prompt: “What is 2 plus 2? Answer in one sentence.” System message: “You are a helpful assistant.” Greedy generation, up to 32 new tokens. Each saved checkpoint contains `adapter_config.json`, `adapter_model.safetensors`, tokenizer files and `trainer_state.json` at global step 2. The full input YAML is `smoke.yaml` at the corresponding run root; the trainer log is `training/log/run.log`.

## Timings and cost

| Phase (seconds) | Qwen3 | Ministral 3 |
|---|---:|---:|
| Train submission to remote entry (queue and cold start combined) | 6.65 | 9.85 |
| Dataset download and staging | 9.56 | 9.50 |
| Base snapshot download / training weight load (log progress, whole-second precision) | 32 / 1 | 108 / 5 |
| Halo launch through trainer exit, including download and load | 84.22 | 164.37 |
| Trainer-reported `train_runtime`, including the step checkpoint | 6.27 | 3.47 |
| Checkpoint save window (tokenizer through adapter, approximate) / Volume commit | ~1 / 0.82 | ~1 / 1.92 |
| Reload submission to fresh remote entry (queue and cold start combined) | 10.67 | 7.21 |
| Reload base / reload adapter and tokenizer / generate | 5.66 / 4.39 / 2.67 | 15.25 / 4.33 / 2.85 |
| Reload container entry through output (including imports and preflight) | 34.87 | 38.92 |
| Launcher wall (first remote submission through generation result) | 147.95 | 232.56 |
| Modal app lifetime (created to stopped) | 157 | 242 |
| Billed H100 seconds, inferred from GPU line item at $4.29/hour | 159.57 | 200.00 |
| Estimated GPU-only cost, using timed function-body intervals | $0.15549 | $0.25658 |
| Reported GPU charge | $0.19015141 | $0.23833180 |
| Reported total app usage charge | $0.21101780 | $0.30137951 |

Rates checked 2026-12-08 on [Modal pricing](https://modal.com/pricing): H100 $0.001192/s, H200 $0.001386/s. Workspace CLI rates were $4.29/h and $4.99/h, respectively. The estimate excludes time outside the timed function bodies and non-GPU charges. Reported app costs come from `modal billing report --for today --show-resources --json` and include GPU, CPU, RAM and app egress, before applying credits or shared Volume storage charges.

## Qwen3 SFT smoke setup failures

On December 8, two Modal apps on the Qwen3 SFT+LoRA smoke path failed before the first optimizer step. Both used `neomatrix369/main`, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, Modal Image Builder `2025.06`, and requested one H100. Modal's per-app billing identifies H100 for both apps.

The original submission commands were:

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/profiling/modal_sft_smoke.py --recipe qwen3 --run-id smoke-qwen3-20261208-a > /home/ubuntu/repos/halo-sft-qwen3.log 2>&1
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/profiling/modal_sft_smoke.py --recipe qwen3 --run-id smoke-qwen3-20261208-b > /home/ubuntu/repos/halo-sft-qwen3-b.log 2>&1
```

- `-a` failed during the remote import with `IndexError: 2` at `Path(__file__).resolve().parents[2]`. Modal imported a flattened module, so the launcher moved the repo-root lookup and input mounts to the client. The intended config was the [Qwen3 UltraChat LoRA smoke](#generic-qwen3). The import failed before GPU preflight, config generation, or the inner Halo command. The same client command first failed before app creation because the remote destinations passed to `add_local_file` were `Path` objects. The client passed strings on the retry. Modal metered $0.00533979 for the failed app. [App log](https://modal.com/apps/neomatrix369/main/ap-nJZVN1p0uRQxO1WJVSH6cJ) · [Client session](https://app.devin.ai/sessions/f3c243b24036448c9a806859ffe53fd5)
- `-b` reported an NVIDIA H100 80GB HBM3 in preflight. It ran `halo launch sft /mnt/halo/checkpoints/smoke-qwen3-20261208-b/smoke.yaml -n 1`, and Halo exited 1 because `output_dir` already held the staged `dataset` and `smoke.yaml`. The original config is at `halo-runs:/checkpoints/smoke-qwen3-20261208-b/smoke.yaml` in Modal `main`, SHA-256 `7da60986cec6747432468526a9af3f2c0b1401691bbff6d8e33dcbcda97605b0`. Its only differences from the [passing YAML](#generic-qwen3) are `dataset` pointing to the `-b` run and `output_dir` pointing to that run's root. The trainer log is at `halo-runs:/checkpoints/smoke-qwen3-20261208-b/log/run.log`. Modal metered $0.05757442. [App log](https://modal.com/apps/neomatrix369/main/ap-VwVHAZZMnRd24uTV8mCBuA)

The launcher set `output_dir` to a fresh `training/` subdirectory. Attempt `-c` used the same SFT+LoRA recipe, completed two steps, saved and reloaded `checkpoint-2`, and generated an answer. The smoke failure is resolved. The four apps totaled $0.57531152 and all stopped with zero tasks. [Passing retry](https://modal.com/apps/neomatrix369/main/ap-Gb2iLQdxiBSb2RkcvS9BPW) · [Historical log and Volume commands](modal-main-history.md#inspect-an-earlier-run)

## Reproduction

For new runs from the private checkout, set the environment and image builder as shown in the [Modal guide](../human-docs/modal.md#halo-competition-environment). The launcher generates a fresh run ID when you omit `--run-id`.

```bash
modal run --env "$MODAL_ENVIRONMENT" scripts/profiling/modal_sft_smoke.py --recipe qwen3 --wandb-mode disabled
modal run --env "$MODAL_ENVIRONMENT" scripts/profiling/modal_sft_smoke.py --recipe ministral3 --wandb-mode disabled
```

The commands below are the original invocations in `main`. See the [cutover record](modal-main-history.md) for their environment and app IDs.

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/profiling/modal_sft_smoke.py --recipe qwen3 --run-id smoke-qwen3-20261208-c
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/profiling/modal_sft_smoke.py --recipe ministral3 --run-id smoke-ministral3-20261208-a
```

Exact training commands inside the image:

```bash
halo launch sft /mnt/halo/checkpoints/smoke-qwen3-20261208-c/smoke.yaml -n 1
halo launch sft /mnt/halo/checkpoints/smoke-ministral3-20261208-a/smoke.yaml -n 1
```

The complete supplied YAMLs are below, with no command-line config overrides. Unlisted fields use Halo 1.3.0 image defaults.

### Generic Qwen3

```yaml
model_name_or_path: Qwen/Qwen3-4B-Instruct-2507
dataset: /mnt/halo/checkpoints/smoke-qwen3-20261208-c/dataset
conversation_field: messages
assistant_message_template: "<|im_start|>assistant\n"
test_size: 0.01
use_peft: true
lora_r: 64
lora_alpha: 128
lora_target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
num_train_epochs: 1.0
gradient_accumulation_steps: 1
gradient_checkpointing_kwargs: {use_reentrant: false}
learning_rate: 0.0001
lr_scheduler_type: cosine
warmup_steps: 0
max_length: 1024
packing: false
output_dir: /mnt/halo/checkpoints/smoke-qwen3-20261208-c/training
eval_strategy: "no"
eval_steps: 500
save_total_limit: 1
save_only_model: true
logging_steps: 1
logging_first_step: true
report_to: none
dataloader_num_workers: 0
model_revision: cdbee75f17c01a7cc42f958dc650907174af0554
max_steps: 2
seed: 42
save_strategy: steps
save_steps: 2
```

### Ministral 3 8B LoRA

```yaml
model_name_or_path: mistralai/Ministral-3-8B-Instruct-2512-BF16
use_liger_kernel: false
dataset: /mnt/halo/checkpoints/smoke-ministral3-20261208-a/dataset
conversation_field: messages
use_peft: true
lora_r: 16
lora_alpha: 32
lora_target_modules: '.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
num_train_epochs: 2.0
gradient_accumulation_steps: 1
gradient_checkpointing_kwargs: {use_reentrant: false}
learning_rate: 0.0001
lr_scheduler_type: cosine
warmup_steps: 0
seed: 42
max_length: 1024
packing: false
output_dir: /mnt/halo/checkpoints/smoke-ministral3-20261208-a/training
eval_strategy: "no"
eval_steps: 25
save_strategy: steps
save_steps: 2
save_total_limit: 1
save_only_model: true
logging_steps: 1
logging_first_step: true
report_to: none
dataloader_num_workers: 0
assistant_message_template: "[/INST]"
model_revision: fb3313d27dd71163eb24636a1845883489b542f2
max_steps: 2
```

## Ministral 3 8B LoRA — full single-H100 draft, 2026-12-09 UTC

The [measured run](https://modal.com/apps/neomatrix369/main/ap-shiLWBE8Ukm9CQJnrxshBW) used the competition [draft YAML](output_prediction/halo_sft/sft_lora_single_h100.yaml) without training overrides. It ran on one NVIDIA H100 80GB HBM3 with the same Halo 1.3.0 image and FlashAttention 3 as above. The pinned BF16 model and v0.1 pilot data revisions were unchanged; only the 12 train and 6 dev rows were staged, with dev as `test`.

| Metric | Result |
|---|---|
| Schedule | Train/eval batch size 8, gradient accumulation 2, max length 2,048, no packing; 2 epochs and 2 of 2 optimizer steps completed |
| Peak observed GPU memory | 22,360 MiB (~21.8 GiB), device-wide maximum sampled during the Halo training subprocess (250 samples at 200 ms); not an allocator peak or a worst-case 2,048-token stress test |
| Training loss | 0.754975 at both steps |
| Evaluation | Ran at step 2 on all 6 dev rows: loss 0.487141, mean token accuracy 0.925926 |
| Save and reload | Saved at step 2 and committed `checkpoints/ministral3-draft-h100-20261209-b/training/checkpoint-2` on `halo-runs`; pinned base, adapter and saved tokenizer loaded in a fresh H100 container |
| Generated text | “The sum of 2 plus 2 is **4**.” (same prompt and decoding settings as above) |
| Timing | Trainer runtime 4.71 s; launcher wall time 105.90 s |
| Modal charges | $0.11080503 H100 / $0.12237251 total app usage |

An [initial run without device memory sampling](https://modal.com/apps/neomatrix369/main/ap-gApYNP0QbXFg305aunOYnF) also completed two steps, evaluated, and saved and reloaded `checkpoint-2`. Halo's efficiency callback skipped both steps as measurement warmup, so the measured run used `nvidia-smi` sampling instead. The first app cost $0.18797121; both apps together cost $0.31034372 per `modal billing report --for today --show-resources --json` (before credits or shared Volume storage).

The periodic eval/save thresholds (25 / 50) were not reached; both actions ran at training end. The 10-step LR warmup covered the entire pilot (logged LR 0 at step 1 and 1e-5 at step 2, versus the configured peak of 1e-4). For a subsequent two-step pilot quality run, propose `warmup_steps: 0`; if intermediate evaluation or saving is useful, set the corresponding interval to 1. Neither change is required to validate training or checkpoint usability, and neither was applied. This run does not measure output-prediction task quality.

Reproduce with a fresh run ID (the launcher uses the same Modal and dataset prerequisites as above):

```bash
modal run --env "$MODAL_ENVIRONMENT" scripts/profiling/modal_sft_smoke.py --recipe ministral3 --keep-draft-settings --wandb-mode disabled
```

The supplied YAML for the measured run is `checkpoints/ministral3-draft-h100-20261209-b/smoke.yaml` relative to the Volume mount; it differs from the draft only in `dataset` and `output_dir`. The trainer log is `training/log/run.log` under that run root.
