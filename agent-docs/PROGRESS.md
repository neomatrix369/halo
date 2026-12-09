# Competition progress and run ledger

The lead records each dataset handoff and training run here. Use the recorded dataset and model
revisions when resuming. Record the config, provider, GPU, seed, runtime, cost, and metrics for each
training run.

## Dataset v0.1 on 2026-12-08 at 17:28 UTC

**Stage:** dataset freeze, local Halo loader dry run, and private Hub staging complete; Modal access and GPU run pending.

- Private Git revision: the ft-mistral commit that adds this entry. Private Hugging Face dataset:
  `neomatrix369/white-circle-halo-hackathon` at immutable revision
  `4f17a719e8bc51fb6c12cbae84ec1610e834f594`. The license-corrected card is at revision
  `446ff1997cdd6ac60ce9b96b32eb86c71586d49e`; its rows and Parquets are byte-identical to `4f17a719`.
- Canonical release: train 12, dev 6, final evaluation 6, regression 8. The
  [dataset card](data/output-prediction-dataset.md) owns the schema, split hashes, archive provenance,
  license status, and excluded-item reasons. Generator and split seeds are both `1729`; generator version is `1`.
  Both labeling lanes omit exactly one terminal LF from full stdout.
- Environment: Linux, CPython 3.12.16 Docker base; CPU loader uses PyTorch 2.11.0+cpu,
  Transformers 5.24.1, Datasets 5.0.1, and PyArrow 24.0.0. No GPU job or model run.
- Ran the [labeling and freeze commands](data/output-prediction-dataset.md#provenance-and-labeling):
  the audit retained 8 of 10 rows, generation retained 24 of 24 rows, and the five frozen files
  rebuilt byte-for-byte. Targeted tests passed: audit 2, pilot 4, split 6, converter 5, Halo split loading 8.
  Ruff lint and format checks passed. The initial CPU loader attempt used a UID with no passwd entry
  in the test image; running checks in the container with its default user resolved it without a code change.
- The [CPU dry run](data/output-prediction-dataset.md#halo-sft-and-private-hub-staging) matched train
  and dev IDs and messages through Halo's loader. None of the 14 final evaluation or regression IDs
  entered the staged pair. The local Hugging Face layout also loaded all four intended splits.
- Handoff locations on the integration worker: `~/halo-handoff/integration-v0.1-final.tar.gz` for
  repo-relative files; `~/halo-handoff/hf-release-v0.1/` for the private staging layout.
- Next: confirm train/dev access in Modal, then run a bounded smoke job with the
  [unverified SFT draft](data/output-prediction-dataset.md#halo-sft-and-private-hub-staging).
  Confirm the scorer and evaluation prompt before the baseline.

## Dataset v0.1 review on 2026-12-08 at 17:41 UTC

- The competition pilot lives in `competition/output_prediction/`. This leaves the Hugging Face
  `datasets` dependency classified as third-party in Ruff without changing shared configuration.
  The audit, pilot, split, converter, and release checks run in the standard CPU test tier.
- Split membership and answers are unchanged. The regenerated freeze records the corrected
  asyncio row's non-eager task-factory assumption. Terminal-bench is inventory only.
- The [private staging path](data/output-prediction-dataset.md#halo-sft-and-private-hub-staging) pins
  train and dev hashes and IDs. Release manifest SHA-256:
  `cf900ce277ba7ab86a80c84a942d775cb50b70128c830dd8d71a0820dbfcc047`.
  The upload function verifies the configured private destination and freeze.
- Repository-wide Ruff lint and format passed. The output-prediction and adjacent Halo data suites
  passed 34 tests, and the CPU loader verified 12 train rows and 6 dev rows with no held-out rows.
  The canonical freeze and private release layout rebuilt byte-for-byte.
- The pipeline/eval lane owns the pending scorer verification, rendered prompt parity, and
  acceptance of the pinned handoff. The baseline waits for all three.

## Dataset ownership and license on 2026-12-08

- @neomatrix369 confirmed ownership of the eight v0.1 regression rows from their earlier project and
  licensed them under the Halo License, the same as the generated rows. The rebuilt local dataset
  card covers all 32 rows. The previously uploaded Hub revision remains private and unchanged.

## Halo runtime on Modal on 2026-12-08 at 23:05 UTC

**Stage:** Halo runtime preparation done. No training run.

- Image: `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, digest
  `sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5` (same digest as
  `:hopper`). Release tag `v1.3.0` is the newest Halo tag; the image's `/workspace` is Halo 1.3.0.
- Competition base: `base_commit` `2e91de0e3aab1387d608845ecc3ec119c7924775` descends from `v1.3.0`.
  Six commits between them touch `halo/` or `scripts/training/`, and the image runs its own 1.3.0 copy,
  not this checkout. `halo/competition` has moved on to `d1828363` (fixes #436 to #443).
- Ran `MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/profiling/modal_hopper_smoke.py`
  (Modal client 1.6.4, workspace neomatrix369, app `ap-MbXIVScj6ov06IrVrwpAIG`). It ran on one
  NVIDIA H100 80GB HBM3 (driver 620.70.06). The bf16 matmul, `huggingface-secret`, and the `halo-runs`
  Volume write all passed. `halo launch sft examples/sft/ministral3/ministral3-8b-ultrachat-full.yaml --dry_run`
  resolved to `/usr/bin/python /workspace/scripts/training/sft.py ...`. The image needs no Docker daemon.
- Versions in the image: Python 3.12.3, CUDA toolkit 13.2, torch 2.11.0+cu130, cuDNN 91900,
  transformers 5.24.1, peft 0.22.0, trl 1.14.2, accelerate 1.11.0, datasets 5.0.1, flash_attn 2.8.3.post1,
  flash_attn_3 3.0.0, liger_kernel 0.8.4, bitsandbytes 0.49.2.
- Ministral 3 examples in the image: `ministral3-8b-ultrachat-full.yaml` and `ministral3-14b-ultrachat-lora.yaml`.
  Neither is an 8B LoRA. The draft `competition/output_prediction/halo_sft/sft_lora_single_h100.yaml`
  adapts both and has not run on a GPU yet.
- Next: a bounded `halo launch sft` smoke run of that draft on the v0.1 train split, then check that
  the checkpoint loads.

## SFT smoke runs on Modal on 2026-12-08 at 23:45 UTC

**Stage:** setup and smoke done. Two short smoke runs, no real training.

- Launcher: `scripts/profiling/modal_sft_smoke.py`. It runs two SFT steps on one H100, commits the Volume, then reloads the base model, LoRA adapter and tokenizer in a new container and generates one answer.
- Generic Qwen3 4B LoRA on UltraChat (32 rows): `checkpoint-2` saved, reloaded and generated "2 plus 2 is 4." This checks the image and launcher only, not Mistral.
- Ministral 3 8B LoRA on the output-prediction v0.1 pilot (12 train / 6 dev rows), batch size 1, 1,024-token cap: `checkpoint-2` saved, reloaded and generated an answer. Full schedule, peak memory and task quality are not yet tested.
- GPU: NVIDIA H100 80GB HBM3, image `hopper-1.3.0`. Reported Modal cost $0.58 total for 4 apps, including 2 failed launcher attempts.
- Commands, YAMLs, timings and costs: [competition/sft-smoke-runs.md](../competition/sft-smoke-runs.md).
- Next: baseline evaluation of the base model, then a bounded LoRA run from the draft config.

## Model and SFT config check (Learning Guide 2-2) on 2026-12-08 at 23:55 UTC

**Stage:** model, config, schema and license check done. No GPU run.

- Inspected the `halo-private` `ft-mistral` archive at `c01d933dcc4187841663fbba617a5119c48b326c` (verified by `git get-tar-commit-id`); submission `base_commit` is `2e91de0e3aab1387d608845ecc3ec119c7924775`. Public references: [competition tip](https://github.com/whitecircle/halo/tree/d18283633f241412d888c2d9a3c3858698be38bd), [main inspected](https://github.com/whitecircle/halo/tree/f655b42ed2d5d052d27e7cd87b4c679e002b0fc6), and [v1.3.0 runtime source](https://github.com/whitecircle/halo/tree/14a6ce3199ce22005bd683e8f60c67391637b4bc). The archive does not include a working Git index.
- Selected **`mistralai/Ministral-3-8B-Instruct-2512-BF16` @ `fb3313d27dd71163eb24636a1845883489b542f2`** ([pinned model card](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2), [Hub revision API](https://huggingface.co/api/models/mistralai/Ministral-3-8B-Instruct-2512-BF16/revision/main), [pinned config](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/blob/fb3313d27dd71163eb24636a1845883489b542f2/config.json)). The private manifest names `ft-mistral` at `competition/submission.yaml:26`, and `extra.model` (`:166`) and `competition/SUBMISSION.md:9` name this Hub ID. The [official Mistral track](https://whitecircle.com/halo/competition.md#track-prizes) says “Use Halo for post-training a Mistral model on a task of your choice”; the [competition branch track table](https://github.com/whitecircle/halo/blob/d18283633f241412d888c2d9a3c3858698be38bd/README.md#tracks) says “Mistral.” No exact Hub ID or SHA is mandated in those public pages. Mistral Small 4 rows refer to the optimization benchmarks, not this post-training recipe. Participant-only rules or organizer announcements not inspected.
- **SFT with LoRA, not offline GRPO.** [Model notes](https://github.com/whitecircle/halo/blob/v1.3.0/agent-docs/models/ministral3.md) and the two [example YAMLs](https://github.com/whitecircle/halo/tree/v1.3.0/examples/sft/ministral3) are byte-identical between the private archive and v1.3.0. The 8B recipe is full training, the 14B recipe is LoRA, both documented on eight GPUs. The single-H100 pilot draft is `competition/output_prediction/halo_sft/sft_lora_single_h100.yaml`. Put the pinned commit in `model_revision` when running the draft directly: it is absent from the draft and both examples, and the smoke launcher injects it.
- Pilot: [private HF dataset](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/4f17a719e8bc51fb6c12cbae84ec1610e834f594) @ `4f17a719e8bc51fb6c12cbae84ec1610e834f594`; hash-checked staging uses train 12 and dev 6 (named `test`) only, with `conversation_field: messages` and no `test_size`. Each converted row has string `id`, `family`, and ordered system/user/assistant entries in `messages`, each with string `role` and `content`; the assistant answer is `<answer>…</answer>`. The explicit system prompt avoids the date-dependent default. The pilot is under the Halo License; the license-corrected card is at `446ff1997cdd6ac60ce9b96b32eb86c71586d49e` (same Parquets per repository docs). UltraChat is the examples' dataset, not the pilot.
- Base/adapter license is [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0.txt): fine-tuning and distribution are permitted subject to its conditions (including applicable notices). [Terms §§4.2, 6.2](https://whitecircle.com/halo/competition/terms.md) require attribution and versions, preserve base-model and third-party licenses, use Halo License for Halo derivatives and Apache-2.0 for separable submission code/configs/recipes. [Halo License](https://github.com/whitecircle/halo/blob/v1.3.0/LICENSE) excludes training by/for oneself from its Training as a Service definition; Halo redistribution requires the full license and public model releases have a specific attribution requirement above the stated annual revenue threshold. Final post-training submissions require a public dataset/model and held-out evaluation; a token-dependent private smoke run is not the final reproduction command.
- Existing [documented Modal run](https://modal.com/apps/neomatrix369/main/ap-yRuZW2rjefzw1yTiRpm1Dh): two steps on a single H100 80 GB, FA3, batch size 1, 1,024-token cap, eval off, checkpoint-2 saved/reloaded with pinned base and tokenizer; nonempty arithmetic generation. This establishes bounded 8B text LoRA compatibility on Halo 1.3.0, **not** draft batch size 8, 2,048-token cap, full schedule, peak memory, or output-prediction quality. No new GPU run in this audit.
- Unresolved: no per-track "Track Rules" page for `ft-mistral` was found (Terms 2.4 refers to one), so it is not confirmed whether the track accepts any Mistral model or only the Halo-supported Ministral 3 / Mistral Small 4 releases. No Hub revision is mandated; the pin above is our choice, and Terms 4.2 asks us to list model and dataset versions. The draft's batch 8, 2,048-token cap and full schedule have not run.
- Full key-by-key trace and Hub matrix: [competition/ministral3-sft-config-audit.md](../competition/ministral3-sft-config-audit.md).
- Next: add `model_revision: fb3313d27dd71163eb24636a1845883489b542f2` to the draft, then a bounded run at the draft's batch size and length.

## Draft single-H100 LoRA config run on Modal on 2026-12-09 at 00:30 UTC

**Stage:** the draft config runs end to end at its real settings. No quality evaluation.

- The draft `competition/output_prediction/halo_sft/sft_lora_single_h100.yaml` now pins `model_revision: fb3313d27dd71163eb24636a1845883489b542f2`. Its launch and packing comments were corrected.
- `scripts/profiling/modal_sft_smoke.py --keep-draft-settings` runs the draft unchanged (only dataset and output paths are set) and samples GPU memory.
- [Measured run](https://modal.com/apps/neomatrix369/main/ap-shiLWBE8Ukm9CQJnrxshBW) on one H100 80GB, image `hopper-1.3.0`: batch 8, grad accumulation 2, 2,048-token cap, 2 epochs = 2 of 2 optimizer steps, no OOM. Peak device memory 21.8 GiB. Train loss 0.755, final dev loss 0.487. Eval and save ran at the final step. `checkpoint-2` reloaded with the pinned base and generated an answer. Cost $0.12 for this run, $0.31 including one run without memory reporting.
- Details: [competition/sft-smoke-runs.md](../competition/sft-smoke-runs.md).

### Non-critical notes (none blocks progress)

- No `ft-mistral` track-rules page found; public pages say "a Mistral model". Confirm with organisers before submission, not before training.
- No Hub revision is mandated; our pin covers the Terms 4.2 request to list model versions.
- With 12 train rows, the 10-step warmup covers the whole 2-step run and periodic eval/save never trigger. For a quality pilot, consider `warmup_steps: 0`. Revisit for a larger dataset.
- Peak memory was measured on the short pilot rows, not a worst-case 2,048-token batch.
- Next: baseline evaluation of the base model on the dev split.
