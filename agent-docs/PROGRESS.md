# Competition progress and run ledger

The lead records each dataset handoff and training run here. Use the recorded dataset and model
revisions when resuming. Record the config, provider, GPU, seed, runtime, cost, and metrics for each
training run. For a fresh Modal run, use the [current environment commands](../human-docs/modal.md#halo-competition-environment). Earlier entries retain their original commands and app links.

## Agent log supplement on 2026-12-17

The December 14 cutoff snapshot had an empty `trajectories` list. On December 16 we recovered
Halo sessions dated December 1–12 UTC. On December 17 we published the
[redacted archive and index](https://huggingface.co/datasets/neomatrix369/white-circle-halo-agent-trajectories/tree/19d26b1ad8c0a4a9cd3da3fabb5a9c77d91a53ca)
as a post-deadline supplement. The archive covers 189 Devin Cloud sessions (150 children),
18 Devin Local sessions, two Claude Code sessions and ten Codex sessions. Filtering left project
text in 15,224 events and metadata only in 20,342. Gitleaks 8.24.3 reported no findings in the
extracted release. Anonymous downloads matched the published files byte for byte.
[Verification checksum and links](../competition/SUBMISSION.md#agent-logs-published-after-the-deadline)

## Modal spend reconciliation on 2026-12-12

The earlier estimate filtered by app description and missed a small non-Halo-named app. The project
boundary is instead every Modal billing row in `main` and `white-circle-halo-hackathon` from Dec 1
through the Dec 12 snapshot (end exclusive Dec 13). This captures all usage in the two project
environments without guessing from app names. The [itemized reconciliation](data/modal-cost-reconciliation-2026-12-12.md)
lists every app object and resource subtotal.

- Modal-metered usage before credits: **$19.86694513** across **151 app objects** and **508 resource
  rows**. All returned rows were in the two project environments.
- Environment totals: `main` **$2.94367955**; `white-circle-halo-hackathon` **$16.92326558**.
- Resource totals: H100 **$17.87849153**; CPU **$0.84463806**; memory **$1.05593298**; network
  egress **$0.08788256**.
- The total includes the five `modal shell` objects and `agentvetter-scan` under the environment/date
  scope. Their per-experiment purposes are not all recoverable, but their costs are included.
- W&B now has 229 records, including 151 unique app-billing records and one reconciliation summary.
  The 57 missing app records were added and the 94 existing billing summaries were refreshed; all
  app IDs and eight-decimal costs match the Modal register. No experiment results or history points
  were changed. See the [W&B reconciliation run](https://forge.coreweave.com/wandb/sadhak001/halo-output-prediction/runs/e35334d5f5405df9d5d05d3b).
- No separate Volume/storage resource row appeared. The HF sync app still has no billing row; that
  is "no row", not proof of zero usage. Sealed final-evaluation metrics remain excluded from W&B.

This is a billing snapshot, not a final invoice; delayed billing can change it. After every Modal app
stops, record its exact app ID, environment, outcome, runtime/GPU, seed, config, required run metrics,
and provider cost. Keep cost pending if Modal has not published a row; never infer zero from a
missing app row. See the [post-run cost check](../human-docs/modal.md#post-run-cost-check).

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
  card covers all 32 rows. The previously uploaded Hub revision was private and unchanged then.

## Halo runtime on Modal on 2026-12-08 at 23:05 UTC

**Stage:** Halo runtime preparation done. No training run.

- Image: `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, digest
  `sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5` (same digest as
  `:hopper`). Release tag `v1.3.0` is the newest Halo tag; the image's `/workspace` is Halo 1.3.0.
- Competition base: `base_commit` `2e91de0e3aab1387d608845ecc3ec119c7924775` descends from `v1.3.0`.
  Six commits between them touch `halo/` or `scripts/training/`, and the image runs its own 1.3.0 copy,
  not this checkout. The upstream `competition` branch had reached `d1828363` (fixes #436 to #443).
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
- Commands, YAMLs, timings and costs are in the [smoke run record](../competition/sft-smoke-runs.md). The [two Qwen3 setup failures](../competition/sft-smoke-runs.md#qwen3-sft-smoke-setup-failures) were resolved by client-side input mounting and a fresh trainer output directory. The same SFT+LoRA recipe passed on retry.
- Next: baseline evaluation of the base model, then a bounded LoRA run from the draft config.

## Model and SFT config check (Learning Guide 2-2) on 2026-12-08 at 23:55 UTC

**Stage:** model, config, schema and license check done. No GPU run.

- Inspected the `halo-private` `ft-mistral` archive at `c01d933dcc4187841663fbba617a5119c48b326c` (verified by `git get-tar-commit-id`); submission `base_commit` is `2e91de0e3aab1387d608845ecc3ec119c7924775`. Public references: [competition tip](https://github.com/whitecircle/halo/tree/d18283633f241412d888c2d9a3c3858698be38bd), [main inspected](https://github.com/whitecircle/halo/tree/f655b42ed2d5d052d27e7cd87b4c679e002b0fc6), and [v1.3.0 runtime source](https://github.com/whitecircle/halo/tree/14a6ce3199ce22005bd683e8f60c67391637b4bc). The archive does not include a working Git index.
- Selected **`mistralai/Ministral-3-8B-Instruct-2512-BF16` @ `fb3313d27dd71163eb24636a1845883489b542f2`** ([pinned model card](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2), [Hub revision API](https://huggingface.co/api/models/mistralai/Ministral-3-8B-Instruct-2512-BF16/revision/main), [pinned config](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/blob/fb3313d27dd71163eb24636a1845883489b542f2/config.json)). The private manifest names `ft-mistral` at `competition/submission.yaml:26`, and `extra.model` (`:166`) and `competition/SUBMISSION.md:9` name this Hub ID. The [official Mistral track](https://whitecircle.com/halo/competition.md#track-prizes) says “Use Halo for post-training a Mistral model on a task of your choice”; the [competition branch track table](https://github.com/whitecircle/halo/blob/d18283633f241412d888c2d9a3c3858698be38bd/README.md#tracks) says “Mistral.” No exact Hub ID or SHA is mandated in those public pages. Mistral Small 4 rows refer to the optimization benchmarks, not this post-training recipe. Participant-only rules or organizer announcements not inspected.
- **SFT with LoRA, not offline GRPO.** [Model notes](https://github.com/whitecircle/halo/blob/v1.3.0/agent-docs/models/ministral3.md) and the two [example YAMLs](https://github.com/whitecircle/halo/tree/v1.3.0/examples/sft/ministral3) are byte-identical between the private archive and v1.3.0. The 8B recipe is full training, the 14B recipe is LoRA, both documented on eight GPUs. The single-H100 pilot draft is `competition/output_prediction/halo_sft/sft_lora_single_h100.yaml`. Put the pinned commit in `model_revision` when running the draft directly: it is absent from the draft and both examples, and the smoke launcher injects it.
- Pilot: [then-private HF dataset](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/4f17a719e8bc51fb6c12cbae84ec1610e834f594) @ `4f17a719e8bc51fb6c12cbae84ec1610e834f594`; hash-checked staging uses train 12 and dev 6 (named `test`) only, with `conversation_field: messages` and no `test_size`. Each converted row has string `id`, `family`, and ordered system/user/assistant entries in `messages`, each with string `role` and `content`; the assistant answer is `<answer>…</answer>`. The explicit system prompt avoids the date-dependent default. The pilot is under the Halo License; the license-corrected card is at `446ff1997cdd6ac60ce9b96b32eb86c71586d49e` (same Parquets per repository docs). UltraChat is the examples' dataset, not the pilot.
- Base/adapter license is [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0.txt): fine-tuning and distribution are permitted subject to its conditions (including applicable notices). [Terms §§4.2, 6.2](https://whitecircle.com/halo/competition/terms.md) require attribution and versions, preserve base-model and third-party licenses, use Halo License for Halo derivatives and Apache-2.0 for separable submission code/configs/recipes. [Halo License](https://github.com/whitecircle/halo/blob/v1.3.0/LICENSE) excludes training by/for oneself from its Training as a Service definition; Halo redistribution requires the full license and public model releases have a specific attribution requirement above the stated annual revenue threshold. Final post-training submissions require a public dataset/model and held-out evaluation; a token-dependent private smoke run is not the final reproduction command.
- Existing [documented Modal run](https://modal.com/apps/neomatrix369/main/ap-yRuZW2rjefzw1yTiRpm1Dh): two steps on a single H100 80 GB, FA3, batch size 1, 1,024-token cap, eval off, checkpoint-2 saved/reloaded with pinned base and tokenizer; nonempty arithmetic generation. This establishes bounded 8B text LoRA compatibility on Halo 1.3.0, **not** draft batch size 8, 2,048-token cap, full schedule, peak memory, or output-prediction quality. No new GPU run in this audit.
- Unresolved: no per-track "Track Rules" page for `ft-mistral` was found (Terms 2.4 refers to one), so it is not confirmed whether the track accepts any Mistral model or only the Halo-supported Ministral 3 / Mistral Small 4 releases. No Hub revision is mandated; the pin above is our choice, and Terms 4.2 asks us to list model and dataset versions. The draft's batch 8, 2,048-token cap and full schedule have not run.
- Full key-by-key trace and Hub matrix: [competition/ministral3-sft-config-audit.md](../competition/ministral3-sft-config-audit.md).
- Next: add `model_revision: fb3313d27dd71163eb24636a1845883489b542f2` to the draft, then a bounded run at the draft's batch size and length.

## Draft single-H100 LoRA config run on Modal on 2026-12-09 at 00:05 UTC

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

## Python-output evaluation contract on 2026-12-09

**Stage** — v0.1 scorer contract frozen. Split audit, manual scorer cases, and CPU tokenizer preflight passed. Scored GPU runs are pending.

- Reused the v0.1 freeze with 12 training, 6 development, 6 final evaluation, and 8 regression rows. The manifest and four split hashes matched. Across 372 cross-split pairs, there were no ID, family, normalized-AST, or flagged token-similarity matches. The final split covers two asyncio families. [Counts, hashes, and scope](data/output-prediction-dataset.md#frozen-splits)
- The scorer compares one `<answer>` payload exactly with the stored reference. Full stdout omits one terminal LF. Only explicit first-line prompts use the first-line target. All 12 hand-labeled cases and the missing-prediction check passed. Malformed or truncated generations count against accuracy.
- Base and LoRA evaluation share the pinned Ministral weights, tokenizer and template, BF16 SDPA, batch size 1, a 2,048-token context, 256 new tokens, and greedy decoding with seeds `17`, `29`, and `43`. CPU preflight verified the SFT template prefix and exact wrapped-reference decode on all 32 rows using Transformers 5.20.2 and tokenizers 0.23.1. Across the 20 evaluation rows, the longest prompt was 181 tokens and the longest reference with EOS was 27. [Scorer contract and commands](../competition/output_prediction/evaluation/README.md) · [Inference pins](../competition/output_prediction/evaluation/inference.json)
- The public-rules review found a shared base/trained evaluator with three seeds and disjoint training data. Judges check fresh items and regressions. Exact-match stdout is the task metric. [Post-training rules](https://github.com/whitecircle/halo/blob/d18283633f241412d888c2d9a3c3858698be38bd/AGENTS.md#post-training-tracks) · [Submission evaluation fields](https://github.com/whitecircle/halo/blob/d18283633f241412d888c2d9a3c3858698be38bd/competition/submission.yaml#L101-L115)
- Parallel reviews covered [public rules](https://app.devin.ai/sessions/9e7d8b581b0e4348b1dc40e852841bcd), [exact stdout scoring](https://app.devin.ai/sessions/1ef965a7c0cc4c99bc20381d73d2a04e), [split design and leakage](https://app.devin.ai/sessions/144c13aafeef41e0bce976d967047300), and [Ministral inference](https://app.devin.ai/sessions/dc01a103b5134cdfbd3006d086229bab).
- Next, verify rendered prompt parity with the Halo SFT loader in the pinned Hopper runtime (Transformers 5.24.1) and score the base model on development and regression. Reserve final evaluation for the base and selected adapter comparison.

## Base-model baseline on 2026-12-09 at 00:41 UTC

**Stage** — measured on `ft-mistral` (starting revision `f5cc7e15`) after the v0.1 split freeze and before the four-update candidate quality pilot was launched. The two-step SFT smoke runs above preceded this baseline. This run loaded the unadapted base weights. Final evaluation remains reserved for the selected-adapter comparison.

```bash
modal run --detach competition/output_prediction/evaluation/modal_pilot.py --run-id ministral-baseline-v01-20261209b
python -m competition.output_prediction.evaluation.evaluate --split dev --split regression
```

The first command launches the Modal run. The launcher executes the second command inside the pinned Halo Hopper image (`sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`). Model and tokenizer were `mistralai/Ministral-3-8B-Instruct-2512-BF16` at `fb3313d27dd71163eb24636a1845883489b542f2`. The run used one NVIDIA H100 80GB HBM3, driver 620.70.06, CUDA 13.0, Torch 2.11.0+cu130, Transformers 5.24.1, and Tokenizers 0.23.1. The evaluator uses the shared candidate inference settings and exact `<answer>` extraction in [the frozen contract](../competition/output_prediction/evaluation/README.md).

Frozen v0.1 (Hub revision `4f17a719e8bc51fb6c12cbae84ec1610e834f594`) passed split integrity, scorer fixtures, and Halo SFT token rendering checks on Hopper. Prompt parity covered 12 train, 6 development, and 8 regression rows. The final split was read for the integrity audit only. The run scored all 14 evaluation rows for each of three seeds, for 42 verdicts. Each seed had 6 development output mismatches, 7 regression output mismatches, 1 regression answer outside the extraction contract, and zero truncations.

| Split | Category | Seed 17 | Seed 29 | Seed 43 | Mean accuracy |
|---|---|---:|---:|---:|---:|
| Development | All and `full_stdout` | 0/6 | 0/6 | 0/6 | 0% |
| Development | `generator_send` | 0/3 | 0/3 | 0/3 | 0% |
| Development | `generator_throw_recovery` | 0/3 | 0/3 | 0/3 | 0% |
| Regression | All and `full_stdout` | 0/8 | 0/8 | 0/8 | 0% |
| Regression | `asyncio-gather-exception-type` | 0/1 | 0/1 | 0/1 | 0% |
| Regression | `asyncio-task-cancelled` | 0/1 | 0/1 | 0/1 | 0% |
| Regression | `asyncio-yield-before-finish` | 0/1 | 0/1 | 0/1 | 0% |
| Regression | `generator-exhaustion` | 0/1 | 0/1 | 0/1 | 0% |
| Regression | `late-binding-closure` | 0/1 | 0/1 | 0/1 | 0% |
| Regression | `mutable-default-arg` | 0/1 | 0/1 | 0/1 | 0% |
| Regression | `string-lexicographic-max` | 0/1 | 0/1 | 0/1 | 0% |
| Regression | `wrong-base-case` | 0/1 | 0/1 | 0/1 | 0% |

- **Time** — 64.60 seconds inside the successful function, including 25.34 seconds for checks and 39.26 seconds for model loading and evaluation. Modal app lifetime was 101 seconds (00:39:53–00:41:34 UTC).
- **Cost** — $0.11119944 USD for the [successful run](https://modal.com/apps/neomatrix369/main/ap-jxzeZ945kqXEvGjVkPzfh7) and $0.00963236 for the [initial startup failure](https://modal.com/apps/neomatrix369/main/ap-AI0JAAxaRzzak8rDA1NUkJ), $0.12083180 total. Modal-metered usage before credits, queried by exact app ID with `modal billing report --start 2026-12-09 --end 2026-12-10 --resolution h --show-resources --json` at 00:42 UTC. The initial launcher failed before scoring because its repo-root lookup assumed a deeper path than Modal's import location. The retry fixed the launcher and used the frozen inference settings.
- **Evidence** — `halo-runs:/evaluations/ministral-baseline-v01-20261209b/` contains `baseline.json` (SHA-256 `8247ac816c7b26644830dffba07cafd3cbf2cb429b8d664deea5a96145c54688`), `baseline.log`, `checks.log`, and `timing.json`. All verdict IDs, counts, and category aggregates were independently checked against the frozen rows. [Split provenance](https://app.devin.ai/sessions/552c722a3023433eb79eaa2e6b096f98) · [Model and evaluator review](https://app.devin.ai/sessions/5ddcc82c70334c28932cf8d3058e3c68) · [Billing review](https://app.devin.ai/sessions/fcf311a070ed4af4b6456723578ba354) · [Run evidence review](https://app.devin.ai/sessions/eedd11b5a9a84529930894401d2aafb6)

- **Runtime checks** — `python -m competition.output_prediction.evaluation.score`, `python -m unittest competition.output_prediction.evaluation.test_score`, and `python -m competition.output_prediction.evaluation.verify_halo_prompt_parity`. [Halo SFT prompt rendering](https://app.devin.ai/sessions/9d6f10af991e4461be17107c58ce677b) · [Hopper evaluator compatibility](https://app.devin.ai/sessions/653df7fb222446918bb7eaaed8f7f07e) · [Current competition rules](https://app.devin.ai/sessions/72e617f1043140ca8f43610ccb5f3838)

## Four-update candidate on 2026-12-09

```bash
modal run --detach competition/output_prediction/evaluation/modal_pilot.py --run-id ministral-pilot-v01-20261209 --train
```

The launcher hash-verified the same v0.1 dataset, staged 12 training rows and 6 development rows as Halo's train/test pair, and called `halo launch sft /mnt/halo/evaluations/ministral-pilot-v01-20261209/pilot.yaml -n 1`. Only training rows received optimizer updates. It used seed 42, batch 3, gradient accumulation 2, two epochs, no warmup, cosine scheduling at initial learning rate `1e-4`, and a 2,048-token cap. LoRA rank was 16 and alpha was 32. Halo saved and reloaded `checkpoint-4` with PEFT 0.22.0. Trainer-reported mean loss was 0.5193 over four steps.

At each of seeds 17, 29 and 43, the adapter scored 4/6 development (66.7%) and 3/8 regression (37.5%) against the same inference settings as the baseline. All other responses were well-formed wrong answers. Selected this single candidate on development and regression before any held-out generation.

- **Time and cost** — 134.49 seconds inside the function, including 22.54 seconds for checks, 63.04 seconds for training and save, and 48.91 seconds for loading and scoring the adapter. Modal metered $0.18455484 before credits. [Candidate run](https://modal.com/apps/neomatrix369/main/ap-udxoQ6bvPV7teGpgYqqI4M)
- **Evidence** — `halo-runs:/evaluations/ministral-pilot-v01-20261209/` holds `pilot.yaml`, `training.log`, `timing.json`, `adapter.json` and `training/checkpoint-4`. Adapter weights SHA-256 `cafaa7ffe46726688e6a2c23a477d1edd2a9ab070ce0caf9c9541ea6073acedd` and adapter config SHA-256 `0e6b9c2ba1a5e1d4129d16a9b993e3133cf9908344fb6d946a13a59c789d9eb8`.

## Held-out comparison on 2026-12-09

```bash
modal run --detach competition/output_prediction/evaluation/modal_pilot.py \
  --run-id ministral-final-v01-20261209 \
  --adapter-path /mnt/halo/evaluations/ministral-pilot-v01-20261209/training/checkpoint-4 --final
```

Both models ran in one H100 job on the same final evaluation and regression examples with matched settings. The adapter hashes matched the checkpoint selected by the development and regression run.

| Split | Base at each seed | Adapter at each seed | Mean change |
| --- | ---: | ---: | ---: |
| Final evaluation | 0/6 | 0/6 | 0 percentage points |
| Regression | 0/8 | 3/8 | +37.5 percentage points |

All six final answers from each model at each seed had valid tags and mismatched the reference. Greedy evaluation produced identical aggregate counts at seeds 17, 29 and 43. The final split covers two asyncio families. This run verified the training and evaluation pipeline and measured no gain on the headline metric. Reserve these six examples from future training and candidate selection.

- **Time and cost** — 90.45 seconds inside the function, including 21.98 seconds for checks and 68.47 seconds for loading and scoring both models. Modal metered $0.12890276 for this job and $0.43428940 across the four apps for this baseline-to-final sequence, including the startup failure, before credits. [Held-out comparison](https://modal.com/apps/neomatrix369/main/ap-icEFLsVguZ4wmvLuZULF3j)
- **Evidence** — `halo-runs:/evaluations/ministral-final-v01-20261209/` contains `baseline.json` (SHA-256 `ee6988cf01b2ad73640b3cf78ac24ed9326de0056ff68162177b0125b9cc9c71`), `adapter.json` (SHA-256 `14c3863bc3703c0c33c6a83b37246bf6b61d557dc6a8f43560be8114ed358b2c`), separate evaluation logs and `timing.json`.
- **Private packaging** — the draft manifest and description record the measured points. The public checkpoint, the judge-compatible clean-checkout reproduction command, and publication remain pending. The private job is reproducible with the Modal commands above.

## Pipeline review verification on 2026-12-09

- The pinned H100 image passed prompt parity with the selected four-update recipe and loaded the original checkpoint with strict PEFT validation. The base and adapter reports matched the original held-out reports byte for byte. Replaying 84 predictions across 12 files reproduced every verdict. The Volume contains both reports, timing, prediction files, and two offline W&B runs under `/evaluations/nw-verify-37c97d-r2/`. [Saved-checkpoint verification](https://modal.com/apps/neomatrix369/main/ap-PoxRFxiRMNVRnVSKu3N1vZ)
- A fresh H100 run using the checked-in recipe completed four updates and reproduced 4/6 development and 3/8 regression at seeds 17, 29 and 43. Its weights SHA-256 was `c530e72de15f2fbb65ff8780d65ee65dde8d84970d2ae02897313d11230c0173`. The previously selected checkpoint remains the source of the held-out results. [Training verification](https://modal.com/apps/neomatrix369/main/ap-rv50tMfea0QITsIdQuDpb1)

## Split freeze audit on 2026-12-09 at 02:27 UTC

- **Verified on `ft-mistral` at `f2fb8822`.** Recomputed the v0.1 manifest and four split hashes from the freeze first committed at `9f05fae7`. The scorer found zero duplicate IDs, family matches, normalized AST matches, or near-duplicates across 372 cross-split pairs. The six final items cover two asyncio families. [Split counts and hashes](data/output-prediction-dataset.md#frozen-splits)
- **Verified original run inputs.** The saved Modal training dataset matched the 12 frozen train rows and 6 development validation rows after SFT conversion. The baseline and pilot adapter reports contained development and regression only. The final base and adapter reports matched their recorded hashes, and the final adapter matched the checkpoint hashes in the development report.
- **Guarded future runs.** Standalone evaluation and tokenizer preflight default to development and regression. Final scoring requires explicit split selection, and the Modal worker rejects a request to train and score final in the same run. The evaluator and dataset checks passed locally (49 tests), along with Ruff and the documentation link check. [Evaluation commands](../competition/output_prediction/evaluation/README.md#run)

## Pinned Hugging Face data verified inside Modal on 2026-12-09

The `ft-mistral` launcher based on `e1672338` ran in `neomatrix369/main` with the existing `halo-runs` Volume and a session-scoped, fine-grained read token passed as a per-run Secret. Hugging Face confirmed that `neomatrix369/white-circle-halo-hackathon` was private at the time. Both jobs fetched v0.1 at `4f17a719e8bc51fb6c12cbae84ec1610e834f594` and verified release manifest SHA-256 `cf900ce277ba7ab86a80c84a942d775cb50b70128c830dd8d71a0820dbfcc047`, split Parquet hashes, and row IDs. Evaluator rows also matched the frozen scoring references. [Split counts and hashes](data/output-prediction-dataset.md#frozen-splits)

| Run | Hub splits read | Evidence under `halo-runs:/evaluations/` |
| --- | --- | --- |
| Four-update training | `train` 12, `dev` 6 staged as Halo `test` | `output-prediction-hub-train-20261209/training-data.json`, `training/checkpoint-4` in the same run directory |
| Candidate evaluation in the training run | `dev` 6, `regression` 8 | `output-prediction-hub-train-20261209/adapter.json` |
| Separate held-out evaluation | `final_eval` 6, `regression` 8 | `output-prediction-hub-final-20261209-r2/baseline.json`, `adapter.json` in the same run directory |

Both jobs used the pinned Halo Hopper image (`sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`) on one H100 and `mistralai/Ministral-3-8B-Instruct-2512-BF16` at `fb3313d27dd71163eb24636a1845883489b542f2`. Training used seed 42 and reproduced 4/6 development and 3/8 regression at each evaluation seed (17, 29, 43). The separate final job used the previously selected `ministral-pilot-v01-20261209/training/checkpoint-4`. Base and adapter scored 0/6 on final at each seed. Regression remained 0/8 for base and 3/8 for the adapter.

- `--run-id output-prediction-hub-train-20261209 --train --wandb-mode disabled` took 175.64 seconds inside the job and cost $0.23681551. [Training and candidate evaluation](https://modal.com/apps/neomatrix369/main/ap-srUeV9YhTAsmPF5welkmK8)
- `--run-id output-prediction-hub-final-20261209-r2 --adapter-path /mnt/halo/evaluations/ministral-pilot-v01-20261209/training/checkpoint-4 --final --wandb-mode disabled` took 100.50 seconds and cost $0.12890501. The first attempt saved the baseline report, then hit a Hugging Face connection reset while downloading the manifest for the adapter. That attempt cost $0.09615146. [Completed held-out evaluation](https://modal.com/apps/neomatrix369/main/ap-rAk34wCviTTLIIKytZOjGU) · [First attempt](https://modal.com/apps/neomatrix369/main/ap-89ooB0Zb4HDtDcwQHidFgS)
- Passed 47 targeted CPU tests, Ruff lint and format checks, and the full 372-pair split audit. Downloaded the Modal reports and checked that the commit, manifest hash, and split counts agreed across training, candidate evaluation, and held-out evaluation.

## Modal environment cutover on 2026-12-09

Active Halo jobs use `neomatrix369/white-circle-halo-hackathon`. Jobs from December 8 and early December 9 used `neomatrix369/main`. For both environments’ resource IDs, copy verification and original run URLs, see the [cutover record](../competition/modal-main-history.md#environment-cutover-on-december-9-2026-utc). For the exact `--env` flags and rerun commands, see the [Modal guide](../human-docs/modal.md#competition-smoke-tests).

| Smoke check in the new environment | Result and persisted evidence | Modal app |
| --- | --- | --- |
| Hopper runtime | Halo 1.3.0 imported on an H100 with CUDA 13.0, ran a BF16 matmul and resolved a Halo SFT dry run. HF injection passed. The CLI found the committed probe at `halo-runs:/smoke/2c135b3b80bc44e3ae8f1beab9d185b0.txt`. | [Hopper smoke](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-10Km6LnYldWagzjDXrjflJ) |
| Two-step Ministral SFT and reload | Loaded the pinned Hub train/dev data, trained for two steps, committed `halo-runs:/checkpoints/modal-cutover-sft-smoke-20261209/training/checkpoint-2`, reloaded the adapter in a fresh H100 container and generated the expected answer to the arithmetic prompt. | [SFT smoke](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-sDemqryYsvHjNmn0gEpceI) |
| Migrated adapter replay | Verified the Hub development and regression splits and the original adapter hashes. Reproduced 4/6 development and 3/8 regression at seeds 17, 29 and 43 with the selected adapter. Evidence is at `halo-runs:/evaluations/modal-cutover-adapter-smoke-20261209/adapter.json`. | [Adapter replay](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-NLhOboK5z9bwoh5VjbqLYr) |

The SFT and replay jobs used one H100 each, the model revision `fb3313d27dd71163eb24636a1845883489b542f2` and dataset revision `4f17a719e8bc51fb6c12cbae84ec1610e834f594`. W&B tracking was disabled in the GPU checks. The separate Secret check verified W&B authentication.

## Modal review follow-up on 2026-12-09

Four nWave reviewers checked `ft-mistral` from `f2fb8822` through `7a13eb99`. The follow-up rejects a mismatched Modal environment before submission, pins all three competition launchers to the verified Hopper digest, and fixes the smoke and pilot command examples. Final runs validate the selected checkpoint before opening the holdout and reuse one verified Hub download for both evaluations. Development and regression remain the default evaluation splits.

- The H100 runtime smoke passed and a separate CLI lookup found `halo-runs:/smoke/d11557a3cdae4f6f889577d02986e3da.txt`. [Hopper smoke](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-7ufjB1OqUfSVy9hNxYREdb)
- The two-step SFT smoke committed `halo-runs:/checkpoints/smoke-ministral3-10b900a2e260/training/checkpoint-2` and loaded it in a fresh container that generated an answer. [SFT smoke](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-75eF5vPcz1m6Mp074mTUph)
- The migrated adapter reproduced 4/6 development and 3/8 regression at seeds 17, 29, and 43. Its report is under `halo-runs:/evaluations/modal-adapter-smoke-20261209-032630-95155/adapter.json`. A separate CPU check validated the migrated adapter with the final checkpoint preflight and matched both historical SHA-256 digests. [Adapter replay](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-HV01pcnR4ZllGbExvDjWeA)
- The output-prediction CPU suite passed 55 tests and 21 subtests. Modal CLI checks accepted the target and rejected `main` and an unset environment before submission. A local Hugging Face SDK test reused verified cached splits offline and rejected a corrupted Parquet. The smoke runs left the final holdout unscored and used W&B disabled.

## Train-only four-update LoRA smoke on 2026-12-09

- **Runtime.** `halo launch sft <recipe> -n 1` ran on one NVIDIA H100 80 GB HBM3 in `neomatrix369/white-circle-halo-hackathon`, with the Halo 1.3.0 Hopper image at `sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`. Trainer runtime was 6.384 seconds, excluding startup and reload. The Modal app cost $0.13015301. [H100 smoke](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-9uElEZ6fBLdrhXhNgHtzmR)
- **Recipe.** `mistralai/Ministral-3-8B-Instruct-2512-BF16` at `fb3313d27dd71163eb24636a1845883489b542f2`, seed 42, LoRA rank 16 and alpha 32, microbatch 3 with 2 accumulation steps, context cap 2,048, no packing, and four updates over two epochs with zero warmup steps. All 12 rows used the same explicit system message. Re-rendering them with different dates produced identical prompts. [Four-update recipe](../competition/output_prediction/halo_sft/sft_lora_four_update_h100.yaml)
- **Inputs.** The smoke read `neomatrix369/white-circle-halo-hackathon` v0.1 at `4f17a719e8bc51fb6c12cbae84ec1610e834f594` from the archived `dataset/train` directory. The train Arrow SHA-256 was `6b9a6f07a6fea63f3319d40b94897b983e9172b6000fd7e2cbfa2b16f44d810d`. Halo normalized 12 train rows and 12 placeholder `test` rows. Both ordered ID lists matched the frozen train split. Tokenization dropped zero rows and the trainer ran no evaluation. The earlier paired pilot loaded six development rows as `test`.
- **Output.** `/mnt/halo/evaluations/output-prediction-train-only-h100-20261209/training` on `halo-runs`. `checkpoint-4` reloaded and generated eight tokens. The resolved YAML, trainer log, and verification JSON are in the parent run directory.
- **Modal pilot rerun.** After two [verification wrapper setup failures](#ministral-train-only-sft-launcher-failures-on-2026-12-09), `--run-id output-prediction-train-only-launcher-20261209 --train --wandb-mode disabled` fetched only the pinned train Parquet for SFT. The staged Arrow matched the smoke hash and the trainer repeated the 12 train and 12 placeholder counts, zero dropped rows, and four updates without evaluation. It saved `/mnt/halo/evaluations/output-prediction-train-only-launcher-20261209/training/checkpoint-4`. The separate evaluator loaded the adapter and averaged 4/6 development and 3/8 regression across the three evaluation seeds. The run took 175.73 seconds in the job, including 70.59 seconds for training and save, and cost $0.22110287. [Modal pilot rerun](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-Qs6dIWgS8FQa89LwaT5ZY6)

## SFT target and evaluation agreement on 2026-12-09

- Verified from `ft-mistral` at `2fc307e5` with the pinned v0.1 splits and Ministral tokenizer (`fb3313d27dd71163eb24636a1845883489b542f2`, Transformers 5.24.1, tokenizers 0.23.1). All 32 frozen targets survived chat-template tokenization and scored `correct`. A payload change, repeated wrapper, and missing EOS each produced 32 `wrong_answer`, `invalid_answer`, and `truncated` verdicts, respectively. Holdout rows were used only for the format check. No weights were loaded.
- A CPU replay also passed through JSONL and the evaluator's generation decoder using stubbed generation for all 26 non-final rows and seven synthetic cases. Synthetic cases exercised empty answers, both stdout projections, significant whitespace, CRLF, and Unicode. Three independent reviews checked [target round trips](https://app.devin.ai/sessions/2e6054cf1f0d4b27a0b3b4f2daa63707), [extraction](https://app.devin.ai/sessions/468606f2bd7444b0a030b03432c384d4), and [generation boundaries](https://app.devin.ai/sessions/5ccbb01d13134ff5829b16ebcc1b9a8c).
- Preflight now rejects EOS inside an SFT target. With the pinned tokenizer, literal `</s>` in stdout previously passed preflight even though it would stop generation before `</answer>`. The focused scorer, evaluator, labeler, and training-recipe suite passed 16 tests and 18 subtests. [Evaluation contract](../competition/output_prediction/evaluation/README.md#exact-match-contract)

## First full v0.1 SFT candidate on 2026-12-09

Completed training seed 42 on all 12 frozen train rows for two epochs and four optimizer updates. The clean private `ft-mistral` checkout was `cf9670988446f00b4171e52b164afdb0ac5e2c8a`. The launcher used the named `huggingface-secret`, one NVIDIA H100 80 GB HBM3, and Volume v2 `halo-runs` at `/mnt/halo-runs`. The pinned Halo 1.3.0 Hopper image was `public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`. [Modal run](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-gnzL48DcROSKweh5VEIzgW)

The run used Modal CLI 1.6.4. From a clean checkout of that commit, use a fresh run ID for each rerun.

```bash
RUN_ID=ministral-sft-v01-seed42-20261209
ENVIRONMENT=white-circle-halo-hackathon
env -u HALO_HF_DATASET_READ_TOKEN HALO_MODAL_MOUNT=/mnt/halo-runs MODAL_IMAGE_BUILDER_VERSION=2025.06 \
  modal run --env "$ENVIRONMENT" competition/output_prediction/evaluation/modal_pilot.py \
  --run-id "$RUN_ID" --train --wandb-mode disabled
```

- **Config and inputs.** The launcher ran `halo launch sft /mnt/halo-runs/evaluations/ministral-sft-v01-seed42-20261209/pilot.yaml -n 1`. It resolved the [checked-in recipe](../competition/output_prediction/halo_sft/sft_lora_four_update_h100.yaml) with train and output paths under `/mnt/halo-runs`. The resolved YAML SHA-256 is `c41ca48528788499e711fdddaf981b1e0b5e777b4664a5d01ff8ba857f3dac5b`. Model `mistralai/Ministral-3-8B-Instruct-2512-BF16` was pinned to `fb3313d27dd71163eb24636a1845883489b542f2`. The then-private `neomatrix369/white-circle-halo-hackathon` dataset was pinned to `4f17a719e8bc51fb6c12cbae84ec1610e834f594`. Its release manifest SHA-256 was `cf900ce277ba7ab86a80c84a942d775cb50b70128c830dd8d71a0820dbfcc047` and the verified train Parquet SHA-256 was `aa25b6c6245b37b159346fb212dd83b87e98b2fd12cf6229e4`.
- **Checkpoint.** `halo-runs:/evaluations/ministral-sft-v01-seed42-20261209/training/checkpoint-4/`. After the Volume commit, an independent CLI download retrieved all nine files. The downloaded `trainer_state.json` confirmed step 4 and epoch 2. The adapter weights SHA-256 `04179e68f0b0b11cfcc5afc459f7ab3b2a5c9f6f8174501e460556c9116c52e1` and config SHA-256 `0e6b9c2ba1a5e1d4129d16a9b993e3133cf9908344fb6d946a13a59c789d9eb8` matched the evaluator's hashes. The same run directory holds `pilot.yaml`, `training-data.json`, `training.log`, `adapter.json`, and `timing.json`.
- **Evaluation.** The saved adapter reloaded and scored 4/6 on development and 3/8 on regression at each of evaluation seeds 17, 29, and 43. This matches the prior pilot scores. The final holdout was not scored in this run.
- **Runtime and actual cost.** The worker took 181.94 seconds, with 70.13 seconds for training and save and 7.055 seconds reported by the trainer. The Modal app lifetime was 211 seconds (19:26:53–19:30:24 UTC). Modal metered $0.25533393 USD before credits, including $0.23115755 for H100. Cost sums the resource rows matching the exact app and environment from `modal billing report --start 2026-12-09 --end 2026-12-10 --resolution h --show-resources --json`.

Retrieve the checkpoint into an existing local directory.

```bash
mkdir -p ./halo-checkpoint-copy
modal volume get --env "$ENVIRONMENT" halo-runs \
  "/evaluations/$RUN_ID/training/checkpoint-4/" ./halo-checkpoint-copy/
```

## Frozen general-Python regression comparison on 2026-12-09

Recounted the saved per-item verdicts for the eight frozen v0.1 `full_stdout` cases at seeds 17, 29, and 43. The historical base and pilot adapter were evaluated together. The first full v0.1 candidate is a separate checkpoint. Its saved verdicts matched the pilot adapter on every item and seed, and its comparison against the archived base also yielded a 37.5 percentage-point gain.

| Model | Seed 17 | Seed 29 | Seed 43 | Mean accuracy |
| --- | ---: | ---: | ---: | ---: |
| Ministral base | 0/8 | 0/8 | 0/8 | 0% |
| Selected pilot `checkpoint-4` | 3/8 | 3/8 | 3/8 | 37.5% |
| First full v0.1 `checkpoint-4` | 3/8 | 3/8 | 3/8 | 37.5% |

Both adapters corrected two stdout mismatches (`asyncio-gather-exception-type`, `asyncio-task-cancelled`) and one invalid answer (`mutable-default-arg`). Five items stayed `wrong_answer` (`asyncio-yield-before-finish`, `generator-exhaustion`, `late-binding-closure`, `string-lexicographic-max`, `wrong-base-case`). There were zero correct-to-incorrect flips, zero new invalid answers, and zero truncations at every seed. The base had no passing cases on this split, so it cannot measure retention of answers the base already gets right. Greedy decoding repeated the same eight cases across the three seeds. The original five Level 1 smoke items were outside these counts.

The Hub baseline and first full candidate reports matched the frozen dataset revision `4f17a719e8bc51fb6c12cbae84ec1610e834f594`, regression Parquet SHA-256 `99bdd43e0a0c8dfbb48b2c828098150826f04283c7b849bc2775d66f4b4bc2a6`, base revision `fb3313d27dd71163eb24636a1845883489b542f2`, and Hopper inference settings. The different reported token maxima describe the evaluated splits (`final_eval` plus `regression` or `dev` plus `regression`). Each example was generated independently with the same pinned 256-token cap. The first full candidate report matched the checkpoint weights hash above. No new inference job was needed for this verification.

| Saved report on `halo-runs` | SHA-256 |
| --- | --- |
| `main:/evaluations/output-prediction-hub-final-20261209-r2/baseline.json` | `ea7d0337d570cf2fd756b770a04f7f362bc1f0cfacf932e2711133ef8e7decf3` |
| `white-circle-halo-hackathon:/evaluations/ministral-sft-v01-seed42-20261209/adapter.json` | `e599b369106793dea8f9dc39de4200345b9b73e80e06d8db2ee50beb291732d5` |

The original paired report hashes are in [Held-out comparison](#held-out-comparison-on-2026-12-09). Independent checks covered the [original pair](https://app.devin.ai/sessions/6a278a3fecb343959bd544572fc4ce97), [first full checkpoint](https://app.devin.ai/sessions/8746aee6db3449d7bfc55b9eb1cb59ad), and [per-item outcomes and benchmark coverage](https://app.devin.ai/sessions/448d8568f9ce4dca82e228af1dedf719).

## Ministral train-only SFT launcher failures on 2026-12-09

Two apps failed on the same verification wrapper before it could invoke `halo launch sft`. Both used a private working tree based on `cf0e5c97`, the intended [four-update Ministral SFT+LoRA recipe](../competition/output_prediction/halo_sft/sft_lora_four_update_h100.yaml) with seed 42 and the 12 frozen training rows, `huggingface-secret`, `halo-runs` v2 at `/mnt/halo`, and `public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`. The wrapper requested `H100!`. Neither failed attempt generated a resolved trainer YAML or trainer log. [Wrapper source and launch transcript](https://app.devin.ai/sessions/eb317dc7ea344e89994ea073fe6cbe85)

Both failed runs used this command from the scratch checkout, with `MODAL_ENVIRONMENT=white-circle-halo-hackathon` also set:

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 ../.venv/bin/modal run --env white-circle-halo-hackathon verify_training_entry.py::verify_launcher > ../launcher-smoke.log 2>&1
```

- At 18:37:23 UTC, import of `competition.output_prediction.evaluation.modal_pilot` failed in the remote container. The repeated import errors belong to one Modal app. Modal's resource report lists H100, and the import failed before the worker's GPU preflight. The retry staged `modal_pilot.py` explicitly in the image. [Import failure log](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-CLUbixicfjpxBsuRZudVbJ)
- At 18:37:56 UTC, the retry got past import and the wrapper's H100 check. Modal metered H100. It then raised `FileExistsError` at `/mnt/halo/evaluations/output-prediction-train-only-launcher-20261209`. The direct launcher had started in the same run directory while the wrapper retry was queued. [Directory collision log](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-0UsjJ1C6RYWIhnRF99A1lM) · [Launch chronology](https://app.devin.ai/sessions/eb317dc7ea344e89994ea073fe6cbe85)

The supported `competition/output_prediction/evaluation/modal_pilot.py` launcher completed the train-only smoke with the same SFT+LoRA recipe and saved `checkpoint-4`. The resolved `pilot.yaml` and `training.log` are in `halo-runs:/evaluations/output-prediction-train-only-launcher-20261209/` in the competition environment. The full v0.1 SFT candidate also passed. Use the supported launcher with a fresh run ID for any future SFT run. [Passing train-only run](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-Qs6dIWgS8FQa89LwaT5ZY6) · [Full candidate](#first-full-v01-sft-candidate-on-2026-12-09)

### Handling repeated SFT failures

If the same SFT path fails twice, record both attempts here with the exact commands, resolved configs or the intended recipe if setup prevented resolution, requested and observed GPUs, Halo image, exact errors, private log locations, and the next action. Fix the smallest verified setup or data issue first. A change of training method, including GRPO, requires an explicit plan update and user authorization. Work on a public repository requires separate authorization.

## v0.1 candidate error review and decision on 2026-12-09

**Decision — iterate.** Keep the [full v0.1 checkpoint](#first-full-v01-sft-candidate-on-2026-12-09) as the comparison point. The candidate improves exact-match output and formatting on the smoke sets. Its two development misses are real stdout errors, and the regression base scored 0/8, so the regression set cannot verify retention. The playbook calls for measurable improvement and regression checks before lock. The reviewed records specify no numerical lock threshold.

### Development and regression evidence

Compared the full v0.1 adapter from `cf9670988446f00b4171e52b164afdb0ac5e2c8a` with the matched base rerun from `8d044c66d2c4d4b3d05c8c0cb75e7a26a215830e`. The revisions have identical `competition/output_prediction` trees. Both reports pin the same base, data release and split hashes. Greedy predictions were identical across evaluation seeds 17, 29 and 43. The counts below are per seed and the spread was zero.

| Development family | Base | Full adapter |
| --- | ---: | ---: |
| `generator_send` | 0/3 | 3/3 |
| `generator_throw_recovery` | 0/3 | 1/3 |
| All development | 0/6 | 4/6 |

| Development case | Base → adapter | Error analysis |
| --- | --- | --- |
| `pilot-3ee566bcb66450c98424` | Wrong → correct | Removed extra newlines inside the answer tags. |
| `pilot-6780d98c10919227b05c` | Wrong → correct | Removed extra newlines inside the answer tags. |
| `pilot-e4f6a89989bb7084d758` | Wrong → correct | Removed extra newlines inside the answer tags. |
| `pilot-06654de12c7ec04c3dac` | Wrong → correct | Removed extra newlines inside the answer tags. |
| `pilot-a9cabf5928c6299084d7` | Wrong → wrong | Base included the expected lines with extra boundary newlines. Adapter stopped normally after two lines and omitted the final yield. |
| `pilot-c3b0cccc5d3604b7a324` | Wrong → wrong | Base repeated the input as the recovery yield. Adapter printed the offset `10` instead of the input plus `10`. |

Regression was 0/8 → 3/8. The [per-family regression verdicts](#frozen-general-python-regression-comparison-on-2026-12-09) also match this rerun. Two asyncio gains came from removing extra newlines inside the tags. `mutable-default-arg` gained a valid wrapper and the right values. The five remaining adapter errors are an empty payload for `asyncio-yield-before-finish`, reuse of a spent generator for `generator-exhaustion`, and incorrect closure binding, string ordering, and recursion outputs for `late-binding-closure`, `string-lexicographic-max`, and `wrong-base-case`. The base emitted the right `asyncio-yield-before-finish` value with extra newlines, so the empty adapter payload is a loss of valid stdout content even though both exact-match verdicts are wrong. There were no exact correct-to-wrong flips, new malformed responses, or truncations.

Replayed 84 non-final predictions with `python -m competition.output_prediction.evaluation.score --split <split> --predictions <file>` and matched every saved verdict and aggregate. Re-executed the 14 development and regression programs on CPython 3.12.13 and matched every reference under the frozen stdout projection. The three scorer unit tests passed, and the development audit found zero flagged overlaps across 216 train, development and regression pairs. The extra payload newlines violate the [exact-match contract](../competition/output_prediction/evaluation/README.md#exact-match-contract). The replay found no scorer or label defect that warrants a change.

| Saved report in `white-circle-halo-hackathon` on `halo-runs` | SHA-256 |
| --- | --- |
| `/evaluations/ministral-baseline-v01-matched-20261209/baseline.json` | `f74cd87342bed568641bf644a7c48ad7fa04aa80e96eee6e4361b54dede97d09` |
| `/evaluations/ministral-sft-v01-seed42-20261209/adapter.json` | `e599b369106793dea8f9dc39de4200345b9b73e80e06d8db2ee50beb291732d5` |

The raw completions sit beside the reports under `baseline-predictions/` and `adapter-predictions/`. [Matched base run](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-ys3ddObWvnbCZ4lhP3ICMU) · [Full adapter run](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-gnzL48DcROSKweh5VEIzgW)

### Final-set status and next action

The v0.1 final set is consumed. The [original pilot comparison](#held-out-comparison-on-2026-12-09) and the [paired full-checkpoint comparison](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-YoWFcqsNIiVGIoyScZHnRN) both used the same six final rows after candidate selection. The base and each adapter scored 0/6 at all three seeds. The full comparison ran on `8d044c66d2c4d4b3d05c8c0cb75e7a26a215830e` with the saved full checkpoint and v0.1 Hub pin. At the time of this v0.1 review, no replacement final split had a verified freeze. This error review used development and regression only and did not rerun final inference. [Full comparison and artifact hashes](https://app.devin.ai/sessions/3b59857e866c4590bd4363accccdad1f)

**Next cycle — change training-set composition only.** Prepare a size-matched, execution-verified training variant with distinct templates that exercise exception recovery through the final yield and generator state after exhaustion. Keep the base, LoRA recipe, four-update budget, seed, prompt, inference and scorer fixed. Version the variant and audit it for overlap with all evaluation splits. Compare the new adapter, current adapter and base on the same frozen development and regression rows. Use additional base-correct probes on a separately versioned regression check to measure retention before lock. Reassess against the agreed quality criteria. Once a candidate passes, record the code commit, resolved training and inference config hashes, checkpoint hashes, and immutable dataset revision with split hashes before scoring a fresh, family-disjoint final set.

## v0.3 iteration and private Hub publication on 2026-12-10

The size-matched iteration described above is complete. v0.3 leads with 6/6 development and 4/8
regression at each of seeds 17, 29, and 43. Saved predictions for the matched base and v0.3 replayed
exactly. The base scored 0/8 on regression, so separately versioned base-correct retention probes
are still needed before candidate lock. The fresh v0.3 final set is frozen and unscored. The final
launcher still resolves the consumed v0.1 holdout. [Iteration and split evidence](data/output-prediction-iteration.md)

The private Hub backfill was verified for three dataset tags and four trained adapter tags, including
the original v0.1 pilot. Each saved run has a Modal receipt with the paired immutable commits. A
v0.3 retry from the saved checkpoint returned the same pair. Future training runs publish the pair
after saving the checkpoint and development and regression reports. [Published versions](data/output-prediction-iteration.md#private-hugging-face-versions) · [Operator commands](../competition/output_prediction/evaluation/README.md#publish-trained-versions)

## v0.4.3 controlled challenger on 2026-12-10

Replaced one v0.4.1 asyncio training example in place with a recursive return trace. The staged freeze had 15 rows. Seed 42 completed six updates and two epochs with the v0.4.1 recipe on one H100. The completed checkpoint is `halo-runs:/evaluations/ministral-sft-v043-seed42-20261210/training/checkpoint-6`. Modal metered $0.76989 before credits across training and five new evaluation jobs. [Iteration record](data/output-prediction-iteration.md#v043-one-row-recursion-challenger-on-2026-12-10) · [Run evidence](../competition/output_prediction/evaluation/v0.4.3-comparison.json)

At inference seeds 17, 29, and 43, both adapters scored 0/12 on the fresh panel and retained 22/22 base-correct cases. v0.4.3 kept the same development, regression, and confirmation passes. It lost the original lexical-order control `v04-diag-4-01`. Replay reproduced all 360 verdicts. **v0.4.1 remains selected.** The first seed failed promotion, so the second training seed and new sealed-final evaluation remain gated.

## v0.4.1 reproduction and public Hub release on 2026-12-10

Two clean, network-disabled CPU builds reproduced all 29 labels and the staged 15-row SFT payload. PyArrow 26.0.1 reproduced the published release manifest and Parquet bytes. The locked PyArrow 24.0.0 produced identical typed rows and schema metadata with different Parquet hashes. Three re-executed examples needed their archived Python build strings to reproduce the canonical JSONL bytes. The audit reused the retired final split's recorded overlap aggregate. [Dataset audit](https://app.devin.ai/sessions/00c00527f2fd4c8895c4b319ad2ca70f)

On a fresh H100, the pinned base and saved v0.4.1 adapter reproduced the following exact-match counts at each of seeds 17, 29, and 43. Two offline scoring implementations agreed on all 288 completions and all 21 available historical prediction-file hashes matched. The worker took 168.565 seconds. The historical sealed final scored 0/6 in one run at seed 17 and was excluded from these checks. [H100 run](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-jhT4m2vJEIJV0Q62JBlbwv) · [Sealed result metadata](../competition/output_prediction/evaluation/v0.4.1-final-result.json)

| Split | Pinned base | v0.4.1 adapter |
|---|---:|---:|
| Development | 0/6 | 6/6 |
| Regression | 0/8 | 5/8 |
| Original diagnostics | 0/12 | 4/12 |
| Base-correct retention | 22/22 | 22/22 |

The release uses dedicated Hub repositories. The dataset contains only train, development, and regression. The adapter preserves the checkpoint, provenance, and resolved six-update recipe. A download from an empty cache without a Hub token matched the expected SHA-256 for all 16 published files. The former `neomatrix369/white-circle-halo-hackathon` staging histories contain older evaluation splits; both repositories became public on 2026-12-12, as confirmed by the anonymous API checks below. [Public dataset at `090bd911b30d14b34aa3e80b91fdad362e42044b`](https://huggingface.co/datasets/neomatrix369/white-circle-halo-output-prediction-v041/tree/090bd911b30d14b34aa3e80b91fdad362e42044b) · [Public adapter at `f47edd8bd539aaf7bf191f5fe879368168f85d8d`](https://huggingface.co/neomatrix369/white-circle-halo-ministral-8b-output-prediction-v041/tree/f47edd8bd539aaf7bf191f5fe879368168f85d8d)

A second fresh H100 downloaded the pinned base, dataset and adapter from the public Hub without a Hub token or mounted cache. Development and regression matched the table at all three seeds. Two offline scorers agreed on all 84 completions, and all 12 prediction-file hashes matched the historical record. The app took 2m 52s end to end, including a 60.5-second cold base download. [Public-input H100 run](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-0IIPJr9b2krRfmBG4e134W)

At 10:56 UTC, the private reproducibility pass on `ft-mistral` added the [v0.4.1 runbook](../competition/output_prediction/README.md). A clean checkout of `dc11cb89` regenerated 24 pilot candidates and reproduced the v0.4.1 manifest, all three split files, all 29 execution labels, the 15-row SFT conversion, and the release manifest hash. The training launcher staged 15 rows and resolved six updates on CPU with the Halo subprocess mocked. Twenty-six evaluation and publication tests passed. Saved predictions reproduced 6/6 development at seed 17 and matched all six verdicts in the sealed receipt. No new GPU job ran. Anonymous requests to both pinned public artifact revisions returned HTTP 200.

The manifest's standalone `run.command` verifies the pinned v0.4.1 data and tokenizer files, then scores the public base and adapter without importing checkout files. It reproduced the recorded counts at all three seeds from two isolated working directories. On an H100 in the pinned Halo 1.3.0 image, the cold-cache command took 140.270 seconds (2.338 minutes); an immediate warm-cache run took 71.200 seconds. This check did not clone the full base and submission histories. [H100 command check](https://modal.com/apps/neomatrix369/main/ap-AeMGoRERvf1YXkI5W9CFkA)

## Submission readiness on 2026-12-11

The private draft of `competition/submission.yaml` and `competition/SUBMISSION.md` is committed and pushed (`a15e9307`). The evaluation code review landed in `2acc0bb4`: Hub adapters stage through the local cache with hash checks, unused run reservations are released, and 38 CPU tests pass. The organizers moved the cutoff on Dec 6 to Dec 13, 11:59 PM PT (Dec 14, 07:59 UTC); this copy's README.md, AGENTS.md, and setup script now name that deadline.

Open participant actions before the hand-in:

- The public fork had an `ft-mistral` branch. The final commit and review still required the participant's decision at this point.
- The [public Hugging Face Space](https://huggingface.co/spaces/neomatrix369/python-output-precisely) is published with "Platforms used" and "Team lead: @neomatrix369"; `writeup` now holds its URL. Its repository evidence links point to the public fork's `ft-mistral` branch.
- The X post linking the writeup is published at https://x.com/theNeomatrix369/status/2131877465014305215 and recorded in `finetune.post`.
- Trajectories are optional for this track and were not included.
- The participant had not selected a final commit at this point, so `final_review` remained false.

## Writeup status on 2026-12-11

The [write-up source](../competition/WRITEUP.md) covers the task, method, data provenance, measured results, error analysis, runtime and cost, limits, reproduction, third-party materials and a "Platforms used" section. Measured numbers come from this ledger, the iteration record, the [Modal cost register](data/modal-cost-reconciliation-2026-12-12.md), or the manifest. The authored rows came from Devin Fusion sessions, but their lead and sidekick model IDs are not in the recorded session metadata. Devin's local model-list command is unavailable, and its documentation says Fusion pairs are selected per session. The disclosure audit used four child research sessions whose routed model IDs are not exposed. Exact model IDs remain an open hand-in check; do not guess. The voice scanner found no strong tells in the public text.

The static Space package under `competition/writeup-space/` renders the Markdown source as a responsive page and keeps a readable Markdown copy. Its evidence links point to the public fork's `ft-mistral` branch and open outside the Space iframe. The builder also copies four offline flashcards into the Space gallery. On 2026-12-12 the participant authorized publication of [the Space](https://huggingface.co/spaces/neomatrix369/python-output-precisely); anonymous browser checks opened GitHub and Hub citations in new tabs and loaded all four cards. The builder uses Markdown through `uv run --no-project --python 3.12 --with markdown`. The X post is published and recorded in the manifest. At that point, the participant had not selected a final commit.

2026-12-12 browser-ui-qa public Space: 1280 OK · 390 OK · console 0 · overflow 0 · keyboard first link focus OK · compared with Exa's blue grid and White Circle's dot field; one mobile overflow fixed.

2026-12-12 browser-ui-qa published Space revision `4c56574d5bad9f51237195aaf99fbdbc54ee9ba7`: desktop/mobile checks passed, console 0, overflow 0, keyboard navigation passed; immutable Hugging Face URLs return 200 for the index, write-up, card, preview, and linked screenshot.

2026-12-12 browser-ui-qa local candidate after the X-post correction: 1280 OK · 390 OK · console 0 · overflow 0 · first-link keyboard focus visible · all previews loaded · card return link passed.

2026-12-12 anonymous Hub API checks returned HTTP 200 with `private: false` and `gated: false` for the model `neomatrix369/white-circle-halo-hackathon` at `a4fd7d66ce943d2e3d18ebde3e4a8d3a301d8d21` and the dataset of the same name at `ecd078bb2d728b6934d557fc9327e1635285283e`. The judged v0.4.1 adapter and dataset remain pinned separately in `competition/submission.yaml`.

Anonymous requests to the exact staging dataset and adapter revisions in `competition/submission.yaml`, plus their release manifest, provenance, and resolved recipe files, returned HTTP 200.

Resolved since the list above: `5b3342e8` pointed `finetune.checkpoint` and `finetune.dataset` at the public releases, and both public cards name the White Circle Halo Competition (checked with anonymous HTTP requests on 2026-12-11).
- Trajectories are optional for this track and are not included.
- On 2026-12-12, the participant selected the `ft-mistral` submission and set `final_review: true`. The manifest passed YAML parsing and the template key/type check. The H100 judge-command check cited above used isolated working directories, not full clean base and submission clones. The clean private checkout run below covers CPU and tokenizer checks only.

## Clean private checkout reproduction on 2026-12-13

I cloned the private `ft-mistral` branch at `b0e29ec86dd5ab747af3eb435922a695b3f7a344` to `/tmp/halo-private-clean-b0e29ec8`. The clone was clean. I ran the documented CPU data rebuild in `competition/output_prediction/README.md` with CPython 3.12.16. It regenerated 24 candidates, rechecked all 29 frozen train, development and regression labels, and converted 15 training rows. The frozen manifest SHA-256 matched `fe1a06f60d769f166fbce31ac5e966edfbd3c7cd439ca1f81817dc0bd7698da0`.

The release builder used PyArrow 26.0.1 and reproduced release-manifest SHA-256 `1842a961e416656cf7ae3e0e70f01c5195d63356c6342aa3ecdde4b8251d4347`. The train, development and regression Parquet hashes matched the manifest: `d35fa8f35bc3899abd039788928484165c24747e94269c89835b458514d3f49c`, `c24d65c832808d3abfbda4153dd67f459dc1b48d5b59c7c302297c4ead5a424c` and `de960fda8506727d042070f9e13bd50f36965c16c1b289addfad23f2f09a041c`.

With Transformers 5.24.1, Tokenizers 0.23.1 and Jinja2 3.1.6, `python -B -m competition.output_prediction.evaluation.evaluate --tokenizer-only` passed. The maximum prompt and answer budgets were 151 and 27 tokens. Transformers warned that the tokenizer uses a ByteLevel backend and has an incorrect Mistral regex pattern. The tokenizer-only run does not load model weights or score completions.

The CPU scorer, evaluator, publication, conversion and Modal pilot test suites passed: 33 distinct tests. The label replay and release build ran on the Mac; no training or CUDA generation ran. The machine is an Apple M1 Max with 64 GiB unified memory, and Docker reports `linux/aarch64`; `nvidia-smi` is unavailable. Halo's documented training and generation require the pinned Linux CUDA image and one H100. I did not start a Modal job because this task supplied no spending limit.

The official public rerun remains blocked. I did not use a separate public `halo` checkout or run the official judge command. The checkout's required setup check fetched the competition ref from the `halo` remote to compare its current rules. A clean-clone H100 SFT run, base/adapter generation and full official rerun remain unverified.
