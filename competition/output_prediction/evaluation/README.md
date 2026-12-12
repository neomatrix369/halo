# Python output evaluation

For the selected v0.4.1 commands and pinned artifacts, start with the [private reproduction runbook](../README.md).

The [iteration record](../../../agent-docs/data/output-prediction-iteration.md) tracks the selected candidate and prior comparisons. The original baseline used the frozen v0.1 pilot. The [dataset record](../../../agent-docs/data/output-prediction-dataset.md#frozen-splits) holds the raw-byte SHA-256 digests, counts, provenance, and overlap evidence. The evaluator pins that manifest's digest in `inference.json` and verifies all four split files. The v0.1 development split covers 6 generator cases (6 full stdout). Its final split covers 6 asyncio cases (3 full stdout, 3 first line). Its general-Python regression smoke set covers 8 source cases (8 full stdout) across core Python, generators, and asyncio. The v0.1 final set measures two asyncio families, so scores cannot establish broad Python or generator gains.

The [v0.4.4 run record](../../../agent-docs/data/output-prediction-v0.4.4.md) and [case-level comparison](v0.4.4-comparison.json) document the 30-row challenger. The fresh development, regression, and blind diagnostic panels contain 6, 8, and 12 cases respectively. The challenger failed promotion, so v0.4.1 remains the fallback. The separate 12-case final panel is sealed and unscored.

## Exact-match contract

Render the system and user turns with the same converter as SFT. Use the frozen `target_mode` on each row. For prompts asking what the program prints, `full_stdout` omits one terminal LF from captured stdout if present. For prompts explicitly asking for the first line, `first_line` takes the text before the first LF. Compare against the already projected `answer` from the verified split file. The terminal-LF convention and answer tags match the existing v0.1 labels and SFT converter.

Extract one complete `<answer>…</answer>` from the assistant continuation. Allow only ASCII space, tab, CR, and LF outside the tags. Compare the payload exactly with the stored answer. This preserves case, Unicode code points, spaces, tabs, and all internal and remaining terminal line breaks. A first-line prompt still requires an exact match of the entire payload. The empty payload is valid for an empty reference. Nested or repeated tags, prose outside the tags, and Markdown fences are malformed. A completion that hits the length cap without EOS scores zero even if its payload matches. Preflight rejects reference answers that tokenize to EOS inside the wrapper, where generation would stop before the closing tag. Missing, duplicate, or failed requests make the run incomplete.

Report exact correct/total and accuracy for the whole split, by family, and by target mode. Retain per-item verdicts. Use `dev` to compare candidate checkpoints, `regression` for general-Python smoke checks, and `final_eval` for the selected candidate and the matching base. `final_eval` supplies the headline metric. Report each evaluation seed and the arithmetic mean of the three accuracies. Greedy decoding can yield identical scores across seeds.

## Public Halo requirements

Use the same evaluation command for the base and trained models across three evaluation seeds. Keep training data disjoint from evaluation. Judges check for exact and near duplicates, use fresh items, and check for regressions. The public `ft-mistral` materials reviewed specify no separate refusal or fabrication metric. The submission template records the evaluation command and data, baseline and trained values, and measurement conditions. Its `result.seed` field records the training seed. The FAQ says accepted entrants may receive additional track requirements. [Post-training rules](https://github.com/whitecircle/halo/blob/d18283633f241412d888c2d9a3c3858698be38bd/AGENTS.md#post-training-tracks) · [Submission template](https://github.com/whitecircle/halo/blob/d18283633f241412d888c2d9a3c3858698be38bd/competition/submission.yaml) · [FAQ](https://whitecircle.com/halo/competition#rules)

For the final submission, the public rules call for public code, configs, data generation and evaluation code, plus public Hub data and model or adapter. The judge rerun installs nothing and has no tokens. Record the actual result values only after the scored runs. [Post-training rules](https://github.com/whitecircle/halo/blob/d18283633f241412d888c2d9a3c3858698be38bd/AGENTS.md#post-training-tracks) · [Rerun requirements](https://github.com/whitecircle/halo/blob/d18283633f241412d888c2d9a3c3858698be38bd/competition/submission.yaml#L44-L61)

## Verification on 2026-12-09

- Manifest and four split digests matched. The isolation audit compared 372 cross-split row pairs and found zero matches by ID, family, normalized AST, or the configured token-similarity threshold.
- All 12 manually labeled cases passed, along with the missing-prediction check. Cases cover reordered or added lines, whitespace and Unicode, empty output, prose, repeated tags, and a correct-looking answer cut off at the cap.
- CPU preflight verified the pinned tokenizer and chat-template hashes. On all 32 v0.1 rows, the evaluation prompt IDs matched the prefix of the tokenized SFT conversation and the wrapped reference decoded exactly. Across the 20 evaluation rows, the longest prompt was 181 tokens and the longest wrapped reference plus EOS was 27 tokens. This check used Transformers 5.20.2 and tokenizers 0.23.1. Transformers emitted its Mistral tokenizer regex advisory with the default tokenizer load. Compare prompt IDs with the Halo SFT loader in the pinned Hopper runtime before changing tokenizer settings.
- Halo's SFT processor matched the evaluator's prompt IDs in the pinned Hopper image on the training, development, and regression rows. The recorded H100 baseline and subsequent pilot runs are in the run ledger. [Run ledger](../../../agent-docs/PROGRESS.md)

## Run

Standalone generation and tokenizer preflight default to development and regression. Select the checkpoint before passing `--split final_eval`. Reserve v0.1 final scores and examples from future tuning. If they inform a recipe change, use fresh reviewed families for an independent final comparison.

From the checkout root, verify counts, byte hashes, and train/holdout isolation, then run the manually labeled scorer fixtures.

```bash
python -m competition.output_prediction.evaluation.score
python -m unittest competition.output_prediction.evaluation.test_score
```

Use the pinned Halo Hopper image in `inference.json` for generation, on one GPU. The same code loads the Hub-pinned BF16 base and tokenizer for both runs. Pass an immutable Hub revision separately for a LoRA adapter. The pinned chat template receives an explicit system prompt from the SFT converter. Decode only generated IDs, remove only terminal EOS, and disable tokenization cleanup. Batch size is 1, context budget is 2,048 tokens, and response budget is 256 new tokens. There are no newline or tag stops. Use greedy decoding and seeds `17`, `29`, and `43` for both base and adapter. Record the actual GPU and CUDA versions with each result.

```bash
# CPU budget check only, without model weights
python -m competition.output_prediction.evaluation.evaluate --tokenizer-only

# Inside the pinned Hopper image, verify Halo's text SFT row processor
python -m competition.output_prediction.evaluation.verify_halo_prompt_parity

# Baseline development and regression
python -m competition.output_prediction.evaluation.evaluate --split dev --split regression

# Final base and selected-adapter measurements, each including regression
python -m competition.output_prediction.evaluation.evaluate --split final_eval --split regression
python -m competition.output_prediction.evaluation.evaluate --split final_eval --split regression \
  --adapter "$ADAPTER_REPO" --adapter-revision "$ADAPTER_REVISION"
```

## Private Modal pilot

Run from the checkout root with Modal authenticated to the `neomatrix369` workspace. Target
`white-circle-halo-hackathon`, which holds the `halo-runs` Volume at `/mnt/halo`. The launcher uses
`huggingface-secret` for dataset access. You can override it for one run by securely injecting a
scoped `HALO_HF_DATASET_READ_TOKEN`. See the [Modal cutover and run history](../../modal-main-history.md)
for earlier jobs and the [Modal smoke tests](../../../human-docs/modal.md#competition-smoke-tests)
for a repeatable setup check.

Use a unique run ID for each training or evaluation run. Run the baseline before training. By default, training
reads only the pinned v0.1 Hub `train` Parquet. For later freezes, pass the staged dataset's
`--training-manifest-sha256` and keep the corresponding `splits/<version>` freeze in the checkout.
Halo 1.3.0 loads a `test` placeholder from the same training rows with trainer evaluation disabled.
After saving the checkpoint, the separate evaluator scores the pinned v0.1 `dev` and `regression`
references. Changing the training manifest leaves the evaluation pin at v0.1.
See the [dataset record](../../../agent-docs/data/output-prediction-dataset.md#halo-sft-and-private-hub-staging)
for the exact commit and manifest digest.

```bash
export MODAL_ENVIRONMENT=white-circle-halo-hackathon
export MODAL_IMAGE_BUILDER_VERSION=2025.06
RUN_SUFFIX="$(date -u +%Y%m%d-%H%M%S)-$$"
BASE_RUN_ID="pilot-base-$RUN_SUFFIX"
TRAIN_RUN_ID="pilot-train-$RUN_SUFFIX"
modal run --env "$MODAL_ENVIRONMENT" competition/output_prediction/evaluation/modal_pilot.py --run-id "$BASE_RUN_ID"
uv run --no-project --python 3.12 --with modal==1.6.4 --with huggingface-hub==1.33.0 \
  --with datasets==5.0.1 --with pyyaml==6.0.3 \
  python -m modal run --env "$MODAL_ENVIRONMENT" competition/output_prediction/evaluation/modal_pilot.py \
  --run-id "$TRAIN_RUN_ID" --train
```

The run directory is `/mnt/halo/evaluations/<run-id>` on Modal. It holds the scorer and parity logs,
per-seed JSON report, and timings. For Hub-backed inputs, the data receipts record the commit, release
manifest digest, and loaded Parquet counts and digests. For a staged training freeze, `training-data.json`
records the canonical training manifest digest and the `train.jsonl` count and digest. Training also stores
the resolved recipe, trainer log, and `training/checkpoint-<max_steps>`. v0.4, v0.4.1, and v0.4.3
use 15 rows and six updates over two epochs. v0.4.2 uses 19 rows and eight updates. v0.4.4 uses
30 rows and six updates, with the first complete pass ending at update five. The launcher checks
prompt parity on the pinned training manifest before training. To rescore historical development
and regression, pass the checkpoint's absolute Volume path with `--adapter-path`.
Local and Hub adapters must declare the pinned base model and base revision in
`adapter_config.json`. Evaluation fails if PEFT reports incomplete or unexpected adapter tensors.
In adapter evaluation mode, `--final` scores the base and selected adapter on final evaluation and
regression in one job. It currently reads the consumed v0.1 final split. Before scoring a fresh final
set, lock the candidate and wire the launcher to the selected holdout by immutable revision and hash.
The job verifies the checkpoint files and pinned base metadata before reading the holdout, checks Halo
prompt parity on all splits, and reuses the verified dataset downloads for both scores.

### Score frozen diagnostics and retention

Use a separate run ID for each split. Set `SPLIT` to `diagnostic` or `retention`, `MANIFEST` and
`MANIFEST_SHA256` to that split's frozen manifest and digest, and `CHECKPOINT` to the Volume-relative
`evaluations/<training-run>/training/checkpoint-<max_steps>` path. Download the training run's
`adapter.json` and pass its local path as `CHECKPOINT_REPORT`.

```bash
modal run --env "$MODAL_ENVIRONMENT" -m competition.output_prediction.evaluation.modal_frozen_eval \
  --run-id "$EVAL_RUN_ID" --split "$SPLIT" --manifest "$MANIFEST" \
  --manifest-sha256 "$MANIFEST_SHA256" --checkpoint "$CHECKPOINT" --checkpoint-report "$CHECKPOINT_REPORT"
```

The worker verifies the checkpoint file hashes from the report and scores seeds 17, 29, and 43. It
stores the run lock, predictions, and score report in the run directory. The [iteration record](../../../agent-docs/data/output-prediction-iteration.md)
contains the comparison and promotion decision.

### Replay the selected v0.4.1 final

The [one-shot lock](v0.4.1-final-lock.json) pins the final split, adapter and dataset revisions, scorer,
base, and runtime. The worker verifies the two adapter files on the Volume before generation. The
same bytes are available under the lock's Hub model revision, which was private during the sealed run. The holdout is independent of
the training release and has its own manifest. Reproduce the score from the saved predictions.

The lock's `source_sha256` pins the evaluator sources at the time of the sealed run. Later commits change
`evaluate.py`, `modal_frozen_eval.py`, `processes.py`, and `convert.py` — Hub-adapter staging through the
local cache, deadline rollback of unused run reservations, a canonical-row guard — so their hashes no
longer match that lock. These changes do not touch `score.py`, answer extraction, seeds, or split
hashing, so the recorded scores are unaffected: a replay of the sealed verdicts uses the saved
predictions, and a fresh frozen run writes a new lock.

```bash
modal volume get --env "$MODAL_ENVIRONMENT" halo-runs \
  /evaluations/ministral-v041-sealed-final-once/predictions/final_eval-seed-17.jsonl \
  /tmp/halo-v041-final-predictions.jsonl
python - <<'PY'
import json
from pathlib import Path

from competition.output_prediction.evaluation.score import get_sha256, load_splits, read_jsonl, score

root = Path('competition/output_prediction')
lock = json.loads((root / 'evaluation/v0.4.1-final-lock.json').read_bytes())['run']
receipt = json.loads((root / 'evaluation/v0.4.1-final-result.json').read_bytes())
predictions = Path('/tmp/halo-v041-final-predictions.jsonl')
assert get_sha256(predictions) == receipt['modal_predictions_sha256']
rows = load_splits(
    ('final_eval',), manifest=root / 'splits/final-v0.4.1/manifest.json',
    manifest_sha256=lock['manifest_sha256'],
)['final_eval']
replayed = score(rows, read_jsonl(predictions))
assert replayed == receipt['score']
print(json.dumps(replayed['groups']['all']))
PY
```

### Publish trained versions

Publication uses the launcher's local Hugging Face login or `HF_TOKEN`. The staging
[dataset repository](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon) and
[model repository](https://huggingface.co/neomatrix369/white-circle-halo-hackathon) became public on 2026-12-12.
Both publishers require private destinations, so they reject these repositories until configured with private
destinations and a credential that can write to them. After the checkpoint and
its development and regression scores are saved, the launcher verifies the adapter against the scoring report
and syncs the frozen dataset before uploading the adapter. For v0.4.4, the dataset tag includes `train`,
`dev`, `regression`, and `diagnostic`. The matched releases from v0.4.5 through v0.4.7 declare and sync
only `train`. Those revisions can inherit evaluation files from earlier releases. The v0.4.8 through
v0.4.11 comparisons use dedicated staging revisions with canonical training rows, a baked training
archive, and a training manifest. Their verified file inventories contain no evaluation data.
Evaluation panels stay in private run evidence. Hub receipts are in the public staging repositories.
The separately sealed final payload stays outside both Hub repos.
This staging sync records each run independently of promotion. The dataset tag is its frozen split version.
The model tag is its run ID, including for repeat training runs on the same dataset. Both commit SHAs are printed
and saved to `hub-model.json` in the Modal run directory. Use
`--adapter neomatrix369/white-circle-halo-hackathon --adapter-revision <commit-sha>` with the evaluator.

```mermaid
flowchart LR
    run[Modal training and dev/regression] --> saved[Saved checkpoint and reports]
    saved --> dataset[Verify and tag the staging Hub dataset]
    saved --> selection[Frozen diagnostics and retention]
    saved --> wandb["Verify aggregate metrics in private W&B (non-final runs only)"]
    wandb --> tracking[Commit W&B receipt on Modal]
    dataset --> model[Verify and tag the staging Hub adapter]
    model --> receipt[Record both commits on Modal]
```

To publish a completed run or retry an interrupted upload, use the same Modal environment and pass the
original run ID. This maintenance command uses the saved checkpoint and reports and runs without GPU
inference or training.

```bash
uv run --no-project --python 3.12 --with modal==1.6.4 --with huggingface-hub==1.33.0 \
  --with datasets==5.0.1 --with pyyaml==6.0.3 \
  python -m modal run --env "$MODAL_ENVIRONMENT" competition/output_prediction/evaluation/modal_pilot.py \
  --run-id "$TRAIN_RUN_ID" --publish-existing
```

Modal writes the raw decoded completions under `baseline-predictions/` or `adapter-predictions/` in the run directory. Each `<split>-seed-<seed>.jsonl` file contains `id`, `completion`, and `finish_reason` (`stop` or `length`) for every row in one split. For direct evaluation, pass `--predictions-dir` with a new directory to write the same files.

For a saved v0.1 baseline, set `BASE_RUN_ID` and rescore a prediction file against the scorer CLI's default v0.1 manifest. For a later freeze, use the explicit manifest and digest in the Python scorer API, as in the [v0.4.1 final replay](#replay-the-selected-v041-final).

```bash
modal volume get --env "$MODAL_ENVIRONMENT" halo-runs \
  "/evaluations/$BASE_RUN_ID/baseline-predictions/dev-seed-17.jsonl" ./dev-seed-17.jsonl
python -m competition.output_prediction.evaluation.score --split dev --predictions dev-seed-17.jsonl
```

### Weights & Biases

The Modal pilot, frozen diagnostics and retention evaluator, and
[SFT smoke launcher](../../../scripts/profiling/modal_sft_smoke.py) sync to W&B online by default.
They commit the run evidence to `halo-runs` first. A separate CPU worker reads the saved Trainer
history, aggregate exact-match scores and verdict counts, and elapsed times. It verifies them against
W&B and commits `wandb-receipt.json` alongside the run. Use the Modal run ID in the W&B **Group**
column. The receipt has a status and timestamp, a stable W&B run ID for attempted uploads, and a
URL and payload checksum after verification. Prompts, completions, and checkpoints stay on the Volume.
Sealed evaluations are excluded from W&B.

The online worker uses the `halo-env` Modal Secret with `WANDB_API_KEY`. It checks that the target
project is non-public. Set `WANDB_ENTITY` and `WANDB_PROJECT` in the Secret, or pass `--wandb-entity`
and `--wandb-project` on the launcher. The default project name is `halo-output-prediction`.
`--wandb-mode offline` saves under `wandb-offline/` and `--wandb-mode disabled` skips W&B. Use these
options only if online tracking interferes with a run. The training and scoring processes retain their
own logs and checkpoints independently from the CPU worker.

**Maintenance.** If synchronization fails, the launcher reports the failure and the worker records
it in the receipt when the Volume is available. Retry from the original run directory without a GPU
or another Hub publication. For an SFT smoke run, add `--root checkpoints`. For a non-default W&B
destination, pass `--entity` and `--project` again.

```bash
modal run --env "$MODAL_ENVIRONMENT" -m competition.output_prediction.evaluation.modal_tracking \
  --run-id "$RUN_ID"
```

A successful retry reuses the same W&B ID and checks the current metrics before reporting success.
Custom experiment launchers can include `modal_tracking.app` and call `sync_saved_run` after their
Volume commit, then pass the returned receipt to `require_sync` to surface a failed upload.
Standalone `evaluate` syncs only when invoked with `--wandb`. The standalone SFT YAML uses
`report_to: none`.

W&B records are not billing receipts. After each Modal app stops, reconcile its app ID against
`modal billing report` and record the exact resource sum in the run ledger. The
[post-run cost check](../../../human-docs/modal.md#post-run-cost-check) provides the command and
defines how to handle a not-yet-published billing row.

**Historical recovery (2026-12-10).** The backfill verified 166 records in the
[private W&B project](https://wandb.ai/sadhak001/halo-output-prediction). The batch included 46 evaluation,
15 training and evaluation, eight training, 94 Modal billing, and three Volume inventory records. The
166 rows count records across these categories, with multiple records possible per experiment. W&B
also verified 104 historical loss points across 22 records. One unreadable partial report could not be
recovered. Search W&B by the original run ID in the **Group** column and use the backfill config for
the originating Modal environment and path. The trainer state, evaluation reports, and checkpoints
on Modal remain the source of truth. Stage timings and receipt statuses describe the run. They do
not provide distributed tracing.

The 2026-12-12 backfill brought the project from 171 to 229 records: 57 missing app-billing records
and one dated reconciliation summary were added, while 94 existing billing summaries were updated
from Modal's exact resource rows. There is now exactly one W&B billing record for each of the 151
Modal app objects in scope. Only billing summaries were changed; experiment metrics and history
were left untouched. The [itemized Modal register](../../../agent-docs/data/modal-cost-reconciliation-2026-12-12.md)
is the cost source of truth. The unrecovered partial evaluation report remains a separate metrics
gap.
