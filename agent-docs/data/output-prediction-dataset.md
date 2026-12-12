# Python output-prediction dataset

Version `v0.1` checks the Halo SFT data path with 32 rows. It cannot measure model improvement reliably.
Fit on `train`, select on `dev`, and keep `final_eval` out of both. Use `regression` only for Python smoke checks.

## Frozen splits

The canonical UTF-8 JSONL files and `manifest.json` live in `competition/output_prediction/splits/v0.1/`.
The split builder orders whole families with seed `1729`, assigns generated families to final evaluation, then
development, then training, and assigns the kept source rows to regression. The six final rows are 18.75% of
all verified rows or 25% of generated rows. The manifest lists the families, counts, and source archive hash.

| Split | Rows / families | Full stdout / first line | Canonical JSONL SHA-256 | Hub Parquet SHA-256 |
| --- | ---: | ---: | --- | --- |
| `train` | 12 / 4 | 9 / 3 | `3f468d164dcd5f70f194a9d227d099468f7770b66c88b1b41bb7ab96952600b6` | `aa25b6c6245b37b159346fb212dd83b87e98b2fd12cf6229e4e7beff3d650cc9` |
| `dev` | 6 / 2 | 6 / 0 | `f27a6081534c79986212794feb14f04157b9fd1351c00ef2416217011c672fab` | `6ba58fd98e8da909d224d3f2b21a10d826967d7e122813e246170456c3639242` |
| `final_eval` | 6 / 2 | 3 / 3 | `9de277b39476a40b6d47528ad3d009ef4e2583d1556dc648c1132d53a5336ada` | `68f7766c6b126dd6c0d08d6c590dbd317be02e1a2c43f869a79937518cf54074` |
| `regression` | 8 / 8 | 8 / 0 | `cf0d4a55c87c3c892fdfc776ca48b64bd8af240a3b978acb3526e90b42448009` | `99bdd43e0a0c8dfbb48b2c828098150826f04283c7b849bc2775d66f4b4bc2a6` |

Manifest SHA-256: `362d9aa6c3d06d63406402a87c39489794ecbdd72a8fcddced78ba7e3a60e595`.
All six split pairings (372 row pairs) have zero matches by ID, family, or normalized Python AST.
The largest token similarity is 0.56701 against a refusal threshold of 0.85; the check masks literal
values and ignores comments. It does not rule out semantic duplicates.

Development covers two generator families and final evaluation covers two asyncio families. Each
final item moves accuracy by 16.7 percentage points, and the regression split is a smoke check across
eight source families. For a later evaluation release, the split review proposed 64 development,
128 final and 64 regression rows, with both generators and asyncio in development and final, and a
mix of core Python topics in regression. Those are proposed counts for a separate release.

Keep the v0.1 final IDs and labels fixed. Check new rows against all evaluation splits before freezing
another release. The [evaluation contract](../../competition/output_prediction/evaluation/README.md)
records the verification commands, scoring rules and inference settings.

## Record and scoring contract

- Identity and input: string `id`, `family`, `source`, `question`, and `code`; `level` is an integer
  for source rows and null for generated rows.
- Label: string `target_mode` and `answer`; `original_label` is the untouched source string or null.
- Review: integer `runs`, boolean `outputs_consistent`, string `status` and `python_version`, nullable
  string `exclusion_reason`, string `provenance`, and nullable string `license`. Only kept rows enter the splits.

For `full_stdout`, remove exactly one terminal LF from executed stdout if present. For `first_line`,
take the substring before the first LF. Compare the projected stdout directly to the stored answer;
do not trim either target or extracted answer again. Preserve internal breaks, a deliberate final blank
line, spaces, punctuation, and case. The converter wraps the stored answer verbatim in
`<answer>…</answer>`. The upstream source extractor can truncate tagged multiline output and normalize
text, so it is not a scorer for these splits.

The six `first_line` items are:

- Train, `generator_delegated_return`: `pilot-16022b37c53e9a106e16`, `pilot-78aae98cea5164cb87ae`,
  `pilot-df5c33afe6d15fa33eda`.
- Final evaluation, `asyncio_queue_fifo`: `pilot-aca6f9a53ab17a5d2287`, `pilot-edda0a0261a17fdd99a2`,
  `pilot-f8c9bcfd65c230672d27`.

## Provenance and labeling

The original templates use the repository's Halo License. Generator v1 with seed `1729` produces
24 kept rows across eight families (120 executions). They cover generator control flow, explicitly
ordered asyncio, and basic Python. Each candidate must agree on complete stdout across five isolated
subprocesses, including when only the first line is requested.

The `py_bug_trace_dataset.zip` audit verifies the archive SHA-256 and all six payload checksums, then
checks the ten Level 1/2 rows three times each. Thirty runs completed without errors or stderr.
Seven original labels match and three disagree. The audit keeps eight rows:

| Disputed ID | Source label | Observed stdout (escaped) | Disposition |
| --- | --- | --- | --- |
| `timer-execution-order` | `main` | `timer\nmain\n` | Exclude: nothing orders the two prints. |
| `thread-race-counter` | `True` | `False\n` | Exclude: shared increments are unsynchronized. |
| `asyncio-yield-before-finish` | `True` | `False\n` | Keep `False` for the default CPython event loop with a non-eager task factory. Main resumes before the task continuation. |

Five Level 3 code-repair tasks have prose answers and supply no output targets. The
`terminal-bench-legacy-tasks-by-difficulty.zip` inventory contains 90 container tasks and supplies no
output-prediction rows. Treat that inventory as background; the freeze does not require that ZIP.
On 2026-12-08, @neomatrix369 confirmed that the eight retained regression rows came from their own
earlier project and licensed them under the same [Halo License](../../LICENSE) as the generated rows.
That grant covers all eight regression rows in this release. The frozen audit records retain
`license: null` as captured during the original audit; it does not describe the release license.
The corrected asyncio row's provenance and the manifest record its runtime assumption. An eager
task factory changes its result to `True`.

Run the following from the checkout root on Linux with CPython 3.12.16. Both lanes in the frozen
release used `python:3.12.16-slim` (GCC 14.2.0); exact interpreter strings are in the manifest. Both
use isolated interpreters, site imports disabled, and fresh temporary directories. The pilot uses a
2-second timeout and a 128 MiB address-space limit; the audit uses 3 seconds and 256 MiB. These
controls are not a sandbox for untrusted code, and repeated output does not prove determinism.

```sh
base=competition/output_prediction
sources="$HOME/halo-handoff"  # directory containing the reviewed py_bug_trace ZIP
python -B -m competition.output_prediction.audit.audit_source "$sources/py_bug_trace_dataset.zip"
python -B -m competition.output_prediction.pilot.generator --seed 1729 --n 24  # optional unlabeled preview
python -B -m competition.output_prediction.pilot.labeler --seed 1729 --n 24 > "$base/pilot/candidates.jsonl"
python -B -m competition.output_prediction.splits.freeze_splits \
  --pilot "$base/pilot/candidates.jsonl" --audit "$base/audit/audited_source.jsonl" \
  --py-bug-trace-archive "$sources/py_bug_trace_dataset.zip" \
  --seed 1729 --generator-version 1 --generator-seed 1729 --version v0.1 --output "$sources/rebuilt-v0.1"
diff -qr "$base/splits/v0.1" "$sources/rebuilt-v0.1"
```

The freezer checks new training, development, and regression rows against the pinned v0.1 final split.
It also checks new final rows against the v0.1 training, development, and regression splits. To check
another release, pass `--prior-release /path/to/manifest.json` using its verified manifest and split files.
The checks reject shared IDs, families, normalized code, and near duplicates.

The audit evidence in `competition/output_prediction/audit/run_results.jsonl` preserves raw stdout and stderr,
projected output, label comparisons and timings. Timing measurements are not byte-reproducible.

### Execution-state drills and CPU checks

From the checkout root, use CPython 3.12.16 and a fresh output path. The regular corpus build
copies the 15 v0.4.1 anchors byte for byte and labels 15 original terminal-frame, caller-return,
and iterator-state drills. It compares instrumented stdout with the ordinary labels and replays
each trace under five hash seeds. The maintenance check runs eight variants that deliberately apply
an incorrect execution rule and requires each to change exact stdout.

```sh
python -m competition.output_prediction.pilot.execution_state.check_state_failure_modes
python -m competition.output_prediction.pilot.execution_state.build_state_corpus \
  --anchors competition/output_prediction/splits/v0.4.1/train.jsonl \
  --output /path/to/new/execution-state-corpus
```

Rebuilds on Linux and macOS produce identical trace bytes. The training JSONL records the full
interpreter build string for new rows, so its hash can vary across interpreter builds. The checks
run trusted authored programs with wall and CPU time limits on macOS. Linux enforces an additional
address-space limit on the trace worker. The working directory receives only training rows and
trace data, while evaluation cases are managed separately.

The final data comparison keeps those 15 anchors and nine original drills. The v0.4.11 treatment
changes three pairs in fixed slots to test a closure's live view, fresh versus exhausted iterators,
and the value sent into a generator after an exception. Both arms have 30 rows and train on one-turn
stdout answers with the same Halo completion mask. The original six retrospective fixtures remain
separate from both training sets and the independent development panel.
[Final data comparison](output-prediction-iteration.md#final-answer-only-data-comparison-v0410-and-v0411)

## Halo SFT and private Hub staging

The [SFT conversation format](dataset-formats.md) uses `conversation_field: messages` here. Each row
has string `id` and `family`, plus an ordered list of role/content objects: explicit system prompt, user
question with target-mode instruction and fenced Python, and assistant answer. The fixed system turn
prevents Ministral from inserting today's date. Use the same system prompt at evaluation and leave
Halo's `system_prompt` unset:

> You are a precise Python execution engine. Given a Python program, predict exactly what it prints when run with CPython 3.12. Reply with only the output inside `<answer></answer>` tags.

```sh
base=competition/output_prediction
release="$HOME/halo-handoff/hf-release-v0.1"
python -m competition.output_prediction.halo_sft.convert "$base/splits/v0.1/train.jsonl" /tmp/train-sft.jsonl
python -m competition.output_prediction.halo_sft.build_hf_release "$base/splits/v0.1" "$release"
digest=$(sha256sum "$release/release-manifest.json" | cut -d ' ' -f 1)
python -m competition.output_prediction.halo_sft.loader_dry_run "$base/splits/v0.1" "$release" \
  --release-manifest-sha256 "$digest"
```

The builder writes one `data/<split>.parquet` per split, the card, license copies, and a release manifest
with the Parquet hashes and ordered IDs. Keep versioned Hub releases in
[neomatrix369/white-circle-halo-hackathon](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon)
and pin consumers to exact commits. The staging repository was private during preparation. It became
public on 2026-12-12, and its history contains older evaluation splits. The dataset publisher still requires
a private destination, so it rejects this now-public repository until its destination changes. It reads
`HF_TOKEN` from the environment and verifies the pinned manifest, Parquet hashes and rows, card, and
licenses before uploading. Record the returned commit SHA and release manifest SHA-256 in the
[run ledger](../PROGRESS.md).
The v0.1 upload was private when published and is pinned at `4f17a719e8bc51fb6c12cbae84ec1610e834f594`. The Hub release manifest
SHA-256 is `cf900ce277ba7ab86a80c84a942d775cb50b70128c830dd8d71a0820dbfcc047`.
The license-corrected card is at `446ff1997cdd6ac60ce9b96b32eb86c71586d49e`; the manifest and Parquets are byte-identical.

The [four-update Modal pilot](../../competition/output_prediction/evaluation/README.md#private-modal-pilot)
uses a single staged train Dataset from this revision. Halo 1.3.0 derives a placeholder `test` view from
its first 100 training rows when `test_size` is unset. The pilot disables trainer evaluation.

The earlier draft smoke and its loader dry run use the paired setup below. Halo reserves `@` in a Hub
path for split selection, so fetch the release manifest and the train and dev Parquets by commit SHA.
Verify their hashes and IDs, then save them as a `DatasetDict` with keys `train` and `test`. Point the
draft config at that folder with `test_size` unset to preserve the curated pair.

```sh
HF_DATASET_REPO='neomatrix369/white-circle-halo-hackathon' \
  HF_DATASET_REVISION='4f17a719e8bc51fb6c12cbae84ec1610e834f594' \
  RELEASE_MANIFEST_SHA256='cf900ce277ba7ab86a80c84a942d775cb50b70128c830dd8d71a0820dbfcc047' \
  STAGED_SFT_DIR='/mnt/halo/data/output-prediction-v0.1-4f17a719e8bc51fb6c12cbae84ec1610e834f594' \
  python - <<'PY'
import os
from pathlib import Path

from huggingface_hub import hf_hub_download

from competition.output_prediction.halo_sft.build_hf_release import RELEASE_MANIFEST, stage_training_data

repo_id = os.environ["HF_DATASET_REPO"]
revision = os.environ["HF_DATASET_REVISION"]
train, dev = (
    Path(hf_hub_download(repo_id, f"data/{split}.parquet", repo_type="dataset", revision=revision))
    for split in ("train", "dev")
)
manifest = Path(hf_hub_download(repo_id, RELEASE_MANIFEST, repo_type="dataset", revision=revision))
stage_training_data(
    train, dev, Path(os.environ["STAGED_SFT_DIR"]),
    manifest=manifest, manifest_sha256=os.environ["RELEASE_MANIFEST_SHA256"],
)
PY
```

The local CPU dry run checks IDs and messages after the Halo loader reads the staged folder. The
[evaluation contract](../../competition/output_prediction/evaluation/README.md) records the completed
scorer and tokenizer checks. The [run ledger](../PROGRESS.md) records the Modal smoke run at the draft
settings and the remaining pinned-runtime evaluation checks.
