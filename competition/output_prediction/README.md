# Reproduce the v0.4.1 Python output-prediction release

Run from a clean `halo-private` checkout of `ft-mistral`. v0.4.1 is the selected fallback. Its training data, execution labeler, Halo SFT recipe, and scorer are tracked here. The [run ledger](../../agent-docs/PROGRESS.md#v041-reproduction-and-public-hub-release-on-2026-12-10) records the pinned public Hub artifacts and the original and reproduced measurements.

```mermaid
flowchart LR
    inputs["1. Authored and reused Python examples"] --> label["2. Isolated CPython labeler"]
    label --> freeze["3. Frozen v0.4.1 train / dev / regression splits"]
    freeze --> train["4. Halo SFT on one H100"]
    freeze --> dataset["5. Pinned public Hub dataset"]
    train --> adapter["5. Pinned public LoRA adapter"]
    dataset --> eval["6. Tokenless base/adapter evaluation"]
    adapter --> eval
    base["5. Pinned public base model"] --> eval
```

## Rebuild data on CPU

Use CPython 3.12.16 on Linux or macOS and a fresh scratch directory. Run the labeler on the trusted, checked-in examples. These commands use `uv` without syncing Halo's CUDA dependencies.

```bash
work=$(mktemp -d "${TMPDIR:-/tmp}/halo-v041.XXXXXX")
project=competition/output_prediction
freeze="$project/splits/v0.4.1"
py() { uv run --no-project --python 3.12.16 python -B "$@"; }

py -m competition.output_prediction.pilot.generator --seed 1729 --n 24 > "$work/generated.jsonl"
py -m competition.output_prediction.pilot.labeler --seed 1729 --n 24 > "$work/labeled.jsonl"
py -m competition.output_prediction.splits.freeze_iteration \
  "$freeze/training-originals.jsonl" "$work/rebuilt" --version v0.4.1
py -m competition.output_prediction.halo_sft.convert "$freeze/train.jsonl" "$work/train-sft.jsonl"
```

The freezer retains 12 training rows from v0.3 and labels three authored inputs. It copies development and regression and recomputes overlap checks using the retired v0.3 final rows for static comparison. The [original v0.1 source audit](../../agent-docs/data/output-prediction-dataset.md#provenance-and-labeling) requires the archived `py_bug_trace_dataset.zip`. The v0.4.1 freeze inherits those audited regression rows from Git.

Compare the rebuilt manifest and the three split files with `cmp`. The manifest and training JSONL can differ if the three re-executed examples record a different full interpreter build string (`python -VV`). The following check validates row identity apart from that field and re-executes all 29 training, development, and regression labels five times each.

```bash
py - "$project" "$work" <<'PY'
import sys
from pathlib import Path

from competition.output_prediction.pilot.labeler import label_candidate, require_python_version
from competition.output_prediction.splits.freeze_splits import get_rows

project, work = map(Path, sys.argv[1:])
frozen = project / 'splits/v0.4.1'
runtime = require_python_version()
for old, new in zip(get_rows(project / 'pilot/candidates.jsonl'), get_rows(work / 'labeled.jsonl'), strict=True):
    assert (old | {'python_version': runtime}) == new, old['id']
for split in ('train', 'dev', 'regression'):
    for old, new in zip(get_rows(frozen / f'{split}.jsonl'), get_rows(work / 'rebuilt' / f'{split}.jsonl'), strict=True):
        assert (new | {'python_version': old['python_version']}) == old, old['id']
        replay = label_candidate(old, seed=1729, python_version=runtime)
        assert (replay['status'], replay['answer']) == ('kept', old['answer']), old['id']
print('24 pilot candidates and 29 frozen labels verified')
PY
```

Build the release from the checked-in canonical bytes. Use PyArrow 26.0.1 for byte-identical Parquet. The project's locked PyArrow 24.0.0 yields equivalent typed rows and different Parquet hashes. The builder writes the staging card. The public card was edited for release.

```bash
uv run --no-project --python 3.12.16 --with datasets==5.0.1 --with huggingface-hub==1.33.0 \
  --with pyarrow==26.0.1 python -B -m competition.output_prediction.halo_sft.build_hf_release \
  "$freeze" "$work/release"
```

The release manifest SHA-256 is `1842a961e416656cf7ae3e0e70f01c5195d63356c6342aa3ecdde4b8251d4347`. Counts are 15 train, 6 development, and 8 regression. [Public dataset at `090bd911b30d14b34aa3e80b91fdad362e42044b`](https://huggingface.co/datasets/neomatrix369/white-circle-halo-output-prediction-v041/tree/090bd911b30d14b34aa3e80b91fdad362e42044b)

## Training command

Run inside the [pinned Halo 1.3.0 Hopper image](evaluation/inference.json) with the checkout at `/workspace` on one H100. Confirm GPU capacity and scratch space for the BF16 base and checkpoint. Set `HALO_REPRO_SCRATCH` to an existing absolute path on a persistent mount to retain outputs after exit. This command runs training only, with W&B disabled. It stages the hash-verified training rows and records the resolved YAML and data receipt in the new run directory.

```bash
scratch=$(mktemp -d "${HALO_REPRO_SCRATCH:-/tmp}/halo-v041-train.XXXXXX") &&
sha=fe1a06f60d769f166fbce31ac5e966edfbd3c7cd439ca1f81817dc0bd7698da0 &&
freeze=competition/output_prediction/splits/v0.4.1 &&
mkdir -p "$scratch/datasets/$sha" &&
cp "$freeze/manifest.json" "$freeze/train.jsonl" "$scratch/datasets/$sha/" &&
env -u HF_TOKEN HF_HUB_DISABLE_IMPLICIT_TOKEN=1 WANDB_MODE=disabled \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_MAX_CONNECTIONS=1 \
  python -B -m competition.output_prediction.evaluation.train_pilot \
  competition/output_prediction/halo_sft/sft_lora_four_update_h100.yaml \
  "$scratch/evaluations/v041" --training-manifest-sha256 "$sha"
```

For this freeze, the launcher resolves the [SFT recipe](halo_sft/sft_lora_four_update_h100.yaml) to six optimizer updates and writes `training/checkpoint-6` under the run directory. The historical job ran two epochs at training seed 42 and used the pinned Ministral BF16 revision in the recipe. The [Modal training and evaluation job](evaluation/README.md#private-modal-pilot) is a combined launcher. [Original v0.4.1 training record](../../agent-docs/data/output-prediction-iteration.md#v04-and-v041-comparison-on-2026-12-10)

## Evaluation command

Use one evaluator for both models inside the same pinned GPU image. This uses the checked-in scoring references and the pinned public adapter. Omit the adapter flags for the base model or use `--adapter-path "$checkpoint"` for a locally reproduced adapter. Omit `--seed` to run all three frozen seeds, 17, 29, and 43. W&B is opt-in.

```bash
out=$(mktemp -d "${HALO_REPRO_SCRATCH:-/tmp}/halo-v041-eval.XXXXXX")
evaluate_v041() {
  env -u HF_TOKEN HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python -B \
    -m competition.output_prediction.evaluation.evaluate \
    --split dev --split regression \
    --dataset-manifest competition/output_prediction/splits/v0.4.1/manifest.json \
    --dataset-manifest-sha256 fe1a06f60d769f166fbce31ac5e966edfbd3c7cd439ca1f81817dc0bd7698da0 \
    "$@"
}
evaluate_v041 --predictions-dir "$out/base" > "$out/base.json" &&
evaluate_v041 --predictions-dir "$out/adapter" \
  --adapter neomatrix369/white-circle-halo-ministral-8b-output-prediction-v041 \
  --adapter-revision f47edd8bd539aaf7bf191f5fe879368168f85d8d > "$out/adapter.json"
```

The cold public-input H100 run reproduced base scores of 0/6 development and 0/8 regression and adapter scores of 6/6 and 5/8 at each seed. For scoring without a GPU, use the [CPU scorer tests](evaluation/README.md#run) or [replay the saved predictions](evaluation/README.md#replay-the-selected-v041-final). The sealed receipt covers one adapter pass at seed 17. [Public-input H100 run](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-0IIPJr9b2krRfmBG4e134W)

## Official judge rerun

The private draft records the v0.4.1 Modal training launch in `finetune.command` and the three-seed comparison in `result`. Its `finetune.eval_command` still uses the checkout's evaluator.

The official `run.command` in the [manifest](../submission.yaml) is a standalone Python heredoc. It verifies the public v0.4.1 dataset manifest and split hashes, checks the tokenizer files, then evaluates the pinned base and adapter. It imports no files from the checkout, so the base commit's missing `competition/output_prediction` package does not block the rerun. It uses only the public Halo 1.3.0 image and public Hub artifacts, with no token, install, upload, or service logging.

On an H100, one cold-cache run took 140.270 seconds (2.338 minutes) for Ministral 3 8B across 14 development and regression prompts at three seeds. An immediate warm-cache run took 71.200 seconds and returned the same scores. The check ran the command from two isolated working directories; it did not clone the full base and submission histories. [H100 command check](https://modal.com/apps/neomatrix369/main/ap-AeMGoRERvf1YXkI5W9CFkA) · [Reproduce requirements](../../AGENTS.md#the-reproduce-command) · [Post-training requirements](../../AGENTS.md#post-training-tracks)

The public fork has an `ft-mistral` branch. Final hand-in remains participant-owned: the X post and final-review decision are still pending.
