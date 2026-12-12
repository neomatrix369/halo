# Python output, precisely

An 8B model learned to predict the exact output of short Python programs. On the frozen regression set, its score moved from **0/8 to 5/8**. On a separate six-program final set, the adapter scored **0/6 in one pass**; the base was not measured there. The run is a small pilot, not a general Python interpreter. [Result conditions and evidence](#results)

Team lead: @neomatrix369. White Circle Halo Competition, `ft-mistral`.

Model: [`mistralai/Ministral-3-8B-Instruct-2512-BF16`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2), revision `fb3313d27dd71163eb24636a1845883489b542f2`. [Public dataset](https://huggingface.co/datasets/neomatrix369/white-circle-halo-output-prediction-v041/tree/090bd911b30d14b34aa3e80b91fdad362e42044b) · [Public adapter](https://huggingface.co/neomatrix369/white-circle-halo-ministral-8b-output-prediction-v041/tree/f47edd8bd539aaf7bf191f5fe879368168f85d8d)

> **The experiment in one line:** Python program -> execute five times for a stable label -> train with Halo SFT -> predict stdout -> compare characters exactly. [Data audit](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-dataset.md) · [Run record](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md)

For the short visual version, [open the four story cards](https://neomatrix369-python-output-precisely.static.hf.space/#story-cards). The methods and evidence follow below.

## What I did and why

I fine-tuned Ministral 3 8B with a LoRA adapter so that, given a short Python program, it prints the program's exact stdout inside `<answer>` tags. The task is execution prediction with exact-match scoring: a model that misses one newline or one character scores zero on that row.

I already owned Python trace puzzles from an earlier project. On the six development and eight regression rows, the unadapted base scored zero. Each label is produced by executing the program; the scorer compares strings rather than asking a judge.

The track opened December 4; Mani Sarkar committed the dataset, training and evaluation work described here between December 8 and 12. The earlier puzzles are identified as reused data, not new work. [Track opening](https://github.com/neomatrix369/halo/commit/1b816b27c4b347822ae55032312100a264a10208) · [Dataset provenance](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-dataset.md) · [Iteration history](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md)

## Method

Training is `halo launch sft` with the recipe in [`output_prediction/halo_sft/sft_lora_four_update_h100.yaml`](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/output_prediction/halo_sft/sft_lora_four_update_h100.yaml): LoRA rank 16 and alpha 32, per-device batch 3 with gradient accumulation 2, two epochs, cosine schedule from `1e-4`, no warmup, 2,048-token cap, training seed 42, BF16. On the 15 selected training rows that resolves to six optimizer updates. Training and checkpoint save took 56.4 seconds on one H100 80 GB in the Halo 1.3.0 Hopper image.

Every row is a system message, a user message with the program and the question, and an assistant answer of `<answer>…</answer>`. The same chat template renders the training rows and the evaluation prompts; a parity check in the pinned image confirmed the token sequences match. Evaluation loads the pinned base with and without the adapter in one job, decodes greedily with up to 256 new tokens at seeds 17, 29 and 43, and compares the extracted payload with the stored stdout byte for byte. A missing tag, a repeated tag or a cut-off answer counts as wrong.

The [manifest's `run.command`](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/submission.yaml) scores the base and adapter in one invocation, using pinned public inputs. The [reproduction runbook](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/output_prediction/README.md) gives the separate training and evaluation commands. The manifest command is self-contained so it also runs on the unmodified Halo base, which has no `competition/output_prediction` package. [Base-compatible rerun change](https://github.com/neomatrix369/halo/commit/fcd1962a827fc59c8ffdd90f9363ca698aefcc83)

## Data

The public dataset is [`neomatrix369/white-circle-halo-output-prediction-v041`](https://huggingface.co/datasets/neomatrix369/white-circle-halo-output-prediction-v041/tree/090bd911b30d14b34aa3e80b91fdad362e42044b) at revision `090bd911`, with 15 training, 6 development and 8 regression rows. Every label is the stdout of the program run five times in isolated CPython 3.12.16 interpreters with a timeout and a memory limit; a row is kept only when all five runs agree. Full-stdout answers drop exactly one trailing newline.

Where the rows came from:

- The 8 regression rows are from my earlier `py_bug_trace_dataset.zip`. I re-executed the ten Level 1 and 2 items three times each. Seven original labels matched. Of the three that did not, I dropped `timer-execution-order` and `thread-race-counter` because their output depends on scheduling, and I corrected `asyncio-yield-before-finish` from `True` to `False` under the default CPython event loop with a non-eager task factory. Five code-repair items had prose answers and were left out. I licensed the retained rows under the Halo License on 2026-12-08.
- The 12 retained generator rows and the 6 development rows come from a template generator (`pilot/generator.py`, version 1, seed 1729). All 24 candidates were kept.
- The authored replacement rows added in v0.2 through v0.4.1, the 12-row diagnostic panel, the 12-row confirmation panel, the 56 retention probes and the six sealed final rows were written in Devin Fusion sessions and labeled by execution. The session IDs are recorded per split, but the Fusion lead and sidekick model IDs were not retained. The data provenance therefore names Fusion without guessing its model IDs.

Overlap checks between every pair of splits compare IDs, families, a normalized AST and a token-sequence similarity with a 0.85 threshold, after masking literals and comments. Every check returned zero flags. For v0.4.1 the highest train-to-development similarity was 0.7285 and train-to-regression 0.5670. One diagnostic draft was replaced by hand after review because it resembled a regression template. The check does not rule out semantic duplicates.

## Results

Each count is identical at seeds 17, 29 and 43, so the spread is zero. Both models ran in the same H100 job with the same rows and settings.

<p class="mobile-table-hint results-table-hint">On a narrow screen, scroll the table sideways to compare the scores.</p>

| Split | Rows | Pinned base | v0.4.1 adapter |
| --- | ---: | ---: | ---: |
| Development (used for candidate selection) | 6 | 0 | 6 |
| Regression | 8 | 0 | 5 |
| Original diagnostics (fresh, frozen before inference) | 12 | 0 | 4 |
| Independent confirmation panel | 12 | not scored | 3 |
| Base-correct retention | 22 | 22 | 22 |
| Sealed final, one pass at seed 17 | 6 | not scored | 0 |

The headline number in the [manifest](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/submission.yaml) is regression: 0/8 to 5/8 (0.625). The three remaining misses are `late-binding-closure`, `string-lexicographic-max` and `wrong-base-case`. The retention set holds the 22 of 56 hand-labeled probes that the base got right at all three seeds, frozen before the adapter was scored; the adapter kept all 22. The confirmation and sealed rows have no matched base score, so neither is evidence of improvement over the base. [Saved result](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/output_prediction/evaluation/v0.4.1-final-result.json) · [Run ledger](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/PROGRESS.md)

A fresh H100 run on 2026-12-10 downloaded the base, dataset and adapter from the public Hub without a token and reproduced the development and regression counts at all three seeds. The sealed final was scored once and is reported as measured: 0 of 6.

The public adapter is [`neomatrix369/white-circle-halo-ministral-8b-output-prediction-v041`](https://huggingface.co/neomatrix369/white-circle-halo-ministral-8b-output-prediction-v041/tree/f47edd8bd539aaf7bf191f5fe879368168f85d8d) at revision `f47edd8b`.

## What the error analysis changed

The first candidate (v0.1, 12 rows, four updates) scored 4 of 6 on development and 3 of 8 on regression. Reading the 14 completions showed that four of the six development gains were formatting: the base printed the right lines with extra newlines inside the tags, and the adapter removed them. The two misses were real: one completion stopped before the final yield, and one printed the offset instead of the input plus the offset. So the next change was to the data only. I replaced four redundant training rows with examples of generator exception recovery and iterator exhaustion, kept the base, recipe, seed, prompt and scorer fixed, and reran. v0.2 used shorter question wording in the new rows and gained nothing on development; v0.3 used the exact v0.1 wording and reached 6 of 6 development and 4 of 8 regression. That comparison is why the question wording is now held constant across every row.

The four regression misses left by v0.3 named the next rows: iterator exhaustion, closure binding, lexicographic ordering and recursion. v0.4 added four such rows and removed one asyncio row; it gained two regression cases and lost one regression case and one development case, so I rejected it. v0.4.1 restored the asyncio row and dropped the recursion example. It kept every v0.3 pass, gained `generator-exhaustion`, and passed one lexical-ordering diagnostic. That is the selected adapter.

## The versions we tried

The version number identifies a frozen training dataset and, where trained, a separate LoRA adapter. Later versions were experiments; v0.4.1 remains the selected public release. The comparison panels changed between experiments, so a score on one fresh panel cannot be compared directly with a score on another. [Version and revision record](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#private-hugging-face-versions)

<p class="mobile-table-hint">On a narrow screen, scroll the table sideways to read the version outcomes.</p>

| Version | Change | Recorded outcome |
| --- | --- | --- |
| [v0.4.2](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/output_prediction/evaluation/v0.4.2-comparison.json) | Four added full-stdout programs; 19 training rows | Historical regression 5/8, original diagnostic 3/12; no promotion |
| [v0.4.3](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/output_prediction/evaluation/v0.4.3-comparison.json) | Replace one training row with recursion; 15 rows | Historical regression 5/8, original diagnostic 3/12, fresh full stdout 0/12; no promotion |
| [v0.4.4](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-v0.4.4.md#matched-results) | Add recursion, closure, ordering and iterator rows; 30 rows | Historical regression 4/8, fresh blind diagnostic 0/12; no promotion |
| v0.4.5 | Private matched training release; dataset `d436d8b`, adapter `12b9e95` | W&B means: dev 1.000, regression 0.500, diagnostic 0.3203125; no checked-in selection verdict |
| v0.4.6 | Private matched training release; dataset `bde620d`, adapter `aae8079` | W&B means: dev 1.000, regression 0.625, diagnostic 0.3437500; no checked-in selection verdict |
| v0.4.7 | Private matched training release; dataset `ecd078b`, adapter `a4fd7d6` | W&B means: dev 1.000, regression 0.625, diagnostic 0.3671875; no checked-in selection verdict |
| [v0.4.8](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#v048-and-v049-execution-state-comparison-on-2026-12-10) | Answer-only training with execution-state drills; 30 rows | Fresh targeted 0/12, protected historical 19/20; no promotion |
| [v0.4.9](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#v048-and-v049-execution-state-comparison-on-2026-12-10) | Same drills plus auxiliary trace loss; 30 rows | Fresh targeted 0/12, protected historical 17/20; no promotion |
| [v0.4.10](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#final-answer-only-data-comparison-v0410-and-v0411) | Answer-only control for the paired-data test; 30 rows | Fresh targeted 1/12, protected historical 19/20; no promotion |
| [v0.4.11](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#final-answer-only-data-comparison-v0410-and-v0411) | Replace six drills with three paired exercises; 30 rows | Fresh targeted 2/12, protected historical 19/20; no promotion |

The v0.4.2 and v0.4.3 adapters remain on the private Modal Volume. Versions v0.4.4 through v0.4.11 have pinned dataset and model commits in the [version record](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#private-hugging-face-versions); those Hub repositories require collaborator access. The v0.4.8 and v0.4.9 fresh panel differs from the v0.4.10 and v0.4.11 panel. On that final panel, v0.4.1 scored 1/12 fresh and 20/20 protected; v0.4.11 gained one fresh pass but lost one protected pass. The trace arm lost three protected passes on its own panel. Neither displaced v0.4.1 under the recorded gates.

I accepted a small training set. Fifteen rows and six updates make the comparison cheap to repeat, but the zero on the sealed final shows this run has not established transfer to six new programs. [Candidate comparisons](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md)

## Runtime and cost

All GPU work ran on one NVIDIA H100 80 GB HBM3 on Modal in the pinned image `public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5` (Halo 1.3.0, torch 2.11.0+cu130, Transformers 5.24.1, PEFT 0.22.0). Costs are Modal-metered before credits.

<p class="mobile-table-hint">On a narrow screen, scroll the table sideways to see the job costs.</p>

| Job | Wall time | Cost |
| --- | ---: | ---: |
| v0.4.1 training, save and development/regression scoring | 128.8 s, of which 56.4 s training and save | $0.1770 |
| v0.4.1 diagnostics | | $0.1301 |
| v0.4.1 retention | | $0.1322 |
| v0.4.1 sealed final, one pass | | $0.0965 |
| Fresh-H100 reproduction with saved adapter | 168.6 s | $0.23268237 |
| Tokenless public-input rerun with cold downloads | 2 min 52 s, of which 60.5 s base download | $0.23105078 |
| Judge `run.command` H100 check (one app object) | 140.270 s cold; 71.200 s warm | $0.30297903 |

The Dec 12 Modal billing snapshot covers every resource row in `main` and `white-circle-halo-hackathon` from Dec 1 through the snapshot (end exclusive Dec 13): **$19.86694513** across 151 app objects and 508 resource rows. `main` totals $2.94367955 and `white-circle-halo-hackathon` $16.92326558. By resource, H100 totals $17.87849153, CPU $0.84463806, memory $1.05593298, and network egress $0.08788256. The scope includes the five `modal shell` apps and the `agentvetter-scan` app because they ran in the project environments during this period; task-level mapping is not available for every app. These are Modal-metered charges before credits, not a final invoice. The [itemized app IDs, W&B cross-check, resource totals, query window, and limitations](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/modal-cost-reconciliation-2026-12-12.md) document the evidence. The two reproduction costs and judge-command check above are already included in this total.

## Limitations

- The sealed final scored 0 of 6 in one adapter pass at seed 17, with no matched base measurement on those rows. The gain is on the selection sets and a 12-row diagnostic panel, and it did not transfer to six new programs.
- On the independent confirmation panel v0.4.1 tied v0.3 at 3 of 12, so the lexical-ordering gain seen on the original diagnostics did not recur.
- Fifteen training rows is a pilot. Development holds only two generator families, and 21 of the 22 retention probes are first-line answers, so full-stdout retention rests on one row.
- The overlap check is syntactic and cannot find semantic duplicates.
- The official `run.command` is a self-contained evaluator that pins the public dataset, base model, and adapter. It imports no checkout files, so it runs even though the unmodified Halo base at `base_commit` has no `competition/output_prediction` package.

## How to reproduce

The exact base-and-adapter rerun is [`run.command` in the submission manifest](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/submission.yaml). In the Halo 1.3.0 Hopper image on one H100, run that command from section 2 as written: it downloads the pinned public dataset, base and adapter, validates their inputs, and prints per-seed scores. Its [cold H100 check](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/PROGRESS.md) took 140.270 seconds. Repository evidence links on this page point to the public fork's `ft-mistral` branch. The model and dataset links above are public.

For a separate checkout-local evaluation after the fork is available, this scores the base:

```bash
env -u HF_TOKEN HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
  python -m competition.output_prediction.evaluation.evaluate \
  --split dev --split regression \
  --dataset-manifest competition/output_prediction/splits/v0.4.1/manifest.json \
  --dataset-manifest-sha256 fe1a06f60d769f166fbce31ac5e966edfbd3c7cd439ca1f81817dc0bd7698da0
```

Add these two arguments to that checkout-local command to score the adapter:

```bash
--adapter neomatrix369/white-circle-halo-ministral-8b-output-prediction-v041 \
--adapter-revision f47edd8bd539aaf7bf191f5fe879368168f85d8d
```

The training command, the CPU rebuild of all 29 labels and the saved-prediction replay are in [`output_prediction/README.md`](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/output_prediction/README.md). A clean checkout rebuilt the manifest, the three split files and the 15-row SFT conversion byte for byte, apart from the interpreter build string on three re-executed rows.

## Third-party materials

- `mistralai/Ministral-3-8B-Instruct-2512-BF16`, revision `fb3313d27dd71163eb24636a1845883489b542f2`, Apache-2.0.
- Halo 1.3.0 in image `hopper-1.3.0`, digest `sha256:aaeab65b…`, and the `competition` branch at `base_commit` `2e91de0e3aab1387d608845ecc3ec119c7924775`.
- The regression rows reuse my earlier Python bug-trace evaluation data. The related public rollout datasets are listed in the submission description. They are my own datasets, so `builds_on` is empty; that field lists other people's published work.
- Coding agents: Devin Fusion for earlier row authorship. The recorded disclosure audit used Devin with GPT-6 Luna Medium Thinking and four child research agents whose exact routed model IDs are unavailable. Devin with GPT-6 Sol Medium Thinking prepared this Space and checked the public page. No trajectory files are included. [Recorded disclosure](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/submission.yaml)

## Platforms used

Modal ran every GPU job: workspace `neomatrix369`, environments `main` until 2026-12-09 and `white-circle-halo-hackathon` after, one H100 per job, image builder 2025.06, Volume `halo-runs` for checkpoints and reports. Hugging Face Hub hosts the pinned public [dataset](https://huggingface.co/datasets/neomatrix369/white-circle-halo-output-prediction-v041/tree/090bd911b30d14b34aa3e80b91fdad362e42044b) and [adapter](https://huggingface.co/neomatrix369/white-circle-halo-ministral-8b-output-prediction-v041/tree/f47edd8bd539aaf7bf191f5fe879368168f85d8d). Weights & Biases was disabled on the recorded GPU runs; a later private reconciliation now has 229 records, including 151 app-billing records covering all 151 Modal app objects in scope. The [itemized cost register](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/modal-cost-reconciliation-2026-12-12.md) links those records; Modal billing remains the cost source of truth. This submission enters the `modal` best-use track. [Modal usage record](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/submission.yaml)

## Links

- Writeup address: [Python output, precisely](https://huggingface.co/spaces/neomatrix369/python-output-precisely)
- Post on X: not published; the [`finetune.post` field](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/submission.yaml) remains empty.
- Public-fork branch: `ft-mistral`
