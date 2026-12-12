# Teaching Ministral 3 8B to predict Python output with Halo SFT

**Private draft. Not published.** This is the text for the public writeup on a HuggingFace Space or Lovable. Every number here comes from a run recorded in [the run ledger](../agent-docs/PROGRESS.md) or [the iteration record](../agent-docs/data/output-prediction-iteration.md), and the manifest [`submission.yaml`](submission.yaml) holds the same numbers. `<HUMAN INTERVENTION ONLY>` [Review the claims, complete the marked fields, and approve publication.]

Team lead: @neomatrix369

Track: `ft-mistral`. Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16` at revision `fb3313d27dd71163eb24636a1845883489b542f2`.

## What I did and why

I fine-tuned Ministral 3 8B with a LoRA adapter so that, given a short Python program, it prints the program's exact stdout inside `<answer>` tags. The task is execution prediction with exact-match scoring: a model that misses one newline or one character scores zero on that row.

I picked this task because I already owned a small set of Python trace puzzles from an earlier project (`py_bug_trace_dataset.zip`), and because the unadapted base scored 0 of 14 on my development and regression rows. A task where the base fails every row, where every label is produced by running the program, and where the scorer is a string comparison leaves no room for a judgment call in the score. The method is ordinary Halo SFT on one H100, so the whole loop of train, score and decide fits inside three minutes of GPU time per candidate.

## Method

Training is `halo launch sft` with the recipe in [`output_prediction/halo_sft/sft_lora_four_update_h100.yaml`](output_prediction/halo_sft/sft_lora_four_update_h100.yaml): LoRA rank 16 and alpha 32, per-device batch 3 with gradient accumulation 2, two epochs, cosine schedule from `1e-4`, no warmup, 2,048-token cap, training seed 42, BF16. On the 15 selected training rows that resolves to six optimizer updates. Training and checkpoint save took 56.4 seconds on one H100 80 GB in the Halo 1.3.0 Hopper image.

Every row is a system message, a user message with the program and the question, and an assistant answer of `<answer>…</answer>`. The same chat template renders the training rows and the evaluation prompts; a parity check in the pinned image confirmed the token sequences match. Evaluation loads the pinned base with and without the adapter in one job, decodes greedily with up to 256 new tokens at seeds 17, 29 and 43, and compares the extracted payload with the stored stdout byte for byte. A missing tag, a repeated tag or a cut-off answer counts as wrong.

The one command that scores either model is `finetune.eval_command` in the manifest; adding `--adapter` and `--adapter-revision` scores the adapter. The [private runbook](output_prediction/README.md) has the full training and evaluation commands.

## Data

The public dataset is [`neomatrix369/white-circle-halo-output-prediction-v041`](https://huggingface.co/datasets/neomatrix369/white-circle-halo-output-prediction-v041/tree/090bd911b30d14b34aa3e80b91fdad362e42044b) at revision `090bd911`, with 15 training, 6 development and 8 regression rows. Every label is the stdout of the program run five times in isolated CPython 3.12.16 interpreters with a timeout and a memory limit; a row is kept only when all five runs agree. Full-stdout answers drop exactly one trailing newline.

Where the rows came from:

- The 8 regression rows are from my earlier `py_bug_trace_dataset.zip`. I re-executed the ten Level 1 and 2 items three times each. Seven original labels matched. Of the three that did not, I dropped `timer-execution-order` and `thread-race-counter` because their output depends on scheduling, and I corrected `asyncio-yield-before-finish` from `True` to `False` under the default CPython event loop with a non-eager task factory. Five code-repair items had prose answers and were left out. I licensed the retained rows under the Halo License on 2026-12-08.
- The 12 retained generator rows and the 6 development rows come from a template generator (`pilot/generator.py`, version 1, seed 1729). All 24 candidates were kept.
- The authored replacement rows added in v0.2 through v0.4.1, the 12-row diagnostic panel, the 12-row confirmation panel, the 56 retention probes and the six sealed final rows were written in Devin Fusion sessions and labeled by execution. The session IDs are recorded per split, but the Fusion lead and sidekick model IDs were not retained. The data provenance therefore names Fusion without guessing its model IDs.

Overlap checks between every pair of splits compare IDs, families, a normalized AST and a token-sequence similarity with a 0.85 threshold, after masking literals and comments. Every check returned zero flags. For v0.4.1 the highest train-to-development similarity was 0.7285 and train-to-regression 0.5670. One diagnostic draft was replaced by hand after review because it resembled a regression template. The check does not rule out semantic duplicates.

## Results

Each count is identical at seeds 17, 29 and 43, so the spread is zero. Both models ran in the same H100 job with the same rows and settings.

| Split | Rows | Pinned base | v0.4.1 adapter |
| --- | ---: | ---: | ---: |
| Development (used for candidate selection) | 6 | 0 | 6 |
| Regression | 8 | 0 | 5 |
| Original diagnostics (fresh, frozen before inference) | 12 | 0 | 4 |
| Independent confirmation panel | 12 | not scored | 3 |
| Base-correct retention | 22 | 22 | 22 |
| Sealed final, one pass at seed 17 | 6 | not scored | 0 |

The headline number in the manifest is regression: 0 of 8 to 5 of 8, a fraction of 0.625. The three remaining regression misses are `late-binding-closure`, `string-lexicographic-max` and `wrong-base-case`. The retention set holds the 22 of 56 hand-labeled probes that the base got right at all three seeds, frozen before the adapter was scored; the adapter kept all 22.

A fresh H100 run on 2026-12-10 downloaded the base, dataset and adapter from the public Hub without a token and reproduced the development and regression counts at all three seeds. The sealed final was scored once and is reported as measured: 0 of 6.

The public adapter is [`neomatrix369/white-circle-halo-ministral-8b-output-prediction-v041`](https://huggingface.co/neomatrix369/white-circle-halo-ministral-8b-output-prediction-v041/tree/f47edd8bd539aaf7bf191f5fe879368168f85d8d) at revision `f47edd8b`.

## What the error analysis changed

The first candidate (v0.1, 12 rows, four updates) scored 4 of 6 on development and 3 of 8 on regression. Reading the 14 completions showed that four of the six development gains were formatting: the base printed the right lines with extra newlines inside the tags, and the adapter removed them. The two misses were real: one completion stopped before the final yield, and one printed the offset instead of the input plus the offset. So the next change was to the data only. I replaced four redundant training rows with examples of generator exception recovery and iterator exhaustion, kept the base, recipe, seed, prompt and scorer fixed, and reran. v0.2 used shorter question wording in the new rows and gained nothing on development; v0.3 used the exact v0.1 wording and reached 6 of 6 development and 4 of 8 regression. That comparison is why the question wording is now held constant across every row.

The four regression misses left by v0.3 named the next rows: iterator exhaustion, closure binding, lexicographic ordering and recursion. v0.4 added four such rows and removed one asyncio row; it gained two regression cases and lost one regression case and one development case, so I rejected it. v0.4.1 restored the asyncio row and dropped the recursion example. It kept every v0.3 pass, gained `generator-exhaustion`, and passed one lexical-ordering diagnostic. That is the selected adapter.

Seven later challengers (v0.4.2 through v0.4.11) tried more rows, a recursion row, paired execution-state drills, and an auxiliary trace target. Each had a gate written down before the run: improve on the fresh panel at every seed, keep every historical pass and keep 22 of 22 retention. None passed. The trace variant lost three protected passes, and two 30-row arms printed `12, 0` for a tuple whose correct output is `(12, 0)`. v0.4.1 stayed selected because no challenger beat it under a gate set in advance.

The trade-off I accepted is scale. Fifteen rows and six updates make the comparison between base and adapter clean and cheap to repeat, and they are also why the adapter does not transfer to six new programs in the sealed final.

## Runtime and cost

All GPU work ran on one NVIDIA H100 80 GB HBM3 on Modal in the pinned image `public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5` (Halo 1.3.0, torch 2.11.0+cu130, Transformers 5.24.1, PEFT 0.22.0). Costs are Modal-metered before credits.

| Job | Wall time | Cost |
| --- | ---: | ---: |
| v0.4.1 training, save and development/regression scoring | 128.8 s, of which 56.4 s training and save | $0.1770 |
| v0.4.1 diagnostics | | $0.1301 |
| v0.4.1 retention | | $0.1322 |
| v0.4.1 sealed final, one pass | | $0.0965 |
| Fresh-H100 reproduction with saved adapter | 168.6 s | not recorded |
| Tokenless public-input rerun with cold downloads | 2 min 52 s, of which 60.5 s base download | not recorded |

The ledger records no grand total for the project. Adding every itemized Modal cost in the ledger gives about $5 across smoke runs, baselines, eleven candidates and their evaluations; several evaluation and reproduction apps have no recorded cost, so the true total is higher.

## Limitations

- The sealed final scored 0 of 6 in one adapter pass at seed 17, with no matched base measurement on those rows. The gain is on the selection sets and a 12-row diagnostic panel, and it did not transfer to six new programs.
- On the independent confirmation panel v0.4.1 tied v0.3 at 3 of 12, so the lexical-ordering gain seen on the original diagnostics did not recur.
- Fifteen training rows is a pilot. Development holds only two generator families, and 21 of the 22 retention probes are first-line answers, so full-stdout retention rests on one row.
- The overlap check is syntactic and cannot find semantic duplicates.
- The official `run.command` is a self-contained evaluator that pins the public dataset, base model, and adapter. It imports no checkout files, so it runs even though the unmodified Halo base at `base_commit` has no `competition/output_prediction` package.

## How to reproduce

From the public fork branch `ft-mistral` inside the pinned Hopper image on one H100, this scores the base:

```bash
env -u HF_TOKEN HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
  python -m competition.output_prediction.evaluation.evaluate \
  --split dev --split regression \
  --dataset-manifest competition/output_prediction/splits/v0.4.1/manifest.json \
  --dataset-manifest-sha256 fe1a06f60d769f166fbce31ac5e966edfbd3c7cd439ca1f81817dc0bd7698da0
```

Add these two arguments to score the adapter:

```bash
--adapter neomatrix369/white-circle-halo-ministral-8b-output-prediction-v041 \
--adapter-revision f47edd8bd539aaf7bf191f5fe879368168f85d8d
```

The training command, the CPU rebuild of all 29 labels and the saved-prediction replay are in [`output_prediction/README.md`](output_prediction/README.md). A clean checkout rebuilt the manifest, the three split files and the 15-row SFT conversion byte for byte, apart from the interpreter build string on three re-executed rows.

## Third-party materials

- `mistralai/Ministral-3-8B-Instruct-2512-BF16`, revision `fb3313d27dd71163eb24636a1845883489b542f2`, Apache-2.0.
- Halo 1.3.0 in image `hopper-1.3.0`, digest `sha256:aaeab65b…`, and the `competition` branch at `base_commit` `2e91de0e3aab1387d608845ecc3ec119c7924775`.
- The regression rows reuse my earlier Python bug-trace evaluation data. The related public rollout datasets are listed in the submission description. They are my own datasets, so `builds_on` is empty; that field lists other people's published work.
- Coding agents: Devin Fusion for earlier row authorship. This disclosure audit also used Devin with GPT-6 Luna Medium Thinking and four child research agents whose exact routed model IDs are unavailable. No trajectory files are included.

## Platforms used

Modal ran every GPU job: workspace `neomatrix369`, environments `main` until 2026-12-09 and `white-circle-halo-hackathon` after, one H100 per job, image builder 2025.06, Volume `halo-runs` for checkpoints and reports. Hugging Face Hub holds the public dataset and adapter and the private staging history. Weights & Biases was disabled on the recorded GPU runs. This submission enters the `modal` best-use track.

## Links

- Writeup address: `<HUMAN INTERVENTION ONLY>` [Paste the public Space or Lovable URL after publication.] (goes in `writeup`)
- Post on X: `<HUMAN INTERVENTION ONLY>` [Paste the public status URL; it should link to this writeup.] (goes in `finetune.post`)
- Public-fork branch: `ft-mistral`
