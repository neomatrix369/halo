# Python output, <span class="headline-word"><span>precisely</span></span>

**<span class="headline-score">0% → 62.5%</span> exact-match accuracy after fine-tuning.** On the same eight regression programs, the base model scored 0/8 before fine-tuning and the selected **v0.4.1** adapter scored 5/8 after.

In this small pilot, I fine-tuned an 8B model to predict the exact output of short Python programs. In one sealed pass on six new programs, the adapter scored **0/6 (0%)**. [See the results](#results) · [Reproduce the regression score](#how-to-reproduce)

Team lead: [@neomatrix369](https://github.com/neomatrix369/halo/tree/ft-mistral). [White Circle Halo Competition](https://whitecircle.com/halo), `ft-mistral`.

Model: [`mistralai/Ministral-3-8B-Instruct-2512-BF16`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2), revision `fb3313d27dd71163eb24636a1845883489b542f2`. [Public dataset](https://huggingface.co/datasets/neomatrix369/white-circle-halo-output-prediction-v041/tree/090bd911b30d14b34aa3e80b91fdad362e42044b) · [Public adapter](https://huggingface.co/neomatrix369/white-circle-halo-ministral-8b-output-prediction-v041/tree/f47edd8bd539aaf7bf191f5fe879368168f85d8d)

<!-- platform-credits -->
<!-- space-workflow -->

<section class="experiment-flow" aria-labelledby="experiment-flow-title">
  <p class="flow-title" id="experiment-flow-title">How the experiment worked</p>
  <ol class="flow-steps" role="list">
    <li>Collect Python programs</li>
    <li>Verify outputs and freeze splits</li>
    <li>Fine-tune on verified examples</li>
    <li>Compare base and adapter scores</li>
    <li>Release and reproduce v0.4.1</li>
  </ol>
  <p class="flow-sources"><a href="#training-workflow">Training and evaluation workflow</a> · <a href="https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-dataset.md">Data audit</a> · <a href="https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md">Run record</a></p>
</section>

[Read the four story cards](https://neomatrix369-python-output-precisely.static.hf.space/#story-cards) or see [why I kept v0.4.1 after testing through v0.4.11](#the-versions-we-tried).

## What I did and why

Given a short Python program, could Ministral 3 8B predict exactly what it would print? I tested that with a LoRA adapter and asked the model to put **standard output (stdout)** inside `<answer>` tags. An extra character or newline inside the tags makes the prediction wrong. [Scoring and replay instructions](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/output_prediction/evaluation/README.md)

**From stdout to execution tracing.** Exact stdout prediction is a first step toward teaching models to trace execution. I fine-tuned the model on short Python programs paired with output verified in CPython, then scored each prediction by exact match. The longer-term goal is for models to follow unfamiliar code step by step, predicting which branches run and how variable values change along the way.

I started with Python trace puzzles from an earlier project. The base model got none of the six development or eight regression cases exactly right, which gave me a baseline for testing the adapter. [Base and adapter comparison](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/output_prediction/evaluation/v0.4-comparison.json)

The track opened December 4. I committed the dataset, training and evaluation work between December 8 and 12 and documented which puzzles came from the earlier project. [Track opening](https://github.com/neomatrix369/halo/commit/1b816b27c4b347822ae55032312100a264a10208) · [Dataset provenance](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-dataset.md) · [Iteration history](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md)

## Method

<figure class="training-workflow" id="training-workflow">
  <figcaption>How v0.4.1 was trained, evaluated, and reproduced</figcaption>
  <ol class="workflow-stages" role="list">
    <li class="workflow-node workflow-shared">
      <strong>Verify labels and freeze the dataset</strong>
      <span>Run each program five times in isolated CPython, then check the splits for overlap.</span>
    </li>
    <li class="workflow-branches">
      <div class="workflow-node">
        <strong>Training · 15 examples</strong>
        <span>Format prompt-and-answer pairs. Train with <a href="https://whitecircle.com/halo">Halo SFT</a> on one <a href="https://x.com/modal">Modal</a> H100 and save the LoRA adapter.</span>
      </div>
      <div class="workflow-node">
        <strong>Evaluation · 6 dev + 8 regression</strong>
        <span>Use the same frozen programs, prompt tokens, and greedy decoding settings for both models.</span>
      </div>
    </li>
    <li class="workflow-node workflow-shared workflow-score">
      <strong>Score the pinned base and saved adapter</strong>
      <span>Compare predicted stdout with the verified output using exact match. Regression went from 0/8 to 5/8.</span>
    </li>
  </ol>
  <dl class="workflow-followup">
    <div><dt><a href="#what-the-error-analysis-changed">Iterate and select</a></dt><dd>Revise examples based on misses. Keep v0.4.1 after checking fresh gains and protected passes.</dd></div>
    <div><dt><a href="#results">Check the sealed set</a></dt><dd>One separate adapter-only pass scored 0/6 at seed 17.</dd></div>
    <div><dt><a href="#how-to-reproduce">Publish and reproduce</a></dt><dd>Pin the dataset and adapter on <a href="https://huggingface.co/">Hugging Face</a>. Rerun the matched evaluation without a token.</dd></div>
  </dl>
</figure>

I trained v0.4.1 with `halo launch sft` on 15 examples for two epochs, using **training seed 42**. The BF16 recipe used LoRA rank 16 and alpha 32, a per-device batch size of 3 with gradient accumulation of 2, and a cosine schedule starting at `1e-4` with no warmup. It capped sequences at 2,048 tokens. Six optimizer updates and the checkpoint save took 56.4 seconds on one 80 GB H100 in the [Halo 1.3.0](https://whitecircle.com/halo) Hopper image. [Training recipe](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/output_prediction/halo_sft/sft_lora_four_update_h100.yaml) · [Run and timing record](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#v04-and-v041-comparison-on-2026-12-10)

**Prediction without tools.** The model receives the Python program, the question, and the required `<answer>` format. It has no interpreter, external tools, or supplied skills. It relies on its learned weights and biases to predict stdout.

A check in the pinned image confirmed that [Halo](https://whitecircle.com/halo) and the evaluator produced the same prompt tokens. The official rerun loads the base and adapter in one job and uses greedy decoding with up to 256 new tokens. The scorer compares the text inside the tags character for character with the CPython-verified reference. Missing or repeated tags and truncated answers count as wrong. [Evaluator and scoring contract](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/output_prediction/evaluation/README.md)

The [manifest's `run.command`](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/submission.yaml) scores the base and adapter in one invocation, using pinned public inputs. The [reproduction runbook](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/output_prediction/README.md) gives the separate training and evaluation commands. The manifest command is self-contained so it also runs on the unmodified [Halo](https://whitecircle.com/halo) base, which has no `competition/output_prediction` package. [Base-compatible rerun change](https://github.com/neomatrix369/halo/commit/fcd1962a827fc59c8ffdd90f9363ca698aefcc83)

## Data

The public dataset is [`neomatrix369/white-circle-halo-output-prediction-v041`](https://huggingface.co/datasets/neomatrix369/white-circle-halo-output-prediction-v041/tree/090bd911b30d14b34aa3e80b91fdad362e42044b) at revision `090bd911`, with **15 training, 6 development and 8 regression rows**. I ran each program five times in isolated CPython 3.12.16 processes with time and memory limits, and kept it when all five runs agreed. The full-output reference omits one trailing newline. [Dataset audit and label procedure](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-dataset.md)

Where the rows came from:

- The 8 regression rows are from my earlier `py_bug_trace_dataset.zip`. I re-executed the ten Level 1 and 2 items three times each. Seven original labels matched. Of the three that did not, I dropped `timer-execution-order` and `thread-race-counter` because their output depends on scheduling, and I corrected `asyncio-yield-before-finish` from `True` to `False` under the default CPython event loop with a non-eager task factory. Five code-repair items had prose answers and were left out. I licensed the retained rows under the [Halo License](https://github.com/neomatrix369/halo/blob/ft-mistral/LICENSE) on 2026-12-08.
- The template generator (`pilot/generator.py`, version 1, seed 1729) produced 24 verified programs for v0.1, split into 12 training, 6 development and 6 initial holdout rows. v0.4.1 kept eight of those training rows and all six development rows.
- The authored replacement rows added in v0.2 through v0.4.1, the 12-row diagnostic panel, the 12-row confirmation panel, the 56 retention probes and the six sealed final rows were written in [Devin Fusion](https://devin.ai/) sessions and labeled by execution. The session IDs are recorded per split, but the Fusion lead and sidekick model IDs were not retained. The data provenance therefore names Fusion without guessing its model IDs.

Overlap checks between every pair of splits compare IDs, families, a normalized AST and a token-sequence similarity with a 0.85 threshold, after masking literals and comments. Every check returned zero flags. For v0.4.1 the highest train-to-development similarity was 0.7285 and train-to-regression 0.5670. One diagnostic draft was replaced by hand after review because it resembled a regression template. The check does not rule out semantic duplicates.

## Results

The submitted comparison used the same development and regression cases and settings for the base model and v0.4.1. The scores were identical across greedy evaluation seeds **17, 29 and 43**. Separate jobs scored the other panels. The sealed final ran once, at seed **17**. [Submission manifest](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/submission.yaml) · [Matched results](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#v04-and-v041-comparison-on-2026-12-10) · [Sealed result](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/output_prediction/evaluation/v0.4.1-final-result.json)

<p class="mobile-table-hint results-table-hint">On a narrow screen, scroll the table sideways to compare the scores.</p>

| Split | Base model (before fine-tuning) | v0.4.1 adapter (after fine-tuning) | Change on the same cases |
| --- | ---: | ---: | --- |
| Development (used to select the adapter) | 0/6 (0%) | 6/6 (100%) | <strong class="score-gain">Gain +100 pp</strong> |
| Regression (headline result) | 0/8 (0%) | 5/8 (62.5%) | <strong class="score-gain">Gain +62.5 pp</strong> |
| Original diagnostics | 0/12 (0%) | 4/12 (33.3%) | <strong class="score-gain">Gain +33.3 pp</strong> |
| Independent confirmation (original run) | No base run | 3/12 (25%) | v0.3 also scored 3/12 |
| Base-correct retention | 22/22 (100%) | 22/22 (100%) | All 22 passes kept |
| **Sealed final** (one pass) | No base run | **0/6 (0%)** | No matched comparison |

Scores are the share of cases with an exact match. I calculated percentage-point changes (pp) from the exact counts before rounding. The three regression misses were `late-binding-closure`, `string-lexicographic-max` and `wrong-base-case`. For retention, I froze the 22 of 56 probes the base had passed at every seed, then scored the adapter on those same probes. [Case-level comparison](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/output_prediction/evaluation/v0.4-comparison.json) · [Retention record](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/output_prediction/splits/retention-v0.1/result.json)

The original confirmation run compared v0.3 with v0.4.1 at seeds 17, 29 and 43. Both passed the same 3/12 cases. The matched v0.4.4 study later scored the base at 2/12 (16.7%) and replayed v0.4.1 at 3/12 (25%), a gain of 8.3 pp in that study. The sealed final had only the single v0.4.1 pass. [Confirmation replay](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/output_prediction/splits/diagnostic-confirmation-v0.1/result.json) · [Later base measurement](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-v0.4.4.md#matched-results)

A fresh H100 run reproduced the development and regression scores for the base and adapter at all three seeds using public [Hugging Face Hub](https://huggingface.co/) inputs without a token. [H100 reproduction record](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/PROGRESS.md#v041-reproduction-and-public-hub-release-on-2026-12-10)

The public adapter is [`neomatrix369/white-circle-halo-ministral-8b-output-prediction-v041`](https://huggingface.co/neomatrix369/white-circle-halo-ministral-8b-output-prediction-v041/tree/f47edd8bd539aaf7bf191f5fe879368168f85d8d) at revision `f47edd8b`.

## What the error analysis changed

The base model and the five early adapters were scored on the same six development and eight regression programs. On regression, the first adapter, v0.1, scored **3/8 (37.5%)** and the selected v0.4.1 scored **5/8 (62.5%)**. Two more exact matches out of eight raised the score by **25 percentage points**. [v0.1–v0.3 comparison](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#v03-controlled-run-and-route-decision) · [v0.4 and v0.4.1 comparison](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#v04-and-v041-comparison-on-2026-12-10)

<p class="mobile-table-hint early-scores-hint">On a narrow screen, scroll the table sideways to compare the scores.</p>

| Model | Development | Regression |
| --- | ---: | ---: |
| Base model | 0/6 (0%) | 0/8 (0%) |
| v0.1 | 4/6 (66.7%) | 3/8 (37.5%) |
| v0.2 | 4/6 (66.7%) | 4/8 (50%) |
| v0.3 | 6/6 (100%) | 4/8 (50%) |
| v0.4 | 5/6 (83.3%) | 5/8 (62.5%) |
| **v0.4.1** (selected) | 6/6 (100%) | 5/8 (62.5%) |

1. **v0.1 exposed formatting errors.** With 12 examples and four updates, all four development wins came from removing extra newlines around otherwise correct output. The two remaining errors involved a missing final `yield` and an incorrect offset calculation. [First error review](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/PROGRESS.md#v01-candidate-error-review-and-decision-on-2026-12-09)
2. **v0.2 and v0.3 tested the examples and question wording.** I replaced four redundant examples with generator recovery and iterator exhaustion cases. v0.2 shortened the question in the new rows. v0.3 restored the original wording and gained two development passes (<strong class="score-gain">gain +33.3 pp</strong>), with regression unchanged. I kept the original wording from then on.
3. **v0.4 and v0.4.1 targeted specific misses.** v0.4 added four examples on iterator exhaustion, closure binding, string ordering and recursion, and dropped one asyncio example. It gained two regression passes and lost one, and it lost a development pass (<strong class="score-loss">loss −16.7 pp</strong>). v0.4.1 restored the asyncio example and removed the recursion example. It kept every v0.3 pass, added the iterator exhaustion case on regression and one original diagnostic pass, then advanced to the sealed test.

These training runs (v0.1, v0.2, v0.3, v0.4 and v0.4.1) used seed **42**. Each reported development and regression comparison used evaluation seeds **17, 29 and 43**. v0.3 and v0.4.1 each scored a separate sealed six-program set once at seed **17**, and each scored **0/6 (0%)**. [v0.3 sealed result](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#v03-retention-and-final-evaluation) · [v0.4.1 sealed result](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#v041-sealed-final)

## The versions we tried

I tested ten further versions after v0.4.1. The last one, **v0.4.11**, went from 1/12 (8.3%) to 2/12 (16.7%) on the same fresh targeted cases, but fell from 20/20 (100%) to 19/20 (95%) on the protected cases. I kept **v0.4.1** because the release criteria required preserving those passes and making a larger gain on fresh cases, including a gain at medium or transfer difficulty. The other comparisons used different fresh panels, so read each result against its own comparison. [Final comparison and release criteria](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#final-answer-only-data-comparison-v0410-and-v0411) · [Pinned datasets and adapters by version](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#private-hugging-face-versions)

<details class="writeup-details" markdown="1">
<summary>All 10 later experiments (v0.4.2–v0.4.11)</summary>

<p class="mobile-table-hint versions-table-hint">On a narrow screen, scroll the table sideways to read the version outcomes.</p>

| Version | What I tested | Result and decision |
| --- | --- | --- |
| [v0.4.2](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/output_prediction/evaluation/v0.4.2-comparison.json) | Added four full-output examples (19 training rows) | Regression stayed at 5/8 (62.5%) with one pass gained and one lost. Original diagnostics fell to 3/12 (25%, <strong class="score-loss">loss −8.3 pp</strong>). |
| [v0.4.3](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/output_prediction/evaluation/v0.4.3-comparison.json) | Replaced one example with a recursion case (15 rows) | Historical regression held at 5/8 (62.5%). Both adapters scored 0/12 (0%) on the fresh panel. Original diagnostics fell to 3/12 (25%, <strong class="score-loss">loss −8.3 pp</strong>). |
| [v0.4.4](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-v0.4.4.md#matched-results) | Expanded training to 30 rows covering recursion, closures, ordering and iterators | Both adapters scored 0/12 (0%) on fresh blind diagnostics. Historical regression fell to 4/8 (50%, <strong class="score-loss">loss −12.5 pp</strong>). |
| [v0.4.5](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/blob/12b9e9574dfb39cc9ba0e3f08c3d2281760e61a0/provenance.json) | Matched run with dataset `d436d8b` and adapter `12b9e95` | [W&B](https://x.com/wandb) mean accuracy was 100% development, 50% regression and 32.03% diagnostics. Run time 745 s. |
| [v0.4.6](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/blob/aae807955fafa7789a4c9d7969ed574daab697e0/provenance.json) | Matched run with dataset `bde620d` and adapter `aae8079` | [W&B](https://x.com/wandb) mean accuracy was 100% development, 62.5% regression and 34.38% diagnostics. Run time 416 s. |
| [v0.4.7](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/blob/a4fd7d66ce943d2e3d18ebde3e4a8d3a301d8d21/provenance.json) | Matched run with dataset `ecd078b` and adapter `a4fd7d6` | [W&B](https://x.com/wandb) mean accuracy was 100% development, 62.5% regression and 36.72% diagnostics. Run time 452 s. |
| [v0.4.8](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#v048-and-v049-execution-state-comparison-on-2026-12-10) | Added answer-only drills about execution state (30 rows) | Fresh targeted score stayed at 0/12 (0%). Protected cases fell to 19/20 (95%, <strong class="score-loss">loss −5 pp</strong>). |
| [v0.4.9](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#v048-and-v049-execution-state-comparison-on-2026-12-10) | Added supervision on an execution trace to the same drills (30 rows) | Fresh targeted score stayed at 0/12 (0%). Protected cases fell to 17/20 (85%, <strong class="score-loss">loss −15 pp</strong>). |
| [v0.4.10](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#final-answer-only-data-comparison-v0410-and-v0411) | Kept the answer-only drills for the paired-exercise control (30 rows) | Fresh targeted score stayed at 1/12 (8.3%). Protected cases fell to 19/20 (95%, <strong class="score-loss">loss −5 pp</strong>). |
| [v0.4.11](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#final-answer-only-data-comparison-v0410-and-v0411) | Replaced six drills with three pairs about object identity and iterator state (30 rows) | Fresh targeted score reached 2/12 (16.7%, <strong class="score-gain">gain +8.3 pp</strong>). Protected cases fell to 19/20 (95%, <strong class="score-loss">loss −5 pp</strong>). |

The percentages for v0.4.5–v0.4.7 are recorded means. The available summaries do not include a case-level selection verdict. The v0.4.2 and v0.4.3 adapters stayed on [Modal](https://x.com/modal). The pinned v0.4.4–v0.4.11 datasets and adapters are now public on the [Hugging Face Hub](https://huggingface.co/). [W&B summary](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#recovered-wb-summaries-for-v045v047) · [Hub releases](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#private-hugging-face-versions)

</details>

Some challengers changed both the training examples and the number of optimizer updates, leaving the effect of additional updates open. [Example comparison](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#v042-expansion-on-2026-12-10)

**Seeds in the later experiments.** All ten challengers used training seed **42**. The same evaluation seeds, **17, 29 and 43**, appear in the receipts for v0.4.2–v0.4.4, [Hugging Face Hub](https://huggingface.co/) provenance for v0.4.5–v0.4.7, and [Modal](https://x.com/modal) reports for v0.4.8–v0.4.11 and their v0.4.1 controls. The planned training repeat at seed **73** did not run. [Later comparison and replication rule](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#final-answer-only-data-comparison-v0410-and-v0411)

## Runtime and cost

The v0.4.1 training and checkpoint save took **56.4 seconds**. The full job, including development and regression scoring, took **128.8 seconds** and cost **$0.1770** before credits. [Training and timing record](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#v04-and-v041-comparison-on-2026-12-10) · [Billing evidence](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/modal-cost-reconciliation-2026-12-12.md)

<details class="writeup-details" markdown="1">
<summary>Itemized runtime and billing</summary>

Each GPU job used one [NVIDIA](https://x.com/nvidia) H100 80 GB HBM3 on [Modal](https://x.com/modal) in the pinned image `public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5` ([Halo 1.3.0](https://whitecircle.com/halo), torch 2.11.0+cu130, Transformers 5.24.1, PEFT 0.22.0). The costs below are [Modal](https://x.com/modal) charges before credits. [Runtime and billing evidence](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/modal-cost-reconciliation-2026-12-12.md)

<p class="mobile-table-hint">On a narrow screen, scroll the table sideways to see the job costs.</p>

| Job | Wall time | Cost |
| --- | ---: | ---: |
| v0.4.1 training, save and development/regression scoring | 128.8 s, of which 56.4 s training and save | $0.1770 |
| v0.4.1 diagnostics | | $0.1301 |
| v0.4.1 retention | | $0.1322 |
| v0.4.1 sealed final, one pass | | $0.0965 |
| Fresh-H100 reproduction with saved adapter | 168.6 s | $0.23268237 |
| Tokenless public-input rerun with cold downloads | 2 min 52 s, of which 60.5 s base download | $0.23105078 |
| Judge `run.command` H100 check (one app) | 140.270 s cold, 71.200 s warm | $0.30297903 |
| v0.4.2 training and three evaluation jobs | 56.0 s for training and save | $0.52623 |
| v0.4.3 training and five evaluation jobs | 64.5 s for training and save | $0.76989 |
| v0.4.4 training and comparison (eight jobs) | | $1.09954 |
| v0.4.8 / v0.4.9 matched selection app | | $0.89542 |
| v0.4.10 / v0.4.11 matched selection app | | $1.49947 |

[W&B](https://x.com/wandb) runtimes for v0.4.5–v0.4.7 are in the version history. Four matching [Modal](https://x.com/modal) apps total $4.75. The records lack the app IDs needed to assign a cost to each version. [v0.4.2 and v0.4.3 run records](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#v042-expansion-on-2026-12-10) · [v0.4.4 billing](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-v0.4.4.md#modal-runs-and-cost) · [Metered app register](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/modal-cost-reconciliation-2026-12-12.md)

The Dec 12 [Modal](https://x.com/modal) billing snapshot covers every resource row in `main` and `white-circle-halo-hackathon` from Dec 1 through the snapshot (end exclusive Dec 13): **$19.86694513** across 151 app objects and 508 resource rows. `main` totals $2.94367955 and `white-circle-halo-hackathon` $16.92326558. By resource, H100 totals $17.87849153, CPU $0.84463806, memory $1.05593298, and network egress $0.08788256. The scope includes the five `modal shell` apps and the `agentvetter-scan` app because they ran in the project environments during this period; task-level mapping is not available for every app. These are [Modal](https://x.com/modal)-metered charges before credits, not a final invoice. The [itemized app IDs, W&B cross-check, resource totals, query window, and limitations](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/modal-cost-reconciliation-2026-12-12.md) document the evidence. The two reproduction costs and judge-command check above are already included in this total.

</details>

## Limitations

- At seed 17 the adapter got **all six sealed programs wrong** under exact-match scoring. A separate check of the saved predictions ignored leading and trailing whitespace inside the tags, and all six still differed from the reference. That single adapter pass leaves generalization to new programs unproven. [Sealed result and replay](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/output_prediction/evaluation/v0.4.1-final-result.json)
- On the independent confirmation panel v0.4.1 tied v0.3 at 3 of 12, so the lexical-ordering gain seen on the original diagnostics did not recur.
- Fifteen training rows is a pilot. Development holds only two generator families, and 21 of the 22 retention probes are first-line answers, so full-stdout retention rests on one row.
- The overlap check is syntactic and cannot find semantic duplicates.
- The official `run.command` is a self-contained evaluator that pins the public dataset, base model, and adapter. It imports no checkout files, so it runs even though the unmodified [Halo](https://whitecircle.com/halo) base at `base_commit` has no `competition/output_prediction` package.

## Next steps

**Compare training mixes across difficulty levels.** I’d expand both the training and held-out evaluation sets into explicit difficulty tiers, from simple variable updates to programs that combine loops, branches, and function calls. I’d vary the balance of tiers in training and score every model on the same unseen programs at each tier to see which mix improves accuracy on harder code and preserves earlier passes.

**Use a consistent grading rubric each round.** I’d report exact-match accuracy by difficulty and Python behavior alongside a separate whitespace-tolerant score. The difference would show how many misses were due to formatting. I’d use the errors that remain to decide which behaviors and difficulty levels need more examples in the next round.

**Isolate and replicate improvements.** With the examples fixed, I’d vary one setting at a time, such as optimizer updates, LoRA rank, learning rate, warmup, or effective batch size. In a separate comparison, I’d add fresh examples for remaining misses, such as closure binding and recursion base cases. I’d repeat promising runs with a second training seed, checking for gains on fresh programs and preserved passes on protected cases. [Final comparison and replication rule](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-iteration.md#final-answer-only-data-comparison-v0410-and-v0411)

**Sponsors for the next phase.** [NVIDIA](https://x.com/nvidia) ([#Brev](https://x.com/hashtag/Brev?src=hashtag_click)), [Baseten](https://www.baseten.co/), [Lovable](https://lovable.dev/), and [Thinking Machines Lab](https://thinkingmachines.ai/).

## How to reproduce

On **one H100** in the [Halo 1.3.0](https://whitecircle.com/halo) Hopper image, run `run.command` from section 2 of the submission manifest. It downloads and validates the pinned public dataset, base and adapter, then prints the scores for seeds 17, 29 and 43. The cold H100 check took 140.270 seconds. [Submission manifest](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/submission.yaml) · [Timing and rerun scope](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/output_prediction/README.md#official-judge-rerun)

From a checkout of the public `ft-mistral` branch, score the base separately with this command.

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
- [Halo 1.3.0](https://whitecircle.com/halo) in image `hopper-1.3.0`, digest `sha256:aaeab65b…`, and the `competition` branch at `base_commit` `2e91de0e3aab1387d608845ecc3ec119c7924775`.
- The regression rows reuse Python bug-trace evaluation data from my earlier project. The related public rollout datasets and ownership details are in the dataset audit. [Dataset provenance](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/output-prediction-dataset.md)
- Coding agents: [Devin Fusion](https://devin.ai/) for earlier row authorship. The recorded disclosure audit used [Devin](https://devin.ai/) with GPT-6 Luna Medium Thinking and four child research agents whose exact routed model IDs are unavailable. [Devin](https://devin.ai/) with GPT-6 Sol Medium Thinking prepared this Space and checked the public page. The original submission had an empty trajectories list. On December 17, 2026, we published a [redacted agent log supplement](https://huggingface.co/datasets/neomatrix369/white-circle-halo-agent-trajectories/tree/19d26b1ad8c0a4a9cd3da3fabb5a9c77d91a53ca) covering December 1–12 UTC. It includes 219 sessions across Devin Cloud, Devin Local, Claude Code and Codex. Of 35,566 events, 15,224 retain project text and 20,342 retain metadata only. [Recorded disclosure](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/submission.yaml)

## Platforms used

[Modal](https://x.com/modal) ran every GPU job: workspace `neomatrix369`, environments `main` until 2026-12-09 and `white-circle-halo-hackathon` after, one H100 per job, image builder 2025.06, Volume `halo-runs` for checkpoints and reports. [Hugging Face Hub](https://x.com/huggingface) hosts the pinned public [dataset](https://huggingface.co/datasets/neomatrix369/white-circle-halo-output-prediction-v041/tree/090bd911b30d14b34aa3e80b91fdad362e42044b) and [adapter](https://huggingface.co/neomatrix369/white-circle-halo-ministral-8b-output-prediction-v041/tree/f47edd8bd539aaf7bf191f5fe879368168f85d8d). The official judge command runs without service logging. The [Weights & Biases](https://x.com/wandb) reconciliation ([W&B](https://x.com/wandb) is a [CoreWeave company](https://x.com/CoreWeave)) recorded 229 entries, including billing records for all 151 [Modal](https://x.com/modal) apps in scope, and preserved accuracy summaries for v0.4.5–v0.4.7. The [itemized cost register](https://github.com/neomatrix369/halo/blob/ft-mistral/agent-docs/data/modal-cost-reconciliation-2026-12-12.md) links those records; [Modal](https://x.com/modal) billing remains the cost source of truth. This submission enters the [`modal` best-use track](https://x.com/modal). [Modal usage record](https://github.com/neomatrix369/halo/blob/ft-mistral/competition/submission.yaml)

[White Circle](https://x.com/whitecircle)’s [Halo framework](https://whitecircle.com/halo) ran the fine-tuning on [NVIDIA](https://x.com/nvidia) H100s, using [Mistral AI](https://x.com/MistralAI)’s Ministral 3 8B as the base model.

Development tools included [Cognition](https://x.com/cognition)’s [Devin](https://x.com/hashtag/Devin?src=hashtag_click), [OpenAI](https://x.com/OpenAI)’s [Codex](https://x.com/hashtag/Codex?src=hashtag_click), and [Anthropic](https://x.com/AnthropicAI)’s [Claude Code](https://x.com/hashtag/ClaudeCode?src=hashtag_click).

## Links

- Writeup address: [Python output, precisely](https://huggingface.co/spaces/neomatrix369/python-output-precisely)
- Post on X: [White Circle Halo Competition submission](https://x.com/theNeomatrix369/status/2131877465014305215).
- [Public code and experiment records on `ft-mistral`](https://github.com/neomatrix369/halo/tree/ft-mistral)
