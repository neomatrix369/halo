# Submission draft

**Private draft. Public submission blocked by the repository boundary.**

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->
<!-- Human contribution: the public write-up is the participant's text. Make real decisions visible (task choice, data/label review, error analysis, trade-offs, and limitations) only where the run ledger supports them. Official guidance rewards clean writing and marks filler down; it does not specify a separate human-effort bonus. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Best-use tracks: modal
- Team lead: @neomatrix369
- Public-fork branch for the final code: `<HUMAN INTERVENTION ONLY>` [After an approved push, enter and verify the exact branch name.] (intended: `ft-mistral`; not pushed or verified)

## What changed and why

We fine-tuned Ministral on execution-verified Python output-prediction examples using Halo SFT with LoRA. The training and evaluation paths use the same chat template and answer format. A shared evaluator compares the model's predicted stdout with the stored reference and verifies split integrity.

## Result

On one H100, the frozen regression score rose from **0/8 to 5/8**. Each split gave the same counts at evaluation seeds 17, 29 and 43 with greedy BF16 inference in Halo 1.3.0 Hopper. Training used seed 42.

| Split | Pinned base | v0.4.1 adapter |
| --- | ---: | ---: |
| Development (candidate selection) | 0/6 | 6/6 |
| Regression | 0/8 | 5/8 |
| Original diagnostics | 0/12 | 4/12 |
| Base-correct retention | 22/22 | 22/22 |

[Private manifest](submission.yaml) · [Run evidence](../agent-docs/data/output-prediction-iteration.md) · [Matched H100 run](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-jhT4m2vJEIJV0Q62JBlbwv)

## How to reproduce

The private workflow trains on 15 frozen rows for six optimizer updates over two epochs. The manifest records the original Modal command and links the public v0.4.1 dataset and adapter; the private staging pins and resolved recipe stay under `extra`. A clean private checkout reproduced the sealed verdicts from saved predictions. [Private reproduction runbook](output_prediction/README.md) · [Sealed score replay](output_prediction/evaluation/README.md#replay-the-selected-v041-final)

Inside the pinned Hopper image, run `finetune.eval_command` from the private checkout root for the base. To score the adapter, use the same command with these arguments.

```bash
--adapter neomatrix369/white-circle-halo-ministral-8b-output-prediction-v041 \
  --adapter-revision f47edd8bd539aaf7bf191f5fe879368168f85d8d
```

## What it builds on

The manifest currently lists no reused published work. `<HUMAN INTERVENTION ONLY>` [List any published methods, code, or data reused; keep the list empty only after confirming none.] Confirm this before hand-in.

## Limits

The confirmation panel tied v0.3 at 3/12. The separate sealed final scored 0/6 in one adapter pass at seed 17, with no matched base measurement. The public Hub data and adapter passed a tokenless H100 evaluation. The official `run.command` pins those artifacts and does not import `competition/output_prediction`, which is absent from the unmodified Halo base. Its H100 check ran from isolated working directories rather than full source clones; see the [rerun record](output_prediction/README.md#official-judge-rerun). `<HUMAN INTERVENTION ONLY>` [Verify agent and reuse disclosures; publish the writeup and X post; complete the public-fork hand-in only after the repository boundary changes.] [Sealed result](output_prediction/evaluation/v0.4.1-final-result.json)

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @neomatrix369, 2026-12-08
