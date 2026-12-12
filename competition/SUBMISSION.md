# Submission draft

**Draft. The X post is published; final review remains pending.**

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->
<!-- Human contribution: the public write-up is the participant's text. Make real decisions visible (task choice, data/label review, error analysis, trade-offs, and limitations) only where the run ledger supports them. Official guidance rewards clean writing and marks filler down; it does not specify a separate human-effort bonus. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Best-use tracks: modal
- Team lead: @neomatrix369
- Public-fork branch for the final code: ft-mistral
- Public write-up: https://huggingface.co/spaces/neomatrix369/python-output-precisely
- X post: https://x.com/theNeomatrix369/status/2131877465014305215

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

[Submission manifest](submission.yaml) · [Run evidence](../agent-docs/data/output-prediction-iteration.md) · [Matched H100 reproduction record](../agent-docs/PROGRESS.md#v041-reproduction-and-public-hub-release-on-2026-12-10)

## How to reproduce

The private workflow trains on 15 frozen rows for six optimizer updates over two epochs. The manifest's `run.command` scores the public v0.4.1 dataset against the base and adapter in one self-contained invocation on both the Halo base commit and this checkout. Private staging pins and the resolved recipe stay under `extra`. A clean private checkout reproduced the sealed verdicts from saved predictions. [Reproduction runbook](output_prediction/README.md) · [Sealed score replay](output_prediction/evaluation/README.md#replay-the-selected-v041-final)

Inside the pinned Hopper image, section 2 of the [manifest](submission.yaml) scores both models without importing private checkout files. The separate `finetune.eval_command` scores the base from this checkout; add these arguments to score the adapter with that command.

```bash
--adapter neomatrix369/white-circle-halo-ministral-8b-output-prediction-v041 \
  --adapter-revision f47edd8bd539aaf7bf191f5fe879368168f85d8d
```

## What it builds on

The eight regression rows reuse my earlier Python bug-trace evaluation data. The public rollout datasets below document that earlier work. They are my own datasets, so `builds_on` remains empty; that field lists other people's published work.

**Level 1 rollouts**
- https://huggingface.co/datasets/neomatrix369/py-bug-trace-gpt-4-1-mini-l1-rollouts
- https://huggingface.co/datasets/neomatrix369/py-bug-trace-gpt-5-mini-l1-rollouts
- https://huggingface.co/datasets/neomatrix369/py-bug-trace-gpt-5-nano-l1-rollouts
- https://huggingface.co/datasets/neomatrix369/py-bug-trace-laguna-m-1-free-l1-rollouts
- https://huggingface.co/datasets/neomatrix369/py-bug-trace-laguna-xs-2-l1-rollouts
- https://huggingface.co/datasets/neomatrix369/py-bug-trace-qwen3-5-35b-a3b-l1-rollouts
- https://huggingface.co/datasets/neomatrix369/py-bug-trace-qwen3-6-27b-l1-rollouts
- https://huggingface.co/datasets/neomatrix369/py-bug-trace-qwen3-6-35b-a3b-l1-rollouts

**Level 2 rollouts**
- https://huggingface.co/datasets/neomatrix369/py-bug-trace-gpt-4-1-mini-l2-rollouts
- https://huggingface.co/datasets/neomatrix369/py-bug-trace-gpt-5-mini-l2-rollouts
- https://huggingface.co/datasets/neomatrix369/py-bug-trace-gpt-5-nano-l2-rollouts
- https://huggingface.co/datasets/neomatrix369/py-bug-trace-laguna-xs-2-l2-rollouts
- https://huggingface.co/datasets/neomatrix369/py-bug-trace-qwen3-5-35b-a3b-l2-rollouts
- https://huggingface.co/datasets/neomatrix369/py-bug-trace-qwen3-6-27b-l2-rollouts
- https://huggingface.co/datasets/neomatrix369/py-bug-trace-qwen3-6-35b-a3b-l2-rollouts

**Level 3 rollouts**
- https://huggingface.co/datasets/neomatrix369/py-bug-trace-laguna-xs-2-l3-rollouts

## Limits

The confirmation panel tied v0.3 at 3/12. The separate sealed final scored 0/6 in one adapter pass at seed 17, with no matched base measurement. The public Hub data and adapter passed a tokenless H100 evaluation. The official `run.command` pins those artifacts and does not import `competition/output_prediction`, which is absent from the unmodified Halo base. Its H100 check ran from isolated working directories rather than full source clones; see the [rerun record](output_prediction/README.md#official-judge-rerun). No agent session trajectories are included (`trajectories: []`). Exact Fusion and child-agent model IDs remain unavailable in the recorded session metadata. [Sealed result](output_prediction/evaluation/v0.4.1-final-result.json)

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @neomatrix369, 2026-12-08
