# Submission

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

The private workflow trains on 15 frozen rows for six optimizer updates over two epochs. The manifest's `run.command` scores the public v0.4.1 dataset against the base and adapter in one self-contained invocation on both the Halo base commit and this checkout. The staging revisions and resolved recipe are recorded under `extra`. A clean private checkout reproduced the sealed verdicts from saved predictions. [Reproduction runbook](output_prediction/README.md) · [Sealed score replay](output_prediction/evaluation/README.md#replay-the-selected-v041-final)

Inside the pinned Hopper image, section 2 of the [manifest](submission.yaml) scores both models without importing private checkout files. The separate `finetune.eval_command` scores the base from this checkout; add these arguments to score the adapter with that command.

```bash
--adapter neomatrix369/white-circle-halo-ministral-8b-output-prediction-v041 \
  --adapter-revision f47edd8bd539aaf7bf191f5fe879368168f85d8d
```

## What it builds on

The eight regression rows reuse my earlier Python bug-trace evaluation data. The public Level 1–3 rollout datasets are linked in the [Space write-up](https://huggingface.co/spaces/neomatrix369/python-output-precisely). They are my own datasets, so `builds_on` is empty; that field lists other people's published work.

## Limits

The confirmation panel tied v0.3 at 3/12. The separate sealed final scored 0/6 in one adapter pass at seed 17, with no matched base measurement. The public Hub data and adapter passed a tokenless H100 evaluation. The official `run.command` pins those artifacts and does not import `competition/output_prediction`, which is absent from the unmodified Halo base. Its H100 check ran from isolated working directories rather than full source clones; see the [rerun record](output_prediction/README.md#official-judge-rerun). [Sealed result](output_prediction/evaluation/v0.4.1-final-result.json)

## Agent logs published after the deadline

The original submission had an empty trajectories list. On December 17, 2026, we published a [redacted agent log supplement](https://huggingface.co/datasets/neomatrix369/white-circle-halo-agent-trajectories/tree/19d26b1ad8c0a4a9cd3da3fabb5a9c77d91a53ca) covering December 1–12 UTC. It includes 219 sessions across Devin Cloud, Devin Local, Claude Code and Codex. Of 35,566 events, 15,224 retain project text and 20,342 retain metadata only. The session index records available model configurations. Cloud Fusion entries lack individual routed model IDs.

[Download archive](https://huggingface.co/datasets/neomatrix369/white-circle-halo-agent-trajectories/resolve/19d26b1ad8c0a4a9cd3da3fabb5a9c77d91a53ca/trajectories.tar.gz) · [Session index](https://huggingface.co/datasets/neomatrix369/white-circle-halo-agent-trajectories/blob/19d26b1ad8c0a4a9cd3da3fabb5a9c77d91a53ca/index.csv)

Archive SHA-256 is `3de428a42632d43dc843b77ce5c8c69e0243ea8fdaad73f5b143a67d9b96394f`.

## Acknowledgment

- Rules read and accepted by: @neomatrix369, 2026-12-08
