# Submission draft

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @neomatrix369
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

We fine-tuned Ministral on execution-verified Python output-prediction examples using Halo SFT with LoRA. The training and evaluation paths use the same chat template and answer format. A shared evaluator compares the model's predicted stdout with the stored reference and verifies split integrity.

## Result

The selected private v0.4.1 adapter scored 6/6 on development and 5/8 on regression. It retained all 22 base-correct cases at each evaluation seed. It scored 0/6 on six separate sealed full-stdout cases in one pass at seed 17. The result block in the draft manifest still records the original v0.1 matched baseline. [Private manifest notes](submission.yaml) · [Run evidence](../agent-docs/data/output-prediction-iteration.md)

## How to reproduce

The private workflow stages the frozen data, trains the adapter on one H100, and compares it with the base model using the saved checkpoint. A clean private checkout reproduced the six sealed verdicts from the saved predictions. [Training recipe](output_prediction/halo_sft/sft_lora_four_update_h100.yaml) · [Private Modal commands](output_prediction/evaluation/README.md#private-modal-pilot) · [Sealed score replay](output_prediction/evaluation/README.md#replay-the-selected-v041-final)

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

v0.4.1’s gain on the first independent diagnostic panel did not repeat on the confirmation panel. The tokenless judge command and public artifact links are pending.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @neomatrix369, 2026-12-08
