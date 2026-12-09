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

The base and adapter each scored 0/6 on the held-out asyncio examples at every evaluation seed. Development accuracy rose from 0/6 to 4/6 and regression accuracy rose from 0/8 to 3/8. The comparison used one H100, Halo 1.3.0 Hopper, and the same greedy BF16 generation settings across three seeds. [Run evidence](../agent-docs/PROGRESS.md)

## How to reproduce

The private workflow stages the frozen data, trains the adapter on one H100 with the selected pilot recipe, and compares it with the base model using the saved checkpoint. [Training recipe](output_prediction/halo_sft/sft_lora_four_update_h100.yaml) · [Private Modal commands](output_prediction/evaluation/README.md#private-modal-pilot)

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

The six final examples cover two asyncio families. The pilot showed no gain on those examples. The judge-compatible clean-checkout command and public artifact links are pending.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @neomatrix369, 2026-12-08
