# Ministral output prediction v0.4.4

**Promotion failed. v0.4.1 remains the fallback.** Seed 42 produced no new correct cases across the matched panels and lost `generator-exhaustion` on historical regression. The 22-case retention gate passed. The second training seed remains reserved. The 12-case final panel is sealed and unscored.

## Dataset and validation

| Role | Rows | SHA-256 |
| --- | ---: | --- |
| Training | 30 | `649332dca87f1b5078393366416c217999362922aab0a0ccd3d54cf4cd5573c6` |
| Development | 6 | `976f3040fcbc192cfffe6e9757e6d9defa2c8f4d76620a121bee3e8bec50ea17` |
| Regression | 8 | `f9d66dc5dde26e9dd09fecb6ff7dd859ccaf2c63d31aa8d1e5403d7a02f1cbbe` |
| Independent diagnostic | 12 | `bfea0623553f3925e0759f8cb48ce8ed8737af2f975b763448d9129a8b0800bd` |
| Sealed final | 12 | `c74388a79b6f138948cde38f8d74664b1288fb168ea34d564173ba635d336437` |

The v0.4.4 manifest is `f15b2bdd655e39e81eb06ea9af92fba959ef6465a83c78f6fc2d90258868f573`. Its first 15 training rows are byte-identical to v0.4.1. The 15 additions cover recursion (5), closure state (4), lexicographic state (3), and iterator consumption (3). The canonical manifest records each row’s rationale, authorship, source digest, and overlap checks.

CPython 3.12.16 verified five isolated executions per row. New training and evaluation examples passed the repository’s AST and token-similarity checks against each other and 149 distinct historical programs. The highest training-to-fresh-evaluation similarity was 0.8092 below the 0.85 threshold. A development case from the initial draft was replaced before the release freeze due to overlap with the sealed panel. Historical panels kept their original bytes.

The independently authored final manifest is `dd77cadbfd7611d9e02d075ffbdb3ee143b26465dedde73978654c470dd398f6`. Its author’s payload digest is `3750625cfc767d408f117eb06dc666bc926985bd76df9f2587fb704b213ff5f9`. Only metadata accompanies the frozen release. The final payload is stored in the Git-ignored private checkout and excluded from Modal and Hugging Face.

## Training

One H100 80 GB under the pinned Halo Hopper image `public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5` ran Ministral-3-8B-Instruct-2512-BF16 at `fb3313d27dd71163eb24636a1845883489b542f2`. The run used LoRA rank 16, alpha 32, batch size 3, accumulation 2, cosine decay, peak learning rate 0.0001, and seed 42. Halo prompt parity matched all 30 examples. Maximum prompt length was 210 tokens and maximum answer length including EOS was 51 tokens.

The trainer logged 30 examples and five updates per epoch. Update five completed the first full pass over the dataset. The checkpoint finished at update six and epoch 1.2, with 36 example exposures. v0.4.1 used the same update count and learning rates across two passes over 15 examples, with 30 example exposures. The experiment therefore changes both example mix and repeat exposure. The worker reported 61.47 seconds for training and save and 155.94 seconds overall.

Volume checkpoint is `halo-runs:/evaluations/ministral-sft-v044-seed42-20261210/training/checkpoint-6`. Adapter config SHA-256 is `0e6b9c2ba1a5e1d4129d16a9b993e3133cf9908344fb6d946a13a59c789d9eb8`. Adapter weights SHA-256 is `791bd2b76e8c38eed7eede0122052aab1dc308f2f39205ee95b5f8cb0e432b46`.

## Matched results

Counts are exact stdout matches and were identical across inference seeds 17, 29, and 43. The retained-case and diagnostic locks pin the evaluator, scorer, inference configuration, model, adapter, image, manifest, and split hashes. The base and v0.4.1 historical dev and regression runs reuse the same pinned v0.1 Hub Parquets. Historical diagnostics were replayed from saved predictions where the inputs and settings matched. The base retention screen used an earlier evaluator source hash, so the base was rescored on the exact 22-row cohort using the current evaluator.

| Panel | Base | v0.4.1 | v0.4.4 |
| --- | ---: | ---: | ---: |
| Fresh development | 0/6 | 1/6 | 1/6 |
| Fresh regression | 0/8 | 1/8 | 1/8 |
| Fresh blind diagnostic | 0/12 | 0/12 | 0/12 |
| Historical development | 0/6 | 6/6 | 6/6 |
| Historical regression | 0/8 | 5/8 | 4/8 |
| Original diagnostic | 0/12 | 4/12 | 4/12 |
| Independent confirmation | 2/12 | 3/12 | 3/12 |
| Previous challenger diagnostic | 0/12 | 0/12 | 0/12 |
| Matched retention | 22/22 | 22/22 | 22/22 |

Both adapters passed the same two fresh closure-rebinding cases, `v044-dev-03` and `v044-regression-06`. Neither gained a pass on the fresh blind panel. The sole lost pass was `generator-exhaustion`. On the known recursion misses, v0.4.4 still returned `6` instead of `5` for `wrong-base-case` and omitted `enter 8` in `v04-diag-4-05`. It reached the terminal arguments in `v041-confirm-2-05`, but placed terminal prints before the caller prints and returned 3 and 2 where the expected values were 4 and 3. See the case-level comparison for all per-seed verdicts.

## Modal runs and cost

Environment `white-circle-halo-hackathon`. All run directories are under `halo-runs:/evaluations/`.

| Run ID | Modal app | USD |
| --- | --- | ---: |
| `ministral-sft-v044-seed42-20261210` | [Training and historical dev/regression](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-Z31rl9sYFYeDzP9gwdXwYd) | 0.21637 |
| `ministral-base-fresh-v044` | [Base fresh panels](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-rl12DREQ1ly16DKzZ1KozZ) | 0.10565 |
| `ministral-v041-fresh-v044` | [v0.4.1 fresh panels](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-ObVaC0JXe4z7iFdOojbLys) | 0.14182 |
| `ministral-v044-fresh` | [v0.4.4 fresh panels](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-w9H4ZMK9sB5i6bCrwbP4zW) | 0.19758 |
| `ministral-base-old-diags-v044` | [Base confirmation and previous challenger](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-OJdKOkcUzgzXjSgpRp6BVD) | 0.11600 |
| `ministral-v044-old-diags` | [v0.4.4 historical diagnostics](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-duizhrEhGe8fBTVpr7XYXU) | 0.19846 |
| `ministral-v044-retention` | [v0.4.4 retention](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-3HTq6gU2s5fOC7dzojULnf) | 0.06840 |
| `ministral-base-retention-v044` | [Base retention](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-TP2cs2ViSr6BF2B7tbBZ4G) | 0.05525 |

The Modal per-app billing report records $1.09954 for these eight runs. Hugging Face sync reused the saved checkpoint without GPU work and had no app cost line in the billing export.

Fresh combined manifest is `48d9f96a5de49b85e42401337067657cbdcfaaa6f60a5baa3bcd0a56a1ae03e4`. Candidate historical diagnostics manifest is `9bbeb8248ffb71bceddf63aec0f686c7d80b4dc8951e922ecdbe4665879d1a37`. The baseline’s combined confirmation and previous challenger manifest is `902f86da775e43d8a562e5217ea587ace3826bca77b02fbaeed15e051fe47a12`. The matched retention manifest is `320760c3602841ee4c2a056e47bf9da7efa62e22941c955a4f6bca3e195d4e33`.

## Private Hugging Face sync

The per-run publisher verified canonical and Parquet bytes for train, dev, regression, and diagnostic, and checked the adapter against the scored checkpoint. The dataset and adapter tags were resolved again after upload, and both repositories were private at the time. They are public now; current visibility checks are recorded in [PROGRESS.md](../PROGRESS.md). The receipt is stored as `hub-model.json` alongside the Modal training output. [Sync job](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-b3SxwF53A01UwJPX6P5Ix1)

- Dataset tag `v0.4.4`, revision `d9588911a66992ac74529c45cf40b5fb0ee669ed`, release manifest SHA-256 `7a867095ffa5fc07d8f542fdf71b9860866baedc8ff031afec33963418f0de90`. [Staging dataset revision](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/d9588911a66992ac74529c45cf40b5fb0ee669ed)
- Adapter tag `ministral-sft-v044-seed42-20261210`, revision `f34247c6ef217f48be31efb81c37767cd89a845b`. [Staging adapter revision](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/f34247c6ef217f48be31efb81c37767cd89a845b)
