# Halo output-prediction iteration on 2026-12-09

The [v0.1 error review](../PROGRESS.md#v01-candidate-error-review-and-decision-on-2026-12-09) called for replacing four redundant training rows with new examples of generator exception recovery, completion after recovery, and iterator exhaustion. This was a size-matched pilot with 12 training rows, 6 development rows, 8 regression rows and 6 fresh final rows. Three parallel agents audited the prior split, candidate evidence and final-scoring gates. Two other agents authored the new training and final cases independently. The compute plan used one H100 per attempt, four updates and the 600-second worker limit within the project's two-hour improvement allocation and previously approved aggregate Modal budget.

## Split freeze and audit

| Split | Rows | Families | Core Python | Generators and iterators | Asyncio | Full stdout / first line |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 12 | 8 | 2 | 7 | 3 | 9 / 3 |
| Development | 6 | 2 | 0 | 6 | 0 | 6 / 0 |
| Regression | 8 | 8 | 4 | 1 | 3 | 8 / 0 |
| Final | 6 | 3 | 2 | 2 | 2 | 6 / 0 |

Development remains generator-specific to preserve the controlled comparison. Regression retains four Level 1 and four Level 2 cases. The synthetic cases are unrated. Development, regression and final do not cover first-line tasks. The final set has two cases per family and remains a small pilot holdout.

The authors derived the expected outputs independently. The [freeze tool](../../competition/output_prediction/splits/freeze_iteration.py) reproduced all ten new labels with five isolated CPython 3.12.16 executions each. The canonical projection removes one trailing LF. The manifests record the source hashes, row IDs, license, exclusions carried forward, coverage, runtime and split hashes. Both releases passed 372 pairwise cross-split comparisons, with zero duplicate IDs, shared families, normalized AST matches, or token similarity flags at the 0.85 threshold. The highest similarity was 0.7285. The tool also checked cross-release isolation, including all 36 fresh-final versus retired-final pairs. Development and regression stayed byte-identical to v0.1. Every retained training row came from v0.1 train and every replacement was authored from scratch. [Training source](https://app.devin.ai/sessions/98377dd428b44c6ebb6b1384b42b96da) · [Restricted final source](https://app.devin.ai/sessions/6eff2053f1bf444bbe406b55a8ae5f58)

| Release | Manifest SHA-256 | Train SHA-256 |
| --- | --- | --- |
| [v0.2](../../competition/output_prediction/splits/v0.2/manifest.json) | `825095d62e1a6c5dad2c631ac7dfed6e07dd1afc585e7f0aefb1e3f2a617821a` | `7d088fcb436d1c169fe2d833529735df9c1a35e88507758cc380e228075eae9a` |
| [v0.3](../../competition/output_prediction/splits/v0.3/manifest.json) | `09b954ef822789fb4a54ec8d7951cfe99d1cb10e34585393d99d60334596cafd` | `8a5fd82dc3181d32b34b26636983418126aa9d1e2deb7fb196e8cbf95b1a3a94` |

The four added v0.2 training rows used shorter question wording than the v0.1 controls. This introduced a second variable. v0.3 keeps the same four replacements, using the exact v0.1 full-stdout question. Both versions have the same answer-mode mix, code and labels for those replacements. All three evaluation files are byte-identical between v0.2 and v0.3. The six fresh final cases were label-checked only. They were excluded from Modal staging, model scoring and candidate selection.

## Reproduce training and development evaluation

Both attempts started from private `ft-mistral` at `84ec012cb2b553d23be07695a32980ccf1a8f785` with working-tree additions later recorded in `2ac502f71b515b5bcb6a964b8c2eec763fd1eb57`. The launcher SHA-256 was `9dfe3ecca742195de4b264a37e96455d7b5f9cb2a4bd049d3bb7e25357fd94d3`, and the loader SHA-256 was `ed46cd7adefc6eec2ffb7b31b24e1fdc7ad3aec0cfd1cb9b11696c8478602345`. Both ran the same four-update recipe (SHA-256 `1d2dd56218794619e65fa26d3cdc3a9f8ea429a3855985e5214b896b3578f018`), model and tokenizer pin `fb3313d27dd71163eb24636a1845883489b542f2`, and training seed 42. Both used the Halo 1.3.0 Hopper image `public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`. The inference settings SHA-256 was `1c04cc20a96f576ca2906c43b3b12ea4898c9fc40958f4cc83b90bfe84af9230`. The development and regression evaluator read the existing private Hub pin `4f17a719e8bc51fb6c12cbae84ec1610e834f594` using the same settings as the matched baseline and v0.1 candidate. [Training recipe](../../competition/output_prediction/halo_sft/sft_lora_four_update_h100.yaml)

Only `manifest.json` and `train.jsonl` were staged under `halo-runs:/datasets/<manifest-sha256>/`. The mounted training loader verifies both hashes and loads only the train records. The local loader check staged all 12 rows with the two-file layout and rejected tampering with each input. In the pinned image, Halo used its train-derived test placeholder with trainer evaluation disabled. The separate evaluator scores development and regression after checkpoint save.

```bash
HALO_RELEASE=v0.3
HALO_MANIFEST_SHA=09b954ef822789fb4a54ec8d7951cfe99d1cb10e34585393d99d60334596cafd
HALO_RUN_ID=ministral-sft-v03-seed42-20261209
HALO_ENVIRONMENT=white-circle-halo-hackathon
HALO_SPLITS=competition/output_prediction/splits
modal volume put --env "$HALO_ENVIRONMENT" halo-runs \
  "$HALO_SPLITS/$HALO_RELEASE/train.jsonl" "/datasets/$HALO_MANIFEST_SHA/"
modal volume put --env "$HALO_ENVIRONMENT" halo-runs \
  "$HALO_SPLITS/$HALO_RELEASE/manifest.json" "/datasets/$HALO_MANIFEST_SHA/"
env -u HALO_HF_DATASET_READ_TOKEN HALO_MODAL_MOUNT=/mnt/halo-runs MODAL_IMAGE_BUILDER_VERSION=2025.06 \
  modal run --env "$HALO_ENVIRONMENT" competition/output_prediction/evaluation/modal_pilot.py \
  --run-id "$HALO_RUN_ID" --train --wandb-mode disabled --training-manifest-sha256 "$HALO_MANIFEST_SHA"
```

The two uploads are needed only for a fresh mount. Use a new run ID for a reproduced run. The run directory stores the resolved config, training-data receipt, logs, report, raw predictions and checkpoint.

## v0.2 diagnostic run

`ministral-sft-v02-seed42-20261209` completed four updates over two epochs and reloaded checkpoint 4. The worker took 189.60 seconds and Modal metered $0.25816585 before credits. The adapter weights SHA-256 was `5a9995d4b7a81e546ab83193e914815e30aecd4cb48f710161f798ae3aa81da1`. The report SHA-256 was `9215b03ace0d6e2c9494b2e1b9befed95bb0b0754b6d6fccfdc4e44c4522e488`. The run scored 4/6 development and 4/8 regression at seeds 17, 29 and 43. One recovery case improved and one fell back, with no net development gain. The regression gain was `asyncio-yield-before-finish`. The 42 prediction replays, adapter hashes and resolved recipe matched the stored evidence. [Modal run](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-ugMJtXRHTaEvasHiJvVapD)

## v0.3 controlled run and route decision

`ministral-sft-v03-seed42-20261209` passed scorer and Halo prompt-parity checks, completed four updates over two epochs and evaluated checkpoint 4. On an NVIDIA H100 80 GB HBM3, checks took 24.47 seconds, training and checkpoint save took 58.34 seconds, and evaluation took 52.94 seconds. Total worker time was 135.75 seconds. The post-run Modal billing report recorded $0.19373091 before credits for v0.3 and $0.45189676 for both runs combined. [Modal run](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-yxy0INuGejgddSQbD6WO0H)

| Run | Development | Generator exception recovery | Regression |
| --- | ---: | ---: | ---: |
| Matched base | 0/6 | 0/3 | 0/8 |
| v0.1 adapter | 4/6 | 1/3 | 3/8 |
| v0.2 diagnostic adapter | 4/6 | 1/3 | 4/8 |
| v0.3 adapter | 6/6 | 3/3 | 4/8 |

Counts match at seeds 17, 29 and 43. v0.3 fixed both generator recovery misses from v0.1 and `asyncio-yield-before-finish`, retaining all previously correct cases. The four remaining regression misses are `generator-exhaustion`, `late-binding-closure`, `string-lexicographic-max` and `wrong-base-case`. Replaying all 42 v0.3 predictions reproduced every saved verdict. The downloaded checkpoint files matched the report hashes, and the resolved recipe matched v0.1 apart from the dataset and output directory. The training receipt matched the frozen v0.3 manifest and its 12-row train file. All 14 scorer, evaluator and orchestration tests passed with the evaluation dependencies installed. Ruff lint and format checks and `git diff --check` passed.

The checkpoint and evidence are under `halo-runs:/evaluations/ministral-sft-v03-seed42-20261209/`.

| Artifact | SHA-256 |
| --- | --- |
| `training/checkpoint-4/adapter_config.json` | `0e6b9c2ba1a5e1d4129d16a9b993e3133cf9908344fb6d946a13a59c789d9eb8` |
| `training/checkpoint-4/adapter_model.safetensors` | `51560e15ef11f78909c07fcbdc253787923c50e2967f28229b7ec23ebaffa876` |
| `adapter.json` | `9ba59380d64c54ddb9f870a1b8f526e41ce8403164c7b4e28c4573cec30ddee9` |
| `pilot.yaml` | `9d465d64ce69ca3696b7c375cdf7578c56d92de658b416988d540a8d57dfc982` |
| `training-data.json` | `831e1da92b5f08d8953d2345454f8312fdd825352b5e60f7b2c89b39d4844edd` |
| `timing.json` | `b7d007eb03f2d9c6afc1ae1ac6ca29cd5abc13fd2b5afadcfacac87056802b74` |

**Decision — complete this iteration with v0.3 as the leading candidate.** The controlled run closed the development recovery gap. The matched base scored 0/8 on regression, so the suite has no base-correct cases to test retention. Before locking, evaluate retention on separately versioned base-correct probes. The four remaining regression misses, including iterator exhaustion, are evidence for any later data change. The six fresh final cases (SHA-256 `579e2d5f6307c7d84da7bd659c3ef6c9ff2ec5fbadabe9ba7f355cc7caf53a49`) remain unscored. The Modal final entry point still resolves the v0.1 data pin and must be pointed at the chosen fresh freeze before a new final run. Phase 6 awaits candidate lock and a fresh final result.

## Private Hugging Face versions

| Dataset tag and commit | Modal run and model tag | Model commit |
| --- | --- | --- |
| [v0.1](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/4f17a719e8bc51fb6c12cbae84ec1610e834f594) | `ministral-pilot-v01-20261209` | [`2cea3e4`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/2cea3e4c31305c3f91c9d0a604673feaf15e084c) |
| [v0.1](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/4f17a719e8bc51fb6c12cbae84ec1610e834f594) | `ministral-sft-v01-seed42-20261209` | [`a4139d7`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/a4139d74e17493186b400977c786b95b57ddf4b3) |
| [v0.2](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/5befca96162e77c1612b57188b56c36befa6a991) | `ministral-sft-v02-seed42-20261209` | [`d24a2d4`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/d24a2d4b57f1de56c39cf11766178cdbbe56d202) |
| [v0.3](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/64ed84f0ebed0760d320d2405a015b1a32034a4c) | `ministral-sft-v03-seed42-20261209` | [`0be8c9c`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/0be8c9ce49a6032efa32c68eec59ad0455f1a2c2) |

The original pilot ran in `neomatrix369/main`. Its published checkpoint came from the verified copy on the competition Volume. The pilot's Hub provenance records the frozen v0.1 JSONL digest. The dataset commit link for that pilot is in its Modal receipt.

Each `halo-runs:/evaluations/<run-id>/hub-model.json` records both immutable Hub revisions and their tags. The v0.2 and v0.3 data releases include the exact canonical files along with the Parquet splits. The uploaded adapter bytes match the hashes recorded by development and regression evaluation. See [Publish trained versions](../../competition/output_prediction/evaluation/README.md#publish-trained-versions) for the automatic upload and recovery commands.
