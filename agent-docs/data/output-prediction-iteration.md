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

Both attempts started from private `ft-mistral` at `84ec012cb2b553d23be07695a32980ccf1a8f785` with working-tree additions later recorded in `2ac502f71b515b5bcb6a964b8c2eec763fd1eb57`. The launcher SHA-256 was `9dfe3ecca742195de4b264a37e96455d7b5f9cb2a4bd049d3bb7e25357fd94d3`, and the loader SHA-256 was `ed46cd7adefc6eec2ffb7b31b24e1fdc7ad3aec0cfd1cb9b11696c8478602345`. Both ran the same four-update recipe (SHA-256 `1d2dd56218794619e65fa26d3cdc3a9f8ea429a3855985e5214b896b3578f018`), model and tokenizer pin `fb3313d27dd71163eb24636a1845883489b542f2`, and training seed 42. Both used the Halo 1.3.0 Hopper image `public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`. The inference settings SHA-256 was `1c04cc20a96f576ca2906c43b3b12ea4898c9fc40958f4cc83b90bfe84af9230`. The development and regression evaluator read the then-private Hub pin `4f17a719e8bc51fb6c12cbae84ec1610e834f594` using the same settings as the matched baseline and v0.1 candidate. [Training recipe](../../competition/output_prediction/halo_sft/sft_lora_four_update_h100.yaml)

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
  --run-id "$HALO_RUN_ID" --train --training-manifest-sha256 "$HALO_MANIFEST_SHA"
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

**Decision — complete this iteration with v0.3 as the leading candidate.** The controlled run closed the development recovery gap. The matched base scored 0/8 on regression, leaving no base-correct cases for retention. The four remaining regression misses, including iterator exhaustion, are evidence for any later data change. The [separate retention check](#v03-retention-and-final-evaluation) was required before locking the candidate and scoring the fresh final set.

## v0.3 retention and final evaluation

The pinned base scored 5/28 on the [initial screen](../../competition/output_prediction/splits/retention-screen-v0.1/manifest.json) and 17/28 on the [supplemental screen](../../competition/output_prediction/splits/retention-screen-supplement-v0.1/manifest.json) at each greedy seed. Each probe had a hand-derived answer verified in five isolated CPython 3.12.16 runs. The two screens covered six Python families and passed the overlap audit against the current and retired splits.

We froze all 22 cases that the base passed at seeds 17, 29, and 43 in [retention-v0.1](../../competition/output_prediction/splits/retention-v0.1/manifest.json) before scoring v0.3. The candidate retained **22/22 at every seed**, with no invalid or truncated answers. Replaying both base screens and the candidate predictions reproduced all saved verdicts. The cohort covers 21 first-line cases and one full-stdout case, which limits the evidence for full-stdout retention. [Retention decision](../../competition/output_prediction/splits/retention-v0.1/result.json) · [Modal run](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-qchTbKtR3AAAdUik0rfete)

After retention passed, we [locked](../../competition/output_prediction/evaluation/v0.3-final-lock.json) the candidate, training data, v0.3 sealed split, code, and runtime. The single H100 pass at seed 17 scored **0/6**. The scorer classified all six full-stdout completions as wrong answers, and all six reached the stop token. Replaying the saved predictions reproduced all six verdicts and aggregate counts. [Final result and evidence hashes](../../competition/output_prediction/evaluation/v0.3-final-result.json) · [Final Modal run](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-pNm4XgM8XNMEJu1MsIDGG2)

The sealed split has been used for final scoring. The private `halo-runs:/evaluations/ministral-v03-sealed-final-once/` directory holds `report.json`, `predictions/final_eval-seed-17.jsonl`, and `lock.json`.

## v0.4 and v0.4.1 comparison on 2026-12-10

Training grew from 12 to 15 rows. v0.4 added four examples covering iterator reuse, closure lookup, lexical ordering, and recursion, and removed one asyncio example. v0.4.1 restored that asyncio row and omitted the v0.4 recursion example. Both freezes preserve the v0.3 development and regression files byte for byte. The 12 full-stdout diagnostics were authored separately and frozen before inference. They contain three cases for each target behavior. [v0.4 manifest](../../competition/output_prediction/splits/v0.4/manifest.json) · [v0.4.1 manifest](../../competition/output_prediction/splits/v0.4.1/manifest.json) · [Diagnostics](../../competition/output_prediction/splits/diagnostic-v0.1/manifest.json)

Both runs trained a fresh rank-16, alpha-32 LoRA on the pinned Ministral base at seed 42. Batch size 3 with gradient accumulation 2 gave six optimizer updates over two epochs on a single H100. Each run wrote `training/checkpoint-6`, the resolved recipe, the row and manifest receipts, and raw predictions. [v0.4 training](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-FOm9TGBNMZMwyACCFR24VY) · [v0.4.1 training](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-Irt8329KB2DwIfdpHr4edQ)

| Candidate | Development | Regression | Fresh diagnostics | Retention |
| --- | ---: | ---: | ---: | ---: |
| Matched base | 0/6 | 0/8 | 0/12 | 22/22 (qualified) |
| v0.3 | 6/6 | 4/8 | 3/12 | 22/22 |
| v0.4 | 5/6 | 5/8 | 3/12 | 22/22 |
| **v0.4.1** | **6/6** | **5/8** | **4/12** | **22/22** |

Each score is identical at seeds 17, 29, and 43. Replaying the 510 saved predictions reproduced every verdict. Candidate misses were all wrong answers. The matched base had one invalid response per seed on regression, and no run truncated an answer. The [machine-readable comparison](../../competition/output_prediction/evaluation/v0.4-comparison.json) records per-seed counts, family results, row-level flips against the base and v0.3, and the report, raw prediction, recipe, and checkpoint hashes.

- **v0.4 failed promotion.** It gained `generator-exhaustion` and `late-binding-closure`, lost `asyncio-yield-before-finish` and one generator exception-recovery development pass, and matched v0.3 on every diagnostic. During selection, the launcher published the first run to the then-private Hub staging repository by default. [Diagnostics](https://modal.com/apps/neomatrix369/white-circle-halo-competition/ap-O49QSVm1smqYxoj0qkKfSM) · [Retention](https://modal.com/apps/neomatrix369/white-circle-halo-competition/ap-WDuLZrZ2orcOJkyySaHF6f)
- **v0.4.1 passed promotion.** It preserved all ten historical v0.3 passes and all 22 retention passes. Its two gains over v0.3 were `generator-exhaustion` on regression and `v04-diag-4-01` on lexical ordering. The diagnostic pass was the lexical control. The two other lexical cases and all three recursive cases remained wrong. [Diagnostics](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-w2htISHS0glBVlcuv8V3yn) · [Retention](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-LPMf5TSMq9EvvO9XUqtjGO)

| Candidate | Training and save | Full worker run | Metered training app | Metered diagnostics | Metered retention |
| --- | ---: | ---: | ---: | ---: | ---: |
| v0.4 | 61.0 s | 136.0 s | $0.2008 | $0.1318 | $0.0856 |
| v0.4.1 | 56.4 s | 128.8 s | $0.1770 | $0.1301 | $0.1322 |

Costs come from the Modal billing report and include the metered resources for each listed app. The checkpoint for v0.4.1 stayed on the Volume during selection and was published to the then-private staging repository afterward. The selected [final lock](../../competition/output_prediction/evaluation/v0.4.1-final-lock.json) records the adapter and training dataset revisions, their verified hashes, and the one-shot runtime configuration.

### Independent confirmation

The second blind panel had 12 fresh full-stdout rows and used the same four behavior families. Its labels passed independent CPython 3.12.16 execution and the overlap audit. At seeds 17, 29, and 43, v0.3 and v0.4.1 passed the same 3/12 rows. Replaying all 72 completions matched the saved verdicts. The original lexical-control gain did not recur on this panel. The initial v0.3 confirmation app hit a Hub connection reset while loading the adapter. Both scored runs used the verified Volume checkpoints. Modal metered $0.04873 for the failed startup, $0.08431 for the v0.3 replayable run, and $0.08748 for v0.4.1. [Panel manifest](../../competition/output_prediction/splits/diagnostic-confirmation-v0.1/manifest.json) · [Replay receipt](../../competition/output_prediction/splits/diagnostic-confirmation-v0.1/result.json)

### v0.4.1 sealed final

Two independent authors wrote six new full-stdout cases in six distinct families. All six labels matched across five Linux and five macOS CPython 3.12.16 processes per case. The freeze compared 756 prior-to-final pairs and 15 within-final pairs with zero flagged overlaps. The final data was excluded from training and selection. [Holdout manifest](../../competition/output_prediction/splits/final-v0.4.1/manifest.json)

The locked v0.4.1 adapter scored **0/6** in its single pass at seed 17. Modal metered $0.09647. All six completions stopped normally and scored `wrong_answer`. Replaying the saved predictions reproduced every verdict. All six still differed after ignoring boundary whitespace in the payload. v0.4.1 remains the leading candidate on the matched selection sets, and this result provides no evidence of transfer to the six new programs. [Final receipt](../../competition/output_prediction/evaluation/v0.4.1-final-result.json) · [Modal run](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-nM2rEDvswwkjeW3S4E3sOX)

The [replay instructions](../../competition/output_prediction/evaluation/README.md#replay-the-selected-v041-final) regenerate the score from the saved predictions. The private evidence package records the sealed result. The public v0.4.1 artifacts and the three-seed base-and-adapter rerun are recorded in [the reproduction entry](../PROGRESS.md#v041-reproduction-and-public-hub-release-on-2026-12-10).

## v0.4.2 expansion on 2026-12-10

v0.4.2 retained all 15 v0.4.1 training examples and added four reviewed full-stdout programs for generator delegation, lexical ordering, closure rebinding, and recursive termination. Two independent authors supplied eight drafts. The four selected programs passed five isolated CPython 3.12.16 checks apiece and 534 overlap comparisons with zero flags. Development and regression stayed byte-identical to v0.4.1. The release grew by 26.7%. It used the same pinned base, rank, alpha, and seed, with a fresh LoRA trained over two epochs and eight optimizer updates. Training and checkpoint save took 56.03 seconds on one H100. [Training manifest](../../competition/output_prediction/splits/v0.4.2/manifest.json) · [Training run](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-WqiVUzPGPZoSnAtZwlLd73)

The predeclared gate required an improvement on the independent confirmation panel at every seed, preservation of all historical and original diagnostic passes, and 22/22 retention. The same results held at seeds 17, 29, and 43.

| Split | v0.4.1 | v0.4.2 | Case-level change |
| --- | --- | --- | --- |
| Development | 6/6 | 6/6 | Same six correct |
| Regression | 5/8 | 5/8 | Gained late-binding closure and lost generator exhaustion |
| Original diagnostic | 4/12 | 3/12 | Lost `v04-diag-4-01`, the lexical-order control |
| Independent confirmation | 3/12 | 3/12 | Same three correct |
| Base-correct retention | 22/22 | 22/22 | Same 22 correct |

Replaying the 360 completions across the two adapters reproduced all saved verdicts. v0.4.2 failed promotion and its checkpoint remains on the private Modal Volume. v0.4.1 stays selected with its existing one-shot result. Modal metered $0.52623 across v0.4.2 training and the three separate frozen evaluation jobs. [Comparison receipt](../../competition/output_prediction/evaluation/v0.4.2-comparison.json) · [Diagnostics](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-YKGkMyIPeBiNL8Xz8akpb6) · [Confirmation](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-ivfnBqquugLaEUpOIfxxaI) · [Retention](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-II24CbMMzQSIG4LqIcJEbf)

## v0.4.3 one-row recursion challenger on 2026-12-10

The [v0.4.3 freeze](../../competition/output_prediction/splits/v0.4.3/manifest.json) replaces the redundant asyncio row `pilot-935aeb0c353f518764c6` at its existing position with `sign-rail-capacity`, a full-stdout example of recursive early termination and return propagation. The other 14 training rows stayed in order and development and regression stayed byte-identical. A separate author produced the [fresh panel](../../competition/output_prediction/splits/diagnostic-challenger-v0.1/manifest.json) with six recursive cases and six controls. The lead reproduced all 13 new labels in five isolated CPython 3.12.16 executions per case. The freeze found zero flagged overlaps against earlier splits or between the panel and the replacement. [Training example](https://app.devin.ai/sessions/e26b6b6a93414f8b85d8a31a763d2c3f) · [Panel authoring](https://app.devin.ai/sessions/c1ef321c30f3420dae1a31a648c405f2)

The resolved recipe matched v0.4.1 apart from the dataset and output paths. The seed-42 run used all 15 rows and completed six optimizer updates over two epochs on one H100. The saved state and downloaded adapter hashes verified `checkpoint-6`. The worker took 151.39 seconds, including 64.49 seconds for training and save. Modal metered $0.76989 before credits across training and the five new evaluation jobs. [Training run](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-ZKbX0VabonzJHUvzda4Av3) · [Comparison and evidence hashes](../../competition/output_prediction/evaluation/v0.4.3-comparison.json)

| Split | v0.4.1 | v0.4.3 |
| --- | ---: | ---: |
| Development | 6/6 | 6/6 |
| Regression | 5/8 | 5/8 |
| Original diagnostics | 4/12 | 3/12 |
| Independent confirmation | 3/12 | 3/12 |
| Base-correct retention | 22/22 | 22/22 |
| Fresh full stdout | 0/12 | 0/12 |
| Fresh recursion subset | 0/6 | 0/6 |

Replaying all 360 completions reproduced the saved verdicts at inference seeds 17, 29, and 43. Both adapters ran on the fresh panel with identical evaluator sources and runtime. For the historical splits, replay used the stored v0.4.1 completions. The original diagnostic and retention locks recorded earlier launcher revisions and matching generation, prompt, and scorer sources. The only pass lost was the original lexical-order control `v04-diag-4-01`. Every fresh answer stopped normally and still differed from the reference after removing boundary whitespace. [v0.4.1 fresh run](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-PwLDF41LyUItudt3ScPb4Q) · [v0.4.3 fresh run](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-PFKaia3F5IvLaHPEbLFkYS)

**v0.4.1 stays selected.** The challenger gained no fresh cases and lost an existing pass. Its checkpoint remains on the private Modal Volume. A second training seed, data scaling, and a new sealed-final evaluation require a passing challenger.

## v0.4.8 and v0.4.9 execution-state comparison on 2026-12-10

The [corpus build](output-prediction-dataset.md#execution-state-drills-and-cpu-checks) kept all 15 v0.4.1
anchors and added 15 drills for terminal frames, caller returns, and iterator consumption. Both matched
arms attended the same token sequence on every row. v0.4.9 added loss on the execution trace in a second
assistant reply after the official answer. Both seed-42 adapters completed two epochs and ten optimizer
updates. Evaluation used the pinned answer-only prompt.

| Model | Fresh targeted | Controls | Protected historical | Retention | Seen drills |
| --- | ---: | ---: | ---: | ---: | ---: |
| v0.4.1 incumbent | 0/12 | 2/2 | 20/20 | 22/22 | 0/15 |
| v0.4.8 answer-only | 0/12 | 2/2 | 19/20 | 22/22 | 7/15 |
| v0.4.9 auxiliary trace | 0/12 | 2/2 | 17/20 | 22/22 | 4/15 |

**v0.4.1 stays selected.** The trace arm gained no fresh targeted exact passes and lost three protected
passes. On generator exhaustion, the correct payload is `(12, 0)`. The answer-only arm printed `12, 0`
and the trace arm printed `12, 12`. The comparison stopped at development. The independent blind set
remains unscored and seed-73 replication was gated on a qualifying result. [Selection run](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-LfAAAdjmHVgvuYWNj4qdU5)

## Final answer-only data comparison (v0.4.10 and v0.4.11)

The final iteration tested three new paired exercises on object identity and iterator state. Both
arms used one-turn completion-only supervision, 30 rows, two epochs, 10 updates, and training
seed 42 in the pinned Halo image. The treatment replaced six drill slots and kept the 15 anchors
and nine other drills at the same positions. The pinned collator and official evaluator agreed on
the prompt and answer spans. The control saw 1,136 answer-plus-EOS tokens and the treatment saw
1,242, a 9.3% increase. Each saw 60 shared reply markers and zero trace labels.

| Model | Fresh development | Fresh targeted | Controls | Protected historical | Retention |
| --- | ---: | ---: | ---: | ---: | ---: |
| v0.4.1 incumbent | 3/14 | 1/12 | 2/2 | 20/20 | 22/22 |
| v0.4.10 answer-only control | 3/14 | 1/12 | 2/2 | 19/20 | 22/22 |
| v0.4.11 paired-data treatment | 4/14 | 2/12 | 2/2 | 19/20 | 22/22 |

The treatment gained one easy iterator solve over both comparators. It printed `5`, `8/11`, and
`dry` on the three required lines. Both comparators printed `2`, `5/8`, and `dry`. Both trained
arms lost the protected exhaustion case by printing `12, 0` without the tuple parentheses.
All three greedy seeds produced identical completions within each arm.

**Stop at development and retain v0.4.1.** The gate required two net genuine solves across skills,
a gain at medium or transfer difficulty, and full protection and retention. The reserved blind
panel, seed-73 replication, and the locked final stayed closed. The frozen evidence and replay
commands are in the private session handoff. [Selection run](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-xdXgyLfQxoWg0BV3n94AM5)

The post-decision replay scored the six original diagnostics with the saved checkpoints. The incumbent
scored 4/6 and both new arms scored 3/6. Every model answered both generator resumption cases correctly
and missed the snapshot variant of the closure pair. The treatment missed both iterator reuse variants.
[Diagnostic run](https://modal.com/apps/neomatrix369/white-circle-halo-hackathon/ap-XJmch48wjEEljqsJsWp9hX)

## Private Hugging Face versions

These revisions were published while the staging repositories were private. Both repositories became public on 2026-12-12; anonymous API checks confirmed `private: false` and `gated: false` at the revisions recorded in [PROGRESS.md](../PROGRESS.md).

| Dataset tag and commit | Modal run and model tag | Model commit |
| --- | --- | --- |
| [v0.1](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/4f17a719e8bc51fb6c12cbae84ec1610e834f594) | `ministral-pilot-v01-20261209` | [`2cea3e4`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/2cea3e4c31305c3f91c9d0a604673feaf15e084c) |
| [v0.1](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/4f17a719e8bc51fb6c12cbae84ec1610e834f594) | `ministral-sft-v01-seed42-20261209` | [`a4139d7`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/a4139d74e17493186b400977c786b95b57ddf4b3) |
| [v0.2](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/5befca96162e77c1612b57188b56c36befa6a991) | `ministral-sft-v02-seed42-20261209` | [`d24a2d4`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/d24a2d4b57f1de56c39cf11766178cdbbe56d202) |
| [v0.3](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/64ed84f0ebed0760d320d2405a015b1a32034a4c) | `ministral-sft-v03-seed42-20261209` | [`0be8c9c`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/0be8c9ce49a6032efa32c68eec59ad0455f1a2c2) |
| [v0.4](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/0be5d0fe0374640e9fe50ff8da75c3867df9a795) | `ministral-sft-v04-seed42-20261210` | [`eade3c2`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/eade3c2cac7ddccbfd207608fd0b32b3b3144444) |
| [v0.4.1](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/c0948811ac4c3e5fc0aa132a73ff2c37d0156046) | `ministral-sft-v041-seed42-20261210` | [`3c88553`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/3c8855353bb4bab636067d833872cd87437f5cc1) |
| [v0.4.4](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/d9588911a66992ac74529c45cf40b5fb0ee669ed) | `ministral-sft-v044-seed42-20261210` | [`f34247c`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/f34247c6ef217f48be31efb81c37767cd89a845b) |
| [v0.4.5](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/d436d8b74f831275d61fb94d99c54283be25b816) | `ministral-sft-v045-matched-f6923339` | [`12b9e95`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/12b9e9574dfb39cc9ba0e3f08c3d2281760e61a0) |
| [v0.4.6](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/bde620d3a4f698dfb7d56463d3eccf1bdbfbace8) | `ministral-sft-v046-matched-f6923339` | [`aae8079`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/aae807955fafa7789a4c9d7969ed574daab697e0) |
| [v0.4.7](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/ecd078bb2d728b6934d557fc9327e1635285283e) | `ministral-sft-v047-matched-f6923339` | [`a4fd7d6`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/a4fd7d66ce943d2e3d18ebde3e4a8d3a301d8d21) |
| [v0.4.8](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/b0c6748726acbf9125fa711bb335124e3ac4d9b5) | `ministral-sft-v048-state-seed42-0f8e9b77` | [`8eae71a`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/8eae71aedffd464c5d5774378f82eedbb20b6358) |
| [v0.4.9](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/a4fca5ff494e9d0671377bd3bcb403253ef56444) | `ministral-sft-v049-state-seed42-0f8e9b77` | [`24c8698`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/24c8698304b97c8babcc368ae5f4b08884b9f70d) |
| [v0.4.10](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/80eb0a663346d4b810f0d57c49530bbf07b30009) | `ministral-sft-v0410-data-seed42-0f8e9b77` | [`7346578`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/7346578c89f6f5b2e4f99f95421e9ccad89430f6) |
| [v0.4.11](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/be619db81c73c384453a2787e1877656e2dc34a6) | `ministral-sft-v0411-data-seed42-0f8e9b77` | [`0bb5bab`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/0bb5babc7936a6d7293d5c914d17e15fb7784a7f) |

The [v0.4.4 run record](output-prediction-v0.4.4.md) records the 30-row experiment and the failed promotion decision. Its then-private staging dataset release includes the four non-final splits. The 12-case final panel remains sealed and unscored.

The original pilot ran in `neomatrix369/main`. Its published checkpoint came from the verified copy on the competition Volume. The pilot's Hub provenance records the frozen v0.1 JSONL digest. The dataset commit link for that pilot is in its Modal receipt.

v0.4.2 and v0.4.3 were Modal-only challengers. For published adapters, `halo-runs:/evaluations/<run-id>/hub-model.json` records both immutable Hub revisions and their tags. The v0.2 and v0.3 data releases include the exact canonical files along with the Parquet splits. The uploaded adapter bytes match the hashes recorded by development and regression evaluation. See [Publish trained versions](../../competition/output_prediction/evaluation/README.md#publish-trained-versions) for the automatic upload and recovery commands.

## Recovered W&B summaries for v0.4.5–v0.4.7

The private W&B project retains these run summaries. Accuracy values are recorded as W&B means;
the full evaluation receipts remain on the Modal Volume.

| Run ID (W&B group) | Updates | W&B `train/loss` | Run seconds | Dev mean accuracy | Regression mean accuracy | Diagnostic mean accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ministral-sft-v045-matched-f6923339` | 6 | 0.525184 | 745.081 | 1.000000 | 0.500000 | 0.3203125 |
| `ministral-sft-v046-matched-f6923339` | 10 | 0.539941 | 415.939 | 1.000000 | 0.625000 | 0.3437500 |
| `ministral-sft-v047-matched-f6923339` | 10 | 0.710403 | 452.440 | 1.000000 | 0.625000 | 0.3671875 |

The three W&B metric records do not contain their Modal app IDs. Four Modal apps named
`halo-v045-matched` total **$4.75161695**; their individual IDs and charges are in the
[Modal cost register](modal-cost-reconciliation-2026-12-12.md). Do not allocate those four app costs
among the three model runs without a run-to-app receipt.
