# Halo project flashcards

Four judge-facing slides tell the `ft-mistral` story from the first Python output-prediction pilot through candidate selection, the sealed test, and the v0.4.4 scaling comparison. Results are current through December 10, 2026 UTC.

| Card | Contents |
| --- | --- |
| [01-start.html](01-start.html) | The starting goal, model and scoring approach |
| [02-pivot.html](02-pivot.html) | The errors behind the change to the training mix |
| [03-milestones.html](03-milestones.html) | From branch setup through candidate selection and the later challengers |
| [04-current-state.html](04-current-state.html) | Historical comparisons, the sealed result, and the pending judge rerun |

## View or export

Open each HTML file directly in a current browser. Use full-screen mode on a 16:9 display and step through the files in order.

Keep the `.html` files as the versioned originals. Each file is plain text with inline CSS and lossless SVG markup and works offline. Save any exports outside the repository.

- For PNG, capture a 1920×1080 browser viewport at 100% zoom. Use a full-viewport capture to exclude browser chrome.
- For PDF, use Chrome’s Print dialog and select **Save as PDF**. Enable background graphics and disable browser headers and footers. Each card is sized for one 16×9-inch page.

## Evidence

Card footers link to source commits or artifact revisions using six-character IDs. The linked records below explain the scoring and decisions.

- **Starting point.** The internal competition playbook records the initial pilot plan. Git commit [`1b816b`](https://github.com/neomatrix369/halo-private/commit/1b816b27c4b347822ae55032312100a264a10208) records the opening of `ft-mistral`. The [submission draft](../competition/SUBMISSION.md) identifies the model and exact-match scoring.
- **Pilot and pivot.** The [run ledger](../agent-docs/PROGRESS.md) records the December 8 dataset freeze and H100 smoke. The [v0.1 error review](../agent-docs/PROGRESS.md#v01-candidate-error-review-and-decision-on-2026-12-09) explains why the training mix changed. The [iteration notes](../agent-docs/data/output-prediction-iteration.md) record the v0.2 diagnostic and the v0.3 run with prompt wording held fixed.
- **Matched progress.** Historical development and regression went from 0/6 and 0/8 for the base to 4/6 and 3/8 for v0.1, 4/6 and 4/8 for v0.2, and 6/6 and 4/8 for v0.3. v0.4.1 reached 6/6 and 5/8 and preserved all 22 base-correct cases at each of seeds 17, 29, and 43. The retention panel contains 21 first-line cases and one full-stdout case. [v0.1–v0.3](../agent-docs/data/output-prediction-iteration.md#v03-controlled-run-and-route-decision) · [v0.4.1 comparison](../competition/output_prediction/evaluation/v0.4-comparison.json)
- **Sealed evaluation.** v0.3 and v0.4.1 each scored 0/6 on their own independently frozen full-stdout panels, in one pass at seed 17. The selected v0.4.1 run replayed all six verdicts. Its public three-seed judge rerun and artifact packaging are pending. [v0.3 receipt](../competition/output_prediction/evaluation/v0.3-final-result.json) · [v0.4.1 receipt](../competition/output_prediction/evaluation/v0.4.1-final-result.json)

### Why v0.4.1 stayed selected

All four runs below scored 6/6 on historical development and 22/22 on base-correct retention at each matched inference seed. Two challengers matched the historical regression total while losing an original diagnostic pass. The 30-row run gained no matched cases and lost the generator-exhaustion pass. Both the 15-row baseline and 30-row run used six optimizer updates. The larger run completed 1.2 epochs, compared with two for v0.4.1.

| Adapter | Train rows | Historical regression | Original diagnostic | Independent confirmation | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| v0.4.1 | 15 | 5/8 | 4/12 | 3/12 | [Selected](../agent-docs/data/output-prediction-iteration.md#v04-and-v041-comparison-on-2026-12-10) |
| v0.4.2 | 19 | 5/8 | 3/12 | 3/12 | [No promotion](../competition/output_prediction/evaluation/v0.4.2-comparison.json) |
| v0.4.3 | 15 | 5/8 | 3/12 | 3/12 | [No promotion](../competition/output_prediction/evaluation/v0.4.3-comparison.json) |
| v0.4.4 | 30 | 4/8 | 4/12 | 3/12 | [No promotion](../agent-docs/data/output-prediction-v0.4.4.md#matched-results) |

v0.4.1 and v0.4.3 each scored 0/12 on the fresh full-stdout panel, including 0/6 on recursion. v0.4.1 and v0.4.4 each scored 1/6 development, 1/8 regression, and 0/12 blind diagnostics on the v0.4.4 fresh panels. The separate v0.4.4 12-case final panel remains sealed and unscored. [Recursion report](../agent-docs/data/output-prediction-iteration.md#v043-one-row-recursion-challenger-on-2026-12-10) · [Scaling report](../agent-docs/data/output-prediction-v0.4.4.md)

### Weights & Biases coverage

The `sadhak001/halo-output-prediction` project contained one finished run as of December 10. The run logged one training step and one loss value. Candidate scores on the cards come from the committed evaluation receipts. [W&B run](https://wandb.ai/sadhak001/halo-output-prediction/runs/436glpbf) · [Tracking setup](../competition/output_prediction/evaluation/README.md#weights--biases)

## Model and dataset versions

The published LoRA adapters use [Ministral 3 8B Instruct BF16 at `fb3313`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2). The two v0.1 runs produced distinct checkpoints for the same dataset version. Each private Hugging Face link below uses the full revision. The adapter's `provenance.json` records its run ID, base revision, training data hashes, checkpoint hashes, and evaluation evidence.

| Run | Matching dataset release | LoRA adapter | Provenance |
| --- | --- | --- | --- |
| Original v0.1 pilot | [v0.1 · `4f17a7`](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/4f17a719e8bc51fb6c12cbae84ec1610e834f594) | [`2cea3e`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/2cea3e4c31305c3f91c9d0a604673feaf15e084c) | [Run record](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/blob/2cea3e4c31305c3f91c9d0a604673feaf15e084c/provenance.json) |
| Full v0.1 candidate | [v0.1 · `4f17a7`](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/4f17a719e8bc51fb6c12cbae84ec1610e834f594) | [`a4139d`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/a4139d74e17493186b400977c786b95b57ddf4b3) | [Run record](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/blob/a4139d74e17493186b400977c786b95b57ddf4b3/provenance.json) |
| v0.2 diagnostic | [v0.2 · `5befca`](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/5befca96162e77c1612b57188b56c36befa6a991) | [`d24a2d`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/d24a2d4b57f1de56c39cf11766178cdbbe56d202) | [Run record](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/blob/d24a2d4b57f1de56c39cf11766178cdbbe56d202/provenance.json) |
| v0.3 controlled run | [v0.3 · `64ed84`](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/64ed84f0ebed0760d320d2405a015b1a32034a4c) | [`0be8c9`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/0be8c9ce49a6032efa32c68eec59ad0455f1a2c2) | [Run record](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/blob/0be8c9ce49a6032efa32c68eec59ad0455f1a2c2/provenance.json) |
| v0.4 challenger | [v0.4 · `0be5d0`](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/0be5d0fe0374640e9fe50ff8da75c3867df9a795) | [`eade3c`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/eade3c2cac7ddccbfd207608fd0b32b3b3144444) | [Run record](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/blob/eade3c2cac7ddccbfd207608fd0b32b3b3144444/provenance.json) |
| v0.4.1 selected | [v0.4.1 · `c09488`](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/c0948811ac4c3e5fc0aa132a73ff2c37d0156046) | [`3c8855`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/3c8855353bb4bab636067d833872cd87437f5cc1) | [Final lock](../competition/output_prediction/evaluation/v0.4.1-final-lock.json) |
| v0.4.4 scaling challenger | [v0.4.4 · `d95889`](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/d9588911a66992ac74529c45cf40b5fb0ee669ed) | [`f34247`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/f34247c6ef217f48be31efb81c37767cd89a845b) | [Run record](../agent-docs/data/output-prediction-v0.4.4.md#private-hugging-face-sync) |

The original pilot trained on frozen v0.1 JSONL. The historical development and regression rows stayed unchanged across the matched comparisons. The v0.4.2 and v0.4.3 checkpoints remain on the private Modal Volume.
