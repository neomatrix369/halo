# Halo project flashcards

Four judge-facing slides tell the `ft-mistral` story from the first Python output-prediction pilot through the v0.3 release. The scores are from December 9, 2026. The Hugging Face artifact revisions were verified on December 10, 2026.

| Card | Contents |
| --- | --- |
| [01-start.html](01-start.html) | The starting goal, model and scoring approach |
| [02-pivot.html](02-pivot.html) | The errors behind the change to the training mix |
| [03-milestones.html](03-milestones.html) | The dated path from branch setup to pinned dataset and adapter releases |
| [04-current-state.html](04-current-state.html) | Base and adapter scores on the matched cases, plus the next evaluation |

## View or export

Open each HTML file directly in a current browser. Use full-screen mode on a 16:9 display and step through the files in order.

Keep the `.html` files as the versioned originals. Each file is plain text with inline CSS and lossless SVG markup and works offline. Save any exports outside the repository.

- For PNG, capture a 1920×1080 browser viewport at 100% zoom. Use a full-viewport capture to exclude browser chrome.
- For PDF, use Chrome’s Print dialog and select **Save as PDF**. Enable background graphics and disable browser headers and footers. Each card is sized for one 16×9-inch page.

## Evidence

Each card footer links to source commits using six-character IDs. The linked records below explain the scoring and decisions.

- **Starting point.** The internal competition playbook records the initial pilot plan. Git commit [`1b816b`](https://github.com/neomatrix369/halo-private/commit/1b816b27c4b347822ae55032312100a264a10208) records the opening of `ft-mistral`. The [submission draft](../competition/SUBMISSION.md) identifies the model and exact-match scoring.
- **Pilot and pivot.** The [run ledger](../agent-docs/PROGRESS.md) records the December 8 dataset freeze and H100 smoke. The [v0.1 error review](../agent-docs/PROGRESS.md#v01-candidate-error-review-and-decision-on-2026-12-09) explains why the training mix changed. The [iteration notes](../agent-docs/data/output-prediction-iteration.md) record the v0.2 diagnostic and the v0.3 run with prompt wording held fixed.
- **Current score.** The [v0.3 controlled run](../agent-docs/data/output-prediction-iteration.md#v03-controlled-run-and-route-decision) gives 6/6 on development at each matched seed. The [original v0.1 holdout](../agent-docs/PROGRESS.md#held-out-comparison-on-2026-12-09) gave 0/6 for each model at each seed. The [fresh v0.3 holdout](../agent-docs/data/output-prediction-iteration.md#split-freeze-and-audit) was frozen and remains unscored, as marked on the card.

## Model and dataset versions

All four LoRA adapters use [Ministral 3 8B Instruct BF16 at `fb3313`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2). The two v0.1 runs produced distinct checkpoints for the same dataset version. Each private Hugging Face link below uses the full revision. The adapter's `provenance.json` records its run ID, base revision, training data hashes, checkpoint hashes, and evaluation evidence.

| Run | Matching dataset release | LoRA adapter | Provenance |
| --- | --- | --- | --- |
| Original v0.1 pilot | [v0.1 · `4f17a7`](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/4f17a719e8bc51fb6c12cbae84ec1610e834f594) | [`2cea3e`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/2cea3e4c31305c3f91c9d0a604673feaf15e084c) | [Run record](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/blob/2cea3e4c31305c3f91c9d0a604673feaf15e084c/provenance.json) |
| Full v0.1 candidate | [v0.1 · `4f17a7`](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/4f17a719e8bc51fb6c12cbae84ec1610e834f594) | [`a4139d`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/a4139d74e17493186b400977c786b95b57ddf4b3) | [Run record](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/blob/a4139d74e17493186b400977c786b95b57ddf4b3/provenance.json) |
| v0.2 diagnostic | [v0.2 · `5befca`](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/5befca96162e77c1612b57188b56c36befa6a991) | [`d24a2d`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/d24a2d4b57f1de56c39cf11766178cdbbe56d202) | [Run record](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/blob/d24a2d4b57f1de56c39cf11766178cdbbe56d202/provenance.json) |
| v0.3 leading candidate | [v0.3 · `64ed84`](https://huggingface.co/datasets/neomatrix369/white-circle-halo-hackathon/tree/64ed84f0ebed0760d320d2405a015b1a32034a4c) | [`0be8c9`](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/tree/0be8c9ce49a6032efa32c68eec59ad0455f1a2c2) | [Run record](https://huggingface.co/neomatrix369/white-circle-halo-hackathon/blob/0be8c9ce49a6032efa32c68eec59ad0455f1a2c2/provenance.json) |

The original pilot trained on frozen v0.1 JSONL. The v0.2 and v0.3 adapters trained on their own frozen releases and were scored on development and regression rows from the pinned v0.1 Hub release. Those rows stayed unchanged across the iterations.
