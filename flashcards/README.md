# Halo project flashcards

Four judge-facing slides tell the `ft-mistral` story from the first Python output-prediction pilot through the latest recorded iteration. The cards reflect evidence available on December 9, 2026.

| Card | Contents |
| --- | --- |
| [01-start.html](01-start.html) | The starting goal, model and scoring approach |
| [02-pivot.html](02-pivot.html) | The errors behind the change to the training mix |
| [03-milestones.html](03-milestones.html) | The dated path from branch setup to the controlled v0.3 run |
| [04-current-state.html](04-current-state.html) | Base and adapter scores on the matched cases, plus the next evaluation |

## View or export

Open each HTML file directly in a current browser. Use full-screen mode on a 16:9 display and step through the files in order.

Keep the `.html` files as the versioned originals. Each file is plain text with inline CSS and lossless SVG markup and works offline. Save any exports outside the repository.

- For PNG, capture a 1920×1080 browser viewport at 100% zoom. Use a full-viewport capture to exclude browser chrome.
- For PDF, use Chrome’s Print dialog and select **Save as PDF**. Enable background graphics and disable browser headers and footers. Each card is sized for one 16×9-inch page.

## Evidence

Each card footer links to the source commits using six-character IDs. The linked records below explain the scoring and decisions.

- **Starting point.** The internal competition playbook records the initial pilot plan. Git commit [`1b816b`](https://github.com/neomatrix369/halo-private/commit/1b816b27c4b347822ae55032312100a264a10208) records the opening of `ft-mistral`. The [submission draft](../competition/SUBMISSION.md) identifies the model and exact-match scoring.
- **Pilot and pivot.** The [run ledger](../agent-docs/PROGRESS.md) records the December 8 dataset freeze and H100 smoke. The [v0.1 error review](../agent-docs/PROGRESS.md#v01-candidate-error-review-and-decision-on-2026-12-09) explains why the training mix changed. The [iteration notes](../agent-docs/data/output-prediction-iteration.md) record the v0.2 diagnostic and the v0.3 run with prompt wording held fixed.
- **Current score.** The [v0.3 controlled run](../agent-docs/data/output-prediction-iteration.md#v03-controlled-run-and-route-decision) gives 6/6 on development at each matched seed. The [original v0.1 holdout](../agent-docs/PROGRESS.md#held-out-comparison-on-2026-12-09) gave 0/6 for each model at each seed. The [fresh v0.3 holdout](../agent-docs/data/output-prediction-iteration.md#split-freeze-and-audit) was frozen and remains unscored, as marked on the card.
