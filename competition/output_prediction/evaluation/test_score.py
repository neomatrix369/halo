"""Manually labeled scorer cases, including whitespace and first-line false positives."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from competition.output_prediction.evaluation.score import score, verdict
from competition.output_prediction.halo_sft.convert import read_jsonl


class TestExactAnswer(unittest.TestCase):
    def test_known_completions(self):
        cases = (
            ("complete stdout", "ready\ndone", "<answer>ready\ndone</answer>", "stop", "correct"),
            ("reordered stdout", "ready\ndone", "<answer>done\nready</answer>", "stop", "wrong_answer"),
            ("extra final LF", "ready\ndone", "<answer>ready\ndone\n</answer>", "stop", "wrong_answer"),
            ("first line", "ready", "<answer>ready</answer>", "stop", "correct"),
            ("extra line", "ready", "<answer>ready\ndone</answer>", "stop", "wrong_answer"),
            ("preserve payload", "  α\t \n", " \t<answer>  α\t \n</answer>\n", "stop", "correct"),
            ("trimmed payload", "  α\t \n", "<answer>α</answer>", "stop", "wrong_answer"),
            ("empty payload", "", "<answer></answer>", "stop", "correct"),
            ("empty completion", "", "", "stop", "invalid_answer"),
            ("explanation", "ready", "Output: <answer>ready</answer>", "stop", "invalid_answer"),
            ("multiple tags", "ready", "<answer>ready</answer><answer>ready</answer>", "stop", "invalid_answer"),
            ("capped answer", "ready", "<answer>ready</answer>", "length", "truncated"),
        )
        for name, answer, completion, reason, expected in cases:
            with self.subTest(name=name):
                self.assertEqual(verdict({"id": name, "answer": answer}, completion, reason), expected)

    def test_saved_predictions_replay_without_changing_whitespace_or_verdicts(self):
        rows = [
            {"id": "multiline", "answer": " α\t\n", "family": "test", "target_mode": "full_stdout"},
            {"id": "capped", "answer": "ready", "family": "test", "target_mode": "full_stdout"},
        ]
        predictions = [
            {"id": "multiline", "completion": " <answer> α\t\n</answer>\n", "finish_reason": "stop"},
            {"id": "capped", "completion": "<answer>ready</answer>", "finish_reason": "length"},
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "dev-seed-17.jsonl"
            report = score(rows, predictions, predictions_path=path)
            saved = read_jsonl(path)

        self.assertEqual(saved, predictions)
        self.assertEqual(report["per_row"], {"multiline": "correct", "capped": "truncated"})
        self.assertEqual(score(rows, saved), report)

    def test_missing_prediction_is_infrastructure_failure(self):
        with self.assertRaisesRegex(ValueError, "did not return a completion"):
            verdict({"id": "missing", "answer": ""}, None, "error")
