"""Regression checks for deterministic generation and execution-based labels."""

import unittest
from unittest.mock import patch

import pytest

from competition.output_prediction.pilot import labeler
from competition.output_prediction.pilot.generator import generate_candidates


class PilotTest(unittest.TestCase):
    def test_fixed_seed_reproduces_order_and_content(self):
        rows = generate_candidates(seed=1729, n=24)
        self.assertEqual(rows, generate_candidates(seed=1729, n=24))
        self.assertNotEqual(rows, generate_candidates(seed=1730, n=24))
        self.assertEqual(len({row["id"] for row in rows}), 24)
        self.assertGreaterEqual(len({row["family"] for row in rows}), 6)
        self.assertEqual({row["target_mode"] for row in rows}, {"first_line", "full_stdout"})

    def test_inconsistent_later_stdout_excludes_even_first_line_item(self):
        candidate = generate_candidates(seed=1729, n=2)[1]
        self.assertEqual(candidate["target_mode"], "first_line")
        with patch.object(
            labeler, "run_snippet", side_effect=[("same\na\n", None)] * 4 + [("same\nb\n", None)]
        ) as run:
            row = labeler.label_candidate(candidate, seed=1729, python_version="test")
        self.assertEqual(run.call_count, 5)
        self.assertEqual(row["runs"], 5)
        self.assertEqual(row["status"], "excluded")
        self.assertFalse(row["outputs_consistent"])
        self.assertEqual(row["exclusion_reason"], "inconsistent_stdout")
        self.assertEqual(row["answer"], "")

    def test_first_line_preserves_spaces_and_omits_newline(self):
        candidate = generate_candidates(seed=1729, n=2)[1]
        with patch.object(labeler, "run_snippet", return_value=("  same  \nother\n", None)):
            row = labeler.label_candidate(candidate, seed=1729, python_version="test")
        self.assertEqual(row["status"], "kept")
        self.assertIsNone(row["exclusion_reason"])
        self.assertEqual(row["answer"], "  same  ")

    def test_full_stdout_omits_only_one_trailing_lf(self):
        candidate = generate_candidates(seed=1729, n=1)[0]
        self.assertEqual(candidate["target_mode"], "full_stdout")
        for stdout, expected in [("  first \nlast\n\n", "  first \nlast\n"), ("no newline", "no newline")]:
            with self.subTest(stdout=stdout), patch.object(labeler, "run_snippet", return_value=(stdout, None)):
                row = labeler.label_candidate(candidate, seed=1729, python_version="test")
            self.assertEqual(row["status"], "kept")
            self.assertEqual(row["answer"], expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
