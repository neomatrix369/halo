"""Exact-output comparison tests for the source audit."""

import unittest

import pytest

from competition.output_prediction.audit.audit_source import requested_output


class LabelComparisonTest(unittest.TestCase):
    def test_first_line_does_not_flatten_full_stdout(self):
        stdout = "main\ntimer\n"
        self.assertEqual(requested_output(stdout, "first_line"), "main")
        self.assertEqual(requested_output(stdout, "full_stdout"), "main\ntimer")
        self.assertNotEqual(requested_output(stdout, "full_stdout"), "main")

    def test_preserves_spaces_punctuation_and_blank_lines(self):
        self.assertEqual(requested_output(" two words. \n\n", "full_stdout"), " two words. \n")
        self.assertEqual(requested_output("\nnext\n", "first_line"), "")
        self.assertEqual(requested_output("two words.", "first_line"), "two words.")
        self.assertEqual(requested_output("no newline", "full_stdout"), "no newline")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
