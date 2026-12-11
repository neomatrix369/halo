"""Canonical-row guard and kept-record conversion for the SFT converter."""

import unittest

from competition.output_prediction.halo_sft.convert import convert_records, to_sft_row


def kept_record(record_id="x"):
    return {
        "id": record_id,
        "status": "kept",
        "family": "test",
        "target_mode": "full_stdout",
        "question": "What does the program print?",
        "code": "print(1)",
        "answer": "1",
    }


class TestCanonicalGuard(unittest.TestCase):
    def test_to_sft_row_rejects_a_record_without_status(self):
        with self.assertRaisesRegex(ValueError, "canonical row"):
            to_sft_row({"id": "x"})

    def test_convert_records_rejects_a_record_without_status(self):
        with self.assertRaisesRegex(ValueError, "canonical row"):
            list(convert_records([{"id": "x"}]))

    def test_kept_record_converts(self):
        rows = convert_records([kept_record()])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], "x")
        self.assertEqual(rows[0]["messages"][-1]["content"], "<answer>1</answer>")
