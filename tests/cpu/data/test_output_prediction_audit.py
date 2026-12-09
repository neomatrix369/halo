"""Exact-output comparison tests for the source audit."""

import unittest
from hashlib import sha256
from zipfile import ZipFile

import pytest

from competition.output_prediction.audit import audit_source
from competition.output_prediction.audit.audit_source import requested_output


def test_source_archive_parses_the_checked_snapshot(tmp_path, monkeypatch):
    path = tmp_path / "source.zip"
    payload = b'{"id": "reviewed"}\n'
    with ZipFile(path, "w") as archive:
        archive.writestr(audit_source.ARCHIVE_ROOT + "tasks.jsonl", payload)
        archive.writestr(
            audit_source.ARCHIVE_ROOT + "MANIFEST.sha256", f"{sha256(payload).hexdigest()}  tasks.jsonl\n"
        )
    snapshot = path.read_bytes()
    monkeypatch.setattr(audit_source, "ARCHIVE_SHA256", sha256(snapshot).hexdigest())

    def open_snapshot(stream):
        assert hasattr(stream, "read"), "archive must be parsed from the checked bytes, not reopened by path"
        assert stream.read() == snapshot
        stream.seek(0)
        return ZipFile(stream)

    monkeypatch.setattr(audit_source, "ZipFile", open_snapshot)
    assert audit_source.load_source(path) == [{"id": "reviewed"}]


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
