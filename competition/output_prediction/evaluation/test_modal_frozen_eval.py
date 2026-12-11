"""Check the sealed-run freeze gate without Modal credentials."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


def load_frozen():
    app = SimpleNamespace(function=lambda **_: lambda func: func, local_entrypoint=lambda: lambda func: func)
    image = SimpleNamespace()
    image.entrypoint = image.env = lambda _: image
    modal = SimpleNamespace(
        App=lambda _: app,
        Image=SimpleNamespace(from_registry=lambda _: image),
        Volume=SimpleNamespace(from_name=lambda *_, **__: SimpleNamespace(commit=Mock())),
        Secret=SimpleNamespace(from_name=lambda *_, **__: None),
        is_local=lambda: False,
    )
    spec = importlib.util.spec_from_file_location(
        "modal_frozen_eval_test", Path(__file__).with_name("modal_frozen_eval.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modal=modal):
        spec.loader.exec_module(module)
    return module


class TestCheckFinalFreeze(unittest.TestCase):
    def setUp(self):
        self.frozen = load_frozen()
        self.lock = {"run_id": "ministral-v044-sealed-final-once"}

    def test_missing_frozen_evidence_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "matching final lock"):
            self.frozen.check_final_freeze(self.lock, None)

    def test_mismatched_run_lock_is_rejected(self):
        frozen = {"run": {"run_id": "another-run"}, "retention": {"passed": True}}
        with self.assertRaisesRegex(ValueError, "matching final lock"):
            self.frozen.check_final_freeze(self.lock, frozen)

    def test_failed_retention_is_rejected(self):
        frozen = {"run": self.lock, "retention": {"passed": False}}
        with self.assertRaisesRegex(ValueError, "matching final lock"):
            self.frozen.check_final_freeze(self.lock, frozen)

    def test_v041_requires_the_promotion_gate(self):
        lock = {**self.lock, "run_id": self.frozen.V041_FINAL_RUN_ID}
        frozen = {
            "run": lock,
            "retention": {"passed": True},
            "selection": {"promotion_passed": False},
        }
        with self.assertRaisesRegex(ValueError, "promotion gate"):
            self.frozen.check_final_freeze(lock, frozen)

    def test_other_run_passes_with_matching_lock_and_retention(self):
        frozen = {"run": self.lock, "retention": {"passed": True}}
        self.assertIsNone(self.frozen.check_final_freeze(self.lock, frozen))
