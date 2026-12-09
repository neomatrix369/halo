"""Check the evaluator's split routing and adapter-loading contract."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ..halo_sft.convert import to_sft_row
from . import evaluate
from .evaluate import load_adapter

SETTINGS = {"model": "example/base", "model_revision": "a" * 40}
ADAPTER_REVISION = "b" * 40


class TestEvaluationSplits(unittest.TestCase):
    def test_final_split_requires_explicit_selection(self) -> None:
        cases = (
            ([], ("dev", "regression")),
            (["--tokenizer-only"], ("dev", "regression")),
            (["--split", "final_eval", "--split", "regression"], ("final_eval", "regression")),
        )
        # Interrupt after split selection, before generation can load model weights.
        for arguments, expected in cases:
            with self.subTest(arguments=arguments):
                with (
                    patch.object(sys, "argv", ["evaluate", *arguments]),
                    patch.object(evaluate, "load_tokenizer"),
                    patch.object(evaluate, "preflight", side_effect=RuntimeError("stop at preflight")) as preflight,
                    self.assertRaisesRegex(RuntimeError, "stop at preflight"),
                ):
                    evaluate.main()
                self.assertEqual(tuple(preflight.call_args.args[1]), expected)

    def test_hub_evaluation_uses_only_selected_verified_conversations(self):
        selected = ("final_eval", "regression")
        hub_rows = {name: [to_sft_row(row) for row in rows] for name, rows in evaluate.load_splits(selected).items()}
        args = ["evaluate", "--hub-dataset", "--split", "final_eval", "--split", "regression"]
        load_path = "competition.output_prediction.halo_sft.build_hf_release.load_pilot_hub_splits"
        with (
            patch.object(sys, "argv", args),
            patch(load_path, return_value=(hub_rows, {})) as load,
            patch.object(evaluate, "load_tokenizer"),
            patch.object(evaluate, "preflight", side_effect=RuntimeError("stop at preflight")) as preflight,
            self.assertRaisesRegex(RuntimeError, "stop at preflight"),
        ):
            evaluate.main()
        load.assert_called_once_with(selected)
        for name, rows in preflight.call_args.args[1].items():
            self.assertIs(rows[0]["messages"], hub_rows[name][0]["messages"])

        hub_rows["final_eval"][0]["messages"][-1]["content"] = "a different label"
        with (
            patch.object(sys, "argv", args),
            patch(load_path, return_value=(hub_rows, {})),
            patch.object(evaluate, "load_tokenizer") as tokenizer,
            self.assertRaisesRegex(ValueError, "pinned Hub rows differ"),
        ):
            evaluate.main()
        tokenizer.assert_not_called()


class TestAdapterLoading(unittest.TestCase):
    def setUp(self):
        self.model = object()
        self.config = SimpleNamespace(base_model_name_or_path=SETTINGS["model"], revision=SETTINGS["model_revision"])
        self.read_config = Mock(return_value=self.config)
        self.load_weights = Mock()
        peft = SimpleNamespace(
            PeftConfig=SimpleNamespace(from_pretrained=self.read_config),
            PeftModel=SimpleNamespace(from_pretrained=self.load_weights),
        )
        peft_module = patch.dict(sys.modules, {"peft": peft})
        peft_module.start()
        self.addCleanup(peft_module.stop)

    def test_loads_pinned_hub_adapter_with_strict_tensor_validation(self):
        result = load_adapter(self.model, "example/adapter", ADAPTER_REVISION, SETTINGS)

        self.read_config.assert_called_once_with("example/adapter", revision=ADAPTER_REVISION)
        self.load_weights.assert_called_once_with(
            self.model,
            "example/adapter",
            config=self.config,
            revision=ADAPTER_REVISION,
            is_trainable=False,
            strict_adapter_check="error",
        )
        self.assertIs(result, self.load_weights.return_value)

    def test_rejects_local_adapter_without_a_declared_base_revision(self):
        self.config.revision = None
        with self.assertRaisesRegex(ValueError, "Adapter base revision"):
            load_adapter(self.model, "/checkpoints/pilot", None, SETTINGS)
        self.load_weights.assert_not_called()

    def test_rejects_an_adapter_with_conflicting_base_metadata_before_loading_weights(self):
        cases = (
            (SimpleNamespace(base_model_name_or_path="example/other", revision=None), "Adapter base model"),
            (
                SimpleNamespace(base_model_name_or_path=SETTINGS["model"], revision=ADAPTER_REVISION),
                "Adapter base revision",
            ),
        )
        for config, message in cases:
            with self.subTest(message=message):
                self.read_config.return_value = config
                with self.assertRaisesRegex(ValueError, message):
                    load_adapter(self.model, "example/adapter", ADAPTER_REVISION, SETTINGS)
                self.load_weights.assert_not_called()

    def test_incomplete_adapter_checkpoint_fails_loading(self):
        def load_incomplete_adapter(*args, strict_adapter_check="warn", **kwargs):
            if strict_adapter_check == "error":
                raise RuntimeError("missing adapter keys")
            return self.model

        self.load_weights.side_effect = load_incomplete_adapter
        with self.assertRaisesRegex(RuntimeError, "missing adapter keys"):
            load_adapter(self.model, "example/adapter", ADAPTER_REVISION, SETTINGS)
