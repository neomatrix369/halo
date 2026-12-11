"""Check the evaluator's split routing and adapter-loading contract."""

import json
import shutil
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from huggingface_hub.errors import LocalEntryNotFoundError

from competition.output_prediction.evaluation import evaluate, score
from competition.output_prediction.evaluation.evaluate import load_adapter
from competition.output_prediction.halo_sft.convert import to_sft_row

SETTINGS = {"model": "example/base", "model_revision": "a" * 40}
ADAPTER_REVISION = "b" * 40


class TestAnswerPreflight(unittest.TestCase):
    def test_rejects_eos_token_inside_supervised_answer(self):
        """CONTRACT_SHAPE: bounded-change."""
        row = {
            "id": "literal-eos",
            "messages": [
                {"role": "user", "content": "What does print('</s>') print?"},
                {"role": "assistant", "content": "<answer></s></answer>"},
            ],
        }
        tokenizer = Mock(bos_token_id=1, eos_token_id=2, pad_token_id=11)
        tokenizer.convert_tokens_to_ids.return_value = 4
        tokenizer.apply_chat_template.side_effect = (
            {"input_ids": [1, 4]},
            {"input_ids": [1, 4, 7, 2, 8, 2]},
        )
        tokenizer.decode.return_value = row["messages"][-1]["content"]
        settings = {"eos_token_id": 2, "pad_token_id": 11, "max_new_tokens": 16, "context_limit": 32}

        with self.assertRaisesRegex(ValueError, "literal-eos: reference answer contains an EOS token"):
            evaluate.preflight(tokenizer, {"train": [row]}, settings)


class TestEvaluationSplits(unittest.TestCase):
    def test_final_split_requires_explicit_selection(self) -> None:
        """CONTRACT_SHAPE: bounded-change."""
        settings_file = evaluate.ROOT / "inference.json"
        settings = json.loads(settings_file.read_text())
        frozen = evaluate.ROOT.parent / "splits" / settings["dataset_version"]
        manifest = json.loads((frozen / "manifest.json").read_text())
        with TemporaryDirectory() as directory:
            root = Path(directory) / "evaluation"
            splits = root.parent / "splits" / settings["dataset_version"]
            root.mkdir()
            splits.mkdir(parents=True)
            shutil.copyfile(settings_file, root / "inference.json")
            shutil.copyfile(frozen / "manifest.json", splits / "manifest.json")
            for name in ("dev", "regression"):
                filename = manifest["splits"][name]["file"]
                shutil.copyfile(frozen / filename, splits / filename)
            with (
                patch.object(evaluate, "ROOT", root),
                patch.object(score, "ROOT", root),
                patch.object(evaluate, "load_tokenizer"),
                patch.object(evaluate, "preflight", side_effect=RuntimeError("stop at preflight")) as preflight,
            ):
                for args in ([], ["--tokenizer-only"]):
                    with (
                        self.subTest(args=args),
                        patch.object(sys, "argv", ["evaluate", *args]),
                        self.assertRaisesRegex(RuntimeError, "stop at preflight"),
                    ):
                        evaluate.main()
                    self.assertEqual(tuple(preflight.call_args.args[1]), ("dev", "regression"))
                with (
                    patch.object(sys, "argv", ["evaluate", "--split", "final_eval"]),
                    self.assertRaises(FileNotFoundError) as error,
                ):
                    evaluate.main()
                self.assertEqual(Path(error.exception.filename).name, manifest["splits"]["final_eval"]["file"])

    def test_hub_evaluation_uses_only_selected_verified_conversations(self):
        """CONTRACT_SHAPE: bounded-change."""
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
        load.assert_called_once_with(selected, cache_dir=None, local_files_only=False)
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

    def test_loads_staged_adapter_with_strict_tensor_validation(self):
        """CONTRACT_SHAPE: bounded-change."""
        result = load_adapter(self.model, Path("/checkpoints/pilot"), SETTINGS)

        self.read_config.assert_called_once_with("/checkpoints/pilot", local_files_only=True)
        self.load_weights.assert_called_once_with(
            self.model,
            "/checkpoints/pilot",
            config=self.config,
            local_files_only=True,
            is_trainable=False,
            strict_adapter_check="error",
        )
        self.assertIs(result, self.load_weights.return_value)

    def test_hub_adapter_downloads_only_cache_misses_at_pinned_revision(self):
        """CONTRACT_SHAPE: bounded-change."""
        repo = "example/adapter"
        snapshot = f"/hub/snapshots/{ADAPTER_REVISION}"
        with patch(
            "huggingface_hub.hf_hub_download",
            side_effect=[
                f"{snapshot}/adapter_config.json",
                LocalEntryNotFoundError("not cached"),
                f"{snapshot}/adapter_model.safetensors",
            ],
        ) as download:
            self.assertEqual(evaluate.stage_hub_adapter(repo, ADAPTER_REVISION), Path(snapshot))
        self.assertEqual(
            [(entry.args, entry.kwargs) for entry in download.call_args_list],
            [
                ((repo, "adapter_config.json"), {"revision": ADAPTER_REVISION, "local_files_only": True}),
                ((repo, "adapter_model.safetensors"), {"revision": ADAPTER_REVISION, "local_files_only": True}),
                ((repo, "adapter_model.safetensors"), {"revision": ADAPTER_REVISION}),
            ],
        )

    def test_staging_copies_the_pinned_checkpoint_out_of_the_hub_cache(self):
        """CONTRACT_SHAPE: bounded-change."""
        with TemporaryDirectory() as directory:
            snapshot = Path(directory) / "snapshot"
            snapshot.mkdir()
            for name in evaluate.CHECKPOINT_FILES:
                (snapshot / name).write_bytes(name.encode())
            staged = snapshot.with_name("staged")
            args = [
                "evaluate",
                "--adapter",
                "example/adapter",
                "--adapter-revision",
                ADAPTER_REVISION,
                "--stage-adapter-to",
                str(staged),
            ]
            with (
                patch.object(sys, "argv", args),
                patch.object(evaluate, "stage_hub_adapter", return_value=snapshot) as download,
            ):
                evaluate.main()
            download.assert_called_once_with("example/adapter", ADAPTER_REVISION)
            shutil.rmtree(snapshot)
            for name in evaluate.CHECKPOINT_FILES:
                self.assertEqual((staged / name).read_bytes(), name.encode())

    def test_existing_predictions_dir_is_rejected_before_staging(self):
        """CONTRACT_SHAPE: bounded-change."""
        with TemporaryDirectory() as directory:
            args = [
                "evaluate",
                "--adapter",
                "example/adapter",
                "--adapter-revision",
                ADAPTER_REVISION,
                "--predictions-dir",
                directory,
            ]
            with (
                patch.object(sys, "argv", args),
                patch.object(evaluate, "stage_hub_adapter") as download,
                self.assertRaises(FileExistsError),
            ):
                evaluate.main()
            download.assert_not_called()

    def test_invalid_manifest_is_rejected_before_staging(self):
        """CONTRACT_SHAPE: bounded-change."""
        with TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            manifest.write_text("{}")
            args = [
                "evaluate",
                "--adapter",
                "example/adapter",
                "--adapter-revision",
                ADAPTER_REVISION,
                "--split",
                "diagnostic",
                "--dataset-manifest",
                str(manifest),
                "--dataset-manifest-sha256",
                "0" * 64,
            ]
            with (
                patch.object(sys, "argv", args),
                patch.object(evaluate, "stage_hub_adapter") as download,
                self.assertRaisesRegex(ValueError, "manifest SHA-256 mismatch"),
            ):
                evaluate.main()
            download.assert_not_called()

    def test_rejects_local_adapter_without_a_declared_base_revision(self):
        self.config.revision = None
        with self.assertRaisesRegex(ValueError, "Adapter base revision"):
            load_adapter(self.model, Path("/checkpoints/pilot"), SETTINGS)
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
                    load_adapter(self.model, Path("/checkpoints/pilot"), SETTINGS)
                self.load_weights.assert_not_called()

    def test_incomplete_adapter_checkpoint_fails_loading(self):
        def load_incomplete_adapter(*args, strict_adapter_check="warn", **kwargs):
            if strict_adapter_check == "error":
                raise RuntimeError("missing adapter keys")
            return self.model

        self.load_weights.side_effect = load_incomplete_adapter
        with self.assertRaisesRegex(RuntimeError, "missing adapter keys"):
            load_adapter(self.model, Path("/checkpoints/pilot"), SETTINGS)
