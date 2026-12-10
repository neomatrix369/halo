"""Regression checks for publishing saved candidate versions."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import yaml
from huggingface_hub.errors import RevisionNotFoundError

from competition.output_prediction.evaluation import publish_adapter as publisher
from competition.output_prediction.halo_sft import publish_dataset as datasets

RUN = "test-run"
BASE = "test/model"
BASE_REVISION = "a" * 40
REVISION = "b" * 40
HEAD = "c" * 40


class PublicationFilesTests(unittest.TestCase):
    def setUp(self):
        config = json.dumps({"base_model_name_or_path": BASE, "revision": BASE_REVISION}).encode()
        weights = b"adapter weights"
        self.report = {
            "base_model": BASE,
            "base_revision": BASE_REVISION,
            "adapter_sha256": {
                "adapter_config.json": sha256(config).hexdigest(),
                "adapter_model.safetensors": sha256(weights).hexdigest(),
            },
            "mean_accuracy": {"dev": 1.0, "regression": 0.5},
            "runs": [{"seed": 17}],
        }
        self.training = {
            "version": "v0.3",
            "manifest_sha256": "d" * 64,
            "splits": {"train": {"rows": 12, "sha256": "e" * 64}},
        }
        self.files = {
            "pilot.yaml": yaml.safe_dump({"model_name_or_path": BASE, "model_revision": BASE_REVISION, "seed": 42}),
            "training/checkpoint-4/adapter_config.json": config,
            "training/checkpoint-4/adapter_model.safetensors": weights,
        }

    def stage(self, directory, run_id=RUN):
        volume = Mock()

        def read(name):
            relative = name.removeprefix(f"/evaluations/{run_id}/")
            if relative == "adapter.json":
                return iter([json.dumps(self.report).encode()])
            if relative == "training-data.json" and self.training:
                return iter([json.dumps(self.training).encode()])
            if relative not in self.files:
                raise FileNotFoundError(name)
            contents = self.files[relative]
            return iter([contents.encode() if isinstance(contents, str) else contents])

        volume.read_file.side_effect = read
        return publisher.publication_files(volume, run_id, directory)

    def test_preserves_eval_scores_and_pins(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            hashes = self.stage(directory)
            evidence = json.loads((directory / "provenance.json").read_bytes())
        self.assertEqual(evidence["base_revision"], BASE_REVISION)
        self.assertEqual(evidence["training_data"], self.training)
        self.assertEqual(evidence["mean_exact_match"], self.report["mean_accuracy"])
        self.assertEqual(
            hashes["adapter_model.safetensors"], self.report["adapter_sha256"]["adapter_model.safetensors"]
        )

    def test_rejects_adapter_that_differs_from_evaluated_bytes(self):
        self.files["training/checkpoint-4/adapter_model.safetensors"] = b"other weights"
        with TemporaryDirectory() as temp, self.assertRaisesRegex(ValueError, "checkpoint hashes differ"):
            self.stage(Path(temp))

    def test_rejects_unpinned_recipe(self):
        self.files["pilot.yaml"] = yaml.safe_dump({"model_name_or_path": BASE, "model_revision": "main", "seed": 42})
        with TemporaryDirectory() as temp, self.assertRaisesRegex(ValueError, "inconsistent base model provenance"):
            self.stage(Path(temp))

    def test_missing_receipt_uses_frozen_jsonl_pin_only_for_original_pilot(self):
        self.training = None
        with TemporaryDirectory() as temp, self.assertRaises(FileNotFoundError):
            self.stage(Path(temp))
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            self.stage(directory, publisher.LEGACY_PILOT)
            evidence = json.loads((directory / "provenance.json").read_bytes())
        self.assertEqual(evidence["training_environment"], "main")
        self.assertEqual(evidence["training_data"], publisher.LEGACY_TRAINING_DATA)


class HubVersionTests(unittest.TestCase):
    def setUp(self):
        self.api = Mock()
        dataset = patch.object(publisher, "publish_training_dataset", return_value={"tag": "v0.1"})
        self.addCleanup(dataset.stop)
        dataset.start()
        files = patch.object(publisher, "publication_files", side_effect=self.stage)
        self.addCleanup(files.stop)
        files.start()
        self.api.model_info.side_effect = lambda *_args, **kwargs: SimpleNamespace(
            sha=HEAD if kwargs["revision"] == "main" else REVISION, private=True
        )

    @staticmethod
    def stage(_volume, _run, directory):
        (directory / "provenance.json").write_text('{"training_data": {}}', encoding="utf-8")
        return {"provenance.json": "d" * 64}

    def test_public_repo_is_rejected(self):
        self.api.model_info.side_effect = None
        self.api.model_info.return_value = SimpleNamespace(private=False)
        with self.assertRaisesRegex(ValueError, "private model repository"):
            publisher.prepare_model_repo(self.api)
        self.api.create_repo.assert_called_once_with(publisher.MODEL_REPO, private=True, exist_ok=True)

    @patch.object(publisher, "verify_revision")
    def test_existing_verified_tag_does_not_make_another_commit(self, verify):
        self.assertEqual(publisher.publish_saved_run(Mock(), RUN, self.api)["revision"], REVISION)
        verify.assert_called_once()
        self.api.create_commit.assert_not_called()
        self.api.create_tag.assert_not_called()

    @patch.object(publisher, "verify_revision")
    def test_retry_tags_the_existing_commit(self, verify):
        request = httpx.Request("GET", "https://huggingface.co")
        self.api.model_info.side_effect = [
            SimpleNamespace(private=True, sha=HEAD),
            RevisionNotFoundError("No tag", response=httpx.Response(404, request=request)),
            SimpleNamespace(sha=REVISION),
        ]
        self.api.list_repo_commits.return_value = [
            SimpleNamespace(title=f"Record Halo adapter {RUN}", commit_id=REVISION)
        ]
        self.assertEqual(publisher.publish_saved_run(Mock(), RUN, self.api)["revision"], REVISION)
        verify.assert_called_once()
        self.api.create_commit.assert_not_called()
        self.api.create_tag.assert_called_once_with(publisher.MODEL_REPO, tag=RUN, revision=REVISION, exist_ok=True)

    def test_existing_tag_with_different_bytes_is_rejected(self):
        with TemporaryDirectory() as temp:
            downloaded = Path(temp) / "adapter_config.json"
            downloaded.write_text("{}", encoding="utf-8")
            self.api.hf_hub_download.return_value = str(downloaded)
            with self.assertRaisesRegex(ValueError, "different bytes"):
                publisher.publish_saved_run(Mock(), RUN, self.api)
        self.api.create_tag.assert_not_called()
        self.api.create_commit.assert_not_called()


class DatasetVersionTests(unittest.TestCase):
    def test_v01_rejects_a_moved_dataset_tag(self):
        api = Mock()
        api.repo_info.side_effect = [SimpleNamespace(private=True, sha=HEAD), SimpleNamespace(sha=REVISION)]
        with self.assertRaisesRegex(ValueError, "v0.1 dataset tag points to a different commit"):
            datasets.publish_training_dataset(api, publisher.LEGACY_TRAINING_DATA)
        api.create_tag.assert_not_called()
        api.upload_folder.assert_not_called()

    def test_iteration_rejects_a_different_frozen_manifest(self):
        receipt = {"version": "v0.3", "manifest_sha256": "a" * 64}
        api = Mock()
        with self.assertRaisesRegex(ValueError, "does not match the training manifest hash"):
            datasets.publish_iteration(api, receipt, None, HEAD)
        api.upload_folder.assert_not_called()


if __name__ == "__main__":
    unittest.main()
