"""Exercise private release verification and training split staging."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from datasets import load_from_disk

from competition.output_prediction.halo_sft import build_hf_release as release

CANONICAL = Path(__file__).resolve().parents[3] / "competition/output_prediction/splits/v0.1"


@pytest.fixture
def prepared_release(tmp_path):
    output = tmp_path / "release"
    release.build_release(CANONICAL, output)
    return output


def test_training_stage_checks_hashes_and_ids(prepared_release, tmp_path):
    manifest = prepared_release / release.RELEASE_MANIFEST
    digest = release.get_sha256(manifest)
    specs = json.loads(manifest.read_text())["splits"]
    paths = prepared_release / "data"
    staged = tmp_path / "staged"
    with pytest.raises(ValueError, match="Parquet SHA-256 mismatch for dev"):
        release.stage_training_data(
            paths / "train.parquet", paths / "final_eval.parquet", staged, manifest=manifest, manifest_sha256=digest
        )
    assert not staged.exists()

    release.stage_training_data(
        paths / "train.parquet", paths / "dev.parquet", staged, manifest=manifest, manifest_sha256=digest
    )
    loaded = load_from_disk(staged)
    assert set(loaded) == {"train", "test"}
    assert list(loaded["train"]["id"]) == specs["train"]["ids"]
    assert list(loaded["test"]["id"]) == specs["dev"]["ids"]


def test_pilot_downloads_only_selected_splits_at_pinned_revision(prepared_release, monkeypatch, tmp_path):
    """CONTRACT_SHAPE: bounded-change."""
    monkeypatch.setenv("HALO_HF_DATASET_READ_TOKEN", "test-dataset-token")
    manifest = prepared_release / release.RELEASE_MANIFEST
    digest = release.get_sha256(manifest)
    monkeypatch.setattr(release, "PILOT_RELEASE_SHA256", digest)
    download = Mock(side_effect=lambda *, filename, **kwargs: prepared_release / filename)
    monkeypatch.setattr(release, "hf_hub_download", download)

    splits, evidence = release.load_pilot_hub_splits(("dev", "regression"))

    requests = [call.kwargs for call in download.call_args_list]
    assert [request["filename"] for request in requests] == [
        release.RELEASE_MANIFEST,
        "data/dev.parquet",
        "data/regression.parquet",
    ]
    assert all(request["revision"] == release.PILOT_HUB_REVISION for request in requests)
    assert all(request["repo_id"] == release.PRIVATE_STAGING_REPO for request in requests)
    assert all(request["token"] == "test-dataset-token" for request in requests)
    specs = json.loads(manifest.read_text(encoding="utf-8"))["splits"]
    assert evidence == {
        "repo_id": release.PRIVATE_STAGING_REPO,
        "revision": release.PILOT_HUB_REVISION,
        "release_manifest_sha256": digest,
        "splits": {name: {"rows": len(specs[name]["ids"]), "sha256": specs[name]["sha256"]} for name in splits},
    }
    assert list(splits["dev"]["id"]) == specs["dev"]["ids"]

    download.reset_mock()
    cached, cached_evidence = release.load_pilot_hub_splits(
        ("dev", "regression"), cache_dir=tmp_path, local_files_only=True
    )
    assert list(cached["dev"]) == list(splits["dev"])
    assert cached_evidence == evidence
    for request in (call.kwargs for call in download.call_args_list):
        assert request["cache_dir"] == str(tmp_path)
        assert request["local_files_only"] is True
        assert request["force_download"] is False

    manifest.write_text("{}", encoding="utf-8")
    download.reset_mock()
    with pytest.raises(ValueError, match="Release manifest SHA-256 mismatch"):
        release.load_pilot_hub_splits(("dev",))
    download.assert_called_once()


def test_upload_verifies_release_and_returns_commit(prepared_release, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "unit-test")
    api = Mock()
    api.repo_info.return_value = SimpleNamespace(private=True)
    api.upload_folder.return_value = SimpleNamespace(oid="a" * 40)
    monkeypatch.setattr(release, "HfApi", Mock(return_value=api))
    kwargs = {"manifest_sha256": release.get_sha256(CANONICAL / "manifest.json")}
    repo_id = "neomatrix369/white-circle-halo-hackathon"

    assert release.upload_release(CANONICAL, prepared_release, repo_id, **kwargs) == "a" * 40
    api.repo_info.assert_called_once_with(repo_id, repo_type="dataset")
    api.upload_folder.assert_called_once_with(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=prepared_release,
        allow_patterns=list(release.RELEASE_FILES),
    )
    card = (prepared_release / "README.md").read_text(encoding="utf-8")
    assert "For the White Circle Halo Competition" in card
    assert "license: other\nlicense_name: halo-license\nlicense_link: LICENSE\n" in card
    assert "@neomatrix369, who confirmed ownership and licensed them on 2026-12-08" in card
    assert "All four splits in v0.1 are released under the [Halo License](LICENSE)." in card
    api.upload_folder.reset_mock()
    data = prepared_release / "data"
    (data / "dev.parquet").write_bytes((data / "final_eval.parquet").read_bytes())
    with pytest.raises(ValueError, match="Parquet SHA-256 mismatch for dev"):
        release.upload_release(CANONICAL, prepared_release, repo_id, **kwargs)
    api.upload_folder.assert_not_called()


def test_upload_refuses_public_repo_or_unapproved_source(prepared_release, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "unit-test")
    api = Mock()
    api.repo_info.return_value = SimpleNamespace(private=False)
    monkeypatch.setattr(release, "HfApi", Mock(return_value=api))
    digest = release.get_sha256(CANONICAL / "manifest.json")
    repo_id = "neomatrix369/white-circle-halo-hackathon"

    with pytest.raises(ValueError, match="Private staging is configured only"):
        release.upload_release(CANONICAL, prepared_release, "team/pilot", manifest_sha256=digest)
    with pytest.raises(ValueError, match="Private staging is configured only"):
        release.upload_release(CANONICAL, prepared_release, repo_id, manifest_sha256="0" * 64)
    api.repo_info.assert_not_called()
    with pytest.raises(ValueError, match="existing private dataset"):
        release.upload_release(CANONICAL, prepared_release, repo_id, manifest_sha256=digest)
    api.upload_folder.assert_not_called()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
