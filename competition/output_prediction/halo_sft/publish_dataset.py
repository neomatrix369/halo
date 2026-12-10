"""Tag verified private dataset releases referenced by saved training runs."""

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi
from huggingface_hub.errors import RevisionNotFoundError

from .build_hf_release import (
    APPROVED_CANONICAL_SHA256,
    ITERATION_FILES,
    PILOT_HUB_REVISION,
    PILOT_RELEASE_SHA256,
    PRIVATE_STAGING_REPO,
    RELEASE_MANIFEST,
    REPO_ROOT,
    SPLITS,
    V04_RELEASES,
    V04_SPLITS,
    build_release,
    get_sha256,
    verify_release,
)

SPLIT_ROOT = REPO_ROOT / "competition/output_prediction/splits"


def publish_training_dataset(api: HfApi, training_data: dict) -> dict[str, str]:
    """Find or publish the dataset matching the verified training receipt."""
    repo = PRIVATE_STAGING_REPO
    version = training_data.get("version", "v0.1")
    if not re.fullmatch(r"v[0-9]+\.[0-9]+(?:\.[0-9]+)?", version):
        raise ValueError(f"Invalid dataset version: {version}")
    kinds = {"repo_type": "dataset"}
    head = api.repo_info(repo, revision="main", **kinds)
    if head.private is not True:
        raise ValueError(f"Expected a private dataset repository: {repo}")
    api.auth_check(repo, write=True, **kinds)
    try:
        revision = api.repo_info(repo, revision=version, **kinds).sha
    except RevisionNotFoundError:
        revision = None
    needs_tag = revision is None

    manifest_hash = training_data.get("manifest_sha256")
    if version == "v0.1":
        is_hub_pilot = (
            training_data.get("repo_id"),
            training_data.get("revision"),
            training_data.get("release_manifest_sha256"),
        ) == (repo, PILOT_HUB_REVISION, PILOT_RELEASE_SHA256)
        if manifest_hash != APPROVED_CANONICAL_SHA256 and not is_hub_pilot:
            raise ValueError("Training receipt does not match the pinned v0.1 dataset")
        if revision and revision != PILOT_HUB_REVISION:
            raise ValueError("The v0.1 dataset tag points to a different commit")
        revision = PILOT_HUB_REVISION
        manifest = Path(api.hf_hub_download(repo, RELEASE_MANIFEST, revision=revision, **kinds))
        release_hash = get_sha256(manifest)
        if release_hash != PILOT_RELEASE_SHA256:
            raise ValueError("Pinned v0.1 dataset release manifest changed")
        specs = json.loads(manifest.read_bytes())["splits"]
        if is_hub_pilot and specs["train"]["sha256"] != training_data["splits"]["train"]["sha256"]:
            raise ValueError("Training receipt does not match the pinned v0.1 Parquet")
    else:
        revision, release_hash = publish_iteration(api, training_data, revision, head.sha)
    if needs_tag:
        api.create_tag(repo, tag=version, revision=revision, exist_ok=True, **kinds)
        if api.repo_info(repo, revision=version, **kinds).sha != revision:
            raise ValueError(f"Dataset tag {version} already points to a different commit")
    return {"repo_id": repo, "tag": version, "revision": revision, "release_manifest_sha256": release_hash}


def publish_iteration(api: HfApi, training_data: dict, revision: str | None, head: str) -> tuple[str, str]:
    repo = PRIVATE_STAGING_REPO
    version = training_data["version"]
    manifest_hash = training_data["manifest_sha256"]
    canonical = SPLIT_ROOT / version
    if get_sha256(canonical / "manifest.json") != manifest_hash:
        raise ValueError(f"Frozen split {version} does not match the training manifest hash")
    manifest = json.loads((canonical / "manifest.json").read_bytes())
    names = V04_SPLITS if version in V04_RELEASES else SPLITS
    if (
        manifest["version"] != version
        or set(manifest["splits"]) != set(names)
        or any(manifest["splits"][name]["file"] != f"{name}.jsonl" for name in names)
    ):
        raise ValueError(f"Unexpected split names in the {version} manifest")
    train = manifest["splits"]["train"]
    if training_data["splits"]["train"] != {"rows": train["count"], "sha256": train["sha256"]}:
        raise ValueError(f"Training receipt does not match the {version} train split")
    title = f"Record Halo dataset {version}"
    if revision is None:
        revision = next(
            (c.commit_id for c in api.list_repo_commits(repo, revision=head, repo_type="dataset") if c.title == title),
            None,
        )
    with TemporaryDirectory(prefix="halo-dataset-") as temp:
        root = Path(temp)
        if revision is None:
            release = root / "release"
            build_release(canonical, release)
            verify_release(canonical, release, manifest_hash)
            revision = api.upload_folder(
                repo_id=repo,
                repo_type="dataset",
                folder_path=release,
                allow_patterns=list(ITERATION_FILES),
                delete_patterns=["canonical/final_eval.jsonl", "data/final_eval.parquet"]
                if version in V04_RELEASES
                else None,
                commit_message=title,
                revision="main",
                parent_commit=head,
            ).oid
        downloaded = Path(
            api.snapshot_download(
                repo,
                repo_type="dataset",
                revision=revision,
                allow_patterns=list(ITERATION_FILES),
                cache_dir=root / "hub",
            )
        )
        # Verify converted rows against the original freeze and confirm the raw training bytes survived upload.
        verify_release(canonical, downloaded, manifest_hash)
        return revision, get_sha256(downloaded / RELEASE_MANIFEST)
