"""Build a private Hugging Face staging layout from a frozen canonical release."""

import argparse
import hashlib
import json
import os
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from datasets import Dataset, DatasetDict
from huggingface_hub import HfApi, hf_hub_download

from .convert import SYSTEM_PROMPT, convert_records, read_jsonl

SPLITS = ("train", "dev", "final_eval", "regression")
V04_SPLITS = ("train", "dev", "regression")
MATCHED_RELEASES = frozenset({"v0.4.5", "v0.4.6", "v0.4.7", "v0.4.8", "v0.4.9"})
V04_RELEASES = frozenset({"v0.4", "v0.4.1", "v0.4.4"}) | MATCHED_RELEASES
RELEASE_MANIFEST = "release-manifest.json"
REPO_ROOT = Path(__file__).resolve().parents[3]
LICENSE_FILES = ("LICENSE", "APACHE-2.0.txt")
RELEASE_FILES = ("README.md", RELEASE_MANIFEST, *LICENSE_FILES, *(f"data/{split}.parquet" for split in SPLITS))
PRIVATE_STAGING_REPO = "neomatrix369/white-circle-halo-hackathon"
PILOT_HUB_REVISION = "4f17a719e8bc51fb6c12cbae84ec1610e834f594"
PILOT_RELEASE_SHA256 = "cf900ce277ba7ab86a80c84a942d775cb50b70128c830dd8d71a0820dbfcc047"
APPROVED_CANONICAL_SHA256 = "362d9aa6c3d06d63406402a87c39489794ecbdd72a8fcddced78ba7e3a60e595"


def release_splits(version: str) -> tuple[str, ...]:
    if version in MATCHED_RELEASES:
        return ("train",)
    if version == "v0.4.4":
        return (*V04_SPLITS, "diagnostic")
    return V04_SPLITS if version in V04_RELEASES else SPLITS


def iteration_files(splits: tuple[str, ...]) -> list[str]:
    return [
        "README.md",
        RELEASE_MANIFEST,
        *LICENSE_FILES,
        "canonical/manifest.json",
        *(f"data/{split}.parquet" for split in splits),
        *(f"canonical/{split}.jsonl" for split in splits),
    ]


def get_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_card(manifest, parquet_hashes, canonical_sha256):
    metadata = ["---"]
    if canonical_sha256 == APPROVED_CANONICAL_SHA256:
        metadata.extend(["license: other", "license_name: halo-license", "license_link: LICENSE"])
    metadata.extend(["configs:", "- config_name: default", "  data_files:"])
    table = [
        "| Split | Rows | Canonical JSONL SHA-256 | Parquet SHA-256 |",
        "| --- | ---: | --- | --- |",
    ]
    for split in parquet_hashes:
        metadata.extend([f"  - split: {split}", f"    path: data/{split}.parquet"])
        info = manifest["splits"][split]
        table.append(f"| {split} | {info['count']} | `{info['sha256']}` | `{parquet_hashes[split]}` |")
    if manifest["version"] == "v0.4.4":
        sources_by_role = manifest["authored_input_sha256"]
        label_recheck = manifest["label_recheck"]
        runtime_assumptions = {
            "label runtime": f"{label_recheck['runtime']}, {label_recheck['runs_per_row']} executions per row"
        }
        convention = {
            "full_stdout": manifest["answer_convention"],
            "first_line": "Use the substring before the first LF; preserve all characters on that line.",
            "comparison": "Compare the projected stdout directly to the stored answer without trimming it again.",
        }
    else:
        sources_by_role = manifest["source_archive_sha256"]
        runtime_assumptions = manifest["label_runtime_assumptions"]
        convention = manifest["answer_convention"]
    archives = [f"- `{name}`: `{digest}`" for name, digest in sorted(sources_by_role.items())]
    yaml = "\n".join([*metadata, "---"])
    split_table = "\n".join(table)
    sources = "\n".join(archives)
    assumptions = "\n".join(f"- `{item_id}`: {note}" for item_id, note in runtime_assumptions.items())
    if canonical_sha256 == APPROVED_CANONICAL_SHA256:
        provenance = (
            f"The original pilot generator v{manifest['generator_version']} (seed {manifest['generator_seed']}) "
            "supplies train, dev, and final_eval under the repository's Halo License. "
            "The eight audited `py_bug_trace` regression rows come from an earlier project owned by "
            "@neomatrix369, who confirmed ownership and licensed them on 2026-12-08. "
            "All four splits in v0.1 are released under the [Halo License](LICENSE)."
        )
    else:
        provenance = "The [canonical manifest](canonical/manifest.json) records this iteration's training changes."
    split_policy = (
        "Use train for fitting and dev for selection; keep final_eval frozen and regression separate."
        if "final_eval" in parquet_hashes
        else "Use train for fitting and dev for selection. The final split is frozen separately after promotion."
    )
    if "diagnostic" in parquet_hashes:
        split_policy = (
            "Use train for fitting and dev for iteration feedback. Use regression and diagnostic "
            "for evaluation. The separately frozen final split is sealed."
        )
    if manifest["version"] in MATCHED_RELEASES:
        split_policy = "This release contains the training rows. Evaluation panels are tracked separately."
    return (
        f"{yaml}\n\n# Python output prediction {manifest['version']}\n\n"
        "For the White Circle Halo Competition, track `ft-mistral`, "
        "using `mistralai/Ministral-3-8B-Instruct-2512-BF16`.\n\n"
        "This build is for private staging. The pilot checks the Halo SFT data path, not generalization. "
        f"{split_policy}\n\n"
        "`id` and `family` are strings. `messages` is a list of role/content objects with system, user, and "
        "assistant turns. The assistant content is `<answer>…</answer>`.\n\n"
        f"- `full_stdout`: {convention['full_stdout']}\n"
        f"- `first_line`: {convention['first_line']}\n"
        f"- Scoring: {convention['comparison']}\n\n"
        f"## System prompt\n\n> {SYSTEM_PROMPT}\n\n"
        f"## Splits\n\n{split_table}\n\n"
        "## Provenance and license\n\n"
        f"{provenance}\n\n"
        f"{sources}\n\n## Label runtime assumptions\n\n{assumptions}\n"
    )


def get_frozen_rows(canonical: Path, manifest_sha256: str | None = None) -> tuple[dict, dict]:
    manifest_path = canonical / "manifest.json"
    if manifest_sha256 is not None and get_sha256(manifest_path) != manifest_sha256:
        raise ValueError("Canonical manifest SHA-256 mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    converted = {}
    seen_ids = set()
    names = release_splits(manifest["version"])
    if set(manifest["splits"]) != set(names):
        raise ValueError("Unexpected canonical split names")
    for split in names:
        info = manifest["splits"][split]
        source = canonical / info["file"]
        if get_sha256(source) != info["sha256"]:
            raise ValueError(f"Canonical checksum mismatch for {split}")
        rows = convert_records(read_jsonl(source))
        if len(rows) != info["count"]:
            raise ValueError(f"Canonical kept-row count mismatch for {split}")
        ids = {row["id"] for row in rows}
        if not seen_ids.isdisjoint(ids):
            raise ValueError(f"Canonical IDs overlap another split: {split}")
        seen_ids.update(ids)
        converted[split] = rows
    return manifest, converted


def build_release(canonical: Path, output: Path) -> None:
    manifest, converted = get_frozen_rows(canonical)

    data = output / "data"
    output.mkdir()
    data.mkdir()
    parquet_hashes = {}
    for split, rows in converted.items():
        path = data / f"{split}.parquet"
        Dataset.from_list(rows).to_parquet(path)
        parquet_hashes[split] = get_sha256(path)
    release_manifest = {
        "canonical_manifest_sha256": get_sha256(canonical / "manifest.json"),
        "splits": {
            split: {"sha256": parquet_hashes[split], "ids": [row["id"] for row in rows]}
            for split, rows in converted.items()
        },
    }
    (output / RELEASE_MANIFEST).write_text(
        json.dumps(release_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "README.md").write_text(
        build_card(manifest, parquet_hashes, release_manifest["canonical_manifest_sha256"]), encoding="utf-8"
    )
    for license_file in LICENSE_FILES:
        (output / license_file).write_bytes((REPO_ROOT / license_file).read_bytes())
    if release_manifest["canonical_manifest_sha256"] != APPROVED_CANONICAL_SHA256:
        (output / "canonical").mkdir()
        for name in ("manifest.json", *(f"{split}.jsonl" for split in converted)):
            copyfile(canonical / name, output / "canonical" / name)


def get_verified_parquet(path: Path, split: str, spec: Mapping, *, cache_dir: str | None = None) -> Dataset:
    if get_sha256(path) != spec["sha256"]:
        raise ValueError(f"Parquet SHA-256 mismatch for {split}")
    dataset = Dataset.from_parquet(str(path), cache_dir=cache_dir, keep_in_memory=cache_dir is not None)
    if set(dataset.column_names) != {"id", "family", "messages"} or list(dataset["id"]) != spec["ids"]:
        raise ValueError(f"Parquet schema or split IDs mismatch for {split}")
    return dataset


def load_pilot_hub_splits(
    names: tuple[str, ...], *, cache_dir: Path | None = None, local_files_only: bool = False
) -> tuple[dict[str, Dataset], dict]:
    """Verify and load only the requested Parquets from the immutable v0.1 release."""
    token = os.environ.get("HALO_HF_DATASET_READ_TOKEN") or os.environ.get("HF_TOKEN")
    if not token:
        raise ValueError("HALO_HF_DATASET_READ_TOKEN or HF_TOKEN is required for the private dataset")
    hub = {
        "repo_id": PRIVATE_STAGING_REPO,
        "repo_type": "dataset",
        "revision": PILOT_HUB_REVISION,
        "token": token,
        "force_download": not local_files_only,
        "local_files_only": local_files_only,
    }
    splits = {}
    if local_files_only and cache_dir is None:
        raise ValueError("Cache-only dataset loading requires a populated cache directory")
    with TemporaryDirectory() if cache_dir is None else nullcontext(str(cache_dir)) as cache:
        manifest = Path(hf_hub_download(filename=RELEASE_MANIFEST, cache_dir=cache, **hub))
        if get_sha256(manifest) != PILOT_RELEASE_SHA256:
            raise ValueError("Release manifest SHA-256 mismatch")
        specs = json.loads(manifest.read_text(encoding="utf-8"))["splits"]
        for name in names:
            spec = specs[name]
            path = Path(hf_hub_download(filename=f"data/{name}.parquet", cache_dir=cache, **hub))
            splits[name] = get_verified_parquet(path, name, spec, cache_dir=cache)
    return splits, {
        "repo_id": PRIVATE_STAGING_REPO,
        "revision": PILOT_HUB_REVISION,
        "release_manifest_sha256": PILOT_RELEASE_SHA256,
        "splits": {name: {"rows": len(rows), "sha256": specs[name]["sha256"]} for name, rows in splits.items()},
    }


def stage_training_data(train: Path, dev: Path, output: Path, *, manifest: Path, manifest_sha256: str) -> None:
    """Verify the pinned release and save only train and dev, with dev named test for Halo."""
    if get_sha256(manifest) != manifest_sha256:
        raise ValueError("Release manifest SHA-256 mismatch")
    specs = json.loads(manifest.read_text(encoding="utf-8"))["splits"]
    datasets = DatasetDict(
        {
            "train": get_verified_parquet(train, "train", specs["train"]),
            "test": get_verified_parquet(dev, "dev", specs["dev"]),
        }
    )
    if output.exists():
        raise FileExistsError(output)
    datasets.save_to_disk(str(output))


def verify_release(canonical: Path, release: Path, manifest_sha256: str) -> None:
    manifest, converted = get_frozen_rows(canonical, manifest_sha256)
    release_manifest = json.loads((release / RELEASE_MANIFEST).read_text(encoding="utf-8"))
    if release_manifest["canonical_manifest_sha256"] != manifest_sha256 or set(release_manifest["splits"]) != set(
        converted
    ):
        raise ValueError("Release manifest does not match the frozen canonical release")
    parquet_hashes = {}
    for split, expected in converted.items():
        spec = release_manifest["splits"][split]
        actual = get_verified_parquet(release / "data" / f"{split}.parquet", split, spec)
        if list(actual) != expected:
            raise ValueError(f"Parquet rows differ from the frozen canonical split: {split}")
        parquet_hashes[split] = spec["sha256"]
    if (release / "README.md").read_text(encoding="utf-8") != build_card(manifest, parquet_hashes, manifest_sha256):
        raise ValueError("Dataset card does not match the verified release")
    for license_file in LICENSE_FILES:
        if get_sha256(release / license_file) != get_sha256(REPO_ROOT / license_file):
            raise ValueError(f"License file does not match the repository: {license_file}")
    if manifest_sha256 != APPROVED_CANONICAL_SHA256:
        for name in ("manifest.json", *(f"{split}.jsonl" for split in converted)):
            if get_sha256(release / "canonical" / name) != get_sha256(canonical / name):
                raise ValueError(f"Release changed the frozen canonical file: {name}")
    if manifest["version"] in V04_RELEASES and any(
        (release / name).exists() for name in ("canonical/final_eval.jsonl", "data/final_eval.parquet")
    ):
        raise ValueError("v0.4 training releases must exclude final rows")


def upload_release(
    canonical: Path,
    release: Path,
    repo_id: str,
    *,
    manifest_sha256: str,
) -> str:
    """Verify and upload to an existing private dataset repo; return its immutable commit SHA."""
    if (repo_id, manifest_sha256) != (PRIVATE_STAGING_REPO, APPROVED_CANONICAL_SHA256):
        raise ValueError("Private staging is configured only for the recorded repository and canonical manifest")
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN is required for private dataset upload")
    api = HfApi(token=token)
    if api.repo_info(repo_id, repo_type="dataset").private is not True:
        raise ValueError("Upload requires an existing private dataset repository")
    verify_release(canonical, release, manifest_sha256)
    commit = api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=release,
        allow_patterns=list(RELEASE_FILES),
    )
    return commit.oid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("canonical", type=Path, help="Frozen split directory with manifest.json")
    parser.add_argument("output", type=Path, help="New release directory outside the checkout")
    args = parser.parse_args()
    build_release(args.canonical, args.output)


if __name__ == "__main__":
    main()
