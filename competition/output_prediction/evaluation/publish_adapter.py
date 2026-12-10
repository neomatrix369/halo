"""Version evaluated Halo adapters from the Modal Volume in a private Hub model repo."""

import json
import re
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import RevisionNotFoundError

from competition.modal_environment import ENVIRONMENT, VOLUME
from competition.output_prediction.halo_sft.publish_dataset import publish_training_dataset

MODEL_REPO = "neomatrix369/white-circle-halo-hackathon"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
LEGACY_PILOT = "ministral-pilot-v01-20261209"
LEGACY_TRAINING_DATA = {
    "version": "v0.1",
    "manifest_sha256": "362d9aa6c3d06d63406402a87c39489794ecbdd72a8fcddced78ba7e3a60e595",
    "source": "Frozen v0.1 JSONL, per the original four-update candidate run ledger",
    "splits": {"train": {"rows": 12, "sha256": "3f468d164dcd5f70f194a9d227d099468f7770b66c88b1b41bb7ab96952600b6"}},
}


def prepare_model_repo(api: HfApi | None = None) -> str:
    """Provision the private repo and check access before spending GPU time."""
    if api is None:
        api = HfApi()
    api.create_repo(MODEL_REPO, private=True, exist_ok=True)
    main = api.model_info(MODEL_REPO, revision="main")
    if main.private is not True:
        raise ValueError(f"Expected a private model repository: {MODEL_REPO}")
    api.auth_check(MODEL_REPO, write=True)
    return main.sha


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def publication_files(volume, run_id: str, directory: Path) -> dict[str, str]:
    source = f"/evaluations/{run_id}"

    def read(relative_path: str) -> bytes:
        return b"".join(volume.read_file(f"{source}/{relative_path}"))

    report = json.loads(read("adapter.json"))
    scores = report["mean_accuracy"]
    if set(scores) != {"dev", "regression"}:
        raise ValueError(f"{run_id} requires a completed development and regression report")
    recipe_bytes = read("pilot.yaml")
    recipe = yaml.safe_load(recipe_bytes)
    base_model, base_revision = report["base_model"], report["base_revision"]
    if (recipe["model_name_or_path"], recipe["model_revision"]) != (base_model, base_revision):
        raise ValueError(f"{run_id} has inconsistent base model provenance")
    if not re.fullmatch(r"[0-9a-f]{40}", base_revision):
        raise ValueError(f"{run_id} needs a pinned base model revision")

    try:
        training_data = json.loads(read("training-data.json"))
    except FileNotFoundError:
        if run_id != LEGACY_PILOT:
            raise
        training_data = LEGACY_TRAINING_DATA

    train_hash = training_data["splits"]["train"]["sha256"]
    manifest_hash = training_data.get("manifest_sha256") or training_data.get("release_manifest_sha256", "")
    if not all(re.fullmatch(r"[0-9a-f]{64}", value) for value in (train_hash, manifest_hash)):
        raise ValueError(f"{run_id} needs pinned training data and manifest hashes")

    steps = recipe.get("max_steps", 4)
    if type(steps) is not int or steps < 1:
        raise ValueError(f"{run_id} requires a positive checkpoint step")
    checkpoint = f"{source}/training/checkpoint-{steps}"
    hashes = {}
    for name in ADAPTER_FILES:
        path = directory / name
        with path.open("wb") as output:
            for chunk in volume.read_file(f"{checkpoint}/{name}"):
                output.write(chunk)
        hashes[name] = sha256(path)
    if hashes != report["adapter_sha256"]:
        raise ValueError(f"{run_id} checkpoint hashes differ from the evaluated adapter")
    adapter_config = json.loads((directory / "adapter_config.json").read_bytes())
    if (adapter_config["base_model_name_or_path"], adapter_config["revision"]) != (base_model, base_revision):
        raise ValueError(f"{run_id} adapter config disagrees with the base model pin")

    (directory / "training-recipe.yaml").write_bytes(recipe_bytes)
    provenance = {
        "schema_version": 1,
        "run_id": run_id,
        "checkpoint": checkpoint,
        "modal_environment": ENVIRONMENT,
        "modal_volume": VOLUME,
        "training_environment": "main" if run_id == LEGACY_PILOT else ENVIRONMENT,
        "base_model": base_model,
        "base_revision": base_revision,
        "training_seed": recipe["seed"],
        "recipe_sha256": sha256(directory / "training-recipe.yaml"),
        "training_data": training_data,
        "evaluation_data": report.get("dataset"),
        "evaluation_seeds": [run["seed"] for run in report["runs"]],
        "mean_exact_match": scores,
        "adapter_sha256": hashes,
    }
    (directory / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    (directory / "README.md").write_text(
        f"---\nbase_model: {base_model}\nlibrary_name: peft\n---\n\n"
        "# Halo Python output-prediction adapter\n\n"
        f"This LoRA adapter was trained for the White Circle Halo Competition in Modal run `{run_id}`. "
        f"Load it with the base model `{base_model}` at revision `{base_revision}`. "
        "Use the run tag or its full Hub commit SHA to retrieve this version.\n\n"
        "The training data pin, artifact hashes, and development and regression scores are in "
        "[provenance.json](provenance.json).\n",
        encoding="utf-8",
    )
    return {path.name: sha256(path) for path in directory.iterdir()}


def verify_revision(api: HfApi, revision: str, expected: dict[str, str], cache: Path) -> None:
    for name, digest in expected.items():
        downloaded = api.hf_hub_download(MODEL_REPO, name, revision=revision, cache_dir=cache)
        if sha256(Path(downloaded)) != digest:
            raise ValueError(f"Existing Hub revision {revision} has different bytes for {name}")


def publish_saved_run(volume, run_id: str, api: HfApi | None = None) -> dict:
    """Publish once, or recover a commit whose tag was interrupted."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", run_id):
        raise ValueError("Expected a valid Modal run ID")
    if api is None:
        api = HfApi()
    with TemporaryDirectory(prefix="halo-publish-") as temp:
        directory = Path(temp)
        expected = publication_files(volume, run_id, directory)
        provenance_path = directory / "provenance.json"
        provenance = json.loads(provenance_path.read_bytes())
        dataset = publish_training_dataset(api, provenance["training_data"])
        # The pilot was published before the dataset tag was added. Preserve its immutable bytes.
        if run_id != LEGACY_PILOT:
            provenance["training_dataset"] = dataset
            provenance_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
            expected["provenance.json"] = sha256(provenance_path)
        head = prepare_model_repo(api)
        title = f"Record Halo adapter {run_id}"
        try:
            revision = api.model_info(MODEL_REPO, revision=run_id).sha
        except RevisionNotFoundError:
            revision = None
        needs_tag = revision is None
        if needs_tag:
            revision = next(
                (
                    commit.commit_id
                    for commit in api.list_repo_commits(MODEL_REPO, revision=head)
                    if commit.title == title
                ),
                None,
            )
            if revision is None:
                revision = api.create_commit(
                    MODEL_REPO,
                    [CommitOperationAdd(path_in_repo=name, path_or_fileobj=directory / name) for name in expected],
                    commit_message=title,
                    revision="main",
                    parent_commit=head,
                ).oid
        verify_revision(api, revision, expected, directory / "hub-cache")
        if needs_tag:
            api.create_tag(MODEL_REPO, tag=run_id, revision=revision, exist_ok=True)
            if api.model_info(MODEL_REPO, revision=run_id).sha != revision:
                raise ValueError(f"Hub tag {run_id} already points to a different revision")
    return {"model_repo": MODEL_REPO, "tag": run_id, "revision": revision, "training_dataset": dataset}
