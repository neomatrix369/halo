"""Generate and score the same frozen Python-output prompts for the base model or a LoRA adapter."""

import argparse
import hashlib
import importlib.metadata
import json
import re
import sys
import time
from pathlib import Path
from shutil import copyfile

from ..halo_sft.convert import to_sft_row
from .score import ROOT, SPLITS, load_splits, score
from .tracking import log_evaluation

CHECKPOINT_FILES = ("adapter_config.json", "adapter_model.safetensors")


def load_tokenizer(settings):
    from huggingface_hub import hf_hub_download  # noqa: PLC0415 — needed only for tokenizer loading
    from transformers import AutoTokenizer  # noqa: PLC0415

    model = settings["model"]
    revision = settings["tokenizer"]["revision"]
    for name, metadata in settings["tokenizer"]["files"].items():
        path = hf_hub_download(model, name, revision=revision)
        with open(path, "rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != metadata["sha256"]:
                raise ValueError(f"{name}: SHA-256 mismatch")
    return AutoTokenizer.from_pretrained(model, revision=revision, trust_remote_code=False)


def preflight(tokenizer, splits, settings):
    eos = settings["eos_token_id"]
    if (tokenizer.eos_token_id, tokenizer.pad_token_id) != (eos, settings["pad_token_id"]):
        raise ValueError("Tokenizer EOS or padding ID differs from the inference settings")

    tokens = {}
    max_prompt = max_answer = 0
    for rows in splits.values():
        for row in rows:
            messages = row["messages"] if "messages" in row else to_sft_row(row)["messages"]
            ids = tokenizer.apply_chat_template(
                messages[:-1], tokenize=True, add_generation_prompt=True, return_dict=True
            )["input_ids"]
            if ids[0] != tokenizer.bos_token_id or ids[-1] != tokenizer.convert_tokens_to_ids("[/INST]"):
                raise ValueError(f"{row['id']}: missing Ministral input boundaries")
            sft_ids = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True)["input_ids"]
            if sft_ids[: len(ids)] != ids or sft_ids[-1] != eos:
                raise ValueError(f"{row['id']}: evaluation prompt or EOS differs from SFT formatting")
            answer_ids = sft_ids[len(ids) :]
            if eos in answer_ids[:-1]:
                raise ValueError(f"{row['id']}: reference answer contains an EOS token before the end of the answer")
            answer = tokenizer.decode(answer_ids[:-1], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            if answer != messages[-1]["content"]:
                raise ValueError(f"{row['id']}: tokenizer changes the reference answer")
            if len(ids) + settings["max_new_tokens"] > settings["context_limit"]:
                raise ValueError(f"{row['id']}: insufficient context for generation")
            if len(answer_ids) > settings["max_new_tokens"]:
                raise ValueError(f"{row['id']}: answer plus EOS exceeds token budget")
            tokens[row["id"]] = ids
            max_prompt = max(max_prompt, len(ids))
            max_answer = max(max_answer, len(answer_ids))
    return tokens, {"max_prompt_tokens": max_prompt, "max_answer_tokens_including_eos": max_answer}


def generate(model, tokenizer, rows, tokens, generation_config):
    import torch  # noqa: PLC0415 — optional for tokenizer-only preflight

    predictions = []
    eos = generation_config.eos_token_id
    with torch.inference_mode():
        for row in rows:
            row_id = row["id"]
            prompt = torch.tensor([tokens[row_id]], device=model.device)
            output = model.generate(
                input_ids=prompt,
                attention_mask=torch.ones_like(prompt),
                generation_config=generation_config,
            )[0, prompt.shape[1] :].tolist()
            stopped = bool(output) and output[-1] == eos
            completion = tokenizer.decode(
                output[:-1] if stopped else output,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            predictions.append(
                {"id": row_id, "completion": completion, "finish_reason": "stop" if stopped else "length"}
            )
    return predictions


def verify_adapter_base(base_model, base_revision, settings):
    if base_model != settings["model"]:
        raise ValueError(f"Adapter base model {base_model!r} does not match {settings['model']!r}")
    if base_revision != settings["model_revision"]:
        raise ValueError(f"Adapter base revision {base_revision!r} does not match {settings['model_revision']!r}")


def verify_local_adapter(checkpoint: Path, settings: dict) -> dict[str, str]:
    from safetensors import safe_open  # noqa: PLC0415 — only local adapters require file validation

    hashes = {}
    for name in CHECKPOINT_FILES:
        path = checkpoint / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty checkpoint file: {path}")
        with path.open("rb") as source:
            hashes[name] = hashlib.file_digest(source, "sha256").hexdigest()
    config = json.loads((checkpoint / "adapter_config.json").read_text(encoding="utf-8"))
    verify_adapter_base(config.get("base_model_name_or_path"), config.get("revision"), settings)
    with safe_open(checkpoint / "adapter_model.safetensors", framework="np") as weights:
        if not weights.keys():
            raise ValueError(f"Checkpoint has no adapter tensors: {checkpoint}")
    return hashes


def stage_hub_adapter(repo: str, revision: str) -> Path:
    from huggingface_hub import hf_hub_download  # noqa: PLC0415
    from huggingface_hub.errors import LocalEntryNotFoundError  # noqa: PLC0415

    paths = []
    for filename in CHECKPOINT_FILES:
        try:
            path = hf_hub_download(repo, filename, revision=revision, local_files_only=True)
        except LocalEntryNotFoundError:
            path = hf_hub_download(repo, filename, revision=revision)
        paths.append(Path(path).parent)
    if len(set(paths)) != 1:
        raise ValueError("Adapter files must share one pinned Hub snapshot")
    return paths[0]


def load_adapter(model, checkpoint: Path, settings):
    from peft import PeftConfig, PeftModel  # noqa: PLC0415 — needed only when evaluating an adapter

    config = PeftConfig.from_pretrained(str(checkpoint), local_files_only=True)
    verify_adapter_base(config.base_model_name_or_path, config.revision, settings)
    return PeftModel.from_pretrained(
        model, str(checkpoint), config=config, local_files_only=True, is_trainable=False, strict_adapter_check="error"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", choices=(*SPLITS, "retention", "diagnostic"), action="append", help="Defaults to dev and regression"
    )
    parser.add_argument("--dataset-manifest", type=Path, help="Explicit frozen manifest for local splits")
    parser.add_argument("--dataset-manifest-sha256", help="Required SHA-256 of the explicit manifest")
    parser.add_argument("--seed", type=int, help="Use one seed from the frozen settings")
    parser.add_argument("--tokenizer-only", action="store_true", help="Check budgets without loading model weights")
    parser.add_argument(
        "--hub-dataset", action="store_true", help="Read the selected splits from the pinned Hub release"
    )
    parser.add_argument("--hub-cache-dir", type=Path, help="Use a job-local cache for the pinned Hub release")
    parser.add_argument("--hub-cache-only", action="store_true", help="Read the pinned files from the job-local cache")
    parser.add_argument("--adapter", help="Hugging Face repo containing a PEFT adapter")
    parser.add_argument("--adapter-revision", help="Immutable Hub commit of the adapter")
    parser.add_argument("--adapter-path", type=Path, help="Local PEFT checkpoint directory")
    parser.add_argument("--stage-adapter-to", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--predictions-dir", type=Path, help="New directory for per-split, per-seed prediction JSONL")
    parser.add_argument("--wandb", action="store_true", help="Log aggregate scores using the W&B environment")
    args = parser.parse_args()
    if args.tokenizer_only and args.wandb:
        parser.error("--wandb requires generation")
    if args.tokenizer_only and args.predictions_dir is not None:
        parser.error("--predictions-dir requires generation")
    if bool(args.adapter) != bool(args.adapter_revision) or (
        args.adapter_revision and not re.fullmatch(r"[a-f0-9]{40}", args.adapter_revision)
    ):
        parser.error("Pass both --adapter and --adapter-revision with a 40-character Hub commit")
    if args.adapter and args.adapter_path:
        parser.error("Choose a Hub adapter or a local adapter")
    if args.stage_adapter_to is not None:
        if not args.adapter:
            parser.error("Adapter staging requires a pinned Hub adapter")
        snapshot = stage_hub_adapter(args.adapter, args.adapter_revision)
        args.stage_adapter_to.mkdir()
        for name in CHECKPOINT_FILES:
            copyfile(snapshot / name, args.stage_adapter_to / name)
        return
    if args.hub_cache_dir is not None and not args.hub_dataset:
        parser.error("--hub-cache-dir requires --hub-dataset")
    if args.hub_cache_only and args.hub_cache_dir is None:
        parser.error("--hub-cache-only requires --hub-cache-dir")

    if bool(args.dataset_manifest) != bool(args.dataset_manifest_sha256) or (
        args.dataset_manifest_sha256 and not re.fullmatch(r"[a-f0-9]{64}", args.dataset_manifest_sha256)
    ):
        parser.error("Pass an explicit manifest with its lowercase SHA-256 digest")
    if args.dataset_manifest and (not args.split or args.hub_dataset):
        parser.error("Select the local splits explicitly when using --dataset-manifest")
    if {"retention", "diagnostic"}.intersection(args.split or ()) and not args.dataset_manifest:
        parser.error("A pinned dataset manifest is required for retention and diagnostics")

    if args.predictions_dir is not None and args.predictions_dir.exists():
        raise FileExistsError(f"Predictions directory already exists: {args.predictions_dir}")

    started = time.monotonic()
    settings = json.loads((ROOT / "inference.json").read_text(encoding="utf-8"))
    if args.seed is not None and args.seed not in settings["seeds"]:
        parser.error("--seed must be one of the frozen seeds")
    seeds = [args.seed] if args.seed is not None else settings["seeds"]
    adapter = args.adapter
    adapter_hashes = None
    checkpoint = args.adapter_path
    if args.adapter_path:
        checkpoint = args.adapter_path.resolve()
        adapter = str(checkpoint)
    if checkpoint is not None:
        adapter_hashes = verify_local_adapter(checkpoint, settings)
    selected = tuple(dict.fromkeys(args.split or ("dev", "regression")))
    splits = load_splits(selected, manifest=args.dataset_manifest, manifest_sha256=args.dataset_manifest_sha256)
    dataset_evidence = {}
    if args.dataset_manifest:
        dataset_evidence = {"manifest_sha256": args.dataset_manifest_sha256, "splits": list(selected)}
    if args.hub_dataset:
        from ..halo_sft.build_hf_release import load_pilot_hub_splits  # noqa: PLC0415 — only Hub runs need datasets

        datasets, dataset_evidence = load_pilot_hub_splits(
            selected, cache_dir=args.hub_cache_dir, local_files_only=args.hub_cache_only
        )
        for name, rows in splits.items():
            hub_rows = list(datasets[name])
            if hub_rows != [to_sft_row(row) for row in rows]:
                raise ValueError(f"{name}: pinned Hub rows differ from the frozen scoring references")
            for row, hub_row in zip(rows, hub_rows, strict=True):
                row["messages"] = hub_row["messages"]
    tokenizer = load_tokenizer(settings)
    tokens, budget = preflight(tokenizer, splits, settings)
    if args.tokenizer_only:
        if args.hub_dataset:
            budget["dataset"] = dataset_evidence
        sys.stdout.write(json.dumps(budget, indent=2) + "\n")
        return

    packages = ["torch", "transformers", "tokenizers"] + (["peft"] if adapter else [])
    versions = {name: importlib.metadata.version(name) for name in packages}
    for name, installed in versions.items():
        if installed != settings[name]:
            raise ValueError(f"{name} {installed} does not match the frozen runtime version {settings[name]}")

    if args.adapter:
        checkpoint = stage_hub_adapter(args.adapter, args.adapter_revision)
        adapter_hashes = verify_local_adapter(checkpoint, settings)
    if args.predictions_dir is not None:
        args.predictions_dir.mkdir(parents=True, exist_ok=False)

    import torch  # noqa: PLC0415 — optional for tokenizer-only preflight
    from transformers import AutoModelForImageTextToText, GenerationConfig, set_seed  # noqa: PLC0415 — requires torch

    model = AutoModelForImageTextToText.from_pretrained(
        settings["model"],
        revision=settings["model_revision"],
        dtype=settings["dtype"],
        attn_implementation=settings["attention_implementation"],
        device_map={"": "cuda:0"},
        trust_remote_code=False,
    )
    if checkpoint is not None:
        model = load_adapter(model, checkpoint, settings)
    model.eval()
    config = GenerationConfig(
        **{
            key: settings[key]
            for key in (
                "do_sample",
                "num_beams",
                "num_return_sequences",
                "eos_token_id",
                "pad_token_id",
                "max_new_tokens",
            )
        },
        use_cache=True,
    )
    runs = []
    for seed in seeds:
        set_seed(seed)
        reports = {}
        for name, rows in splits.items():
            predictions = generate(model, tokenizer, rows, tokens, config)
            predictions_path = (
                args.predictions_dir / f"{name}-seed-{seed}.jsonl" if args.predictions_dir is not None else None
            )
            reports[name] = score(rows, predictions, predictions_path=predictions_path)
        runs.append({"seed": seed, "splits": reports})

    report = {
        "base_model": settings["model"],
        "base_revision": settings["model_revision"],
        "adapter": adapter,
        "adapter_revision": args.adapter_revision,
        "adapter_sha256": adapter_hashes,
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "versions": versions,
        "token_budget": budget,
        "runs": runs,
        "mean_accuracy": {
            name: sum(run["splits"][name]["groups"]["all"]["accuracy"] for run in runs) / len(runs) for name in splits
        },
    }
    if dataset_evidence:
        report["dataset"] = dataset_evidence
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    if args.wandb:
        log_evaluation(report, settings, time.monotonic() - started)


if __name__ == "__main__":
    main()
