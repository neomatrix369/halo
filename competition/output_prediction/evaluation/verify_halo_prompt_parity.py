"""Verify evaluation tokens against Halo's flat SFT row processor without loading weights."""

import argparse
import json
import sys
from pathlib import Path

import yaml
from transformers import AutoConfig, GenerationConfig, HfArgumentParser

from halo.configs.sft import SFTScriptArguments
from halo.data.pipeline.text_rows import build_chat_row_processor, text_render_kwargs
from halo.data.turn_markers import resolve_eos_token_ids
from halo.model_loading.tokenizer_setup import configure_run_tokenizer, load_processing_class, resolve_tokenizer

from ..halo_sft.convert import to_sft_row
from .evaluate import load_tokenizer, preflight
from .score import DEVELOPMENT_SPLITS, ROOT, load_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_recipe = ROOT.parent / "halo_sft" / "sft_lora_four_update_h100.yaml"
    parser.add_argument("--recipe", type=Path, default=default_recipe)
    parser.add_argument("--include-final", action="store_true", help="Check the held-out prompts in a final run")
    parser.add_argument("--training-manifest", type=Path, help="Check only this frozen training split")
    parser.add_argument("--training-manifest-sha256")
    options = parser.parse_args()
    recipe_path = options.recipe
    settings = json.loads((ROOT / "inference.json").read_text(encoding="utf-8"))
    recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    (args,) = HfArgumentParser(SFTScriptArguments).parse_dict(recipe, allow_extra_keys=True)
    model = recipe["model_name_or_path"]
    revision = recipe["model_revision"]
    if (model, revision) != (settings["model"], settings["model_revision"]):
        raise ValueError("Training and evaluation do not use the same pinned base model")
    if args.tree_packing or recipe["packing"]:
        raise ValueError("Prompt parity expects the flat SFT recipe")

    if options.training_manifest:
        if options.include_final:
            parser.error("--include-final is incompatible with --training-manifest")
        splits = load_splits(
            ("train",), manifest=options.training_manifest, manifest_sha256=options.training_manifest_sha256
        )
    else:
        splits = load_splits() if options.include_final else load_splits(DEVELOPMENT_SPLITS)
    tokenizer = load_tokenizer(settings)
    eval_prompts, budget = preflight(tokenizer, splits, settings)
    training_tokenizer = resolve_tokenizer(load_processing_class(model, revision=revision))
    training_tokenizer = configure_run_tokenizer(
        args, None, training_tokenizer, recipe["max_length"], embeddings_sharded=lambda _: False
    )
    if training_tokenizer.chat_template != tokenizer.chat_template:
        raise ValueError("Halo training and evaluation loaded different chat templates")
    model_config = AutoConfig.from_pretrained(model, revision=revision)
    generation_config = GenerationConfig.from_pretrained(model, revision=revision)
    render = {
        "tokenizer": training_tokenizer,
        "max_length": recipe["max_length"],
        "eos_token_ids": resolve_eos_token_ids(training_tokenizer, model_config, generation_config),
        **text_render_kwargs(args),
    }
    halo_prompt = build_chat_row_processor(**render, add_generation_prompt=True)
    halo_train = build_chat_row_processor(**render)
    for rows in splits.values():
        for row in rows:
            conversation = to_sft_row(row)
            prompt = eval_prompts[row["id"]]
            if halo_prompt(conversation)["input_ids"] != prompt:
                raise ValueError(f"{row['id']}: Halo generation prompt differs from the evaluation prompt")
            ids = halo_train(conversation)["input_ids"]
            answer = tokenizer.decode(ids[len(prompt) : -1], clean_up_tokenization_spaces=False)
            if ids[: len(prompt)] != prompt or ids[-1] != settings["eos_token_id"]:
                raise ValueError(f"{row['id']}: prompt prefix or EOS differs from Halo SFT")
            if answer != conversation["messages"][-1]["content"]:
                raise ValueError(f"{row['id']}: Halo SFT tokenization changes the answer")

    sys.stdout.write(json.dumps({"matched_rows": {name: len(rows) for name, rows in splits.items()}, **budget}) + "\n")


if __name__ == "__main__":
    main()
