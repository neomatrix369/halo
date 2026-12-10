"""Freeze a pilot iteration, with final examples for v0.2 and v0.3."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from shutil import copyfile

from ..halo_sft.convert import to_sft_row
from ..pilot.labeler import label_candidate, require_python_version
from .freeze_splits import (
    V01_MANIFEST,
    V01_MANIFEST_SHA256,
    get_rows,
    get_sha256,
    verify_isolation,
    verify_prior_release,
)

REPLACED_IDS = frozenset(
    {
        "pilot-696fdfd2407241ccdcfe",
        "pilot-aa9cd041df65da5f3189",
        "pilot-bf5bd291b84309ed4151",
        "pilot-f6a5037d1ca6f500ca82",
    }
)
V03_MANIFEST = Path(__file__).with_name("v0.3") / "manifest.json"
V03_MANIFEST_SHA256 = "09b954ef822789fb4a54ec8d7951cfe99d1cb10e34585393d99d60334596cafd"
V04_REPLACED_IDS = frozenset({"pilot-935aeb0c353f518764c6"})
V041_MANIFEST = Path(__file__).with_name("v0.4.1") / "manifest.json"
V041_MANIFEST_SHA256 = "fe1a06f60d769f166fbce31ac5e966edfbd3c7cd439ca1f81817dc0bd7698da0"
V041_FINAL_MANIFEST = Path(__file__).with_name("final-v0.4.1") / "manifest.json"
V041_FINAL_MANIFEST_SHA256 = "7c41e925006c9581411aaa6c700b694419453f634c1ad9c428807d342bbca662"
TRAINING_EXPANSIONS = {
    "v0.4": (V03_MANIFEST, V03_MANIFEST_SHA256, V04_REPLACED_IDS, 3),
    "v0.4.1": (V03_MANIFEST, V03_MANIFEST_SHA256, frozenset(), 3),
    "v0.4.2": (V041_MANIFEST, V041_MANIFEST_SHA256, frozenset(), 4),
    "v0.4.3": (V041_MANIFEST, V041_MANIFEST_SHA256, V04_REPLACED_IDS, 0),
}
QUESTION = "What does this Python program print?"


def review_originals(path: Path, count: int, question: str) -> list[dict]:
    rows = get_rows(path)
    if len(rows) != count:
        raise ValueError(f"Expected {count} original examples in {path.name}")
    python_version = require_python_version()
    reviewed = []
    for row in rows:
        if row["status"] != "kept" or not row["license"].startswith("Halo License") or not row["provenance"]:
            raise ValueError(f"Missing review, license or provenance for {row['id']}")
        if row["target_mode"] != "full_stdout":
            raise ValueError(f"Expected full_stdout for {row['id']}")
        labeled = label_candidate({**row, "question": question}, seed=0, python_version=python_version)
        # The authors' references are captured stdout before the canonical LF projection.
        if labeled["status"] != "kept" or labeled["answer"] != row["answer"].removesuffix("\n"):
            raise ValueError(f"Execution did not verify the reference for {row['id']}")
        reviewed.append({**labeled, "source": row["source"], "provenance": row["provenance"]})
    return reviewed


def task_area(family: str) -> str:
    if family.startswith("asyncio"):
        return "asyncio"
    if family.startswith("generator") or family == "shared_zip_iterator_partial_drain":
        return "generators and iterators"
    return "core Python"


def freeze(new_train_path: Path, fresh_final_path: Path | None, output: Path, version: str) -> None:
    if output.exists():
        raise FileExistsError(output)
    if (version in TRAINING_EXPANSIONS) == (fresh_final_path is not None):
        raise ValueError("A fresh final split is required for v0.2 and v0.3 only")
    parent, parent_hash, replaced_ids, added_count = TRAINING_EXPANSIONS.get(
        version, (V01_MANIFEST, V01_MANIFEST_SHA256, REPLACED_IDS, 0)
    )
    if get_sha256(parent) != parent_hash:
        raise ValueError(f"{parent} SHA-256 mismatch")
    previous = json.loads(parent.read_bytes())
    prior = {
        name: get_rows(parent.with_name(spec["file"]), expected_sha256=spec["sha256"])
        for name, spec in previous["splits"].items()
    }
    training_question = QUESTION
    if version != "v0.2":
        (training_question,) = {row["question"] for row in prior["train"] if row["target_mode"] == "full_stdout"}
    new_train_count = len(replaced_ids) + added_count
    new_train = review_originals(new_train_path, new_train_count, training_question)
    retained = [row for row in prior["train"] if row["id"] not in replaced_ids]
    if len(prior["train"]) - len(retained) != len(replaced_ids):
        raise ValueError("Replacement IDs do not match the frozen training set")
    if version == "v0.4.3":
        # Preserve the indices used by the seeded sampler for the unchanged examples.
        (replacement,) = new_train
        train = [replacement if row["id"] in replaced_ids else row for row in prior["train"]]
    else:
        train = sorted([*retained, *new_train], key=lambda row: row["id"])
    splits = {
        "train": train,
        "dev": prior["dev"],
        "regression": prior["regression"],
    }
    if fresh_final_path is not None:
        fresh_final = review_originals(fresh_final_path, previous["splits"]["final_eval"]["count"], QUESTION)
        splits["final_eval"] = sorted(fresh_final, key=lambda row: row["id"])
    expected_modes = Counter(row["target_mode"] for row in prior["train"])
    expected_modes["full_stdout"] += added_count
    if Counter(row["target_mode"] for row in splits["train"]) != expected_modes:
        raise ValueError("Unexpected training target-mode counts")
    for rows in splits.values():
        for row in rows:
            to_sft_row(row)
    overlap = verify_isolation(splits)
    if version in {"v0.4.2", "v0.4.3"}:
        if get_sha256(V041_FINAL_MANIFEST) != V041_FINAL_MANIFEST_SHA256:
            raise ValueError(f"{V041_FINAL_MANIFEST} SHA-256 mismatch")
        spec = json.loads(V041_FINAL_MANIFEST.read_bytes())["splits"]["final_eval"]
        sealed_rows = get_rows(V041_FINAL_MANIFEST.with_name(spec["file"]), expected_sha256=spec["sha256"])
        verify_isolation({"sealed_final": sealed_rows, "new_training": new_train})
    if fresh_final_path is not None:
        retired_final_overlap = verify_isolation({"retired_final": prior["final_eval"], "fresh_final": fresh_final})
        verify_prior_release(splits, parent, expected_sha256=parent_hash)
    else:
        if "final_eval" not in prior:
            if get_sha256(V03_MANIFEST) != V03_MANIFEST_SHA256:
                raise ValueError(f"{V03_MANIFEST} SHA-256 mismatch")
            spec = json.loads(V03_MANIFEST.read_bytes())["splits"]["final_eval"]
            prior["final_eval"] = get_rows(V03_MANIFEST.with_name(spec["file"]), expected_sha256=spec["sha256"])
        retired_final_overlap = verify_isolation(
            {
                "retired_final": prior["final_eval"],
                "training_and_selection": [row for rows in splits.values() for row in rows],
            }
        )

    manifest = {
        "version": version,
        "prior_release_manifest_sha256": parent_hash,
        "answer_convention": previous["answer_convention"],
        "change": "Size-matched training composition change for generator recovery and exhaustion.",
        "retained_evaluation_splits": ["dev", "regression"],
        "verified_item_count": sum(map(len, splits.values())),
        "new_train_ids": sorted(row["id"] for row in new_train),
        "replaced_train_ids": sorted(replaced_ids),
        "input_jsonl_sha256": {"new_train": get_sha256(new_train_path)},
        "source_archive_sha256": previous["source_archive_sha256"],
        "label_runtime_assumptions": previous["label_runtime_assumptions"],
        "overlap_check": {
            **previous["overlap_check"],
            "split_pairs": overlap,
        },
        "exclusions": previous["exclusions"],
        "splits": {},
    }
    if fresh_final_path is not None:
        manifest["final_eval_status_at_freeze"] = "fresh, no model scoring, excluded from training and selection"
        manifest["input_jsonl_sha256"]["fresh_final"] = get_sha256(fresh_final_path)
        manifest["overlap_check"]["retired_final_vs_fresh_final"] = retired_final_overlap["retired_final:fresh_final"]
    else:
        if version == "v0.4.3":
            manifest["change"] = "Replace one redundant v0.4.1 asyncio example in place with a recursive return trace."
        elif version == "v0.4.2":
            manifest["change"] = "Keep all 15 v0.4.1 training rows and add four reviewed full-stdout examples."
        elif version == "v0.4.1":
            manifest["change"] = "Keep all 12 v0.3 training rows and add three verified examples from v0.4."
        else:
            manifest["change"] = (
                "Expand training from 12 to 15 rows. Add four cases for iterator reuse, closures, string order, and "
                "recursion, and remove one of three asyncio event-handshake cases."
            )
        manifest["final_eval_status_at_freeze"] = "reserved for a separate freeze after promotion"
        manifest["overlap_check"].pop("retired_final_vs_fresh_final", None)
        manifest["overlap_check"]["retired_final_vs_training_and_selection"] = retired_final_overlap[
            "retired_final:training_and_selection"
        ]
    output.mkdir()
    for name, rows in splits.items():
        path = output / f"{name}.jsonl"
        if name in manifest["retained_evaluation_splits"]:
            copyfile(parent.with_name(path.name), path)
        else:
            path.write_text(
                "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
            )
        manifest["splits"][name] = {
            "file": path.name,
            "sha256": get_sha256(path),
            "count": len(rows),
            "families": dict(Counter(row["family"] for row in rows)),
            "task_areas": dict(Counter(task_area(row["family"]) for row in rows)),
            "difficulty": dict(Counter(f"Level {row['level']}" if row["level"] else "Unrated" for row in rows)),
            "target_modes": dict(Counter(row["target_mode"] for row in rows)),
            "first_line_ids": [row["id"] for row in rows if row["target_mode"] == "first_line"],
            "label_runtimes": sorted({row["python_version"] for row in rows}),
        }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(f"Frozen {version} manifest SHA-256: {get_sha256(manifest_path)}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_train", type=Path)
    parser.add_argument("fresh_final", type=Path, nargs="?")
    parser.add_argument("output", type=Path)
    parser.add_argument("--version", required=True, choices=("v0.2", "v0.3", *TRAINING_EXPANSIONS))
    args = parser.parse_args()
    freeze(args.new_train, args.fresh_final, args.output, args.version)


if __name__ == "__main__":
    main()
