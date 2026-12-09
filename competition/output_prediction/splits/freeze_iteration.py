"""Freeze a size-matched pilot iteration with fresh training and final examples."""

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


def freeze(new_train_path: Path, fresh_final_path: Path, output: Path, version: str) -> None:
    if output.exists():
        raise FileExistsError(output)
    if get_sha256(V01_MANIFEST) != V01_MANIFEST_SHA256:
        raise ValueError("v0.1 manifest SHA-256 mismatch")
    previous = json.loads(V01_MANIFEST.read_bytes())
    prior = {
        name: get_rows(V01_MANIFEST.with_name(spec["file"]), expected_sha256=spec["sha256"])
        for name, spec in previous["splits"].items()
    }
    training_question = QUESTION
    if version == "v0.3":
        (training_question,) = {row["question"] for row in prior["train"] if row["target_mode"] == "full_stdout"}
    new_train = review_originals(new_train_path, len(REPLACED_IDS), training_question)
    fresh_final = review_originals(fresh_final_path, previous["splits"]["final_eval"]["count"], QUESTION)
    retained = [row for row in prior["train"] if row["id"] not in REPLACED_IDS]
    if len(retained) + len(new_train) != len(prior["train"]):
        raise ValueError("Replacement IDs do not match the frozen training set")
    splits = {
        "train": sorted([*retained, *new_train], key=lambda row: row["id"]),
        "dev": prior["dev"],
        "regression": prior["regression"],
        "final_eval": sorted(fresh_final, key=lambda row: row["id"]),
    }
    if Counter(row["target_mode"] for row in splits["train"]) != Counter(row["target_mode"] for row in prior["train"]):
        raise ValueError("Training target-mode counts must stay fixed")
    for rows in splits.values():
        for row in rows:
            to_sft_row(row)
    overlap = verify_isolation(splits)
    retired_final_overlap = verify_isolation({"retired_final": prior["final_eval"], "fresh_final": fresh_final})
    verify_prior_release(splits, V01_MANIFEST, expected_sha256=V01_MANIFEST_SHA256)

    manifest = {
        "version": version,
        "prior_release_manifest_sha256": V01_MANIFEST_SHA256,
        "answer_convention": previous["answer_convention"],
        "change": "Size-matched training composition change for generator recovery and exhaustion.",
        "retained_evaluation_splits": ["dev", "regression"],
        "final_eval_status_at_freeze": "fresh, no model scoring, excluded from training and selection",
        "verified_item_count": sum(map(len, splits.values())),
        "new_train_ids": sorted(row["id"] for row in new_train),
        "replaced_train_ids": sorted(REPLACED_IDS),
        "input_jsonl_sha256": {"new_train": get_sha256(new_train_path), "fresh_final": get_sha256(fresh_final_path)},
        "source_archive_sha256": previous["source_archive_sha256"],
        "label_runtime_assumptions": previous["label_runtime_assumptions"],
        "overlap_check": {
            **previous["overlap_check"],
            "split_pairs": overlap,
            "retired_final_vs_fresh_final": retired_final_overlap["retired_final:fresh_final"],
        },
        "exclusions": previous["exclusions"],
        "splits": {},
    }
    output.mkdir()
    for name, rows in splits.items():
        path = output / f"{name}.jsonl"
        if name in manifest["retained_evaluation_splits"]:
            copyfile(V01_MANIFEST.with_name(path.name), path)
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
    parser.add_argument("fresh_final", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--version", required=True, choices=("v0.2", "v0.3"))
    args = parser.parse_args()
    freeze(args.new_train, args.fresh_final, args.output, args.version)


if __name__ == "__main__":
    main()
