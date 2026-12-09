"""Verify v0.1 split integrity and score model-generated answers."""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from ..halo_sft.convert import TARGET_INSTRUCTIONS, read_jsonl, write_jsonl
from ..splits.freeze_splits import get_sha256, verify_isolation

ROOT = Path(__file__).resolve().parent
SPLITS = ("dev", "final_eval", "regression")
ANSWER = re.compile(r"[ \t\r\n]*<answer>(.*?)</answer>[ \t\r\n]*", re.DOTALL)


def verdict(row, completion, finish_reason):
    """Compare one complete answer payload with the preprojected reference."""
    if finish_reason not in ("stop", "length") or not isinstance(completion, str):
        raise ValueError(f"{row['id']}: inference did not return a completion")
    if finish_reason == "length":
        return "truncated"
    match = ANSWER.fullmatch(completion)
    if match is None:
        return "invalid_answer"
    answer = match[1]
    if "<answer>" in answer or "</answer>" in answer:
        return "invalid_answer"
    return "correct" if answer == row["answer"] else "wrong_answer"


def load_splits():
    settings = json.loads((ROOT / "inference.json").read_text(encoding="utf-8"))
    directory = ROOT.parent / "splits" / settings["dataset_version"]
    manifest = directory / "manifest.json"
    if get_sha256(manifest) != settings["dataset_manifest_sha256"]:
        raise ValueError("Frozen data manifest SHA-256 mismatch")
    entries = json.loads(manifest.read_text(encoding="utf-8"))["splits"]
    splits = {}
    for name in ("train", *SPLITS):
        entry = entries[name]
        path = directory / entry["file"]
        if get_sha256(path) != entry["sha256"]:
            raise ValueError(f"{name}: frozen split SHA-256 mismatch")
        rows = read_jsonl(path)
        if len(rows) != entry["count"]:
            raise ValueError(f"{name}: frozen split count mismatch")
        for row in rows:
            if row["status"] != "kept" or row["target_mode"] not in TARGET_INSTRUCTIONS:
                raise ValueError(f"{name}: invalid row {row['id']}")
            if not isinstance(row["answer"], str) or any(tag in row["answer"] for tag in ("<answer>", "</answer>")):
                raise ValueError(f"{row['id']}: answer cannot be represented by the scorer")
            if row["target_mode"] == "first_line" and "\n" in row["answer"]:
                raise ValueError(f"{row['id']}: first-line reference is multiline")
        splits[name] = rows
    return splits


def score(rows, predictions, *, predictions_path: Path | None = None):
    """Score all rows and optionally save the validated predictions for replay."""
    by_id = {prediction["id"]: prediction for prediction in predictions}
    expected = {row["id"] for row in rows}
    if len(by_id) != len(predictions) or by_id.keys() != expected:
        raise ValueError(
            f"Predictions must cover each ID once: missing={expected - by_id.keys()}, extra={by_id.keys() - expected}"
        )
    totals = defaultdict(Counter)
    per_row = {}
    for row in rows:
        prediction = by_id[row["id"]]
        result = verdict(row, prediction["completion"], prediction["finish_reason"])
        per_row[row["id"]] = result
        for group in ("all", f"family/{row['family']}", f"mode/{row['target_mode']}"):
            totals[group][result] += 1
    if predictions_path is not None:
        write_jsonl(predictions, predictions_path)
    return {
        "groups": {
            group: {
                "correct": counts["correct"],
                "total": counts.total(),
                "accuracy": counts["correct"] / counts.total(),
                "verdict_counts": dict(counts),
            }
            for group, counts in totals.items()
        },
        "per_row": per_row,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--predictions", type=Path, help="JSONL with id, completion and finish_reason")
    args = parser.parse_args()
    if bool(args.split) != bool(args.predictions):
        parser.error("Pass both --split and --predictions to score, or neither to verify and audit the frozen splits")
    splits = load_splits()
    if args.predictions:
        report = score(splits[args.split], read_jsonl(args.predictions))
    else:
        report = {"counts": {name: len(rows) for name, rows in splits.items()}, "overlap": verify_isolation(splits)}
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
