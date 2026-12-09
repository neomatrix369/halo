"""Freeze reviewed Python output-prediction rows and record overlap checks."""

import argparse
import ast
import hashlib
import io
import json
import tokenize
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

from ..audit.audit_source import SOURCE_ASSUMPTIONS
from ..halo_sft.convert import validate_answer

HOLDOUT_FRACTION = 0.2
NEAR_DUPLICATE_THRESHOLD = 0.85
IGNORED_TOKENS = {tokenize.COMMENT, tokenize.NL, tokenize.ENDMARKER}
NORMALIZED_TOKENS = {tokenize.NUMBER, tokenize.STRING, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT}
V01_MANIFEST = Path(__file__).with_name("v0.1") / "manifest.json"
V01_MANIFEST_SHA256 = "362d9aa6c3d06d63406402a87c39489794ecbdd72a8fcddced78ba7e3a60e595"
TRAINING_AND_SELECTION = ("train", "dev", "regression")


def get_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def get_rows(path, *, expected_sha256=None):
    payload = path.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError(f"Prior split checksum mismatch: {path}")
    return [json.loads(line.decode("utf-8")) for line in io.BytesIO(payload)]


def build_splits(generated, audited, seed):
    """Keep whole generated families together; use supplied rows only for regression."""
    families = defaultdict(list)
    for row in generated:
        if row["status"] == "kept":
            families[row["family"]].append(row)
    regression = [row for row in audited if row["status"] == "kept"]
    if len(families) < 3 or not regression:
        raise ValueError("Need at least three verified generated families and one verified regression row")
    order = sorted(families, key=lambda name: (hashlib.sha256(f"{seed}:{name}".encode()).digest(), name))
    target_size = HOLDOUT_FRACTION * (sum(map(len, families.values())) + len(regression))

    def prefix_size(names, reserved_families):
        sizes = [0]
        for name in names[:-reserved_families]:
            sizes.append(sizes[-1] + len(families[name]))
        return min(range(1, len(sizes)), key=lambda n: (abs(sizes[n] - target_size), sizes[n]))

    final_end = prefix_size(order, 2)
    dev_end = final_end + prefix_size(order[final_end:], 1)
    splits = {
        "train": [row for family in order[dev_end:] for row in families[family]],
        "dev": [row for family in order[final_end:dev_end] for row in families[family]],
        "final_eval": [row for family in order[:final_end] for row in families[family]],
        "regression": regression,
    }
    return {name: sorted(rows, key=lambda row: row["id"]) for name, rows in splits.items()}


def get_code_signatures(code):
    normalized = ast.dump(ast.parse(code))
    tokens = tuple(
        (token.type, "" if token.type in NORMALIZED_TOKENS else token.string)
        for token in tokenize.generate_tokens(io.StringIO(code).readline)
        if token.type not in IGNORED_TOKENS
    )
    return normalized, tokens


def verify_isolation(splits):
    """Return pairwise overlap evidence, raising if any split boundary is crossed."""
    signatures = {}
    for rows in splits.values():
        for row in rows:
            item_id = row["id"]
            if item_id in signatures:
                raise ValueError(f"Duplicate ID: {item_id}")
            signatures[item_id] = get_code_signatures(row["code"])

    overlaps = {}
    for (left_name, left), (right_name, right) in combinations(splits.items(), 2):
        stats = {
            "pairs_compared": len(left) * len(right),
            "id_matches": 0,
            "family_matches": 0,
            "normalized_code_matches": 0,
            "near_duplicate_matches": 0,
            "max_token_similarity": None,
            "closest_pair_ids": None,
        }
        for a in left:
            for b in right:
                a_code, a_tokens = signatures[a["id"]]
                b_code, b_tokens = signatures[b["id"]]
                if a["family"] == b["family"]:
                    raise ValueError(f"Family overlap between {a['id']} and {b['id']}: {a['family']}")
                if a_code == b_code:
                    raise ValueError(f"Normalized code overlap between {a['id']} and {b['id']}")
                similarity = max(
                    SequenceMatcher(None, a_tokens, b_tokens, autojunk=False).ratio(),
                    SequenceMatcher(None, b_tokens, a_tokens, autojunk=False).ratio(),
                )
                if similarity >= NEAR_DUPLICATE_THRESHOLD:
                    raise ValueError(f"Near-duplicate code between {a['id']} and {b['id']}: {similarity:.3f}")
                if stats["max_token_similarity"] is None or similarity > stats["max_token_similarity"]:
                    stats["max_token_similarity"] = similarity
                    stats["closest_pair_ids"] = [a["id"], b["id"]]
        overlaps[f"{left_name}:{right_name}"] = stats
    return overlaps


def verify_prior_release(splits, manifest_path, *, expected_sha256=None):
    """Keep training and selection separate from final evaluation across releases."""
    payload = manifest_path.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError(f"Prior release manifest checksum mismatch: {manifest_path}")
    entries = json.loads(payload)["splits"]
    prior = {
        name: get_rows(manifest_path.parent / entries[name]["file"], expected_sha256=entries[name]["sha256"])
        for name in (*TRAINING_AND_SELECTION, "final_eval")
    }
    try:
        verify_isolation(
            {
                "training_and_selection": [row for name in TRAINING_AND_SELECTION for row in splits[name]],
                "prior_final_eval": prior["final_eval"],
            }
        )
        verify_isolation(
            {
                "prior_training_and_selection": [row for name in TRAINING_AND_SELECTION for row in prior[name]],
                "final_eval": splits["final_eval"],
            }
        )
    except ValueError as exc:
        raise ValueError(f"Prior release {manifest_path}: {exc}") from exc


def build_exclusions(generated, audited, py_bug_trace_archive):
    exclusions = [
        {"id": row["id"], "source": row["source"], "reason": row["exclusion_reason"]}
        for row in generated + audited
        if row["status"] != "kept"
    ]
    with ZipFile(py_bug_trace_archive) as archive, archive.open("py_bug_trace_dataset/tasks.jsonl") as stream:
        exclusions.extend(
            {"id": row["id"], "source": "py_bug_trace", "reason": "Level 3 is code repair, not output prediction."}
            for row in map(json.loads, stream)
            if row["level"] == 3
        )
    return exclusions


def build_release(args, *, prior_releases=()):
    generated = get_rows(args.pilot)
    audited = get_rows(args.audit)
    py_bug_trace_sha = get_sha256(args.py_bug_trace_archive)
    if any(f"sha256:{py_bug_trace_sha}" not in row["provenance"] for row in audited):
        raise ValueError("The supplied py_bug_trace archive does not match the audit provenance")
    splits = build_splits(generated, audited, args.seed)
    for rows in splits.values():
        for row in rows:
            validate_answer(row)
    overlap = verify_isolation(splits)
    verify_prior_release(splits, V01_MANIFEST, expected_sha256=V01_MANIFEST_SHA256)
    for manifest_path in prior_releases:
        verify_prior_release(splits, manifest_path)
    total = sum(map(len, splits.values()))
    manifest = {
        "version": args.version,
        "seed": args.seed,
        "generator_version": args.generator_version,
        "generator_seed": args.generator_seed,
        "answer_convention": {
            "full_stdout": "Remove exactly one trailing LF from stdout if present; preserve all other characters.",
            "first_line": "Use the substring before the first LF; preserve all characters on that line.",
            "comparison": "Compare the projected stdout directly to the stored answer without trimming it again.",
        },
        "source_archive_sha256": {args.py_bug_trace_archive.name: py_bug_trace_sha},
        "label_runtime_assumptions": {
            row["id"]: SOURCE_ASSUMPTIONS[row["id"]] for row in splits["regression"] if row["id"] in SOURCE_ASSUMPTIONS
        },
        "input_jsonl_sha256": {"pilot": get_sha256(args.pilot), "audit": get_sha256(args.audit)},
        "verified_item_count": total,
        "final_eval_target_fraction": HOLDOUT_FRACTION,
        "final_eval_actual_fraction": len(splits["final_eval"]) / total,
        "final_eval_fraction_of_generated_rows": len(splits["final_eval"]) / (total - len(splits["regression"])),
        "overlap_check": {
            "normalized_code": "Python AST without source attributes",
            "near_duplicates": "Max bidirectional token sequence similarity, ignoring literal values and comment text",
            "near_duplicate_threshold": NEAR_DUPLICATE_THRESHOLD,
            "split_pairs": overlap,
        },
        "exclusions": build_exclusions(generated, audited, args.py_bug_trace_archive),
        "splits": {},
    }
    args.output.mkdir()
    for name, rows in splits.items():
        path = args.output / f"{name}.jsonl"
        payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
        path.write_bytes(payload.encode("utf-8"))
        manifest["splits"][name] = {
            "file": path.name,
            "sha256": get_sha256(path),
            "count": len(rows),
            "families": dict(Counter(row["family"] for row in rows)),
            "first_line_ids": [row["id"] for row in rows if row["target_mode"] == "first_line"],
            "label_runtimes": sorted({row["python_version"] for row in rows}),
        }
    (args.output / "manifest.json").write_bytes(
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--py-bug-trace-archive", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--generator-version", required=True)
    parser.add_argument("--generator-seed", type=int, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", type=Path, required=True, help="New release directory; never overwrites a freeze")
    parser.add_argument(
        "--prior-release",
        type=Path,
        action="append",
        default=[],
        help="Manifest of an additional prior release to check (repeatable). The committed v0.1 is always checked.",
    )
    args = parser.parse_args()
    build_release(args, prior_releases=args.prior_release)


if __name__ == "__main__":
    main()
