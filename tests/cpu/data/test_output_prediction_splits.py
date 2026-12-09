"""Exercise partition and leakage rules for the output-prediction release."""

import json
from argparse import Namespace
from itertools import combinations
from pathlib import Path

import pytest

from competition.output_prediction.audit.audit_source import ARCHIVE_SHA256, save_jsonl
from competition.output_prediction.splits import freeze_splits
from competition.output_prediction.splits.freeze_splits import build_splits, get_rows, verify_isolation

DATA = Path(__file__).resolve().parents[3] / "competition/output_prediction"


def build_row(item_id, family, code, status="kept"):
    return {"id": item_id, "family": family, "code": code, "status": status}


def test_split_keeps_families_intact_and_reserves_audit_rows():
    generated = [
        build_row(f"generated-{family}-{variant}", f"family-{family}", f"print({variant})")
        for family in range(8)
        for variant in range(3)
    ]
    generated.append(build_row("rejected-generated", "excluded", "", status="excluded"))
    audit = [build_row(f"audited-{i}", f"audit-{i}", f"print({i})") for i in range(8)]
    rejected_audit = build_row("rejected-audit", "excluded", "", status="excluded")

    splits = build_splits(generated, [*audit, rejected_audit], seed=1729)

    assert {name: len(rows) for name, rows in splits.items()} == {
        "train": 12,
        "dev": 6,
        "final_eval": 6,
        "regression": 8,
    }
    assert splits["regression"] == audit
    assert {row["id"] for rows in splits.values() for row in rows} == {row["id"] for row in [*generated[:-1], *audit]}
    for left, right in combinations(splits.values(), 2):
        assert {row["family"] for row in left}.isdisjoint(row["family"] for row in right)
    assert splits == build_splits(generated[::-1], [rejected_audit, *audit[::-1]], seed=1729)
    assert splits["final_eval"] != build_splits(generated, audit, seed=42)["final_eval"]


@pytest.mark.parametrize(
    ("regression", "error"),
    [
        (build_row("train-1", "unrelated", "pass"), "Duplicate ID"),
        (build_row("regression-1", "training", "pass"), "Family overlap"),
        (build_row("regression-1", "unrelated", "print( 42 ) # comment"), "Normalized code overlap"),
        (build_row("regression-1", "unrelated", "print(127)"), "Near-duplicate code"),
    ],
)
def test_isolation_refuses_regression_leakage(regression, error):
    splits = {
        "train": [build_row("train-1", "training", "print(42)")],
        "dev": [],
        "final_eval": [],
        "regression": [regression],
    }
    with pytest.raises(ValueError, match=error):
        verify_isolation(splits)


def test_isolation_reports_all_split_pairs():
    splits = {
        "train": [build_row("1", "training", "import asyncio")],
        "dev": [build_row("2", "development", "a = 0")],
        "final_eval": [build_row("3", "final", "pass")],
        "regression": [build_row("4", "regression", "assert True")],
    }
    overlap = verify_isolation(splits)

    assert set(overlap) == {f"{left}:{right}" for left, right in combinations(splits, 2)}
    assert all(pair["pairs_compared"] == 1 and pair["near_duplicate_matches"] == 0 for pair in overlap.values())
    assert overlap["dev:regression"]["closest_pair_ids"] == ["2", "4"]


def test_freeze_preserves_unicode_line_separators_in_exact_stdout(tmp_path):
    rows = [{"answer": "before\u2028after\u2029and\u0085more"}]
    path = tmp_path / "labels.jsonl"
    save_jsonl(path, rows)
    assert get_rows(path) == rows


@pytest.mark.parametrize("overlap_split", [None, "train", "regression", "final_eval"])
def test_new_freeze_preserves_holdout_isolation_across_releases(tmp_path, monkeypatch, overlap_split):
    release_dir = tmp_path / "v0.2"
    archive = tmp_path / "py_bug_trace_dataset.zip"
    get_sha256 = freeze_splits.get_sha256
    monkeypatch.setattr(
        freeze_splits, "get_sha256", lambda path: ARCHIVE_SHA256 if path == archive else get_sha256(path)
    )
    monkeypatch.setattr(freeze_splits, "build_exclusions", lambda *_: [])
    args = Namespace(
        pilot=DATA / "pilot/candidates.jsonl",
        audit=DATA / "audit/audited_source.jsonl",
        py_bug_trace_archive=archive,
        seed=42 if overlap_split is None else 1729,
        generator_version="1",
        generator_seed=1729,
        version=release_dir.name,
        output=release_dir,
    )

    if overlap_split is None:
        with pytest.raises(ValueError, match=r"Prior release.*v0\.1.*Duplicate ID"):
            freeze_splits.build_release(args)
    else:
        prior_split = "train" if overlap_split == "final_eval" else "final_eval"
        row = get_rows(DATA / f"splits/v0.1/{overlap_split}.jsonl")[0]
        entries = {}
        for name in ("train", "dev", "regression", "final_eval"):
            path = tmp_path / f"{name}.jsonl"
            rows = [row | {"id": "historical-example", "family": "historical-family"}] if name == prior_split else []
            save_jsonl(path, rows)
            entries[name] = {"file": path.name, "sha256": get_sha256(path)}
        prior = tmp_path / "prior-manifest.json"
        prior.write_text(json.dumps({"splits": entries}), encoding="utf-8")
        with pytest.raises(ValueError, match=r"Prior release.*prior-manifest.*Normalized code overlap"):
            freeze_splits.build_release(args, prior_releases=[prior])

    assert not release_dir.exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
