"""Exercise partition and leakage rules for the output-prediction release."""

from itertools import combinations

import pytest

from competition.output_prediction.splits.freeze_splits import build_splits, verify_isolation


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
