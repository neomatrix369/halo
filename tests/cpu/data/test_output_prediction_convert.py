import json
from pathlib import Path

import pytest

from competition.output_prediction.halo_sft.convert import SYSTEM_PROMPT, convert_records, main, read_jsonl, to_sft_row

SAMPLE = Path(__file__).resolve().parents[3] / "competition/output_prediction/halo_sft/sample/canonical_sample.jsonl"


def test_row_shape_and_answer_exact():
    record = read_jsonl(SAMPLE)[0]
    row = to_sft_row(record)
    assert set(row) == {"id", "family", "messages"}
    assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
    assert row["messages"][0]["content"] == SYSTEM_PROMPT
    assert record["code"] in row["messages"][1]["content"]
    assert record["question"] in row["messages"][1]["content"]
    assert row["messages"][2]["content"] == f"<answer>{record['answer']}</answer>"


def test_excluded_records_dropped_and_duplicates_refused():
    records = read_jsonl(SAMPLE)
    rows = convert_records(records)
    assert len(rows) == sum(r["status"] == "kept" for r in records) == 4
    with pytest.raises(ValueError, match="duplicate id"):
        convert_records([records[0], records[0]])


def test_first_line_mode_instruction():
    record = next(r for r in read_jsonl(SAMPLE) if r["target_mode"] == "first_line")
    assert "first line" in to_sft_row(record)["messages"][1]["content"]


def test_full_stdout_mode_keeps_an_intentional_final_blank_line():
    record = read_jsonl(SAMPLE)[0] | {"target_mode": "full_stdout", "answer": "  first\nlast\n"}
    row = to_sft_row(record)
    assert "omitting one final LF" in row["messages"][1]["content"]
    assert row["messages"][2]["content"] == "<answer>  first\nlast\n</answer>"


@pytest.mark.parametrize("answer", ["literal <answer>", "literal </answer>"])
def test_converter_rejects_unrepresentable_tag_delimiters(answer):
    record = read_jsonl(SAMPLE)[0] | {"answer": answer}
    with pytest.raises(ValueError, match="answer cannot be represented"):
        to_sft_row(record)


def test_cli_roundtrip(tmp_path):
    out = tmp_path / "sft.jsonl"
    assert main([str(SAMPLE), str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == [r["id"] for r in convert_records(read_jsonl(SAMPLE))]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
