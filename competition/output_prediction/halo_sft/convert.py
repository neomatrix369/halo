"""Convert canonical output-prediction candidate records (JSONL) to Halo SFT ``messages`` rows."""

import argparse
import json
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a precise Python execution engine. Given a Python program, predict exactly what it prints "
    "when run with CPython 3.12. Reply with only the output inside <answer></answer> tags."
)

TARGET_INSTRUCTIONS = {
    "full_stdout": "Give the complete standard output, omitting one final LF if present.",
    "first_line": "Give only the first line of standard output.",
}


def user_content(record: dict) -> str:
    instruction = TARGET_INSTRUCTIONS[record["target_mode"]]
    return f"{record['question']}\n{instruction}\n\n```python\n{record['code']}\n```"


def validate_answer(record: dict) -> None:
    answer = record["answer"]
    if not isinstance(answer, str) or "<answer>" in answer or "</answer>" in answer:
        raise ValueError(f"{record['id']}: answer cannot be represented by the scorer")
    if record["target_mode"] == "first_line" and "\n" in answer:
        raise ValueError(f"{record['id']}: first-line reference is multiline")


def require_canonical(record: dict) -> None:
    if "status" not in record:
        raise ValueError(f"record {record.get('id')!r}: expected a canonical row with a status field")


def to_sft_row(record: dict) -> dict:
    require_canonical(record)
    if record["status"] != "kept":
        raise ValueError(f"record {record['id']} has status {record['status']!r}; only kept records convert")
    validate_answer(record)
    return {
        "id": record["id"],
        "family": record["family"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content(record)},
            {"role": "assistant", "content": f"<answer>{record['answer']}</answer>"},
        ],
    }


def convert_records(records):
    rows, ids = [], set()
    for record in records:
        require_canonical(record)
        if record["status"] != "kept":
            continue
        if record["id"] in ids:
            raise ValueError(f"duplicate id {record['id']}")
        ids.add(record["id"])
        rows.append(to_sft_row(record))
    return rows


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows, path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="canonical split or candidate JSONL")
    parser.add_argument("output", type=Path, help="Halo SFT JSONL (id, family, messages)")
    args = parser.parse_args(argv)
    records = read_jsonl(args.input)
    rows = convert_records(records)
    write_jsonl(rows, args.output)
    logger.info("converted %d of %d records (%d not kept)", len(rows), len(records), len(records) - len(rows))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.exit(main())
