"""Execute isolated wrong-semantics variants without adding them to training."""

import json

from competition.output_prediction.pilot.labeler import require_python_version

from .build_state_corpus import read_trace
from .state_cases import candidates

# Each edit implements a plausible first error from the prior replay.
CHECKS = (
    ("v048-state-01", "Treat a negative stop as exact zero", "if width == 0:", "if width <= 0:"),
    ("v048-state-03", "Skip the terminal print", 'print("seen", saved)', 'if count != 1: print("seen", saved)'),
    ("v048-state-05", "Drop the child return on unwind", "return fee + partial", "return fee + 2"),
    ("v048-state-08", "Relay when the current frame replaces the value", "return answer * 2", "return answer"),
    ("v048-state-09", "Restart the iterator at the second consumer", '"".join(items)', '"".join(codes())'),
    ("v048-state-11", "Consume an extra item after short-circuit", "print(hit)", "next(stream, None)\nprint(hit)"),
    ("v048-state-13", "Ignore the delegated return value", "yield fee - 1", "yield -1"),
    (
        "v048-state-15",
        "Pull once past the recursive stop",
        "if not mark:\n        return 1",
        "if not mark:\n        next(source)\n        return 1",
    ),
)


def main():
    python = require_python_version()
    cases = {case["id"]: case for case in candidates()}
    results = []
    for row_id, failure, before, after in CHECKS:
        row = cases[row_id]
        if row["code"].count(before) != 1:
            raise ValueError(f"{row_id}: ambiguous or absent mutation")
        original, _ = read_trace(row)
        modified, _ = read_trace({**row, "code": row["code"].replace(before, after, 1)})
        if original == modified:
            raise ValueError(f"{row_id}: the failure does not change the observed stdout")
        results.append({"id": row_id, "failure": failure, "stdout": original, "mutation_stdout": modified})
    print(json.dumps({"python": python, "checks": results}, indent=2))  # noqa: T201 - CLI result


if __name__ == "__main__":
    main()
