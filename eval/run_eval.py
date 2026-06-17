"""Offline eval harness — scores extraction against golden documents.

Field-level precision / recall / F1, micro-averaged over every expected field
in `eval/golden/*.json`. Exits non-zero if F1 drops below MIN_F1, so CI fails
on a regression — the discipline the `production-ai-warstory` post is about.

Runs against whatever provider DOCEXTRACT_PROVIDER selects (mock by default,
so it needs no API key).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from docextract.agent import extract_record
from docextract.config import get_settings
from docextract.providers import get_provider

# Load-bearing: the mock can't pull name/company from unlabelled prose
# (see 05_prose.json), so it scores ~0.94 — the threshold has real headroom and
# a genuine extraction regression (e.g. losing email/intent) drops below it.
MIN_F1 = 0.85
GOLDEN_DIR = Path(__file__).parent / "golden"


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def main() -> int:
    settings = get_settings()
    provider = get_provider(settings)

    tp = fp = fn = 0
    rows: list[str] = []

    for path in sorted(GOLDEN_DIR.glob("*.json")):
        case = json.loads(path.read_text())
        expected: dict[str, str] = case["expected"]
        result = extract_record(case["text"], provider, settings)
        record = result["record"] or {}

        correct = 0
        for field, want in expected.items():
            got = (record.get(field) or {}).get("value")
            if got is not None and _norm(str(got)) == _norm(str(want)):
                tp += 1
                correct += 1
            else:
                fn += 1  # expected but missing/wrong
        # produced content fields not in expected = false positives
        for field, cell in record.items():
            if field == "source_quote":
                continue
            if cell.get("value") and field not in expected:
                fp += 1
        rows.append(
            f"  {path.name:18s} {correct}/{len(expected)} fields  "
            f"status={result['status']} conf={result['confidence']}"
        )

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    print(f"docextract eval — provider={provider.name}, {len(rows)} golden docs")
    print("\n".join(rows))
    print(f"\n  precision={precision:.3f}  recall={recall:.3f}  F1={f1:.3f}  (min {MIN_F1})")

    if f1 < MIN_F1:
        print(f"\nFAIL: F1 {f1:.3f} below threshold {MIN_F1}", file=sys.stderr)
        return 1
    print("\nPASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
