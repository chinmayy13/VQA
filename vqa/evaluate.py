"""Measure accuracy on a set of questions, with and without the image.

    python -m vqa.evaluate sample_images/questions.json

The file is a list of {"image", "question", "answers", "type"}. Image paths are
relative to the file. An answer counts as right if it matches any listed answer
after normalization.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from .engine import VQA
from .images import ImageError, load_image
from .text import normalize


def evaluate(vqa: VQA, path: Path) -> dict:
    items = json.loads(path.read_text())
    if not items:
        raise ValueError(f"{path} has no questions.")
    rows = []
    for item in items:
        image = load_image(path.parent / item["image"])
        accepted = {normalize(a) for a in item["answers"]}
        started = time.perf_counter()
        check = vqa.check(image, item["question"])
        rows.append(
            {
                **item,
                "predicted": check.answer.text,
                "confidence": round(check.answer.confidence, 4),
                "verdict": check.verdict,
                "correct": normalize(check.answer.text) in accepted,
                "blind_probability": round(check.blind_probability, 4),
                "blind_predicted": check.blind_answer,
                "blind_correct": normalize(check.blind_answer) in accepted,
                "seconds": round(time.perf_counter() - started, 3),
            }
        )
    return {
        "overall": _summary(rows),
        "by_type": _group(rows, "type"),
        "by_verdict": _group(rows, "verdict"),
        "rows": rows,
    }


def _summary(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "questions": n,
        "accuracy": sum(r["correct"] for r in rows) / n,
        "blind_accuracy": sum(r["blind_correct"] for r in rows) / n,
    }


def _group(rows: list[dict], key: str) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row.get(key, "other")].append(row)
    return {name: _summary(group) for name, group in sorted(groups.items())}


def to_markdown(result: dict) -> str:
    lines = [
        "| Group | Questions | Accuracy | Accuracy without the image |",
        "|---|---:|---:|---:|",
    ]
    groups = [("**All**", result["overall"])]
    groups += [(f"Type: {k}", v) for k, v in result["by_type"].items()]
    groups += [(f"Verdict: {k}", v) for k, v in result["by_verdict"].items()]
    for name, s in groups:
        lines.append(
            f"| {name} | {s['questions']} | {s['accuracy']:.0%} | {s['blind_accuracy']:.0%} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure VQA accuracy.")
    parser.add_argument("questions", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--original", action="store_true", help="skip the fine-tuned adapter")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--json", type=Path, help="also write every prediction to this file")
    args = parser.parse_args()
    try:
        if not args.questions.is_file():
            raise ValueError(f"No such file: {args.questions}")
        adapter = None if args.original else "auto"
        result = evaluate(VQA.load(args.model, args.device, adapter), args.questions)
    except (ImageError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(to_markdown(result))
    wrong = [r for r in result["rows"] if not r["correct"]]
    if wrong:
        print("\nWrong answers:")
    for r in wrong:
        print(
            f"  {r['image']}: {r['question']} said {r['predicted']!r}, "
            f"expected {' or '.join(r['answers'])} ({r['verdict']})"
        )
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
