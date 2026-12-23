"""Record the model's real replies for the two demos on the start page.

    python tools/record_demo.py

The page can then show them at once, even while the model is still loading. Run this again
after changing the model.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vqa import VQA, load_image  # noqa: E402
from vqa.engine import COVER, GRAY, GRID  # noqa: E402

COVERS = [
    ("coffee.png", "is there a spoon?"),
    ("coffee.png", "what is in the cup?"),
    ("cat.png", "what color are the eyes?"),
]
VERDICTS = [
    ("cat.png", "how many eyes can you see?"),
    ("cat.png", "how many legs does the cat have?"),
    ("cat.png", "how old is the cat?"),
]


def covered(image, row: int, col: int):
    """The image with a gray cover centered on one grid square."""
    reach = COVER // 2
    box = (
        round(max(0, col - reach) * image.width / GRID),
        round(max(0, row - reach) * image.height / GRID),
        round(min(GRID, col + reach + 1) * image.width / GRID),
        round(min(GRID, row + reach + 1) * image.height / GRID),
    )
    copy = image.copy()
    copy.paste(GRAY, box)
    return copy


def main() -> None:
    vqa = VQA.load()
    covers, verdicts = [], []
    for name, question in COVERS:
        image = load_image(ROOT / "sample_images" / name)
        answer = vqa.ask(image, question)
        drops = [float(d) for step in vqa.scan(image, answer) for d in step]
        said = [
            vqa.ask(covered(image, row, col), question).text
            for row in range(GRID)
            for col in range(GRID)
        ]
        covers.append(
            {
                "photo": name,
                "question": question,
                "answer": answer.text,
                "confidence": round(answer.confidence, 4),
                "drops": [round(d, 4) for d in drops],
                "said": said,
            }
        )
        print(question, answer.text, f"{max(drops):.2f}", flush=True)
    for name, question in VERDICTS:
        check = vqa.check(load_image(ROOT / "sample_images" / name), question)
        verdicts.append(
            {
                "photo": name,
                "question": question,
                "answer": check.answer.text,
                "confidence": check.answer.confidence,
                **check.to_dict(),
            }
        )
        print(question, check.answer.text, check.verdict, flush=True)
    out = ROOT / "web" / "recorded.json"
    out.write_text(json.dumps({"covers": covers, "verdicts": verdicts}, indent=1) + "\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
