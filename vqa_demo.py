"""Command-line demo. Run it with no arguments to try the sample images."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SAMPLES = Path(__file__).parent / "sample_images"
DEMO = [
    ("cat.png", "what animal is this?"),
    ("cat.png", "what color are the eyes?"),
    ("coffee.png", "what is in the cup?"),
    ("coffee.png", "is there a spoon?"),
    ("rocket.jpg", "is it day or night?"),
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask questions about an image. With no options, runs on the sample images."
    )
    parser.add_argument("-i", "--image", help="path or URL of an image")
    parser.add_argument("-q", "--question", action="append", help="can be given several times")
    parser.add_argument("-c", "--check", action="store_true", help="test whether it is a guess")
    parser.add_argument("--compare", metavar="IMAGE", help="ask about a second image too")
    parser.add_argument("--heatmap", type=Path, metavar="PNG", help="save the evidence picture")
    parser.add_argument("--grid", type=int, default=7, help="heatmap detail, 2 to 16 (default 7)")
    parser.add_argument("--report", type=Path, metavar="HTML", help="save a report on the image")
    parser.add_argument("--top-k", type=int, default=3, help="answers to show (default 3)")
    parser.add_argument("--json", action="store_true", help="print JSON")
    parser.add_argument("--model", help="Hugging Face name or folder of a BLIP VQA model")
    parser.add_argument("--original", action="store_true", help="skip the fine-tuned adapter")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    args = parser.parse_args(argv)
    if not args.image and (args.question or args.compare or args.heatmap or args.report):
        parser.error("--image is needed with these options")
    if args.heatmap and len(args.question or []) != 1:
        parser.error("--heatmap needs exactly one --question")
    if args.compare and not args.question:
        parser.error("--compare needs a --question")
    if not 2 <= args.grid <= 16:
        parser.error("--grid must be between 2 and 16")
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    if args.json and args.image and not args.question:
        parser.error("--json needs a --question")
    return args


def answer(vqa, image, name: str, question: str, args: argparse.Namespace) -> dict:
    """Ask one question, print the result unless JSON was requested, and return it."""
    check = vqa.check(image, question, args.top_k) if args.check else None
    result = check.answer if check else vqa.ask(image, question, args.top_k)
    if not args.json:
        print(f"\n[{name}] {result.question}")
        for c in result.candidates:
            bar = "#" * round(c.probability * 20)
            print(f"  {c.text:<20} {c.probability:>4.0%} {bar}")
        if check:
            print(f"  {check.verdict}: {check.explanation}")
    return {"image": name, **result.to_dict(), **({"check": check.to_dict()} if check else {})}


def chat(vqa, image, name: str, args: argparse.Namespace) -> None:
    print("Type a question, or press Enter to stop.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not question:
            return
        try:
            answer(vqa, image, name, question, args)
        except ValueError as exc:
            print(f"  {exc}")


def run(args: argparse.Namespace) -> None:
    from vqa import VQA, load_image

    images = [(name, load_image(name)) for name in (args.image, args.compare) if name]
    print("Loading the model (the first run downloads about 1.5 GB)...", file=sys.stderr)
    vqa = VQA.load(args.model, args.device, None if args.original else "auto")

    if not images:
        rows = [answer(vqa, load_image(SAMPLES / n), n, q, args) for n, q in DEMO]
    else:
        rows = [answer(vqa, im, n, q, args) for q in args.question or [] for n, im in images]
    if args.json:
        print(json.dumps(rows, indent=2))
    if not images:
        return

    name, image = images[0]
    if args.heatmap:
        heat = vqa.heatmap(image, args.question[0], args.grid)
        heat.overlay.save(args.heatmap)
        note = "" if heat.localized else " No single region mattered, so nothing is highlighted."
        print(
            f"Saved {args.heatmap}. Largest drop: {heat.max_drop * 100:.0f} points.{note}",
            file=sys.stderr,
        )
    if args.report:
        from vqa.report import inspect, to_html

        args.report.write_text(to_html(image, inspect(vqa, image)), encoding="utf-8")
        print(f"Saved {args.report}", file=sys.stderr)
    if not args.question and not args.report:
        chat(vqa, image, name, args)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run(args)
    except (ValueError, OSError) as exc:  # bad image, or the model could not be loaded
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
