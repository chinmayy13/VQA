"""Draw simple scenes whose correct answers are known, for use as a small benchmark.

python -m vqa.scenes --out scenes --count 20 --seed 1
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

COLORS = {
    "red": "#d62828",
    "blue": "#1d5fd1",
    "green": "#2a9d3a",
    "yellow": "#f5c518",
    "black": "#1a1a1a",
}
SHAPES = ("circle", "square", "triangle")
SIZE = 480


def draw_scene(rng: random.Random) -> tuple[Image.Image, list[tuple[str, str]]]:
    """Return an image and its objects as (color, shape), placed on a 3x3 grid."""
    scale = 2  # drawn large and reduced, for smooth edges
    image = Image.new("RGB", (SIZE * scale, SIZE * scale), "#f4f1ea")
    draw = ImageDraw.Draw(image)
    cell = SIZE * scale // 3
    objects = []
    for spot in rng.sample(range(9), rng.randint(1, 5)):
        color, shape = rng.choice(list(COLORS)), rng.choice(SHAPES)
        objects.append((color, shape))
        r = rng.randint(cell // 4, cell * 2 // 5)
        x, y = spot % 3 * cell + cell // 2, spot // 3 * cell + cell // 2
        if shape == "circle":
            draw.ellipse((x - r, y - r, x + r, y + r), fill=COLORS[color])
        elif shape == "square":
            draw.rectangle((x - r, y - r, x + r, y + r), fill=COLORS[color])
        else:
            draw.polygon([(x, y - r), (x - r, y + r), (x + r, y + r)], fill=COLORS[color])
    return image.resize((SIZE, SIZE), Image.Resampling.LANCZOS), objects


def questions_for(objects: list[tuple[str, str]], rng: random.Random) -> list[dict]:
    """Questions with one clear answer. Every scene gets one "yes" and one "no" question."""
    items = [{"type": "count", "question": "how many shapes are there?", "answers": [len(objects)]}]
    shapes = [shape for _, shape in objects]
    unique = [(c, s) for c, s in objects if shapes.count(s) == 1]
    if unique:
        color, shape = rng.choice(unique)
        items.append(
            {"type": "color", "question": f"what color is the {shape}?", "answers": [color]}
        )
    absent = [(c, s) for c in COLORS for s in SHAPES if (c, s) not in objects]
    for (color, shape), answer in ((rng.choice(objects), "yes"), (rng.choice(absent), "no")):
        items.append(
            {"type": "yes/no", "question": f"is there a {color} {shape}?", "answers": [answer]}
        )
    for item in items:
        item["answers"] = [str(a) for a in item["answers"]]
    return items


def write_scenes(out: Path, count: int, seed: int) -> Path:
    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    items = []
    for i in range(1, count + 1):
        image, objects = draw_scene(rng)
        name = f"scene_{i:02d}.png"
        image.save(out / name)
        items += [{"image": name, **q} for q in questions_for(objects, rng)]
    path = out / "questions.json"
    path.write_text(json.dumps(items, indent=2) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw a benchmark with known answers.")
    parser.add_argument("--out", type=Path, default=Path("scenes"))
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    print(f"Wrote {write_scenes(args.out, args.count, args.seed)}")


if __name__ == "__main__":
    main()
