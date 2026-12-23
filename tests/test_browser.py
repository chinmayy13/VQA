"""The version of the site without a server repeats this logic in JavaScript. Both must agree."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from transformers import BertTokenizerFast

from vqa.engine import GRID, Answer, Candidate, Check, Heatmap
from vqa.text import clean_question, normalize, paraphrase

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")

QUESTIONS = [
    "How many people are there?",
    "how many red cups are visible on the table",
    "Is there a dog?",
    "are there any  birds in the sky ?",
    "is there water?",
    "What color is the saucer?",
    "what colour are the cats?",
    "What is the man doing?",
    "where is the spoon?!",
    "Is it day or night...",
]
ANSWERS = [
    "Two.", "2", "The cat", "none", "1,000 people", "3.5", "a.b", "t-shirt", "café", "yes!",
    "an  apple", "it's", "twelve", "U.S.", "snake_case", "½", "",
]  # fmt: skip
WORDS = (
    "[PAD] [UNK] [CLS] [SEP] what is it ' s . , ? ! - a the cafe un ##believ ##able ##s 日 2 don t"
)
TEXTS = [
    "What is it?", "Café", "unbelievables", "it's a 日 cafe.", "xyz", "what's   the\tcafe-cafe!",
    "don't, 2", "UNbelievable", "x" * 120,
]  # fmt: skip
SIZES = [(1024, 683), (300, 451), (384, 384), (7, 7), (1000, 101)]


def make_check(confidence, blind, probability, agrees):
    answer = Answer("q?", [Candidate("Two", confidence, ["Two"])])
    return Check(answer, blind, probability, [("a?", "2", True), ("b?", "x", agrees)])


CHECKS = [
    make_check(c, b, p, a)
    for c in (0.2, 0.36, 0.9)
    for b in ("2", "red")
    for p in (0.02, 0.3, 0.8)
    for a in (True, False)
]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    small = rng.integers(0, 256, (9, 13, 3), dtype=np.uint8)
    picture = Image.fromarray(small).resize((130, 47), Image.Resampling.BICUBIC)
    drops = [rng.normal(0.1, 0.2, GRID * GRID), np.full(GRID * GRID, 0.05)]
    return {"picture": picture, "drops": drops}


@pytest.fixture(scope="module")
def browser(data):
    rgba = data["picture"].convert("RGBA")
    message = {
        "vocabulary": WORDS.split(),
        "questions": QUESTIONS,
        "answers": ANSWERS,
        "texts": TEXTS,
        "picture": {
            "width": rgba.width,
            "height": rgba.height,
            "data": np.asarray(rgba).flatten().tolist(),
        },
        "side": 31,
        "sizes": SIZES,
        "checks": [
            {
                "answer": check.answer.to_dict(),
                "blind": check.blind_answer,
                "probability": check.blind_probability,
                "rephrased": check.to_dict()["rephrased"],
            }
            for check in CHECKS
        ],
        "drops": [drops.tolist() for drops in data["drops"]],
    }
    script = Path(__file__).with_name("browser.mjs")
    run = subprocess.run(
        ["node", script], input=json.dumps(message), capture_output=True, text=True, timeout=60
    )
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def test_text_rules(browser):
    assert browser["normalized"] == [normalize(a) for a in ANSWERS]
    assert browser["cleaned"] == [clean_question(q) for q in QUESTIONS]
    assert browser["reworded"] == [paraphrase(q) for q in QUESTIONS]


def test_word_pieces(browser, tmp_path):
    (tmp_path / "vocab.txt").write_text("\n".join(WORDS.split()), encoding="utf-8")
    tokenizer = BertTokenizerFast.from_pretrained(tmp_path)
    expected = [tokenizer(text).input_ids for text in TEXTS]
    assert browser["pieces"] == expected
    assert browser["joined"] == [tokenizer.decode(e, skip_special_tokens=True) for e in expected]


def test_resizing_matches_pillow(browser, data):
    expected = data["picture"].resize((31, 31), Image.Resampling.BICUBIC)
    difference = np.abs(np.array(browser["resized"]) - np.asarray(expected).flatten().astype(int))
    assert difference.max() <= 1


def test_covers(browser):
    for (width, height), boxes in zip(SIZES, browser["covers"], strict=True):
        w, h = width / GRID, height / GRID
        expected = [
            [
                round(max(c - 1, 0) * w),
                round(max(r - 1, 0) * h),
                round(min(c + 2, GRID) * w),
                round(min(r + 2, GRID) * h),
            ]
            for r in range(GRID)
            for c in range(GRID)
        ]
        assert boxes == expected


def test_verdicts(browser):
    for check, found in zip(CHECKS, browser["verdicts"], strict=True):
        expected = check.to_dict()
        assert found["verdict"] == expected["verdict"]
        assert found["lift"] == pytest.approx(expected["lift"])


def test_evidence(browser, data):
    for drops, found in zip(data["drops"], browser["summaries"], strict=True):
        heat = Heatmap(CHECKS[0].answer, drops.reshape(GRID, GRID), data["picture"])
        assert found["localized"] == heat.localized
        assert found["max_drop"] == pytest.approx(heat.max_drop)
        assert found["focus"] == pytest.approx(heat.focus.flatten().tolist(), abs=0.001)
