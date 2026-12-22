"""Text helpers: answer normalisation and question paraphrasing."""

from __future__ import annotations

import re

_NUMBERS = {
    w: str(i)
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve".split()
    )
}
_NUMBERS["none"] = "0"
_ARTICLES = {"a", "an", "the"}


def normalize(answer: str) -> str:
    """Reduce an answer to a comparable form ("Two." and "2" become the same)."""
    # Thousands separators and decimal points are part of a number; other punctuation is not.
    text = re.sub(r"(?<=\d),(?=\d)", "", answer.lower())
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)
    text = re.sub(r"[^\w\s.]", " ", text)
    words = [_NUMBERS.get(w, w) for w in text.split() if w not in _ARTICLES]
    return " ".join(words)


def clean_question(question: str) -> str:
    """Lower-case, collapse whitespace and end with a question mark."""
    text = " ".join(question.split()).lower().rstrip("?.! ")
    if not text:
        raise ValueError("The question is empty.")
    return text + "?"


# (pattern, rewrites). The first pattern that matches is used.
_RULES: list[tuple[str, list[str]]] = [
    (
        r"how many (?P<x>.+?) (?:are|is) (?:there|visible|shown)(?P<rest>.*)",
        ["what is the number of {x}{rest}?", "how many {x} can you see{rest}?"],
    ),
    (
        r"(?:is|are) there (?P<x>(?:an?|any|some) .+)",
        ["can you see {x}?", "does the picture show {x}?"],
    ),
    (
        r"what colou?r (?P<be>is|are) (?P<x>.+)",
        ["what is the color of {x}?", "{x} {be} what color?"],
    ),
    (
        r"what (?P<be>is|are) (?P<x>.+) doing",
        ["what activity {be} {x} doing?", "what {be} {x} doing in this picture?"],
    ),
    (
        r"where (?P<be>is|are) (?P<x>.+)",
        ["what is the location of {x}?", "in what place {be} {x}?"],
    ),
]


def paraphrase(question: str) -> list[str]:
    """Return two rewordings of a question that should have the same answer."""
    q = clean_question(question)
    body = q[:-1]
    for pattern, rewrites in _RULES:
        match = re.fullmatch(pattern, body)
        if match:
            return [r.format(**match.groupdict()) for r in rewrites]
    return [f"in this picture, {q}", f"look at the image. {q}"]
