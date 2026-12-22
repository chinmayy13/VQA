"""Ask questions about an image, and test how much the answer depends on the image."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from PIL import Image

from .text import clean_question, normalize, paraphrase

GRAY = (123, 117, 104)  # mean color of the model's training images, so "nothing to see"

# Rules of thumb for Check.verdict, not calibrated values. See "Limits" in the README.
MIN_LIFT = 0.15
MIN_CONFIDENCE = 0.35
# Below this drop in probability, no single region of the image explains the answer.
MIN_DROP = 0.10
# Each cover is this many grid squares wide. On coffee.png, three squares found both the
# spoon and the coffee, two found only the spoon, and one found neither.
COVER = 3
GRID = 7


@dataclass
class Candidate:
    text: str
    probability: float
    variants: list[str] = field(default_factory=list)  # spellings that were merged


@dataclass
class Answer:
    question: str
    candidates: list[Candidate]

    @property
    def text(self) -> str:
        return self.candidates[0].text

    @property
    def confidence(self) -> float:
        return self.candidates[0].probability

    def to_dict(self) -> dict:
        return {"answer": self.text, "confidence": self.confidence, **asdict(self)}


@dataclass
class Check:
    """Result of asking again without the image, and again in other words."""

    answer: Answer
    blind_answer: str  # what the model says when it sees a plain gray picture
    blind_probability: float  # probability of the real answer on the gray picture
    rephrased: list[tuple[str, str, bool]]  # question, answer, agrees

    @property
    def lift(self) -> float:
        """Probability that the image added to the answer."""
        return self.answer.confidence - self.blind_probability

    @property
    def verdict(self) -> str:
        same = normalize(self.blind_answer) == normalize(self.answer.text)
        if same and self.lift < MIN_LIFT:
            return "guess"
        if self.answer.confidence < MIN_CONFIDENCE or not all(ok for *_, ok in self.rephrased):
            return "shaky"
        return "guess" if self.lift < MIN_LIFT else "grounded"

    @property
    def explanation(self) -> str:
        if self.verdict == "guess":
            return "Without the image, this answer is about as likely."
        if self.verdict == "grounded":
            return (
                "The image made this answer more likely, "
                "and rewording the question did not change it."
            )
        changed = [a for _, a, ok in self.rephrased if not ok]
        if changed:
            return f"Reworded, the same question got: {', '.join(changed)}."
        return "The model is not confident in this answer."

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "explanation": self.explanation,
            "blind_answer": self.blind_answer,
            "blind_probability": self.blind_probability,
            "lift": self.lift,
            "rephrased": [
                {"question": q, "answer": a, "agrees": ok} for q, a, ok in self.rephrased
            ],
        }


@dataclass
class Heatmap:
    """How far the answer's probability falls when each part of the image is covered."""

    answer: Answer
    # Drop for the cover centered on each square; negative where covering helped.
    drops: np.ndarray
    image: Image.Image

    @property
    def max_drop(self) -> float:
        return float(self.drops.max())

    @property
    def localized(self) -> bool:
        return self.max_drop >= MIN_DROP

    @property
    def focus(self) -> np.ndarray:
        """Importance of each square from 0 to 1.

        Several covers hide each square. Averaging them puts the highlight on the object
        itself; the single strongest cover is often centered to one side of it.
        """
        if not self.localized:
            return np.zeros_like(self.drops)
        reach = (COVER - 1) // 2
        rows, cols = self.drops.shape
        shared = np.array(
            [
                [
                    self.drops[
                        max(r - reach, 0) : r + reach + 1, max(c - reach, 0) : c + reach + 1
                    ].mean()
                    for c in range(cols)
                ]
                for r in range(rows)
            ]
        )
        return np.clip(shared / max(float(shared.max()), 1e-6), 0, 1)

    @property
    def overlay(self) -> Image.Image:
        """Keep the important regions in color and fade the rest to dark gray."""
        if not self.localized:
            return self.image.copy()
        heat = Image.fromarray((self.focus * 255).astype(np.uint8))
        heat = heat.resize(self.image.size, Image.Resampling.BICUBIC)
        faded = self.image.convert("L").point(lambda v: int(v * 0.35)).convert("RGB")
        return Image.composite(self.image, faded, heat)


class VQA:
    def __init__(self, backend):
        self.backend = backend
        self._cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._lock = threading.Lock()
        self._blank = Image.new("RGB", (384, 384), GRAY)

    @classmethod
    def load(
        cls, model: str | None = None, device: str = "auto", adapter: str | None = "auto"
    ) -> VQA:
        """Load BLIP. With "auto", the fine-tuned adapter is used with the default model."""
        from .backend import BlipBackend

        return cls(BlipBackend.load(model, device, adapter))

    def ask(self, image: Image.Image, question: str, top_k: int = 5) -> Answer:
        question = clean_question(question)
        return self._ask(self._embed(image), question, top_k)

    def check(
        self, image: Image.Image, question: str, top_k: int = 5, answer: Answer | None = None
    ) -> Check:
        """Answer, then ask the same thing on a gray picture and in two other wordings.

        Pass ``answer`` if the question was already asked, to save time.
        """
        answer = answer or self.ask(image, question, top_k)
        blank = self._embed(self._blank)
        blind = self._ask(blank, answer.question, top_k)
        rephrased = []
        for other in paraphrase(question):
            reply = self._ask(self._embed(image), other, top_k).text
            rephrased.append((other, reply, normalize(reply) == normalize(answer.text)))
        return Check(
            answer=answer,
            blind_answer=blind.text,
            blind_probability=self._probability(blank, answer)[0],
            rephrased=rephrased,
        )

    def scan(
        self, image: Image.Image, answer: Answer, grid: int = GRID, batch_size: int = 8
    ) -> Iterator[list[float]]:
        """Cover the area around each grid square and yield how far that lowers the answer.

        Squares go row by row. Each step yields the drops for the next few of them.
        """
        if not 2 <= grid <= 16:
            raise ValueError("grid must be between 2 and 16.")
        width, height = image.width / grid, image.height / grid
        reach = (COVER - 1) // 2  # squares covered on each side of the middle one
        boxes = [
            (
                round(max(c - reach, 0) * width),
                round(max(r - reach, 0) * height),
                round(min(c + reach + 1, grid) * width),
                round(min(r + reach + 1, grid) * height),
            )
            for r in range(grid)
            for c in range(grid)
        ]
        for start in range(0, len(boxes), batch_size):
            batch = []
            for box in boxes[start : start + batch_size]:
                covered = image.copy()
                covered.paste(GRAY, box)
                batch.append(covered)
            scores = self._probability(self.backend.encode(batch), answer)
            yield [answer.confidence - score for score in scores]

    def heatmap(self, image: Image.Image, question: str, grid: int = GRID) -> Heatmap:
        """Find the part of the image that the answer depended on."""
        answer = self.ask(image, question)
        drops = [drop for step in self.scan(image, answer, grid) for drop in step]
        return Heatmap(answer, np.array(drops).reshape(grid, grid), image)

    def _embed(self, image: Image.Image) -> torch.Tensor:
        """Encode an image, or reuse the encoding if it was seen recently."""
        key = hashlib.sha1(repr(image.size).encode() + image.tobytes()).hexdigest()
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        embeds = self.backend.encode([image])
        with self._lock:
            self._cache[key] = embeds
            while len(self._cache) > 8:
                self._cache.popitem(last=False)
        return embeds

    def _ask(self, embeds: torch.Tensor, question: str, top_k: int) -> Answer:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        # Search a little wider than asked, because the exact scores can reorder the beams.
        texts = self.backend.propose(embeds, question, max(top_k, 5))
        if not texts:
            return Answer(question, [Candidate("(no answer)", 0.0, [])])
        scores = self.backend.score(embeds, question, texts)[0].exp().tolist()
        merged: dict[str, Candidate] = {}
        for text, p in sorted(zip(texts, scores, strict=True), key=lambda pair: -pair[1]):
            entry = merged.setdefault(normalize(text), Candidate(text, 0.0))
            entry.probability += p
            entry.variants.append(text)
        ranked = sorted(merged.values(), key=lambda c: -c.probability)
        return Answer(question, ranked[:top_k])

    def _probability(self, embeds: torch.Tensor, answer: Answer) -> list[float]:
        """Probability of the top answer, in any of its spellings, for each image."""
        variants = answer.candidates[0].variants
        if not variants:
            return [0.0] * len(embeds)
        return self.backend.score(embeds, answer.question, variants).exp().sum(-1).tolist()
