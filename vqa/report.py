"""Look around an image by asking a tree of questions, where each answer picks the next one."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from html import escape

from PIL import Image

from .engine import VQA, Check
from .text import normalize


@dataclass
class Finding:
    topic: str
    check: Check


def inspect(vqa: VQA, image: Image.Image) -> list[Finding]:
    """Ask about the subject, people and place, following up only where it makes sense."""
    findings: list[Finding] = []

    def ask(topic: str, question: str) -> str:
        check = vqa.check(image, question)
        findings.append(Finding(topic, check))
        # A guess must not steer the follow-up questions.
        return "" if check.verdict == "guess" else normalize(check.answer.text)

    subject = ask("Subject", "what is the main object in the picture?")
    if subject and subject not in ("yes", "no"):
        ask("Subject", f"what color is the {subject}?")
        ask("Subject", f"where is the {subject}?")
    if ask("Living things", "are there any people?") == "yes":
        ask("Living things", "how many people are there?")
        ask("Living things", "what are the people doing?")
    if ask("Living things", "is there an animal?") == "yes":
        ask("Living things", "what animal is it?")
    place = ask("Place", "is this indoors or outdoors?")
    if "outdoor" in place or place == "outside":
        ask("Place", "is it day or night?")
        ask("Place", "how is the weather?")
    elif "indoor" in place or place == "inside":
        ask("Place", "what room is this?")
    return findings


_STYLE = """
body{font:16px/1.5 system-ui,sans-serif;max-width:760px;margin:40px auto;padding:0 20px;
color:#191919;background:#fff}
img{max-width:100%;border-radius:8px}h2{font-size:1.1rem;margin:2rem 0 .3rem}
table{width:100%;table-layout:fixed;border-collapse:collapse}
td,th{padding:.5rem .6rem .5rem 0;text-align:left;
border-bottom:1px solid #ddd;vertical-align:top}th{color:#666;font-weight:500;font-size:.85rem}
th:nth-child(1){width:34%}th:nth-child(2){width:18%}th:nth-child(3){width:14%}
td:nth-child(3){font-variant-numeric:tabular-nums}small{color:#666}
@media(prefers-color-scheme:dark){body{color:#efefef;background:#191919}
td,th{border-color:#3a3a3a}th,small{color:#9c9c9c}}
"""


def to_html(image: Image.Image, findings: list[Finding], title: str = "Image report") -> str:
    """A single HTML file with the image inside it, so it can be shared as is."""
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=88)
    picture = base64.b64encode(buffer.getvalue()).decode()
    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>{escape(title)}</title><style>{_STYLE}</style><h1>{escape(title)}</h1>",
        f'<img alt="The image this report is about" src="data:image/jpeg;base64,{picture}">',
    ]
    for topic in dict.fromkeys(f.topic for f in findings):
        parts.append(
            f"<h2>{escape(topic)}</h2><table><tr><th>Question<th>Answer<th>Confidence<th>Check</tr>"
        )
        for check in (f.check for f in findings if f.topic == topic):
            parts.append(
                f"<tr><td>{escape(check.answer.question)}<td><b>{escape(check.answer.text)}</b>"
                f"<td>{check.answer.confidence:.0%}<td>{check.verdict}"
                f"<br><small>{escape(check.explanation)}</small></tr>"
            )
        parts.append("</table>")
    parts.append("<p><small>Answers come from a BLIP model and can be wrong.</small></p></html>")
    return "".join(parts)
