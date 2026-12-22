import pytest

pytest.importorskip("gradio")

import app  # noqa: E402
from vqa import VQA  # noqa: E402
from vqa.engine import Answer, Candidate  # noqa: E402


def test_app_builds(color_backend):
    assert app.build(VQA(color_backend))


def test_answer_html_is_escaped():
    html = app.answer_html(Answer("q?", [Candidate("<img onerror=x>", 0.5, [])]))
    assert "<img" not in html
