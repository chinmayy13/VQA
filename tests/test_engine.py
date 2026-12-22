import pytest
from PIL import Image

from vqa import VQA, Answer, Candidate, Check
from vqa.report import inspect, to_html


@pytest.fixture
def corner():
    """White, with red only in the top left."""
    image = Image.new("RGB", (280, 280), "white")
    image.paste("#ff0000", (0, 0, 80, 80))
    return image


@pytest.fixture
def vqa(color_backend):
    return VQA(color_backend)


def test_spellings_are_merged_and_ranked(vqa, corner):
    answer = vqa.ask(corner, "how many cats are there?")
    assert [c.text for c in answer.candidates] == ["2", "3"]
    assert answer.confidence == pytest.approx(0.8)
    assert answer.candidates[0].variants == ["2", "two"]


def test_an_answer_that_ignores_the_image_is_a_guess(vqa, corner):
    check = vqa.check(corner, "how many cats are there?")
    assert check.verdict == "guess"
    assert check.lift == pytest.approx(0)


def test_an_answer_that_needs_the_image_is_grounded(vqa, corner):
    check = vqa.check(corner, "which color is in the corner?")
    assert (check.answer.text, check.blind_answer) == ("red", "gray")
    assert check.lift > 0.5
    assert check.verdict == "grounded"


def test_a_changed_answer_after_rewording_is_shaky(vqa, corner):
    check = vqa.check(corner, "what color is the corner?")
    assert check.verdict == "shaky"
    assert "blue" in check.explanation


def test_heatmap_finds_the_region(vqa, corner):
    seen = []
    heat = vqa.heatmap(corner, "which color is in the corner?", grid=7, progress=seen.append)
    assert heat.localized
    assert heat.drops[0, 0] == pytest.approx(heat.max_drop)
    assert abs(heat.drops[3:, :]).max() == abs(heat.drops[:, 3:]).max() == pytest.approx(0)
    assert seen[-1] == 1
    # Kept in colour where it mattered, faded elsewhere.
    assert heat.overlay.getpixel((20, 20))[0] > 200
    assert max(heat.overlay.getpixel((260, 260))) < 110


def test_heatmap_says_when_nothing_mattered(vqa, corner):
    heat = vqa.heatmap(corner, "how many cats are there?", grid=3)
    assert not heat.localized
    assert heat.overlay.tobytes() == corner.tobytes()


def test_an_image_is_encoded_once(vqa, corner, color_backend):
    for question in ("a?", "b?", "c?"):
        vqa.ask(corner, question)
    assert color_backend.encoded == 1


def test_empty_question_is_rejected(vqa, corner):
    with pytest.raises(ValueError, match="empty"):
        vqa.ask(corner, " ?? ")


def test_report_escapes_model_output(vqa, corner):
    findings = inspect(vqa, corner)
    findings[0].check.answer.candidates[0].text = "<script>x</script>"
    html = to_html(corner, findings)
    assert "<script>" not in html
    assert "data:image/jpeg;base64," in html


@pytest.mark.parametrize(
    ("confidence", "blind", "blind_answer", "agrees", "verdict"),
    [
        (0.9, 0.2, "cat", True, "grounded"),  # same answer, but the image made it far surer
        (0.9, 0.8, "cat", True, "guess"),
        (0.4, 0.38, "dog", True, "guess"),  # different answer, yet the image added nothing
        (0.2, 0.0, "dog", True, "shaky"),
        (0.9, 0.1, "dog", False, "shaky"),
    ],
)
def test_verdicts(confidence, blind, blind_answer, agrees, verdict):
    answer = Answer("what is it?", [Candidate("cat", confidence, ["cat"])])
    check = Check(answer, blind_answer, blind, [("is it?", "cat" if agrees else "cow", agrees)])
    assert check.verdict == verdict
    assert check.explanation
