import json
import random
from pathlib import Path

import pytest

import vqa_demo
from vqa import VQA
from vqa.evaluate import evaluate, to_markdown
from vqa.scenes import draw_scene, questions_for, write_scenes

SAMPLES = Path(__file__).parent.parent / "sample_images"


def test_scene_answers_match_the_objects():
    rng = random.Random(3)
    for _ in range(50):
        _, objects = draw_scene(rng)
        for item in questions_for(objects, rng):
            words, answer = item["question"].rstrip("?").split(), item["answers"][0]
            if item["type"] == "count":
                assert int(answer) == len(objects)
            elif item["type"] == "color":
                assert [c for c, s in objects if s == words[-1]] == [answer]
            else:
                assert ((words[-2], words[-1]) in objects) == (answer == "yes")


def test_scenes_are_reproducible(tmp_path):
    first = write_scenes(tmp_path / "a", 3, seed=5)
    second = write_scenes(tmp_path / "b", 3, seed=5)
    assert first.read_text() == second.read_text()


def test_evaluate(color_backend, tmp_path):
    result = evaluate(VQA(color_backend), write_scenes(tmp_path, 4, seed=2))
    counts = [r for r in result["rows"] if r["type"] == "count"]
    # The stand-in always says 2, so its accuracy is the share of scenes with two shapes.
    assert result["by_type"]["count"]["accuracy"] == pytest.approx(
        sum(r["answers"] == ["2"] for r in counts) / 4
    )
    assert "| **All** |" in to_markdown(result)


def test_sample_questions_are_usable():
    items = json.loads((SAMPLES / "questions.json").read_text())
    assert items
    for item in items:
        assert (SAMPLES / item["image"]).is_file()
        assert item["question"] and item["answers"] and item["type"]


def test_cli_json(color_backend, monkeypatch, capsys):
    monkeypatch.setattr(VQA, "load", classmethod(lambda cls, *a: cls(color_backend)))
    image = str(SAMPLES / "cat.png")
    assert vqa_demo.main(["-i", image, "-q", "how many cats are there?", "-c", "--json"]) == 0
    row = json.loads(capsys.readouterr().out)[0]
    assert (row["answer"], row["check"]["verdict"]) == ("2", "guess")


def test_cli_demo_and_files(color_backend, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(VQA, "load", classmethod(lambda cls, *a: cls(color_backend)))
    assert vqa_demo.main([]) == 0
    image = str(SAMPLES / "coffee.png")
    out, page = tmp_path / "h.png", tmp_path / "r.html"
    args = ["-i", image, "-q", "which color?", "--heatmap", str(out), "--grid", "3"]
    assert vqa_demo.main([*args, "--report", str(page)]) == 0
    assert out.stat().st_size and page.stat().st_size


def test_cli_errors(capsys):
    assert vqa_demo.main(["-i", "missing.png", "-q", "what?"]) == 1
    assert "No such image" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        vqa_demo.main(["-q", "what is this?"])
