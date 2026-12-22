"""The scores must agree with what the BLIP implementation itself computes."""

import pytest
import torch
from PIL import Image

from vqa import VQA


@pytest.fixture
def pictures():
    return [Image.new("RGB", (40, 30), c) for c in ("red", "blue", "white")]


def test_score_matches_the_models_own_loss(tiny_backend, pictures):
    question, answer = "what color is the cat?", "red dog"
    score = tiny_backend.score(tiny_backend.encode(pictures[:1]), question, [answer])[0, 0]
    processor, model = tiny_backend.processor, tiny_backend.model
    inputs = processor(images=pictures[0], text=question, return_tensors="pt")
    labels = processor(text=answer, return_tensors="pt").input_ids
    labels[:, 0] = model.config.text_config.bos_token_id
    model.text_decoder.label_smoothing = 0.0
    with torch.inference_mode():
        loss = model(**inputs, labels=labels).loss
    assert score.item() == pytest.approx(-loss.item() * (labels.shape[1] - 1), rel=1e-4)


def test_batches_do_not_change_scores(tiny_backend, pictures):
    answers = ["yes", "two red dog"]  # different lengths, so one is padded
    together = tiny_backend.score(tiny_backend.encode(pictures), "how many?", answers)
    assert together.shape == (3, 2)
    for i, picture in enumerate(pictures):
        for j, answer in enumerate(answers):
            alone = tiny_backend.score(tiny_backend.encode([picture]), "how many?", [answer])
            assert together[i, j].item() == pytest.approx(alone[0, 0].item(), abs=1e-4)


def test_one_word_answers_have_total_probability_below_one(tiny_backend, pictures):
    from conftest import WORDS

    embeds = tiny_backend.encode(pictures[:1])
    total = tiny_backend.score(embeds, "is there a dog?", sorted(set(WORDS))).exp().sum()
    assert 0 < total.item() < 1


def test_full_pipeline_runs_on_a_real_blip_network(tiny_backend, pictures):
    vqa = VQA(tiny_backend)
    check = vqa.check(pictures[0], "What color is the cat")
    assert check.answer.candidates
    assert 0 <= check.answer.confidence <= 1
    heat = vqa.heatmap(pictures[0], "what color is the cat?", grid=3, batch_size=4)
    assert heat.drops.shape == (3, 3)
    assert heat.overlay.size == pictures[0].size
