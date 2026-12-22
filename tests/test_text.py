import pytest

from vqa.text import clean_question, normalize, paraphrase


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Two.", "2"),
        ("the  Red, car!", "red car"),
        ("none", "0"),
        ("1,000", "1000"),
        ("3.5", "3.5"),
        ("black and white", "black and white"),
    ],
)
def test_normalize(raw, expected):
    assert normalize(raw) == expected


def test_clean_question():
    assert clean_question("  What   IS this??") == "what is this?"


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("How many red cars are there?", "what is the number of red cars?"),
        ("how many dogs are there in the park?", "what is the number of dogs in the park?"),
        ("Is there a dog?", "can you see a dog?"),
        ("what colour are the eyes", "what is the color of the eyes?"),
        ("what is the man doing?", "what activity is the man doing?"),
        ("why is it wet?", "in this picture, why is it wet?"),
    ],
)
def test_paraphrase(question, expected):
    variants = paraphrase(question)
    assert variants[0] == expected
    assert len(variants) == 2
    assert clean_question(question) not in variants
