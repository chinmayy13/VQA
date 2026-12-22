"""Test models. Neither needs a download.

tiny_backend: a real BLIP network, very small and untrained. Tests the model code.
ColorBackend: a stand-in that "sees" how red each image is. Tests the logic on top.
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from vqa.backend import BlipBackend  # noqa: E402

WORDS = "yes no red blue green cat dog two what color is the how many are there ? 1 2".split()


@pytest.fixture(scope="session")
def tiny_backend(tmp_path_factory):
    from transformers import (
        BertTokenizer,
        BlipConfig,
        BlipForQuestionAnswering,
        BlipImageProcessor,
        BlipProcessor,
    )

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "[DEC]", *WORDS]
    path = tmp_path_factory.mktemp("tok") / "vocab.txt"
    path.write_text("\n".join(vocab))
    tokenizer = BertTokenizer(str(path))
    size = {"hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 2}
    config = BlipConfig(
        text_config={
            **size,
            "vocab_size": len(vocab),
            "encoder_hidden_size": 32,
            "num_hidden_layers": 2,
            "bos_token_id": 5,
            "sep_token_id": 3,
            "eos_token_id": 3,
            "pad_token_id": 0,
        },
        vision_config={**size, "num_hidden_layers": 2, "image_size": 32, "patch_size": 16},
        projection_dim=32,
    )
    torch.manual_seed(0)
    processor = BlipProcessor(BlipImageProcessor(size={"height": 32, "width": 32}), tokenizer)
    return BlipBackend(BlipForQuestionAnswering(config), processor, device="cpu")


class ColorBackend:
    """Answers "red" when red is present. "how many" always gets "2", image or not."""

    def __init__(self):
        self.encoded = 0

    def encode(self, images):
        self.encoded += len(images)
        rows = []
        for image in images:
            pixels = torch.tensor(list(image.convert("RGB").resize((64, 64)).tobytes()))
            r, g, _ = pixels.view(-1, 3).float().unbind(-1)
            rows.append(((r > 180) & (g < 80)).float().mean())
        return torch.stack(rows)[:, None]

    def table(self, share, question):
        if "how many" in question or "number of" in question:
            return {"2": 0.6, "two": 0.2, "3": 0.1}
        if "what color?" in question:  # one wording of the colour question confuses it
            return {"blue": 0.7, "red": 0.2}
        p = min(0.9, 0.05 + 10 * float(share))
        return {"red": p, "gray": 0.95 - p}

    def propose(self, embeds, question, count=5):
        table = self.table(embeds[0, 0], question)
        return sorted(table, key=table.get, reverse=True)[:count]

    def score(self, embeds, question, answers):
        return torch.tensor(
            [[self.table(s, question).get(a, 1e-9) for a in answers] for s in embeds[:, 0]]
        ).log()


@pytest.fixture
def color_backend():
    return ColorBackend()
